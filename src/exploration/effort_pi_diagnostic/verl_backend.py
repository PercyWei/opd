"""Native verl rollout and reference scoring for an offline diagnostic.

The fixed-width layout is adapted from THU-BPM/RLCSD, MIT, Copyright (c) 2026
BPM Team of Tsinghua University. See https://github.com/THU-BPM/RLCSD/blob/main/LICENSE
and https://github.com/THU-BPM/RLCSD/blob/main/src/self_distill_main.py#L480-L602.
"""

import asyncio
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


def build_generation_tensors(prompts, pad_token_id, prompt_width=None):
    """Left-pad exact prompt IDs and number only the attended positions."""
    if not prompts or any(len(row) == 0 for row in prompts):
        raise ValueError("Generation or scoring requires at least one nonempty prompt per row")
    longest = max(map(len, prompts))
    width = longest if prompt_width is None else prompt_width
    if width < longest:
        raise ValueError("Prompt does not fit its allotted width")

    ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    positions = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        prompt_offset = width - len(prompt)
        ids[i, prompt_offset:] = torch.as_tensor(prompt, dtype=torch.long)
        mask[i, prompt_offset:] = 1
        positions[i, prompt_offset:] = torch.arange(len(prompt))
    return {"input_ids": ids, "attention_mask": mask, "position_ids": positions}


def build_scoring_tensors(prompts, completions, pad_token_id, response_width):
    """Keep the rollout response width fixed, even if every completion ends early."""
    if len(prompts) != len(completions) or response_width < 1:
        raise ValueError("Scoring requires paired prompt/response rows and positive response width")
    if any(len(response) > response_width for response in completions):
        raise ValueError("Completion exceeds the fixed rollout response width")

    prefix = build_generation_tensors(prompts, pad_token_id)
    suffix_ids = torch.full((len(prompts), response_width), pad_token_id, dtype=torch.long)
    suffix_mask = torch.zeros_like(suffix_ids)
    suffix_positions = torch.zeros_like(suffix_ids)
    for i, (prompt, response) in enumerate(zip(prompts, completions, strict=True)):
        response_count = len(response)
        suffix_ids[i, :response_count] = torch.as_tensor(response, dtype=torch.long)
        suffix_mask[i, :response_count] = 1
        suffix_positions[i, :response_count] = torch.arange(
            len(prompt), len(prompt) + response_count
        )
    return {
        "prompts": prefix["input_ids"],
        "responses": suffix_ids,
        "response_mask": suffix_mask,
        "input_ids": torch.cat((prefix["input_ids"], suffix_ids), dim=1),
        "attention_mask": torch.cat((prefix["attention_mask"], suffix_mask), dim=1),
        "position_ids": torch.cat((prefix["position_ids"], suffix_positions), dim=1),
    }


def _data_proto_type():
    from verl.protocol import DataProto

    return DataProto


def build_generation_dataproto(
    prompts, pad_token_id, meta_info=None, data_proto=None, prompt_width=None
):
    proto = data_proto or _data_proto_type()
    raw_prompt_ids = np.empty(len(prompts), dtype=object)
    raw_prompt_ids[:] = [list(prompt) for prompt in prompts]
    return proto.from_dict(
        tensors=build_generation_tensors(prompts, pad_token_id, prompt_width),
        non_tensors={"raw_prompt_ids": raw_prompt_ids},
        meta_info=dict(meta_info or {}),
    )


def build_scoring_dataproto(prompts, completions, pad_token_id, response_width, data_proto=None):
    proto = data_proto or _data_proto_type()
    return proto.from_dict(
        tensors=build_scoring_tensors(prompts, completions, pad_token_id, response_width),
        meta_info={"temperature": 1.0, "pad_token_id": pad_token_id},
    )


def _eos_ids(value):
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


def extract_rollouts_from_dataproto(data, expected_prompts=None, eos_token_ids=None):
    """Slice the valid left-padded prefix and valid right-padded response by mask."""
    prompts = data.batch["prompts"]
    responses = data.batch["responses"]
    mask = data.batch["attention_mask"]
    width = prompts.shape[1]
    if tuple(mask.shape) != (prompts.shape[0], width + responses.shape[1]):
        raise ValueError("Rollout worker returned a malformed attention mask")
    if expected_prompts is not None and len(expected_prompts) != len(prompts):
        raise ValueError("Rollout worker returned an unexpected number of rows")
    eos_ids = _eos_ids(eos_token_ids) | _eos_ids(data.meta_info.get("eos_token_id"))
    reasons = getattr(data, "non_tensor_batch", {}).get("finish_reason")
    rows = []
    for i, (prompt, response, attention) in enumerate(zip(prompts, responses, mask, strict=True)):
        prompt_count = int(attention[:width].sum())
        response_count = int(attention[width:].sum())
        expected_mask = torch.zeros_like(attention)
        expected_mask[width - prompt_count : width + response_count] = 1
        if not prompt_count or not torch.equal(attention, expected_mask):
            raise ValueError("Rollout worker returned noncontiguous attended tokens")
        prompt_ids = prompt[width - prompt_count :].tolist()
        completion_ids = response[:response_count].tolist()
        if expected_prompts is not None and prompt_ids != list(expected_prompts[i]):
            raise ValueError(f"Rollout worker changed the prompt tokens for row {i}")
        eos_index = response_count - 1 if completion_ids and completion_ids[-1] in eos_ids else None
        reason = (
            reasons[i] if reasons is not None else ("stop" if eos_index is not None else "length")
        )
        rows.append(
            {
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": completion_ids,
                "eos_index": eos_index,
                "finish_reason": str(reason),
            }
        )
    return rows


def extract_logprobs_from_dataproto(data, completion_lengths, response_width):
    scores = data.batch["ref_log_prob"]
    if tuple(scores.shape) != (len(completion_lengths), response_width):
        raise ValueError("ref_log_prob must have the fixed rollout response width")
    result = []
    for i, (row, length) in enumerate(zip(scores, completion_lengths, strict=True)):
        if not 0 <= length <= response_width:
            raise ValueError(f"Row {i} has invalid completion length {length}")
        active = row[:length]
        if not torch.isfinite(active).all():
            raise ValueError(f"Nonfinite ref_log_prob at completion positions for row {i}")
        result.append(active.tolist())
    return result


def _optional_module(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def resolve_worker_class(worker_impl):
    """Resolve installed worker modules without hiding dependency failures."""
    modules = {"engine": "engine_workers", "fsdp": "fsdp_workers"}
    for name in ("engine", "fsdp") if worker_impl == "auto" else (worker_impl,):
        module = _optional_module(f"verl.workers.{modules[name]}")
        if module is not None and hasattr(module, "ActorRolloutRefWorker"):
            return name, module.ActorRolloutRefWorker
    raise RuntimeError(
        f"No ActorRolloutRefWorker for worker_impl={worker_impl!r} in installed verl"
    )


def build_worker_config(cfg, model_path, purpose):
    """Compose installed verl's Hydra schema and set only offline worker overrides."""
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    path = Path(verl.__file__).parent / "trainer" / "config"
    with initialize_config_dir(config_dir=str(path.resolve()), version_base=None):
        config = compose(config_name="ppo_trainer")

    worker = config.actor_rollout_ref
    settings = cfg.verl
    generation = purpose == "rollout"
    logprob = {
        "log_prob_micro_batch_size_per_gpu": settings.log_prob_micro_batch_size_per_gpu,
        "log_prob_use_dynamic_bsz": settings.use_dynamic_bsz,
        "log_prob_max_token_len_per_gpu": settings.log_prob_max_token_len_per_gpu,
    }
    with open_dict(config.trainer):
        config.trainer.n_gpus_per_node = settings.n_gpus_per_node
        config.trainer.nnodes = settings.nnodes
    with open_dict(worker.model):
        worker.model.path = model_path
        worker.model.use_remove_padding = True
        worker.model.use_fused_kernels = False
    with open_dict(worker.actor), open_dict(worker.ref):
        worker.actor.strategy = "fsdp2"
        worker.actor.use_dynamic_bsz = settings.use_dynamic_bsz
        worker.actor.ppo_mini_batch_size = settings.n_gpus_per_node * settings.nnodes
        worker.actor.ppo_max_token_len_per_gpu = settings.log_prob_max_token_len_per_gpu
        worker.ref.strategy = "fsdp2"
        worker.ref.update(logprob)
    for fsdp in (worker.actor.fsdp_config, worker.ref.fsdp_config):
        with open_dict(fsdp):
            fsdp.model_dtype = "bf16"
            fsdp.param_offload = settings.param_offload
            if "strategy" in fsdp:
                fsdp.strategy = "fsdp2"
    with open_dict(worker.rollout):
        worker.rollout.update(logprob)
        worker.rollout.name = settings.rollout_name
        worker.rollout.tensor_model_parallel_size = settings.tensor_model_parallel_size
        worker.rollout.gpu_memory_utilization = settings.gpu_memory_utilization
        worker.rollout.dtype = "bfloat16"
        worker.rollout.n = 1
        worker.rollout.prompt_length = cfg.max_model_len - cfg.sample.max_new_tokens
        worker.rollout.response_length = cfg.sample.max_new_tokens
        worker.rollout.max_model_len = cfg.max_model_len
        worker.rollout.temperature = cfg.sample.temperature if generation else 1.0
        worker.rollout.top_p = cfg.sample.top_p if generation else 1.0
        worker.rollout.top_k = cfg.sample.top_k if generation else -1
        worker.rollout.calculate_log_probs = False
        worker.rollout.free_cache_engine = False
        worker.rollout.load_format = "safetensors"
        worker.rollout.max_num_batched_tokens = max(
            worker.rollout.max_num_batched_tokens, cfg.max_model_len
        )
        if "seed" in worker.rollout or "_target_" not in worker.rollout:
            worker.rollout.seed = cfg.sample.seed
        if "enable_sleep_mode" in worker.rollout:
            worker.rollout.enable_sleep_mode = False
    OmegaConf.resolve(worker)
    return worker


class _EngineReference:
    """Convert the fixed-width DataProto to the engine's jagged TensorDict contract."""

    def __init__(self, group):
        self.group = group

    def compute_ref_log_prob(self, data):
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

        padded = data.to_tensordict()
        packed = left_right_2_no_padding(padded)
        tu.assign_non_tensor(packed, temperature=1.0, calculate_entropy=False, compute_loss=False)
        out = self.group.compute_ref_log_prob(packed)
        logprobs = no_padding_2_padding(tu.get(out, "log_probs"), packed)
        return type(data).from_dict(tensors={"ref_log_prob": logprobs.float()})


class _LegacyReference:
    def __init__(self, group, token_budget):
        self.group = group
        self.token_budget = token_budget

    def compute_ref_log_prob(self, data):
        # Legacy dynamic batching checks the padded tensor width before unpadding.
        width = data.batch["input_ids"].shape[1]
        if width > self.token_budget:
            raise ValueError(
                f"Legacy verl needs log_prob_max_token_len_per_gpu >= {width} for this padded "
                f"batch, got {self.token_budget}. Increase that budget or disable use_dynamic_bsz."
            )
        return self.group.compute_ref_log_prob(data)


class _ServerRollout:
    """Use verl's token-in/token-out native replicas in async-only releases."""

    def __init__(self, ray, replicas, cfg, pad_token_id):
        self.ray = ray
        self.handles = [replica.server_handle for replica in replicas]
        self.cfg = cfg
        self.pad_token_id = pad_token_id
        self.requests = 0

    def generate_sequences(self, data):
        settings = self.cfg.sample
        prompts = data.non_tensor_batch["raw_prompt_ids"]
        replies = []
        for i, prompt in enumerate(prompts):
            serial = self.requests + i
            params = {
                "temperature": settings.temperature,
                "top_p": settings.top_p,
                "top_k": settings.top_k,
                "max_tokens": settings.max_new_tokens,
                "seed": (settings.seed + serial) % (2**31),
            }
            replies.append(
                self.handles[serial % len(self.handles)].generate.remote(
                    list(prompt), params, uuid4().hex
                )
            )
        outputs = self.ray.get(replies)
        self.requests += len(replies)
        reasons = [
            "stop" if item.stop_reason == "completed" else item.stop_reason for item in outputs
        ]
        if any(reason in {"abort", "aborted"} for reason in reasons):
            raise RuntimeError("verl rollout server aborted a request")
        return type(data).from_dict(
            tensors=build_scoring_tensors(
                list(prompts),
                [item.token_ids for item in outputs],
                self.pad_token_id,
                settings.max_new_tokens,
            ),
            non_tensors={"finish_reason": np.asarray(reasons, dtype=object)},
        )


class VerlSession:
    """Own only the Ray workers and placement groups created for this invocation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ray = None
        self._owns_ray = False
        self._pool = None
        self._workers = []
        self._replicas = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _resource_pool(self):
        import ray
        from verl.single_controller.ray import RayResourcePool

        if self._pool is None:
            self.ray = ray
            self._owns_ray = not ray.is_initialized()
            if self._owns_ray:
                ray.init()
            settings = self.cfg.verl
            gpu_nodes = sum(
                node["Alive"] and node["Resources"].get("GPU", 0) >= settings.n_gpus_per_node
                for node in ray.nodes()
            )
            if gpu_nodes < settings.nnodes:
                raise RuntimeError(
                    f"Ray has {gpu_nodes} nodes with {settings.n_gpus_per_node} GPUs each; "
                    f"diagnostic requires {settings.nnodes}"
                )
            self._pool = RayResourcePool(
                process_on_nodes=[settings.n_gpus_per_node] * settings.nnodes,
                max_colocate_count=2 if settings.colocate_rollout_and_ref else 1,
            )
        return self._pool

    def create_worker(self, model_path, role, pad_token_id):
        from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup

        worker_config = build_worker_config(self.cfg, model_path, role)
        worker_impl = self.cfg.verl.worker_impl
        if role == "rollout" and worker_config.rollout.get("mode") != "sync":
            return self._create_server_rollout(worker_config, pad_token_id), 1

        if role == "rollout" and worker_impl == "auto":
            worker_impl = "fsdp"
        name, worker_cls = resolve_worker_class(worker_impl)
        if role == "rollout" and not hasattr(worker_cls, "generate_sequences"):
            return self._create_server_rollout(worker_config, pad_token_id), 1
        pool = self._resource_pool()
        remote_cls = RayClassWithInitArgs(
            cls=self.ray.remote(worker_cls), config=worker_config, role=role
        )
        group = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=remote_cls, device_name="cuda")
        self._workers.extend(group.workers)
        group.init_model()
        if role == "ref" and name == "engine":
            return _EngineReference(group), group.world_size
        if role == "ref" and self.cfg.verl.use_dynamic_bsz:
            token_budget = self.cfg.verl.log_prob_max_token_len_per_gpu
            return _LegacyReference(group, token_budget), group.world_size
        return group, group.world_size

    def _create_server_rollout(self, worker_config, pad_token_id):
        from omegaconf import open_dict
        from verl.single_controller.ray.base import split_resource_pool
        from verl.workers.config import HFModelConfig
        from verl.workers.rollout.replica import get_rollout_replica_class

        pool = self._resource_pool()
        with open_dict(worker_config.rollout):
            worker_config.rollout.mode = "async"
        model = HFModelConfig(path=worker_config.model.path, use_remove_padding=True)
        replica_cls = get_rollout_replica_class(worker_config.rollout.name)
        tp = self.cfg.verl.tensor_model_parallel_size
        subpools = split_resource_pool(pool, tp)
        for rank, subpool in enumerate(subpools):
            replica = replica_cls(
                rank, worker_config.rollout, model, gpus_per_node=self.cfg.verl.n_gpus_per_node
            )
            self._replicas.append(replica)
            asyncio.run(replica.init_colocated(subpool))
        return _ServerRollout(self.ray, self._replicas, self.cfg, pad_token_id)

    def close(self):
        if self.ray is None:
            return
        from ray.util.placement_group import remove_placement_group

        for replica in self._replicas:
            self._workers.extend(replica.servers)
            self._workers.extend(replica.workers)
        for worker in self._workers:
            self.ray.kill(worker)
        if self._pool is not None:
            for placement in self._pool.pgs or []:
                remove_placement_group(placement)
        if self._owns_ray:
            self.ray.shutdown()
        self._workers.clear()
        self._replicas.clear()
        self._pool = None
        self.ray = None


def _pad_id(tokenizer):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if not isinstance(pad_id, int):
        raise ValueError("Tokenizer must provide an integer pad or EOS token ID")
    return pad_id


def _dispatch(method, data, pad, unpad, divisor):
    if pad is None or unpad is None:
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

        pad = pad or pad_dataproto_to_divisor
        unpad = unpad or unpad_dataproto
    padded, count = pad(data, divisor)
    return unpad(method(padded), count)


class VerlRolloutSampler:
    def __init__(
        self,
        cfg,
        tokenizer,
        *,
        worker=None,
        data_proto=None,
        pad=None,
        unpad=None,
        divisor=1,
        session=None,
    ):
        self.cfg = cfg
        self.pad_token_id = _pad_id(tokenizer)
        self.eos_token_ids = _eos_ids(tokenizer.eos_token_id)
        self.worker = worker
        self.data_proto = data_proto
        self.pad = pad
        self.unpad = unpad
        self.divisor = divisor
        self.session = VerlSession(cfg) if session is None else session
        self._owned_session = session is None

    def sample(self, prompt_token_ids):
        if not prompt_token_ids:
            return []
        settings = self.cfg.sample
        if max(map(len, prompt_token_ids)) + settings.max_new_tokens > self.cfg.max_model_len:
            raise ValueError("Rollout prompt and response budget exceed max_model_len")
        if self.worker is None:
            from transformers import AutoConfig, GenerationConfig

            path = self.cfg.student_name_or_path
            try:
                generation = GenerationConfig.from_pretrained(path)
            except OSError:
                generation = GenerationConfig.from_model_config(AutoConfig.from_pretrained(path))
            self.eos_token_ids = _eos_ids(generation.eos_token_id) or self.eos_token_ids
            self.worker, self.divisor = self.session.create_worker(
                path, "rollout", self.pad_token_id
            )
        data = build_generation_dataproto(
            prompt_token_ids,
            self.pad_token_id,
            {"do_sample": settings.temperature > 0, "eos_token_id": sorted(self.eos_token_ids)},
            data_proto=self.data_proto,
        )
        out = _dispatch(self.worker.generate_sequences, data, self.pad, self.unpad, self.divisor)
        return extract_rollouts_from_dataproto(out, prompt_token_ids, self.eos_token_ids)

    def close(self):
        if self._owned_session:
            self.session.close()


class VerlTeacherScorer:
    def __init__(
        self,
        cfg,
        tokenizer,
        *,
        worker=None,
        data_proto=None,
        pad=None,
        unpad=None,
        divisor=1,
        session=None,
    ):
        self.cfg = cfg
        self.pad_token_id = _pad_id(tokenizer)
        self.worker = worker
        self.data_proto = data_proto
        self.pad = pad
        self.unpad = unpad
        self.divisor = divisor
        self.session = VerlSession(cfg) if session is None else session
        self._owned_session = session is None

    def score(self, prompt_token_ids, completion_token_ids):
        if not prompt_token_ids and not completion_token_ids:
            return []
        width = self.cfg.sample.max_new_tokens
        lengths = [len(row) for row in completion_token_ids]
        _check_scoring_budget(self.cfg, prompt_token_ids, completion_token_ids)
        data = build_scoring_dataproto(
            prompt_token_ids, completion_token_ids, self.pad_token_id, width, self.data_proto
        )
        if self.worker is None:
            self.worker, self.divisor = self.session.create_worker(
                self.cfg.teacher_name_or_path, "ref", self.pad_token_id
            )
        out = _dispatch(self.worker.compute_ref_log_prob, data, self.pad, self.unpad, self.divisor)
        return extract_logprobs_from_dataproto(out, lengths, width)

    def close(self):
        if self._owned_session:
            self.session.close()


def _check_scoring_budget(cfg, prompts, completions):
    if any(len(p) + len(c) > cfg.max_model_len for p, c in zip(prompts, completions, strict=True)):
        raise ValueError("Teacher prompt and completion exceed max_model_len")


class VLLMEchoTeacherScorer:
    """Reuse the project's OpenAI-compatible token echo provider."""

    def __init__(self, cfg, tokenizer, provider=None):
        self.cfg = cfg
        self.pad_token_id = _pad_id(tokenizer)
        if provider is None:
            from opd_math.trainers.opd_trainer import RemoteVLLMTeacherLogprobProvider

            provider = RemoteVLLMTeacherLogprobProvider(
                cfg.teacher_name_or_path,
                cfg.score.vllm_base_url,
                cfg.score.batch_size,
                cfg.score.vllm_timeout,
            )
        self.provider = provider

    def score(self, prompt_token_ids, completion_token_ids):
        if not prompt_token_ids and not completion_token_ids:
            return []
        _check_scoring_budget(self.cfg, prompt_token_ids, completion_token_ids)
        tensors = build_scoring_tensors(
            prompt_token_ids,
            completion_token_ids,
            self.pad_token_id,
            self.cfg.sample.max_new_tokens,
        )
        prompt_width = tensors["prompts"].shape[1]
        raw_scores = self.provider(
            {
                "prompt_ids": tensors["prompts"],
                "prompt_mask": tensors["attention_mask"][:, :prompt_width],
                "completion_ids": tensors["responses"],
                "completion_mask": tensors["response_mask"],
            }
        )
        return [
            row[: len(tokens)].tolist()
            for row, tokens in zip(raw_scores, completion_token_ids, strict=True)
        ]

    def close(self):
        pass
