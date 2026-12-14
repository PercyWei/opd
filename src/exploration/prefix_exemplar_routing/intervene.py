"""固定预算的教师接管、无特权交还和按批次断点续跑。"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cache

from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from opd_math.rewards.math_verifier import (
    extract_boxed_answer,
    extract_final_answer,
    has_answer_format,
    verify_answer,
)
from opd_math.utils.logging import StageLogger

from .config import RoutingConfig
from .prompts import CONDITIONS, encode_prompts, load_tokenizer
from .score import load_scored_inputs


@dataclass(frozen=True)
class GenerationRequest:
    prompt_ids: list[int]
    max_tokens: int
    seed: int


# 每个返回序列只含新增 token，若提前结束须保留末尾 EOS。
Generator = Callable[[list[GenerationRequest]], list[list[int]]]


def _vllm_generator(config, eos):
    from vllm import LLM, SamplingParams

    model, settings = config.model, config.intervene
    engine = LLM(
        model=model.model_name_or_path,
        tokenizer=model.tokenizer_name_or_path or model.model_name_or_path,
        dtype=model.dtype,
        tensor_parallel_size=model.tensor_parallel_size,
        gpu_memory_utilization=model.gpu_memory_utilization,
        max_model_len=model.max_model_len,
        trust_remote_code=model.trust_remote_code,
        generation_config="vllm",
        use_tqdm_on_load=False,
    )

    def generate(requests):
        params = [
            SamplingParams(
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                repetition_penalty=settings.repetition_penalty,
                max_tokens=req.max_tokens,
                seed=req.seed,
                stop_token_ids=[eos],
                detokenize=False,
            )
            for req in requests
        ]
        results = engine.generate(
            [{"prompt_token_ids": req.prompt_ids} for req in requests],
            sampling_params=params,
            use_tqdm=False,
        )
        return [list(result.outputs[0].token_ids) for result in results]

    return generate


def _hf_generator(config, eos):
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig

    model, settings = config.model, config.intervene
    lm = (
        AutoModelForCausalLM.from_pretrained(
            model.model_name_or_path,
            torch_dtype=getattr(torch, model.dtype),
            trust_remote_code=model.trust_remote_code,
        )
        .to("cuda")
        .eval()
    )
    sampling = {}
    if settings.temperature > 0:
        sampling = {
            "do_sample": True,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "top_k": max(0, settings.top_k),
        }
    generation = GenerationConfig(
        **sampling,
        repetition_penalty=settings.repetition_penalty,
        eos_token_id=eos,
        pad_token_id=eos,
    )

    @torch.inference_mode()
    def generate(requests):
        # HF 按请求独立设置随机流，避免提前 EOS 或断点续跑改变后续请求的采样。
        sequences = []
        with torch.random.fork_rng(devices=[lm.device]):
            for req in requests:
                torch.cuda.manual_seed(req.seed)
                ids = torch.tensor([req.prompt_ids], device=lm.device)
                output = lm.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    generation_config=generation,
                    use_model_defaults=False,
                    max_new_tokens=req.max_tokens,
                )
                sequences.append(output[0, ids.size(1) :].tolist())
        return sequences

    return generate


def _generate(generator, requests, eos, max_model_len):
    if not requests:
        return []
    for req in requests:
        if req.max_tokens <= 0 or len(req.prompt_ids) + req.max_tokens > max_model_len:
            raise ValueError("intervention exceeds admitted model context or completion budget")
    outputs = generator(requests)
    for req, ids in zip(requests, outputs, strict=True):
        if not ids or len(ids) > req.max_tokens or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid generated token IDs or length")
        if eos in ids[:-1] or (len(ids) < req.max_tokens and ids[-1] != eos):
            raise ValueError("generation must end at EOS or exhaust its token budget")
    return outputs


_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LEXEME = re.compile(r"\\[a-zA-Z]+|\d+(?:\.\d+)?|[^\W\d_]+|\S")


def copying_diagnostics(continuation: str, problem: str, exemplar: dict) -> dict:
    """直接比较新生成的文本。数字去重并扣除题干中的数字，公式按词法单元计长。"""
    reference = exemplar["problem"] + "\n" + exemplar["solution"]
    unique = set(_NUMBER.findall(reference)) - set(_NUMBER.findall(problem))
    answer = extract_boxed_answer(exemplar["answer"]) or exemplar["answer"].strip()
    overlap = SequenceMatcher(
        None, _LEXEME.findall(continuation), _LEXEME.findall(reference), autojunk=False
    ).find_longest_match()
    return {
        "exemplar_unique_number_hits": len(unique.intersection(_NUMBER.findall(continuation))),
        "copied_exemplar_answer": extract_final_answer(continuation) == answer,
        "max_ngram_overlap_len": overlap.size,
    }


def _grade(key, prefix, takeover, handoff, rollout, exemplars, tokenizer):
    pid, rid, t, seed, condition = key
    generated = takeover + handoff
    finished = generated[-1] == tokenizer.eos_token_id
    content = generated[:-1] if finished else generated
    decode = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
    full_text = tokenizer.decode(prefix + content, **decode)
    continuation = tokenizer.decode(content, **decode)
    prediction = extract_final_answer(full_text)
    return {
        "problem_id": pid,
        "rollout_id": rid,
        "t": t,
        "t_idx": len(prefix),
        "seed": seed,
        "condition": condition,
        "takeover_ids": takeover,
        "handoff_ids": handoff,
        "takeover_length": len(takeover),
        "handoff_length": len(handoff),
        "completion_length": len(prefix) + len(generated),
        "finished": finished,
        "truncated": not finished,
        "predicted_answer": prediction,
        "has_answer_format": has_answer_format(full_text),
        "correct": finished and verify_answer(prediction, rollout["answer"]),
        "copying": {
            c: copying_diagnostics(continuation, rollout["problem"], exemplars[c])
            for c in ("N", "R")
        },
    }


def _sample_batch(config, batch, rollouts, exemplars, prompts, tokenizer, generator):
    eos, limit = tokenizer.eos_token_id, config.model.max_model_len
    settings = config.intervene
    prefixes, requests = {}, []
    for key, t_idx in batch:
        _, rid, _, _, condition = key
        prefix = rollouts[rid]["completion_token_ids"][:t_idx]
        prefixes[key] = prefix
        count = min(settings.takeover_tokens, settings.total_budget - t_idx)
        # 同题、同前缀、同种子下四个条件共用随机数。交还阶段单独派生随机流。
        seed = int(fingerprint([*key[:-1], "A"])[:8], 16) % (2**31)
        requests.append(GenerationRequest(prompts(rid)[condition] + prefix, count, seed))

    takeover = dict(zip(prefixes, _generate(generator, requests, eos, limit), strict=True))
    pending = {}
    for key, ids in takeover.items():
        remaining = settings.total_budget - len(prefixes[key]) - len(ids)
        if ids[-1] != eos and remaining > 0:
            context = prompts(key[1])["B"] + prefixes[key] + ids
            seed = int(fingerprint([*key[:-1], "B"])[:8], 16) % (2**31)
            pending[key] = GenerationRequest(context, remaining, seed)
    outputs = _generate(generator, list(pending.values()), eos, limit)
    handoff = dict(zip(pending, outputs, strict=True))
    return [
        _grade(
            key,
            prefix,
            takeover[key],
            handoff.get(key, []),
            rollouts[key[1]],
            exemplars[key[0]],
            tokenizer,
        )
        for key, prefix in prefixes.items()
    ]


def _identity(config, inputs):
    settings = config.to_dict()
    del settings["analyze"]
    return fingerprint({"config": settings, "inputs": inputs})


def _read_manifest(path, identity):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["fingerprint"] != identity:
        raise ValueError("intervention config or inputs changed, use a separate output_dir")
    return manifest


def load_results(config: RoutingConfig) -> tuple[list[dict], list[dict]]:
    """分析只使用完整、与当前配置和上游文件一致的结果。"""
    root = config.paths.output_dir
    _, _, scores, inputs = load_scored_inputs(config)
    manifest = _read_manifest(root / "intervene_manifest.json", _identity(config, inputs))
    path = root / "interventions.jsonl"
    if not manifest["complete"] or file_fingerprint(path) != manifest["interventions_sha256"]:
        raise ValueError("interventions incomplete or inconsistent with intervene_manifest.json")
    return scores, read_jsonl(path)


def run_intervene(
    config: RoutingConfig,
    logger: StageLogger | None = None,
    generator: Generator | None = None,
    tokenizer=None,
) -> dict:
    logger = logger or StageLogger()
    root = config.paths.output_dir
    path, meta = root / "interventions.jsonl", root / "intervene_manifest.json"
    rows, exemplars, scores, inputs = load_scored_inputs(config)
    rollouts = {row["rollout_id"]: row for row in rows}
    prompt_hashes = {}
    for score in scores:
        rid, digest = score["rollout_id"], score["prompt_fingerprint"]
        if prompt_hashes.setdefault(rid, digest) != digest:
            raise ValueError(f"{rid}: inconsistent prompt fingerprints across positions")
    settings = config.intervene
    tasks = {
        (s["problem_id"], s["rollout_id"], s["t"], seed, condition): s["t_idx"]
        for s in scores
        for seed in settings.seeds
        for condition in CONDITIONS
    }
    identity = _identity(config, inputs)
    manifest = {
        "fingerprint": identity,
        "inputs": inputs,
        "intervene": config.to_dict()["intervene"],
        "complete": False,
        "intervention_count": 0,
        "batches": [],
    }
    if meta.exists():
        manifest = _read_manifest(meta, identity)
        if manifest["complete"]:
            if file_fingerprint(path) != manifest["interventions_sha256"]:
                raise ValueError("interventions.jsonl digest mismatch")
            logger.info("Interventions complete", path=path, count=len(tasks))
            return manifest
    elif path.exists():
        raise ValueError("cannot resume interventions without intervene_manifest.json")

    # 原子提交每个完整批次，最后只合并一次，避免反复重写此前全部长序列。
    parts = root / ".interventions"
    checkpoints = []
    done = set()
    for i, digest in enumerate(manifest["batches"]):
        part = parts / f"{i}.jsonl"
        if file_fingerprint(part) != digest:
            raise ValueError(f"intervention checkpoint digest mismatch: {part}")
        for row in read_jsonl(part):
            key = tuple(row[k] for k in ("problem_id", "rollout_id", "t", "seed", "condition"))
            if key not in tasks or key in done or row["t_idx"] != tasks[key]:
                raise ValueError(f"unexpected or duplicate intervention checkpoint key: {key}")
            done.add(key)
        checkpoints.append(part)

    pending = [(key, idx) for key, idx in tasks.items() if key not in done]
    logger.info("Intervention plan", total=len(tasks), resumed=len(done), output=path)
    if pending:
        if tokenizer is None:
            tokenizer = load_tokenizer(config)
        if tokenizer.eos_token_id is None:
            raise ValueError("intervention requires a tokenizer EOS token ID")
        if generator is None:
            factory = _vllm_generator if settings.backend == "vllm" else _hf_generator
            generator = factory(config, tokenizer.eos_token_id)

    @cache
    def prompts(rid):
        rollout = rollouts[rid]
        encoded = encode_prompts(tokenizer, rollout, exemplars[rollout["problem_id"]], config)
        if fingerprint(encoded) != prompt_hashes[rid]:
            raise ValueError(f"{rid}: prompt token IDs changed since scoring")
        return encoded

    for start in range(0, len(pending), settings.batch_size):
        batch = pending[start : start + settings.batch_size]
        results = _sample_batch(config, batch, rollouts, exemplars, prompts, tokenizer, generator)
        part = parts / f"{len(checkpoints)}.jsonl"
        manifest["batches"].append(atomic_jsonl(part, results))
        checkpoints.append(part)
        manifest["intervention_count"] += len(results)
        atomic_json(meta, manifest)
        if start == 0 or len(checkpoints) % 10 == 0:
            logger.info("Intervened", completed=manifest["intervention_count"], total=len(tasks))

    manifest["interventions_sha256"] = atomic_jsonl(
        path, (row for part in checkpoints for row in read_jsonl(part))
    )
    manifest["complete"] = True
    del manifest["batches"]
    atomic_json(meta, manifest)
    for part in checkpoints:
        part.unlink()
    if checkpoints:
        parts.rmdir()
    logger.info("Saved interventions", count=len(tasks), path=path)
    return manifest
