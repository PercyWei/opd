import builtins
import json
from dataclasses import replace
from pathlib import Path

import datasets
import numpy as np
import pytest
import torch
import yaml

from exploration.effort_pi_diagnostic.analyze import (
    DECISION_GATES,
    assign_problem_folds,
    classify_token,
    cluster_bootstrap,
    crossfit_residuals,
    decide_go_no_go,
    gopd_health,
    local_block_residuals,
    run_analyze,
)
from exploration.effort_pi_diagnostic.cli import main
from exploration.effort_pi_diagnostic.conditions import (
    TEACHER_PROMPT_TEMPLATE_ANSWER_ONLY,
    TEACHER_PROMPT_TEMPLATE_SOLUTION_ANSWER,
    TEACHER_WRAPPER_VARIANTS,
    build_base_messages,
    build_teacher_messages,
    clean_pi,
    encode_prompt,
    prepare_prompt,
    validate_assistant_suffix,
)
from exploration.effort_pi_diagnostic.config import (
    SampleConfig,
    atomic_json,
    atomic_jsonl,
    atomic_text,
    file_fingerprint,
    fingerprint,
    load_config,
    read_jsonl,
)
from exploration.effort_pi_diagnostic.sample import (
    annotate_rollout,
    completion_boundaries,
    decode_completion,
    run_sample,
)
from exploration.effort_pi_diagnostic.score import (
    marginalize_logprobs,
    run_score,
    wrong_pi_candidates,
)
from exploration.effort_pi_diagnostic.verl_backend import (
    VerlRolloutSampler,
    VerlTeacherScorer,
    VLLMEchoTeacherScorer,
    build_scoring_dataproto,
    extract_logprobs_from_dataproto,
)
from opd_math.data import math_datasets
from opd_math.utils.logging import StageLogger

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


class CodepointTokenizer:
    pad_token_id = 0
    eos_token_id = 2_000_000
    all_special_ids = [pad_token_id, eos_token_id]
    suffix = "<|im_start|>assistant\n<think>\n"

    def encode(self, text, **kwargs):
        return [ord(char) + 1 for char in text]

    def decode(self, ids, **kwargs):
        return "".join(
            "<|im_end|>" if token == self.eos_token_id else chr(token - 1) for token in ids
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is True
        text = "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n"
        return self.encode(text + self.suffix if add_generation_prompt else text)


class ByteTokenizer(CodepointTokenizer):
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode(errors="replace")


def test_dry_run_opens_nothing(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry run touched the filesystem")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden)
        for name in ("open", "read_text", "mkdir", "exists", "is_file", "stat"):
            patch.setattr(Path, name, forbidden)
        main(["--dry-run", "run", "--config", "missing.yaml"])
        main(["analyze", "--dry-run", "--config", "missing.yaml"])
    assert "stages=sample,score,analyze" in capsys.readouterr().out


def test_config_validation_and_atomic_jsonl(tmp_path):
    config = load_config(EXAMPLE)
    assert config.student_name_or_path == config.teacher_name_or_path
    assert config.sample.n_problems * config.sample.rollouts_per_problem == 320
    config_path = tmp_path / "experiment.yaml"
    for line, expected in (
        ("\nunknown_key: 1\n", "unknown config keys"),
        ("\nmax_model_len: 5\n", "duplicate config key"),
        ("\nother: !python/object:bad {}\n", "could not determine a constructor"),
    ):
        config_path.write_text(EXAMPLE.read_text() + line)
        with pytest.raises((ValueError, yaml.YAMLError), match=expected):
            load_config(config_path)
    with pytest.raises(ValueError, match="n_problems must be an integer"):
        replace(config.sample, n_problems=True)
    with pytest.raises(ValueError, match="divide"):
        replace(config.verl, n_gpus_per_node=3, tensor_model_parallel_size=2)
    with pytest.raises(ValueError, match="score.conditions contains duplicates"):
        replace(config.score, conditions=("base", "base"))
    path = tmp_path / "rows.jsonl"
    rows = [{"z": 0, "a": "雪"}]
    assert atomic_jsonl(path, rows) == file_fingerprint(path)
    with pytest.raises(ValueError):
        atomic_jsonl(path, [*rows, {"bad": float("nan")}])
    assert read_jsonl(path) == rows
    assert set(tmp_path.iterdir()) == {path, config_path}
    assert fingerprint(rows[0]) == fingerprint({"a": "雪", "z": 0})


@pytest.mark.parametrize(
    ("train_source", "eval_source"),
    [
        ("train.parquet", "test.jsonl"),
        ("data/raw/DigitalLearningGmbH-MATH-lighteval", "data/benchmarks/math-500"),
    ],
)
def test_sample_config_accepts_local_sources(train_source, eval_source):
    config = SampleConfig(train_source=train_source, eval_source=eval_source)
    assert config.train_source == train_source
    assert config.eval_source == eval_source


@pytest.mark.parametrize("field", ["train_source", "eval_source"])
@pytest.mark.parametrize("source", ["arbitrary", " ", None])
def test_sample_config_rejects_invalid_sources(field, source):
    with pytest.raises(ValueError, match=rf"sample\.{field} must be"):
        SampleConfig(**{field: source})


def test_rlcsd_teacher_wrapping_and_pi_cleaning():
    expected = (
        "Problem: P\n\nHere is a reference solution to this problem:\n"
        "=== Reference Solution Begin ===\nS\n\nCorrect final answer: A\n"
        "=== Reference Solution End ===\n\nAfter reading the reference solution above, "
        "make sure you understand the reasoning behind each step.\n\n"
        r"Please reason step by step, and put your final answer within \boxed{}."
    )
    reference, messages, mode = build_teacher_messages("P", "A", "S")
    assert (reference, mode) == ("S\n\nCorrect final answer: A", "solution_answer")
    assert messages == [{"role": "user", "content": expected}]
    assert (
        TEACHER_PROMPT_TEMPLATE_SOLUTION_ANSWER.format(
            problem="P",
            solution="S",
            answer="A",
        )
        == expected
    )
    _, messages, mode = build_teacher_messages("P", "A", None, mode="answer_only")
    assert mode == "answer_only"
    assert messages[0]["content"] == TEACHER_PROMPT_TEMPLATE_ANSWER_ONLY.format(
        problem="P",
        answer="A",
    )
    assert clean_pi("<|im_start|><think>S</think><|im_end|>") == "S"
    for name, parts in TEACHER_WRAPPER_VARIANTS.items():
        _, messages, _ = build_teacher_messages(
            "P", "<think>A", "S<|im_end|>", wrapper_variant=name
        )
        assert parts["framing"] in messages[0]["content"]
        assert parts["transition"] in messages[0]["content"]
        assert "<|im_end|>" not in messages[0]["content"]
        assert "<think>" not in messages[0]["content"]


def test_budget_keeps_problem_answer_and_assistant_suffix():
    tokenizer = CodepointTokenizer()
    problem = "A full problem that must survive context budgeting."
    prompt, suffix = encode_prompt(tokenizer, build_base_messages(problem), True)
    row = {
        "problem": problem,
        "prompt_token_ids": prompt,
        "assistant_suffix_token_ids": suffix,
        "completion_token_ids": [42, 43],
    }
    fitted = prepare_prompt(
        tokenizer,
        row,
        "base+PI",
        510,
        7,
        solution="<think>" + "abcdefghijklmnop" * 20,
        answer="ANSWER",
    )
    assert fitted.reference_tokens == 7 < fitted.original_reference_tokens
    assert fitted.token_ids[-len(suffix) :] == suffix
    decoded = tokenizer.decode(fitted.token_ids)
    assert problem in decoded and "Correct final answer: ANSWER" in decoded
    assert "abcdefg\n\nCorrect" in decoded
    assert prepare_prompt(tokenizer, row, "base+PI", 40, 7, solution="S", answer="A") is None
    with pytest.raises(ValueError, match="assistant start token suffix"):
        validate_assistant_suffix(prompt, suffix, [42])
    mismatched = {**row, "assistant_suffix_token_ids": [42]}
    with pytest.raises(ValueError, match="assistant start token suffix"):
        prepare_prompt(tokenizer, mismatched, "LT", 510, 7)


def test_capped_pi_uses_same_solution_in_all_effort_arms():
    tokenizer = CodepointTokenizer()
    prompt, suffix = encode_prompt(tokenizer, build_base_messages("P"), True)
    row = {
        "problem": "P",
        "prompt_token_ids": prompt,
        "assistant_suffix_token_ids": suffix,
        "completion_token_ids": [1, 2],
    }
    fixed = prepare_prompt(tokenizer, row, "HT+PI", 1024, 512, solution="", answer="A")
    budget = len(fixed.token_ids) + len(row["completion_token_ids"]) + 13
    for arm in ("base+PI", "LT+PI", "HT+PI"):
        fitted = prepare_prompt(tokenizer, row, arm, budget, 512, solution="s" * 100, answer="A")
        assert fitted.reference_tokens == 13
        assert f"{'s' * 13}\n\nCorrect final answer: A" in tokenizer.decode(fitted.token_ids)


def test_boundaries_cross_byte_and_effective_eos():
    tokenizer = ByteTokenizer()
    text = "é</think>\n\\boxed{2}"
    ids = tokenizer.encode(text)
    full_text, pieces = decode_completion(tokenizer, ids)
    assert full_text == text == "".join(pieces)
    assert pieces[:2] == ["", "é"]
    think, answer, status, control = completion_boundaries(
        text,
        pieces,
        prompt_opens_think=True,
        eos_index=None,
    )
    assert think == [0, 2] and answer == [10, len(ids)] and status == "ok"
    assert control == list(range(2, 10))
    assert (
        completion_boundaries(
            "it</think>answer", ["it</think>", "answer"], prompt_opens_think=True, eos_index=None
        )[2]
        == "token_overlap"
    )
    assert completion_boundaries("a", ["a"], prompt_opens_think=False, eos_index=None)[:3] == (
        None,
        [0, 1],
        "no_think",
    )
    tokenizer = CodepointTokenizer()
    row = {"answer": "2", "assistant_suffix_token_ids": tokenizer.encode(tokenizer.suffix)}
    ids = [*tokenizer.encode(text), tokenizer.eos_token_id]
    result = annotate_rollout(row, ids, tokenizer, len(ids))
    assert result["status"] == "verified_correct" and result["eos_index"] == len(ids) - 1
    assert result["answer_span"][1] == result["eos_index"]
    assert annotate_rollout(row, ids[:-1], tokenizer, len(ids) - 1)["status"] == "truncated"
    assert annotate_rollout(row, [], tokenizer, len(ids), finish_reason="stop")["status"] == (
        "extract_failed"
    )
    with pytest.raises(ValueError, match="tokens after EOS"):
        annotate_rollout(row, [*ids, 3], tokenizer, len(ids) + 1)


def test_v2_first_match_and_style_subcategories():
    assert classify_token("ĠWait") == ("Style", "Style-Hedge/Deliberation")
    assert classify_token(" therefore") == ("Style", "Style-Format/Function")
    assert classify_token(" \n\n") == ("Style", "Style-Format/Function")
    assert classify_token("+!? ") == ("Task", None)
    assert classify_token(r"\frac") == ("Task", None)
    assert classify_token(" construction") == ("Neutral", None)
    assert classify_token("</think>") == ("Control", None)


def test_problem_group_oof_and_local_residual_recover_known_slope():
    problem_ids = [f"q{index // 2}" for index in range(20)]
    effort = [np.arange(-5.0, 5)] * len(problem_ids)
    privilege = [2.4 * row + index for index, row in enumerate(effort)]
    residuals, betas, folds = crossfit_residuals(problem_ids, privilege, effort)
    assert set(folds.values()) == set(range(5))
    assert folds == assign_problem_folds(problem_ids[::-1])
    np.testing.assert_allclose(betas, 2.4)
    np.testing.assert_allclose(
        residuals, np.broadcast_to(np.arange(20)[:, None], (20, 10)), atol=1e-12
    )
    local = local_block_residuals(privilege[-1], effort[-1], np.arange(10))
    np.testing.assert_allclose(local, 19)
    changed = [
        row + 100 * effort[i] if folds[pid] == folds["q0"] else row
        for i, (pid, row) in enumerate(zip(problem_ids, privilege, strict=True))
    ]
    _, changed_betas, _ = crossfit_residuals(problem_ids, changed, effort)
    assert changed_betas[folds["q0"]] == betas[folds["q0"]]
    assert np.all(changed_betas[np.arange(5) != folds["q0"]] > 2.4)


def test_paired_cluster_bootstrap_and_preregistered_decisions():
    draws = []

    def statistic(weights):
        assert weights[0] == weights[1]
        assert weights[2] == weights[3]
        assert weights[0] + weights[2] + weights[4] == 3
        draws.append(tuple(weights))
        return {"effect": float(weights @ np.array([-1, 1, -2, 2, 0]))}

    intervals = cluster_bootstrap(["a", "a", "b", "b", "c"], statistic, replicates=120)
    assert len(set(draws)) > 1
    assert intervals["effect"] == {"low": 0.0, "high": 0.0, "valid_replicates": 120}
    gates = {
        name: {
            "low": threshold + (0.1 if direction == "above" else -0.2),
            "high": threshold + (0.2 if direction == "above" else -0.1),
            "valid_replicates": 110,
        }
        for name, (direction, threshold) in DECISION_GATES.items()
    }
    assert decide_go_no_go(gates, 10, 120)["outcome"] == "Go"
    assert decide_go_no_go(gates, 4, 120)["outcome"] == "Partial"
    gates["task_retention"]["low"] = 0.7
    assert decide_go_no_go(gates, 10, 120)["outcome"] == "Partial"
    gates["task_retention"]["high"] = 0.75
    assert decide_go_no_go(gates, 10, 120)["outcome"] == "No-Go"


def test_gopd_low_variance_neutral_red_light_and_eos():
    offsets = np.array([0.25, 0.75, 0.50, 1.0, 0.0, 0.50])
    logprobs = -3 + offsets[:, None] * np.array([0.001, 1.0, 0.03, 0.0])
    health = gopd_health(logprobs, ["Neutral", "Task", "EOS", "Control"], 0.001)
    assert health["lexical"]["tokens"] == 2
    assert health["including_eos"]["tokens"] == 3
    assert health["eos_only"]["tokens"] == 1
    assert health["lexical"]["primary"]["low_variance_neutral_red"]
    assert not health["eos_only"]["primary"]["low_variance_neutral_red"]
    assert len(health["lexical"]["primary"]["buckets"]) == 4
    assert len(health["lexical"]["sensitivity"]) == 3


class FakeDataProto:
    def __init__(self, tensors, non_tensors=None, meta_info=None):
        self.batch = tensors
        self.non_tensor_batch = non_tensors or {}
        self.meta_info = meta_info or {}

    @classmethod
    def from_dict(cls, tensors, non_tensors=None, meta_info=None):
        return cls(tensors, non_tensors, meta_info)

    def __len__(self):
        return len(next(iter(self.batch.values())))

    def __getitem__(self, index):
        return FakeDataProto(
            {key: values[index] for key, values in self.batch.items()},
            {key: values[index] for key, values in self.non_tensor_batch.items()},
            self.meta_info,
        )


def pad_fake(data, divisor):
    count = -len(data) % divisor
    base = list(range(len(data)))
    return data[base + base[:count]], count


def unpad_fake(data, count):
    return data[: len(data) - count]


def test_fixed_width_dataproto_and_mock_verl_workers():
    proto = FakeDataProto
    wrapped = build_scoring_dataproto([[9, 8], [7]], [[4], [5, 6]], 0, 4, proto)
    assert wrapped.meta_info["temperature"] == 1.0
    assert wrapped.batch["input_ids"].tolist() == [[9, 8, 4, 0, 0, 0], [0, 7, 5, 6, 0, 0]]
    assert wrapped.batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 0, 0]]
    assert wrapped.batch["position_ids"].tolist() == [[0, 1, 2, 0, 0, 0], [0, 0, 1, 2, 0, 0]]
    assert wrapped.batch["responses"].shape == (2, 4)

    tokenizer = CodepointTokenizer()
    config = load_config(EXAMPLE)
    config = replace(config, sample=replace(config.sample, max_new_tokens=4, temperature=0.57))

    class ActorRolloutRefWorker:
        def generate_sequences(self, data):
            assert len(data) == 2
            assert data.batch["input_ids"].tolist() == [[4, 7], [4, 7]]
            assert data.non_tensor_batch["raw_prompt_ids"].tolist() == [[4, 7], [4, 7]]
            return build_scoring_dataproto(
                [[4, 7], [4, 7]],
                [[0, tokenizer.eos_token_id], [42]],
                0,
                4,
                proto,
            )

        def compute_ref_log_prob(self, data):
            assert len(data) == 2 and data.meta_info["temperature"] == 1.0
            assert data.batch["input_ids"].tolist() == [[4, 7, 0, 8, 0, 0]] * 2
            return FakeDataProto(
                {
                    "ref_log_prob": torch.tensor(
                        [
                            [-1.0, -2.0, float("nan"), float("nan")],
                            [-3.0, -4.0, float("nan"), float("nan")],
                        ]
                    )
                }
            )

    injected = dict(
        worker=ActorRolloutRefWorker(), data_proto=proto, pad=pad_fake, unpad=unpad_fake, divisor=2
    )
    result = VerlRolloutSampler(config, tokenizer, **injected).sample([[4, 7]])
    assert result == [
        {
            "prompt_token_ids": [4, 7],
            "completion_token_ids": [0, tokenizer.eos_token_id],
            "eos_index": 1,
            "finish_reason": "stop",
        }
    ]
    assert VerlTeacherScorer(config, tokenizer, **injected).score([[4, 7]], [[0, 8]]) == [[-1, -2]]
    with pytest.raises(ValueError, match="fixed rollout response width"):
        extract_logprobs_from_dataproto(FakeDataProto({"ref_log_prob": torch.zeros(1, 2)}), [1], 4)
    with pytest.raises(ValueError, match="Nonfinite"):
        extract_logprobs_from_dataproto(
            FakeDataProto({"ref_log_prob": torch.full((1, 4), float("nan"))}),
            [1],
            4,
        )


def test_wrong_pi_excludes_target_and_marginalizes_in_probability_space():
    target = {
        "problem_id": "p",
        "rollout_id": "self",
        "status": "verified_wrong",
        "answer": "2",
        "predicted_answer": "1",
        "text": r"No. \boxed{1}",
    }
    pool = [
        target,
        {**target, "rollout_id": "peer"},
        {**target, "rollout_id": "peer2"},
        {**target, "rollout_id": "other", "problem_id": "q"},
        {**target, "rollout_id": "unboxed", "text": "Answer: 3"},
        {**target, "rollout_id": "right", "status": "verified_correct"},
        {**target, "rollout_id": "correct_box", "text": r"\boxed{2}" + "\nFinal answer: 1"},
        {**target, "rollout_id": "think_box", "text": r"\boxed{1}</think>Final answer: 1"},
    ]
    selected = wrong_pi_candidates(target, pool, 5, 42)
    assert {row["rollout_id"] for row in selected} == {"peer", "peer2"}
    assert wrong_pi_candidates(target, pool[::-1], 5, 42) == selected
    assert len(wrong_pi_candidates(target, pool, 1, 42)) == 1
    assert marginalize_logprobs([[-1000, np.log(0.2)], [-1000, np.log(0.6)]]) == pytest.approx(
        [-1000, np.log(0.4)],
    )
    with pytest.raises(ValueError):
        marginalize_logprobs([[0.0], [0.0, 1.0]])


def test_echo_uses_same_exact_prompt_and_completion_ids():
    config = load_config(EXAMPLE)
    config = replace(config, sample=replace(config.sample, max_new_tokens=3))

    def provider(batch):
        assert batch["prompt_ids"][0].tolist() == [2, 3]
        assert batch["completion_ids"].tolist() == [[0, 4, 0], [5, 0, 0]]
        assert batch["completion_mask"].tolist() == [[1, 1, 0], [1, 0, 0]]
        return torch.tensor([[-1.0, -2.0, 0.0], [-3.0, 0.0, 0.0]])

    scorer = VLLMEchoTeacherScorer(config, CodepointTokenizer(), provider)
    assert scorer.score([[2, 3], [7]], [[0, 4], [5]]) == [[-1, -2], [-3]]


def test_sample_reads_local_parquet_and_symlinked_math500(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    train_source = Path("data/raw/DigitalLearningGmbH-MATH-lighteval")
    eval_source = Path("data/benchmarks/math-500")
    (train_source / "data").mkdir(parents=True)
    eval_source.mkdir(parents=True)
    row = {"problem": "Keep me", "solution": r"\boxed{2}", "type": "Algebra", "level": "Level 1"}
    datasets.Dataset.from_list([row, {**row, "problem": "Held out"}]).to_parquet(
        train_source / "data/train-00000-of-00001.parquet"
    )
    raw_eval = Path("data/raw/math-500/test.jsonl")
    atomic_jsonl(raw_eval, [{"problem": "HELD   OUT"}])
    (eval_source / "test.jsonl").symlink_to("../../raw/math-500/test.jsonl")

    load_dataset = datasets.load_dataset

    def load_local_dataset(builder, **kwargs):
        assert builder in {"parquet", "json"}, f"Unexpected remote dataset {builder}"
        return load_dataset(builder, cache_dir=tmp_path / "datasets-cache", **kwargs)

    monkeypatch.setattr(datasets, "load_dataset", load_local_dataset)
    monkeypatch.setattr(math_datasets, "EVAL_SIZE", 1)
    config = replace(
        load_config(EXAMPLE),
        output_dir=tmp_path / "outputs",
        sample=SampleConfig(
            n_problems=1,
            rollouts_per_problem=1,
            train_source=str(train_source),
            eval_source=str(eval_source),
        ),
    )
    tokenizer = CodepointTokenizer()

    class Sampler:
        def sample(self, prompts):
            completion = [*tokenizer.encode(r"</think>\boxed{2}"), tokenizer.eos_token_id]
            return [
                {"prompt_token_ids": prompt, "completion_token_ids": completion}
                for prompt in prompts
            ]

    result = run_sample(config, tokenizer=tokenizer, sampler=Sampler())
    assert result["request"]["source"] == [str(train_source), "train"]
    assert result["request"]["held_out"] == [str(eval_source), "test"]
    assert result["dataset_counts"]["held_out_duplicates"] == 1
    assert result["statuses"]["verified_correct"] == 1
    assert [item["problem"] for item in read_jsonl(config.output_dir / "rollouts.jsonl")] == [
        "Keep me"
    ]
    assert f"dataset={train_source} held_out={eval_source}" in capsys.readouterr().out


def test_stage_pipeline_cache_resume_overflow_and_cpu_analysis(tmp_path):
    config = load_config(EXAMPLE)
    config = replace(
        config,
        output_dir=tmp_path,
        max_model_len=600,
        sample=replace(config.sample, max_new_tokens=32, n_problems=3, batch_size=2),
        score=replace(config.score, conditions=("base", "base+PI"), batch_size=2),
        analysis=replace(config.analysis, bootstrap_replicates=4),
    )
    tokenizer = CodepointTokenizer()
    solution = r"Work: \boxed{2}"
    source = [
        {"problem": problem, "solution": solution, "type": "Algebra", "level": "Level 1"}
        for problem in ("Short problem", "long " * 74, "too long " * 69, "Excluded problem")
    ]
    source[1]["type"] = "Geometry"
    source[1]["solution"] = r"Calc: \boxed{3}"
    source.append({**source[0], "problem": "SHORT   PROBLEM"})

    class Sampler:
        def sample(self, prompts):
            answers = (r"</think>\boxed{2}", r"</think>\boxed{3}")
            return [
                {
                    "prompt_token_ids": prompt,
                    "completion_token_ids": [
                        *tokenizer.encode(f"Wait 1{answers[index]}"),
                        tokenizer.eos_token_id,
                    ],
                }
                for index, prompt in enumerate(prompts)
            ]

    class Scorer:
        def __init__(self, fail_after=None):
            self.calls = 0
            self.fail_after = fail_after

        def score(self, prompts, completions):
            self.calls += 1
            if self.fail_after == self.calls:
                raise RuntimeError("worker interrupted")
            assert all(
                len(p) + len(c) <= config.max_model_len
                for p, c in zip(prompts, completions, strict=True)
            )
            return [
                [-1.0 - len(p) * 0.0001] * len(c) for p, c in zip(prompts, completions, strict=True)
            ]

    sample = run_sample(
        config,
        tokenizer=tokenizer,
        sampler=Sampler(),
        rows=source,
        held_out=[{"problem": "excluded problem"}],
    )
    assert sample["rollout_count"] == 6
    assert sample["dataset_counts"]["held_out_duplicates"] == 1
    assert sample["dataset_counts"]["internal_duplicates"] == 1
    assert sample["statuses"]["context_overflow"] == 2
    assert sample["statuses"]["verified_correct"] == sample["statuses"]["verified_wrong"] == 2
    assert sample["rollouts_sha256"] == file_fingerprint(tmp_path / "rollouts.jsonl")
    with pytest.raises(RuntimeError, match="worker interrupted"):
        run_score(config, tokenizer=tokenizer, scorer=Scorer(fail_after=2))
    assert not (tmp_path / "score_manifest.json").exists()
    resumed = Scorer()
    result = run_score(config, tokenizer=tokenizer, scorer=resumed)
    assert resumed.calls == 2  # One remaining base batch and one fitting PI batch.
    teacher = result["teachers"][config.teacher_name_or_path]
    assert teacher["conditions"]["base"]["counts"] == {"scored": 4, "context_overflow": 2}
    assert teacher["conditions"]["base+PI"]["counts"] == {"scored": 2, "context_overflow": 4}
    baseline = teacher["conditions"]["base"]["path"]
    prior_bytes = (tmp_path / baseline).read_bytes()
    expanded = replace(
        config,
        score=replace(
            config.score,
            conditions=(
                "base",
                "base+PI",
                "LT",
                "HT",
                "LT+PI",
                "HT+PI",
                "wrong_PI",
                "len_matched_irrelevant_PI",
            ),
        ),
    )
    run_score(expanded, tokenizer=tokenizer, scorer=Scorer())
    assert (tmp_path / baseline).read_bytes() == prior_bytes
    # Complete caches can be reused without a tokenizer or worker.
    cached = run_score(expanded)["teachers"][config.teacher_name_or_path]["conditions"]
    positive = {row["rollout_id"]: row for row in read_jsonl(tmp_path / cached["base+PI"]["path"])}
    irrelevant = [
        row
        for row in read_jsonl(tmp_path / cached["len_matched_irrelevant_PI"]["path"])
        if row["status"] == "scored"
    ]
    assert len(irrelevant) == 2
    for row in irrelevant:
        assert row["prompt_token_counts"] == positive[row["rollout_id"]]["prompt_token_counts"]
        assert row["hint_problem_id"] != row["rollout_id"].split(":")[0]

    anchor_path = tmp_path / "anchors.jsonl"
    atomic_jsonl(anchor_path, [{"rollout_id": irrelevant[0]["rollout_id"], "token_index": 5}])
    with_probes = replace(
        expanded,
        analysis=replace(expanded.analysis, task_anchors_path=anchor_path),
        score=replace(expanded.score, noise_repeats=1),
    )
    run_score(with_probes, tokenizer=tokenizer, scorer=Scorer())
    summary = run_analyze(with_probes, StageLogger(), atomic_json, atomic_text)
    assert summary["counts"]["complete_six_conditions"] == 2
    assert summary["decision"]["outcome"] == "Partial"
    assert summary["noise_floor"]["base"]["status"] == "passed"
    assert summary["blind_task_anchors"]["requested"] == 1
    for path in ("summary.json", "report.md", "stratified_metrics.tsv", "top_tokens.tsv"):
        assert (tmp_path / path).stat().st_size > 0
    assert (
        json.loads((tmp_path / "summary.json").read_text())["rollouts_sha256"]
        == (sample["rollouts_sha256"])
    )
    rows = read_jsonl(tmp_path / baseline)
    next(row for row in rows if row["status"] == "scored")["logprobs"][0] -= 0.1
    atomic_jsonl(tmp_path / baseline, rows)
    with pytest.raises(ValueError, match="SHA-256 differs from score_manifest.json"):
        run_score(with_probes)
