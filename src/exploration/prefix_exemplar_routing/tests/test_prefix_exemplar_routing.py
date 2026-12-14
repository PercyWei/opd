"""本地合成样本覆盖从检索到逐题统计的完整协议，不下载权重或数据。"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from exploration.prefix_exemplar_routing.analyze import analyze, run_analyze
from exploration.prefix_exemplar_routing.ceiling import run_ceiling
from exploration.prefix_exemplar_routing.cli import main
from exploration.prefix_exemplar_routing.config import (
    AnalyzeConfig,
    InterveneConfig,
    PathsConfig,
    RoutingConfig,
    ScoringConfig,
    read_samples,
)
from exploration.prefix_exemplar_routing.hard_pool import (
    prepare_hard_datasets,
    screen_hard_rollouts,
)
from exploration.prefix_exemplar_routing.intervene import copying_diagnostics, run_intervene
from exploration.prefix_exemplar_routing.prompts import (
    CONDITIONS,
    FIXED_EXEMPLAR,
    build_messages,
    encode_prompts,
)
from exploration.prefix_exemplar_routing.retrieve import load_exemplars, run_retrieve
from exploration.prefix_exemplar_routing.score import (
    HFScorer,
    eligible_positions,
    load_scored_inputs,
    run_score,
    score_prefixes,
)
from opd_math.data.math_datasets import normalize_problem
from opd_math.data.prompts import build_prompt

EXAMPLE = Path(__file__).parents[1] / "config.example.yaml"
TARGET = "Find red triangle area 7"
NEIGHBOR = "Find red triangle area 9"
PLACEBO = "Count yellow moons"


class Tokenizer:
    eos_token_id = 999

    def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, **kwargs):
        assert enable_thinking
        ids = list(map(ord, messages[0]["content"]))
        return ids + [254, 255] if add_generation_prompt else ids

    def decode(self, ids, **kwargs):
        assert self.eos_token_id not in ids
        pieces = {10: "<think>", 11: "</think>", 12: r"\boxed{42}", 13: " 22 "}
        return "".join(pieces.get(i, ".") for i in ids)


def _pair():
    prompt = Tokenizer().apply_chat_template(build_prompt(TARGET), True, True)
    return [
        {
            "problem_id": "p",
            "rollout_id": f"p:{i}",
            "problem": TARGET,
            "answer": "42",
            "level": "Level 1",
            "prompt_token_ids": prompt,
            "assistant_suffix_token_ids": [254, 255],
            "completion_token_ids": [10, 1, 2 + i, 3, 4, 5, 6, 7, 11, 12, 999],
            "think_span": [1, 8],
            "eos_index": 10,
        }
        for i in (0, 1)
    ]


def _pool():
    solution = r"Use 22. \boxed{42}"
    return [
        {"problem": p, "solution": solution, "level": "Level 1"}
        for p in (
            TARGET,
            "  RED Triangle AREA 7 find ",  # 词频完全相同，题干非精确匹配
            NEIGHBOR,
            NEIGHBOR.upper(),
            "Find red triangle area 8",
        )
    ] + [
        {"problem": PLACEBO, "level": "Level 1", "solution": r"Use 99. \boxed{77}"},
        {"problem": "Find red triangle area 6", "level": "Level 2", "solution": solution},
    ]


@pytest.fixture
def config(tmp_path):
    cfg = RoutingConfig(
        paths=PathsConfig(tmp_path / "samples", tmp_path / "out"),
        scoring=ScoringConfig(intervention_positions=(4,), window_size=3, chunk_size=3),
        intervene=InterveneConfig(takeover_tokens=4, total_budget=12, seeds=(0,), batch_size=4),
        analyze=AnalyzeConfig(bootstrap_replicates=128, permutation_replicates=511),
    )
    digest = atomic_jsonl(cfg.paths.sample_dir / "rollouts.jsonl", _pair())
    atomic_json(
        cfg.paths.sample_dir / "sample_manifest.json",
        {"rollout_count": 2, "rollouts_sha256": digest},
    )
    return cfg


def test_yaml_round_trip_and_strict_validation(tmp_path, config):
    assert RoutingConfig.from_yaml(EXAMPLE) == RoutingConfig()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    assert RoutingConfig.from_yaml(path) == config
    for invalid in (
        "model: {dtype: float32, dtype: bfloat16}",
        "model: {dtype: int8}",
        "model: {enable_thinking: 1}",
        "paths: {sample_dir: ''}",
        "model: {gpu_memory_utilization: 1.1}",
        "retrieval: {dedup_threshold: .nan}",
        "retrieval: {neighbor_topk: 0}",
        "retrieval: {min_sim_neighbor: 0.96}",
        "retrieval: {match_level: 1}",
        "retrieval: {max_sim_placebo: 0.5}",
        "wrapper: {style: unknown}",
        "scoring: {intervention_positions: []}",
        "scoring: {intervention_positions: [512, 256]}",
        "scoring: {intervention_positions: [1, 1]}",
        "scoring: {intervention_positions: [true]}",
        "scoring: {window_size: 0}",
        "scoring: {chunk_size: -1}",
        "scoring: {temperature: 0}",
        "intervene: {seeds: [1, 1]}",
        "intervene: {top_p: 0}",
        "intervene: {total_budget: 256}",
        "analyze: {bootstrap_replicates: 0}",
        "analyze: {typo: 1}",
        "unknown: {}",
    ):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            RoutingConfig.from_yaml(path)


def test_dry_run_all_stages_and_cpu_imports(config, tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()))
    for stage in ("retrieve", "score", "intervene", "analyze", "run"):
        main([stage, "--config", str(path), "--dry-run"])
        assert "eligible_pairs='{4: 1}'" in capsys.readouterr().out
    data = config.to_dict()
    data["paths"]["sample_dir"] = str(tmp_path / "missing")
    path.write_text(yaml.safe_dump(data))
    code = """
import sys
from exploration.prefix_exemplar_routing.cli import main
main(['run', '--config', sys.argv[1], '--dry-run'])
main(['ceiling', '--config', sys.argv[1], '--dry-run'])
for name in ('prepare-hard', 'screen-hard'):
    main([name, '--output-dir', sys.argv[2], '--dry-run'])
assert not set(sys.modules) & {'torch', 'transformers', 'vllm', 'sentence_transformers'}
"""
    output = subprocess.check_output(
        [sys.executable, "-B", "-c", code, path, config.paths.output_dir], text=True
    )
    assert "Synthetic plan" in output
    assert "ceiling" in output and "prepare-hard" in output and "screen-hard" in output
    assert not config.paths.output_dir.exists()


def test_fixed_exemplar_and_wrappers(config):
    assert FIXED_EXEMPLAR == {
        "problem": (
            r"Let $a, b, c$ be positive integers such that $\frac{a}{77}+\frac{b}{91}"
            r"+\frac{c}{143}=1$. What is the smallest possible value of $a+b+c$?"
        ),
        "solution": (
            r"Multiplying the equation by $1001=7\cdot 11\cdot 13$ gives "
            r"$13a+11b+7c=1001$. Let $S=a+b+c$. Then $13(S-77)=2b+6c=2(b+3c)$. "
            r"Because $13$ is coprime to $2$, the positive integer $b+3c$ must be "
            r"divisible by $13$, so $b+3c\ge 13$. Hence $S-77=2(b+3c)/13\ge 2$, and "
            r"therefore $S\ge 79$. Equality is attained by $b=10$, $c=1$, and $a=68$: "
            r"indeed, $13\cdot68+11\cdot10+7\cdot1=1001$. Thus the smallest possible "
            r"value is $\boxed{79}$."
        ),
        "answer": "79",
    }
    examples = {"N": _pool()[2], "R": _pool()[-2]}
    assert build_messages(TARGET, "B", examples) == build_prompt(TARGET)
    neutral = []
    for c, ref in {"F": FIXED_EXEMPLAR, **examples}.items():
        text = build_messages(TARGET, c, examples)[0]["content"]
        assert ref["problem"] in text and ref["solution"] in text
        neutral.append(text.replace(ref["problem"], "X").replace(ref["solution"], "Y"))
    assert len(set(neutral)) == 1
    examples["N"]["problem"] = "<think>alien</think>"
    examples["N"]["solution"] = "<|im_start|>work<|im_end|>"
    for style, phrase in (("op2sd_native", "unrelated"), ("e2opsd_native", "transfer")):
        text = build_messages(TARGET, "N", examples, style)[0]["content"]
        assert phrase in text and "alien" in text and "work" in text
        assert "<think>" not in text and "<|im_" not in text

    row = _pair()[0]
    prompts = encode_prompts(Tokenizer(), row, examples, config)
    assert prompts["B"] == row["prompt_token_ids"]
    assert all(ids[-2:] == [254, 255] for ids in prompts.values())
    with pytest.raises(ValueError, match="suffix"):
        encode_prompts(Tokenizer(), dict(row, assistant_suffix_token_ids=[1]), examples, config)
    with pytest.raises(ValueError, match="B prompt"):
        encode_prompts(Tokenizer(), dict(row, prompt_token_ids=[254, 255]), examples, config)
    relaxed = replace(
        config, intervene=replace(config.intervene, require_prompt_suffix_match=False)
    )
    with pytest.raises(ValueError, match="B prompt"):
        encode_prompts(Tokenizer(), dict(row, prompt_token_ids=[254, 255]), examples, relaxed)


def _retrieve(config, pool=None):
    return run_retrieve(
        config,
        pool=_pool() if pool is None else pool,
        held_out=[{"problem": "find RED triangle area 8"}],
    )


def test_tfidf_dedup_locking_length_and_thresholds(config, tmp_path):
    cfg = replace(config, paths=replace(config.paths, pool_cache_dir=tmp_path / "cache"))
    manifest = _retrieve(cfg)
    assert manifest["pool_counts"]["held_out_duplicates"] == 1
    assert manifest["pool_counts"]["internal_duplicates"] == 1
    assert manifest["exemplar_count"] == manifest["problem_count"] == 1
    examples, digest = load_exemplars(cfg, manifest["rollouts_sha256"])
    n, r = examples["p"]["N"], examples["p"]["R"]
    assert n["problem"] == NEIGHBOR and r["problem"] == PLACEBO
    assert n["level"] == r["level"] == "Level 1"
    assert cfg.retrieval.min_sim_neighbor <= n["similarity"] < cfg.retrieval.dedup_threshold
    assert r["similarity"] < cfg.retrieval.max_sim_placebo
    assert examples["p"]["placebo_length_rel_error"] == 0
    assert not examples["p"]["placebo_length_relaxed"]
    assert _retrieve(cfg)["exemplars_sha256"] == digest
    assert len(list(cfg.paths.pool_cache_dir.glob("*.npy"))) == 1

    pool = _pool()
    pool[-2]["solution"] += " more" * 7
    cfg = replace(cfg, retrieval=replace(cfg.retrieval, neighbor_selection="seeded_topk"))
    first = _retrieve(cfg, pool)
    assert _retrieve(cfg, pool)["exemplars_sha256"] == first["exemplars_sha256"]
    example = read_jsonl(cfg.paths.output_dir / "exemplars.jsonl")[0]
    assert example["placebo_length_relaxed"]
    assert example["placebo_length_tol_used"] >= example["placebo_length_rel_error"] > 0.25
    assert _retrieve(cfg, pool[:-2])["excluded"] == {"p": "no_placebo"}


def test_pair_eligibility_and_coordinates(config):
    pair = _pair()
    assert eligible_positions(pair, config) == {4: [4, 4]}
    offset = replace(config, scoring=replace(config.scoring, position_coord="think_offset"))
    assert eligible_positions(pair, offset) == {4: [5, 5]}
    for changes in (
        {"think_span": None},
        {"think_span": [0, 100]},
        {"think_span": [2, 8]},
        {"think_span": [1, 3]},
        {"eos_index": 3},
        {"eos_index": 0},
        {"completion_token_ids": pair[0]["completion_token_ids"]},
    ):
        assert not eligible_positions([pair[0], dict(pair[1], **changes)], config)
    pair[1].update(think_span=[1, 4], eos_index=4)
    assert eligible_positions(pair, config) == {4: [4, 4]}
    small = replace(config, model=replace(config.model, max_model_len=20))
    for c in CONDITIONS:
        prompts = [{k: [1] for k in CONDITIONS} for _ in pair]
        prompts[0][c] = [1] * (9 if c == "B" else 13)
        assert not eligible_positions(pair, small, prompts)


def test_causal_chunked_scoring_and_both_metrics(config):
    import torch

    class CausalLM:
        device = "cpu"

        def __init__(self):
            self.calls = []

        def eval(self):
            return self

        def __call__(self, input_ids, past_key_values, use_cache):
            assert use_cache and input_ids.shape[1] <= 3
            self.calls.append(past_key_values is None)
            state = input_ids.cumsum(1)
            if past_key_values is not None:
                state += past_key_values
            logits = -(state.unsqueeze(-1) % 16 - torch.arange(16)).float().abs()
            return SimpleNamespace(logits=logits, past_key_values=state[:, -1:])

    model = CausalLM()
    prompts = {c: [1, 2, 3, j] for j, c in enumerate(CONDITIONS)}
    row = _pair()[0]
    mutated = dict(
        row,
        completion_token_ids=row["completion_token_ids"][:4] + [9] * 11,
        think_span=[1, 12],
        eos_index=None,
    )
    plan = {4: 4, 7: 7}
    scorer = HFScorer(config, model)
    before = score_prefixes(row, prompts, plan, config, scorer)
    assert sum(model.calls) == 4  # 两个窗口只需每个条件初始化一次 KV
    after = score_prefixes(mutated, prompts, plan, config, scorer)
    assert before[4] == after[4]
    assert before[7]["s_nf"] != after[7]["s_nf"]
    assert before[4] == score_prefixes(row, prompts, {4: 4}, config, scorer)[4]
    # 用独立的逐步、无缓存公式检查 logits 对齐、KL 方向与目标 token。
    lp = {}
    tokens = row["completion_token_ids"]
    for c, prompt in prompts.items():
        centers = [(sum(prompt) + sum(tokens[:j])) % 16 for j in (1, 2, 3)]
        logits = -np.abs(np.arange(16) - np.array(centers)[:, None])
        lp[c] = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    student_h = -(np.exp(lp["B"]) * lp["B"]).sum(axis=1)
    assert before[4]["student_entropy_mean"] == pytest.approx(student_h.mean())
    assert before[4]["student_entropy_last"] == pytest.approx(student_h[-1])
    logcfg = replace(config, scoring=replace(config.scoring, score_metric="logprob_gain_mean"))
    gains = score_prefixes(row, prompts, plan, logcfg, scorer)
    assert gains[4] == score_prefixes(mutated, prompts, plan, logcfg, scorer)[4]
    fkl = {c: (np.exp(v) * (v - lp["B"])).sum(axis=1).mean() for c, v in lp.items()}
    for c in "NR":
        metric = f"s_{c.lower()}f"
        assert before[4][metric] == pytest.approx(fkl[c] - fkl["F"], abs=2e-6)
        expected = (lp[c] - lp["F"])[np.arange(3), tokens[1:4]].mean()
        assert gains[4][metric] == pytest.approx(expected, abs=2e-6)


def _scorer(prompts, prefix, positions):
    assert len(prefix) == 4 and positions == [1, 2, 3]
    assert set(prompts) == set(CONDITIONS)
    traces = {"student_entropy": [2, 1, 0]}
    for c, value in (("n", prefix[2]), ("f", 1), ("r", 5 - prefix[2])):
        traces[f"fkl_{c}"] = [value] * 3
        traces[f"teacher_entropy_{c}"] = [value / 2] * 3
        traces[f"logprob_gain_{c}"] = [-value] * 3
    return traces


def _score(config):
    _retrieve(config)
    return run_score(config, scorer=_scorer, tokenizer=Tokenizer())


def test_independent_ranks_tie_breaks_and_input_integrity(config):
    assert _score(config)["eligible_pairs"] == {"4": 1}
    rows, _, (a, b), _ = load_scored_inputs(config)
    assert a["nf_low"] and b["nf_high"] and a["rf_high"] and b["rf_low"]
    assert a["prompt_fingerprint"] == b["prompt_fingerprint"]

    def tied(prompts, prefix, positions):
        return _scorer(prompts, rows[0]["completion_token_ids"][:4], positions)

    run_score(config, scorer=tied, tokenizer=Tokenizer())
    a, b = read_jsonl(config.paths.output_dir / "routing_scores.jsonl")
    assert a["rollout_id"] == "p:0" and a["nf_high"] and a["rf_high"]
    assert b["nf_low"] and b["rf_low"]
    with (config.paths.output_dir / "routing_scores.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="score_manifest"):
        load_scored_inputs(config)
    with (config.paths.sample_dir / "rollouts.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="sample_manifest"):
        _retrieve(config)


def test_intervention_eos_handoff_budget_resume_and_report(config):
    _score(config)
    rows, exemplars, _, _ = load_scored_inputs(config)
    teacher = encode_prompts(Tokenizer(), rows[0], exemplars["p"], config)
    batches = []

    def generate(reqs):
        batches.append(reqs)
        if len(batches) == 3:
            raise InterruptedError("mock interruption")
        if len(reqs) == 4:
            # B 提前结束，F 在接管最后一步生成 EOS，N/R 交还给 B。
            return [[11, 12, 999], [13, 11, 12, 999], [13] * 4, [13] * 4]
        return [[11, 12, 999], [13, 13, 11, 12]]

    out = config.paths.output_dir
    with pytest.raises(InterruptedError):
        run_intervene(config, generator=generate, tokenizer=Tokenizer())
    meta = json.loads((out / "intervene_manifest.json").read_text())
    assert not meta["complete"] and meta["intervention_count"] == 4
    with pytest.raises(ValueError, match="incomplete"):
        run_analyze(config)
    manifest = run_intervene(config, generator=generate, tokenizer=Tokenizer())
    assert manifest["complete"] and manifest["intervention_count"] == 8
    assert len(batches) == 5 and batches[2] == batches[3]
    for row, a, b in zip(rows, [batches[0], batches[3]], [batches[1], batches[4]], strict=True):
        prefix = row["completion_token_ids"][:4]
        assert [r.prompt_ids for r in a] == [teacher[c] + prefix for c in CONDITIONS]
        assert len(b) == 2
        assert all(r.prompt_ids == teacher["B"] + prefix + [13] * 4 for r in b)
        assert all(r.max_tokens == 4 for r in a + b)
        assert len({r.seed for r in a}) == len({r.seed for r in b}) == 1
        assert a[0].seed != b[0].seed

    records = read_jsonl(out / "interventions.jsonl")
    assert len(records) == 8
    for row in records:
        assert row["predicted_answer"] == "42" and row["has_answer_format"]
        assert row["completion_length"] <= 12
        if row["condition"] in ("B", "F"):
            assert not row["handoff_ids"] and row["finished"] and row["correct"]
        elif row["condition"] == "N":
            assert row["handoff_ids"][-1] == 999 and row["correct"]
            assert row["copying"]["N"]["copied_exemplar_answer"]
        else:
            assert row["completion_length"] == 12 and row["truncated"]
            assert not row["correct"] and not row["finished"]
    assert run_intervene(config) == manifest  # 已完成时不初始化模型
    changed = replace(config, intervene=replace(config.intervene, temperature=0.5))
    with pytest.raises(ValueError, match="inputs changed"):
        run_intervene(changed)
    metrics = run_analyze(config)
    d = metrics["positions"]["4"]["diagnostics"]["R"]
    assert d["truncation_rate"] == d["B_right_to_wrong"] == 1
    assert d["truncated_format_rate"] == 1 and d["truncated_accuracy"] == 0
    assert d["finished_accuracy"] is None
    assert json.loads((out / "analysis/metrics.json").read_text()) == metrics
    assert len((out / "analysis/problem_table.tsv").read_text().splitlines()) == 2
    assert "Dynamic (R/F)" in (out / "analysis/report.md").read_text()


def test_budget_exhausted_during_takeover_and_copying(config):
    cfg = replace(config, intervene=replace(config.intervene, total_budget=7))
    _score(cfg)

    def generate(reqs):
        assert all(req.max_tokens == 3 for req in reqs)
        return [[13, 11, 12] for _ in reqs]

    run_intervene(cfg, generator=generate, tokenizer=Tokenizer())
    rows = read_jsonl(cfg.paths.output_dir / "interventions.jsonl")
    assert all(r["truncated"] and not r["handoff_ids"] and not r["correct"] for r in rows)
    ref = dict(_pool()[2], answer="42")
    result = copying_diagnostics(r"7 22 22 9. Use 22. \boxed{42}", TARGET, ref)
    assert result["exemplar_unique_number_hits"] == 3  # 9、22、42，题干中的 7 不计
    assert result["copied_exemplar_answer"] and result["max_ngram_overlap_len"] >= 6


def _experiment(config, n=24, pattern="routing"):
    scores, interventions = [], []
    copying = {
        c: {
            "exemplar_unique_number_hits": 0,
            "copied_exemplar_answer": False,
            "max_ngram_overlap_len": 0,
        }
        for c in "NR"
    }
    for i in range(n):
        for high in (True, False):
            key = {"problem_id": str(i), "rollout_id": f"{i}:{int(high)}", "t": 4, "t_idx": 4}
            rf_high = high if pattern == "placebo" else not high
            scores.append(
                {
                    **key,
                    "nf_high": high,
                    "nf_low": not high,
                    "rf_high": rf_high,
                    "rf_low": not rf_high,
                    "student_entropy_mean": i,
                    "student_entropy_last": i / 2,
                    "rel_pos": 0.1,
                    "fkl_f_mean": 1,
                    "fkl_n_mean": 2,
                    "fkl_r_mean": 3,
                    "teacher_entropy_diff_nf": 0,
                    "teacher_entropy_diff_rf": 0,
                }
            )
            if pattern in ("F", "N"):
                correct = pattern
            elif pattern == "reverse":
                correct = "F" if high else "N"
            elif pattern == "placebo":
                correct = "NR" if high else "F"
            else:
                correct = "N" if high else "F"
            for c in CONDITIONS:
                for seed in config.intervene.seeds:
                    interventions.append(
                        {
                            **key,
                            "condition": c,
                            "seed": seed,
                            "correct": c in correct,
                            "truncated": False,
                            "finished": True,
                            "has_answer_format": True,
                            "completion_length": 8,
                            "takeover_length": 2,
                            "handoff_length": 2,
                            "copying": copying,
                        }
                    )
    return scores, interventions


def test_recombination_identities_gates_and_five_branches(config):
    cfg = replace(config, intervene=replace(config.intervene, seeds=(0, 1)))
    scores, outcomes = _experiment(cfg)
    metrics, rows = analyze(scores, outcomes, cfg)
    result = metrics["positions"]["4"]
    assert len(rows) == result["n_problems"] == 24
    assert len(result["policies"]) == len(result["identity_residuals"]) == 10
    assert max(result["identity_residuals"].values()) <= 1e-12
    assert result["policies"]["Random (N/F)"] == 0.5
    assert result["policies"]["Dynamic (N/F)"] == 1
    assert result["policies"]["Reverse (N/F)"] == 0
    for name, expected in {
        "tau_H N/F": 1,
        "tau_L N/F": -1,
        "G_N/F": 0.5,
        "G_R/F": -0.25,
        "G_N/F - G_R/F": 0.75,
        "Dynamic (N/F) - All F": 0.5,
        "Dynamic (N/F) - All N": 0.5,
        "Dynamic (N/F) - Reverse (N/F)": 1,
    }.items():
        assert result["contrasts"][name]["estimate"] == expected
    assert result["gates"] == {"G1": {"N - F": 0, "N - R": 0.5}, "G2": True, "G3": True, "G4": True}
    assert result["branch"] == "Branch 2"
    online, _ = analyze(scores, outcomes, cfg, online_gain=0)
    assert online["positions"]["4"]["branch"] == "Branch 5"
    for pattern, branch in (("N", "Branch 1"), ("placebo", "Branch 3"), ("F", "Branch 4")):
        other, _ = analyze(*_experiment(cfg, pattern=pattern), cfg)
        assert other["positions"]["4"]["branch"] == branch
    with pytest.raises(ValueError, match="incomplete"):
        analyze(scores, outcomes[:-1], cfg)


def test_g2_requires_independent_replication_and_preserves_direction(config):
    for settings in ({"top_k": 1}, {"temperature": 0.0}):
        cfg = replace(config, intervene=replace(config.intervene, seeds=(0, 1), **settings))
        greedy, _ = analyze(*_experiment(cfg), cfg)
        assert not greedy["positions"]["4"]["gates"]["G2"]
    scores, outcomes = _experiment(config, pattern="reverse")
    metrics, _ = analyze(scores, outcomes, config)
    result = metrics["positions"]["4"]
    assert result["direction"] == "compensation" and not result["gates"]["G2"]
    assert result["contrasts"]["G_N/F"]["estimate"] == -0.5
    cfg = replace(config, scoring=replace(config.scoring, intervention_positions=(4, 6)))
    metrics, _ = analyze(
        scores + [dict(r, t=6, t_idx=6) for r in scores],
        outcomes + [dict(r, t=6, t_idx=6) for r in outcomes],
        cfg,
    )
    for result in metrics["positions"].values():
        assert result["gates"]["G2"] and not result["gates"]["G3"]
        assert result["branch"] == "Inconclusive"


def test_problem_bootstrap_and_covariate_control(config):
    cfg = replace(config, intervene=replace(config.intervene, seeds=(0, 1)))
    scores, outcomes = _experiment(cfg)
    # 仅半数题目有潜在收益，且完全由同题高低前缀的学生熵差解释。
    for row in outcomes:
        if int(row["problem_id"]) >= 12:
            row["correct"] = False
    for row in scores:
        if int(row["problem_id"]) < 12 and row["nf_high"]:
            row["student_entropy_mean"] += 1
    first, rows = analyze(scores, outcomes, cfg)
    assert first == analyze(scores, outcomes[::-1], cfg)[0]
    pos = first["positions"]["4"]
    contrast = pos["contrasts"]["G_N/F"]
    assert contrast["estimate"] == 0.25 and contrast["p_value"] < 0.05
    rng = np.random.default_rng([cfg.analyze.seed, 4])
    counts = rng.multinomial(24, np.full(24, 1 / 24), size=128)
    bootstrap = counts @ np.array([row["G_N/F"] for row in rows]) / 24
    assert contrast["ci95"] == pytest.approx(np.quantile(bootstrap, [0.025, 0.975]))
    reg = pos["regression"]
    assert reg["rank"] == 1 and len(reg["covariates"]) == 10
    assert reg["adjusted_gap"] == pytest.approx(0, abs=1e-12) and reg["p_value"] == 1
    assert not pos["gates"]["G4"]
    for row in scores:
        row["student_entropy_mean"] = int(row["nf_high"])
    singular, _ = analyze(scores, outcomes, cfg)
    assert singular["positions"]["4"]["regression"]["adjusted_gap"] is None


def test_dataset_script_download_skip_repair_and_force(tmp_path):
    script = tmp_path / "scripts/prepare_datasets.sh"
    script.parent.mkdir()
    shutil.copy(EXAMPLE.parents[3] / "scripts/prepare_datasets.sh", script)
    assert os.access(script, os.X_OK)
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("bash", "cat", "dirname", "ln", "mkdir", "unlink"):
        (tools / tool).symlink_to(shutil.which(tool))
    fake = tools / "modelscope"
    fake.write_text(
        """#!/bin/bash
set -eu
echo "$0 $*" >> calls
while [[ "$1" != --local-dir ]]; do shift; done
case "$2" in
  */math-lighteval) mkdir -p "$2/data"; > "$2/data/train-00000-of-00001.parquet" ;;
  */math-500|*/omni-math) > "$2/test.jsonl" ;;
  */aime-2024) > "$2/aime_2024_problems.parquet" ;;
  */aime-2025) > "$2/aime2025-I.jsonl"; > "$2/aime2025-II.jsonl" ;;
  */deepscaler-preview) > "$2/deepscaler.json" ;;
  *) exit 1 ;;
esac
"""
    )
    fake.chmod(0o755)
    for name in ("hf", "uv", "uvx"):
        shutil.copy(fake, tools / name)

    def run(*args):
        return subprocess.check_output(
            [script, *args], env={**os.environ, "PATH": str(tools)}, cwd=tools, text=True
        )

    assert len(run("--list").splitlines()) == 6
    assert "--source" in run("--help") and not (tmp_path / "data").exists()
    assert "elapsed=" in run()
    calls = tmp_path / "calls"
    assert len(calls.read_text().splitlines()) == 6
    assert "modelscope download AI-ModelScope/MATH-lighteval" in calls.read_text()
    raw, bench = tmp_path / "data/raw", tmp_path / "data/benchmarks"
    links = [
        "math-500/test.jsonl",
        "omni-math/test.jsonl",
        "aime-2024/aime_2024_problems.parquet",
        "aime-2025/aime2025-I.jsonl",
        "aime-2025/aime2025-II.jsonl",
    ]
    assert sorted(p for p in bench.rglob("*") if p.is_symlink()) == sorted(bench / s for s in links)
    for path in links:
        assert os.readlink(bench / path) == f"../../raw/{path}"
        assert (bench / path).samefile(raw / path)
    (bench / links[0]).unlink()
    (bench / links[0]).symlink_to("broken")
    (raw / links[2]).unlink()
    alternate = raw / "aime-2024/data/train-00000-of-00001.parquet"
    alternate.parent.mkdir()
    alternate.touch()
    run()
    assert len(calls.read_text().splitlines()) == 6
    assert (bench / links[0]).samefile(raw / links[0])
    assert (bench / "aime-2024" / alternate.name).samefile(alternate)
    assert not (bench / links[2]).is_symlink()
    run("--source", "hf", "--force", "math-500")
    assert "hf download HuggingFaceH4/MATH-500" in calls.read_text().splitlines()[-1]
    fake.unlink()
    (tools / "hf").unlink()
    (raw / links[-1]).unlink()
    run("aime-2025")
    assert "uvx --from modelscope modelscope download opencompass/AIME2025" in calls.read_text()
    run("--source", "hf", "--force", "omni-math")
    assert "uv run hf download KbsdJames/Omni-MATH" in calls.read_text()


def test_prepare_hard_datasets_sampling_and_pool_exclusions(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "prepared"
    path = raw / "aime-2024/aime_2024_problems.parquet"
    path.parent.mkdir(parents=True)
    table = pa.Table.from_pylist([{"ID": 1, "Problem": "Aime A", "Solution": "Work", "Answer": 0}])
    pq.write_table(table, path)
    for part in ("I", "II"):
        atomic_jsonl(raw / f"aime-2025/aime2025-{part}.jsonl", [{"question": part, "answer": "4"}])
    base = {
        "problem": "Good",
        "answer": "7",
        "solution": "Work",
        "domain": ["Algebra"],
        "source": "contest",
        "difficulty": 5.0,
    }
    excluded = [
        "YES!",
        "no",
        "True",
        "false",
        "prove it",
        "for all x",
        "none",
        "impossible",
        " ",
        "q" * 31,
        "unverified",
    ]
    omni = [
        base,
        dict(base, problem="Other"),
        dict(base, problem="Six", difficulty=6),
        dict(base, problem="Seven", difficulty=7),
        dict(base, problem=" AIME   A "),
        dict(base, problem="Easy", difficulty=3.99),
        dict(base, problem="Pool", difficulty=4),
        *[dict(base, problem=f"Bad {i}", answer=ans) for i, ans in enumerate(excluded)],
    ]
    atomic_jsonl(raw / "omni-math/test.jsonl", omni)
    atomic_jsonl(raw / "math-500/test.jsonl", [{"problem": "held OUT"}])
    atomic_json(
        raw / "deepscaler-preview/deepscaler.json",
        [
            {"problem": p, "solution": "Work", "answer": "12"}
            for p in (
                "pool",
                "aime a",
                " II ",
                "Held out",
                FIXED_EXEMPLAR["problem"],
                "Ｓeven",
                "Deep",
                "DEEP",
                "  ",
            )
        ]
        + [dict(base, problem="Blank", solution="")],
    )
    monkeypatch.setattr(
        "exploration.prefix_exemplar_routing.hard_pool.verify_answer",
        lambda pred, gold: pred == gold and pred != "unverified",
    )
    quotas = ((5, 6, 1), (6, 7, 5), (7, 8, 1))
    result = prepare_hard_datasets(raw, out, omni_strata=quotas)
    assert result == prepare_hard_datasets(raw, out, omni_strata=quotas)
    assert result == json.loads((out / "preparation.json").read_text())
    assert result["strata"] == {
        "aime_2024": 1,
        "aime_2025": 2,
        "omni_5_6": 1,
        "omni_6_7": 1,
        "omni_7_8": 1,
    }
    candidates, pool = [
        read_jsonl(out / f"{name}.jsonl") for name in ("candidates", "exemplar_pool")
    ]
    assert result["candidate_count"] == len(candidates) == 6
    assert result["pool_count"] == len(pool)
    assert result["exemplar_pool_sha256"] == file_fingerprint(out / "exemplar_pool.jsonl")
    assert result["candidates_sha256"] == file_fingerprint(out / "candidates.jsonl")
    assert candidates[0]["answer"] == "0"
    assert candidates[1]["source"] == "aime-2025" and not candidates[1]["solution"]
    assert not any(r["problem"].startswith("Bad") for r in candidates)
    all_rows = candidates + pool
    assert len({r["problem_id"] for r in all_rows}) == len(all_rows)
    for row in all_rows:
        assert row["problem_id"] == fingerprint(normalize_problem(row["problem"]))
        assert row["level"] == "competition"
    keys = {normalize_problem(r["problem"]) for r in pool}
    assert {"pool", "deep"} <= keys and len(keys & {"good", "other"}) == 1
    assert not keys & {
        "easy",
        "held out",
        "blank",
        "",
        normalize_problem(FIXED_EXEMPLAR["problem"]),
    }
    path.unlink()
    main(["prepare-hard", "--raw-dir", str(raw), "--output-dir", str(out), "--dry-run"])
    only_omni = prepare_hard_datasets(raw, out, include_aime=False)
    assert set(only_omni["strata"]) == {"omni_5_6", "omni_6_7", "omni_7_8"}
    assert only_omni["strata"]["omni_5_6"] == 3


class ScreeningTokenizer(Tokenizer):
    def decode(self, ids, **kwargs):
        pieces = {14: r"\boxed{17}", 15: "missing\nanswer", 999: "<eos>"}
        return "".join(pieces[i] if i in pieces else Tokenizer.decode(self, [i]) for i in ids)


def _screen(tmp_path, strata, outcomes, target=150, batch=3):
    candidates = tmp_path / "candidates.jsonl"
    atomic_jsonl(
        candidates,
        [
            {
                "problem_id": str(i),
                "problem": f"Question {i}",
                "level": "competition",
                "type": "Algebra",
                "answer": "42",
                "stratum": name,
                "solution": "Work",
                "source": "omni-math",
                "difficulty": 5,
            }
            for i, name in enumerate(strata)
        ],
    )
    generated = []
    for k, outcome in enumerate(outcomes):
        think = [10, 1 + k % 2] + [3] * 63
        if outcome == "same":
            think[1] = 1
        if outcome == "truncated":
            generated.append(think + [3] * 5 + [11, 12])
        else:
            answer = {"correct": 12, "same": 12, "wrong": 14, "missing": 15}[outcome]
            generated.append(think + [11, answer, 999])
    requests = []

    def generate(batch):
        assert all(req.max_tokens == 72 for req in batch)
        start = len(requests)
        requests.extend(batch)
        return generated[start : len(requests)]

    summary = screen_hard_rollouts(
        candidates,
        tmp_path,
        model_name_or_path="local",
        max_new_tokens=72,
        batch_size=batch,
        target_problems=target,
        generator=generate,
        tokenizer=ScreeningTokenizer(),
    )
    assert len(requests) == 2 * len(strata) == len({r.seed for r in requests})
    assert json.loads((tmp_path / "screening_summary.json").read_text()) == summary
    return summary


def test_screen_hard_complete_records_and_whole_strata(tmp_path, config):
    strata = ["easy", "hard", "identical"]
    outcomes = ["correct", "correct", "wrong", "wrong", "missing", "same"]
    summary = _screen(tmp_path, strata, outcomes)
    assert summary["selected_strata"] == ["easy", "hard"] and not summary["fallback_reasons"]
    assert summary["selected"]["all_b_accuracy"] == 0.5
    counts = summary["strata"]["identical"]
    assert counts["extract_failed"] == 1 and counts["eligible_t64_diff_pairs"] == 0
    assert counts["verified_correct"] == 1
    assert len(read_jsonl(tmp_path / "all_rollouts.jsonl")) == 6
    assert summary["all_rollouts_sha256"] == file_fingerprint(tmp_path / "all_rollouts.jsonl")
    cfg = replace(config, paths=replace(config.paths, sample_dir=tmp_path))
    rows, digest = read_samples(cfg)
    assert len(rows) == 4 and summary["problem_count"] == 2
    assert digest == summary["rollouts_sha256"]
    assert {(r["stratum"], r["status"]) for r in rows} == {
        ("easy", "verified_correct"),
        ("hard", "verified_wrong"),
    }
    for row in rows:
        assert row["prompt_token_ids"][-2:] == row["assistant_suffix_token_ids"] == [254, 255]
        assert row["think_span"] == [1, 65] and row["answer_span"] == [66, 67]
        assert row["boundary_status"] == "ok" and row["eos_index"] == 67
        assert row["control_indices"] == [0, 65] and row["finish_reason"] == "stop"
        assert "".join(row["token_pieces"]) == row["text"]
    assert _screen(tmp_path, strata, outcomes, batch=1)["rollouts_sha256"] == digest


def test_screen_fallback_and_outcome_independent_cap(tmp_path):
    summary = _screen(tmp_path, ["easy", "long"], ["correct"] * 3 + ["truncated"])
    assert summary["selected_strata"] == ["long"]
    assert summary["fallback_reasons"] == ["truncation_share_above_limit"]
    assert summary["selected"]["truncated"] == 1
    assert summary["selected"]["truncation_share_among_failures"] == 1
    truncated = read_jsonl(tmp_path / "rollouts.jsonl")[1]
    assert truncated["predicted_answer"] == "42" and truncated["finish_reason"] == "length"
    assert truncated["status"] == "truncated" and truncated["eos_index"] is None

    strata = ["mixed"] * 4
    labels = ["correct", "wrong"] * 2 + ["correct"] * 2 + ["wrong"] * 2
    selections = []
    for outcomes in (labels, labels[4:] + labels[:4]):
        summary = _screen(tmp_path, strata, outcomes, target=2)
        assert summary["before_cap"]["problem_count"] == 4 and summary["problem_count"] == 2
        selections.append([r["rollout_id"] for r in read_jsonl(tmp_path / "rollouts.jsonl")])
    assert selections[0] == selections[1]
    empty = _screen(tmp_path, ["short"], ["same", "same"])
    assert empty["fallback_reasons"] == ["no_eligible_pairs"] and empty["rollout_count"] == 0


def test_hard_config_and_unrestricted_local_tfidf(config, tmp_path, monkeypatch):
    hard = RoutingConfig.from_yaml(EXAMPLE.with_name("config.hard.example.yaml"))
    assert hard.retrieval.eval_dataset is None and not hard.retrieval.match_level
    assert hard.scoring.intervention_positions == (64,) and hard.intervene.takeover_tokens == 256
    path = tmp_path / "pool.jsonl"
    atomic_jsonl(path, [dict(_pool()[2], level=""), dict(_pool()[-2], level="competition")])
    monkeypatch.setattr(
        "exploration.prefix_exemplar_routing.retrieve.load_math500",
        lambda source: pytest.fail(f"unexpected MATH-500 load for {source}"),
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    retrieval = replace(hard.retrieval, train_dataset=str(path), embedding_backend="tfidf")
    cfg = replace(config, retrieval=retrieval)
    manifest = run_retrieve(cfg)
    examples, _ = load_exemplars(cfg, manifest["rollouts_sha256"])
    assert examples["p"]["N"]["level"] == "" and examples["p"]["N"]["problem"] == NEIGHBOR
    assert examples["p"]["R"]["level"] == "competition"
    assert manifest["pool_counts"]["held_out_duplicates"] == 0
    with pytest.raises(ValueError, match="level"):
        run_retrieve(replace(cfg, retrieval=replace(retrieval, match_level=True)))


def test_first_reflection_causal_distinct_offsets_and_budgets(config):
    cfg = replace(config, scoring=replace(config.scoring, position_coord="first_reflection"))

    class VisiblePrefix(list):
        def __getitem__(self, key):
            if isinstance(key, slice):
                assert key.stop is not None and key.stop <= self.stop
            else:
                assert 0 <= key < self.stop
            return super().__getitem__(key)

    pair = _pair()
    for row, pieces, stop in zip(
        pair,
        [
            ["<think>", "wait ", "then ", "Wa", "IT", "ing", " HMM", " now"],
            ["<think>", "a", "wait ", "try", " it", " let me ", "check", "ing"],
        ],
        [5, 7],
        strict=True,
    ):
        row["token_pieces"] = VisiblePrefix(pieces)
        row["token_pieces"].stop = stop
        row["text"] = "never read a cue from the full text"
    # 未来的 ing 会改变词边界；触发时只能看到 WaIT 和 let me check。
    assert eligible_positions(pair, cfg) == {4: [5, 7]}
    assert not eligible_positions([pair[0], dict(pair[1], eos_index=6)], cfg)
    assert not eligible_positions([pair[0], dict(pair[1], think_span=[1, 6])], cfg)
    early = ["<think>", "wait ", "I ", "will ", "await", " analysis", " first", "."]
    assert not eligible_positions([pair[0], dict(pair[1], token_pieces=early)], cfg)
    tight = replace(cfg, intervene=replace(cfg.intervene, total_budget=7))
    assert not eligible_positions(pair, tight)
    small = replace(cfg, model=replace(cfg.model, max_model_len=20))
    prompts = [{"B": [0], "N": [0] * length} for length in (11, 9)]
    assert eligible_positions(pair, small, prompts) == {4: [5, 7]}
    prompts[1]["N"].append(0)
    assert not eligible_positions(pair, small, prompts)

    for row in pair:
        row["token_pieces"] = list(row["token_pieces"])
    digest = atomic_jsonl(cfg.paths.sample_dir / "rollouts.jsonl", pair)
    atomic_json(
        cfg.paths.sample_dir / "sample_manifest.json",
        {"rollout_count": 2, "rollouts_sha256": digest},
    )
    _retrieve(cfg)
    calls = []

    def score(prompts, prefix, positions):
        calls.append((prefix, positions))
        return _scorer(prompts, prefix[:4], [1, 2, 3])

    run_score(cfg, scorer=score, tokenizer=Tokenizer())
    assert calls == [
        (pair[0]["completion_token_ids"][:5], [2, 3, 4]),
        (pair[1]["completion_token_ids"][:7], [4, 5, 6]),
    ]
    records = read_jsonl(cfg.paths.output_dir / "routing_scores.jsonl")
    assert [(r["t"], r["t_idx"]) for r in records] == [(4, 5), (4, 7)]


def test_ceiling_crn_full_budget_resume_and_paired_analysis(config):
    cfg = replace(config, intervene=replace(config.intervene, seeds=(0, 1)))
    other = "Find red triangle area 5"
    prompt = Tokenizer().apply_chat_template(build_prompt(other), True, True)
    samples = _pair() + [
        dict(r, problem_id="q", problem=other, prompt_token_ids=prompt, rollout_id=f"q:{i}")
        for i, r in enumerate(_pair())
    ]
    digest = atomic_jsonl(cfg.paths.sample_dir / "rollouts.jsonl", samples)
    atomic_json(
        cfg.paths.sample_dir / "sample_manifest.json",
        {"rollout_count": 4, "rollouts_sha256": digest},
    )
    _retrieve(cfg)
    examples, _ = load_exemplars(cfg, digest)
    root = cfg.paths.output_dir / "ceiling"
    batches = []
    good, bad = [11, 12, 999], [13, 11, 999]

    def generate(requests):
        batches.append(requests)
        if len(batches) == 2:
            raise InterruptedError
        return [
            good if len(batches) == 1 else bad,
            good,
            good if len(batches) <= 3 else bad,
            [13] * 10 + [11, 12],
        ]

    with pytest.raises(InterruptedError):
        run_ceiling(cfg, generator=generate, tokenizer=Tokenizer())
    partial = json.loads((root / "ceiling_manifest.json").read_text())
    assert not partial["complete"] and partial["result_count"] == 4
    assert len(list((root / ".parts").glob("*.jsonl"))) == 1
    metrics = run_ceiling(cfg, generator=generate, tokenizer=Tokenizer())
    assert batches[1] == batches[2] and len(batches) == 5
    for batch, (row, seed) in zip(
        [batches[0], *batches[2:]], [(r, s) for r in samples[::2] for s in (0, 1)], strict=True
    ):
        pid = row["problem_id"]
        prompts = encode_prompts(Tokenizer(), row, examples[pid], cfg)
        assert [req.prompt_ids for req in batch] == [prompts[c] for c in CONDITIONS]
        assert {req.seed for req in batch} == {
            int(fingerprint([pid, seed, "ceiling"])[:8], 16) % 2**31
        }
        assert all(req.max_tokens == cfg.intervene.total_budget for req in batch)

    manifest = json.loads((root / "ceiling_manifest.json").read_text())
    assert manifest["complete"] and manifest["result_count"] == 16
    assert manifest["results_sha256"] == file_fingerprint(root / "results.jsonl")
    results = read_jsonl(root / "results.jsonl")
    assert all(r["t_idx"] == 0 and not r["handoff_ids"] for r in results)
    assert metrics == json.loads((root / "metrics.json").read_text()) == run_ceiling(cfg)
    assert metrics["n_problems"] == 2
    assert metrics["policies"] == {"All B": 0.25, "All F": 1, "All N": 0.5, "All R": 0}
    for label, expected in zip(
        ("NB", "NF", "NR", "FB", "RB", "FR"), (0.25, -0.5, 0.5, 0.75, -0.25, 1), strict=True
    ):
        contrast = metrics["contrasts"][f"All {label[0]} - All {label[1]}"]
        assert contrast["estimate"] == expected and 0 < contrast["p_value"] <= 1
    assert metrics["contrasts"]["All N - All B"]["ci95"] == [0, 0.5]
    diag = metrics["diagnostics"]
    assert diag["B"]["finished_wrong_rate"] == 0.75
    assert diag["N"]["transitions_vs_B"]["finished_wrong"]["verified_correct"] == 1
    assert diag["F"]["copying"]["N"]["copied_answer_rate"] == 1
    assert diag["R"]["truncation_rate"] == 1 and diag["R"]["finished_accuracy"] is None
    assert diag["R"]["mean_generated_length"] == 12
    assert "All N - All R" in (root / "report.md").read_text()
    with pytest.raises(ValueError, match="inputs changed"):
        run_ceiling(replace(cfg, intervene=replace(cfg.intervene, temperature=0.5)))
    with (root / "results.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        run_ceiling(cfg)


def test_ceiling_checks_student_tokens_and_full_context(config):
    _retrieve(config)
    small = replace(config, model=replace(config.model, max_model_len=200))
    with pytest.raises(ValueError, match="full ceiling budget"):
        run_ceiling(small, tokenizer=Tokenizer())
    rows = [dict(row, assistant_suffix_token_ids=[1]) for row in _pair()]
    digest = atomic_jsonl(config.paths.sample_dir / "rollouts.jsonl", rows)
    atomic_json(
        config.paths.sample_dir / "sample_manifest.json",
        {"rollout_count": 2, "rollouts_sha256": digest},
    )
    _retrieve(config)
    with pytest.raises(ValueError, match="suffix"):
        run_ceiling(config, tokenizer=Tokenizer())
