"""本地合成样本覆盖从检索到逐题统计的完整协议，不下载权重或数据。"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from exploration.effort_pi_diagnostic.config import atomic_json, atomic_jsonl, read_jsonl
from exploration.prefix_exemplar_routing.analyze import analyze, run_analyze
from exploration.prefix_exemplar_routing.cli import main
from exploration.prefix_exemplar_routing.config import (
    AnalyzeConfig,
    InterveneConfig,
    PathsConfig,
    RoutingConfig,
    ScoringConfig,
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
assert not set(sys.modules) & {'torch', 'transformers', 'vllm', 'sentence_transformers'}
"""
    output = subprocess.check_output([sys.executable, "-B", "-c", code, path], text=True)
    assert "Synthetic plan" in output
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
