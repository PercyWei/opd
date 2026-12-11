import csv
import io
import json
import math
import random
import urllib.request
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from exploration.effort_pi_diagnostic.conditions import clean_pi, encode_prompt, prepare_prompt
from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from exploration.entropy_flow_spotcheck import judge
from exploration.entropy_flow_spotcheck.analyze import (
    action_verdict,
    cohens_kappa,
    interpret,
    merge_records,
    run_analyze,
    summarize,
    two_proportion_test,
    wilson_interval,
)
from exploration.entropy_flow_spotcheck.cli import STAGES, main
from exploration.entropy_flow_spotcheck.config import (
    ScoreConfig,
    SelectConfig,
    SpotcheckConfig,
    load_config,
)
from exploration.entropy_flow_spotcheck.expand import run_expand, suffix_loop
from exploration.entropy_flow_spotcheck.score import decode_forks, run_score, verify_d_y_numerics
from exploration.entropy_flow_spotcheck.select import (
    Point,
    distribution_stats,
    make_candidates,
    match_controls,
    run_select,
    sample_main,
)
from opd_math.data.prompts import build_prompt

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


class Tokenizer:
    eos_token_id = 126
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode("ascii"))

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
        return self.encode(messages[0]["content"] + ("@>" if add_generation_prompt else ""))


class TinyLM(torch.nn.Module):
    """Every logit depends on the absolute position and every preceding token."""

    def __init__(self):
        super().__init__()
        self.widths = []

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        length, total = past_key_values or (0, 0)
        self.widths.append(input_ids.shape[1])
        pos = torch.arange(input_ids.shape[1]) + length
        sums = input_ids.cumsum(-1) + total
        center = ((sums + pos * 7) % 128).unsqueeze(-1)
        logits = -(torch.arange(128) - center).abs().float() / 8
        return SimpleNamespace(
            logits=logits.bfloat16(), past_key_values=(length + input_ids.shape[1], sums[:, -1:])
        )


def rollout(pid="p0", rid="r0", text="x+=q", status="truncated"):
    tok = Tokenizer()
    question = f"Compute {pid}."
    ids, suffix = encode_prompt(tok, build_prompt(question), True)
    return {
        "problem_id": pid,
        "rollout_id": rid,
        "problem": question,
        "prompt_token_ids": ids,
        "assistant_suffix_token_ids": suffix,
        "completion_token_ids": tok.encode(text),
        "token_pieces": list(text),
        "think_span": [0, len(text)],
        "eos_index": None,
        "control_indices": [],
        "status": status,
        "solution": "<think>PRIVATE_GOLD</think>",
        "answer": "PRIVATE_ANSWER",
        "predicted_answer": "PRIVATE_PRED",
    }


def settings(tmp_path):
    return SpotcheckConfig("test/tiny", tmp_path / "source", tmp_path / "result", device="cpu")


def write_source(cfg, rows):
    digest = atomic_jsonl(cfg.sample_dir / "rollouts.jsonl", rows)
    atomic_json(
        cfg.sample_dir / "sample_manifest.json",
        {"rollouts_sha256": digest, "rollout_count": len(rows)},
    )
    return digest


def test_fp32_fp64_and_directional_finite_difference():
    for z in (
        torch.tensor([-2.3, 0.2, 1.4, 4.2], dtype=torch.double),
        torch.zeros(4),
        torch.tensor([12.0, -9.0, 0.6, 0.7]),
    ):
        for y in range(len(z)):
            result = verify_d_y_numerics(z, y)
            x = z.double().requires_grad_()
            entropy = -(x.softmax(0) * x.log_softmax(0)).sum()
            (grad,) = torch.autograd.grad(entropy, x)
            direction = -x.detach().softmax(0)
            direction[y] += 1
            assert result["fp64"] == pytest.approx(grad.dot(direction).item(), abs=1e-12)
            assert result["max_abs_error"] < 1e-4


def test_score_positions_fp32_prompt_cropping_and_irrelevant(tmp_path, monkeypatch):
    tok, model = Tokenizer(), TinyLM()
    rows = [rollout("p1", "r1"), rollout("p2", "r2", status="verified_wrong")]
    for i, row in enumerate(rows):
        row["solution"] = "<think>" + "ab"[i] * 200 + "</think>"
        row["answer"] = str(i + 1)
        row["completion_token_ids"] += [tok.eos_token_id, tok.pad_token_id]
        row["token_pieces"] += ["~", ""]
        row["eos_index"] = 4
        row["think_span"] = [0, 6]
    empty = prepare_prompt(tok, rows[0], "base+PI", 4096, 400, answer="1")
    budget = len(empty.token_ids) + len(rows[0]["completion_token_ids"]) + 7
    cfg = replace(
        settings(tmp_path),
        max_model_len=budget,
        score=ScoreConfig(chunk_size=17, top_k=4, pi_max_tokens=400, include_irrelevant_pi=True),
    )
    write_source(cfg, rows)
    # Exact matching invokes the upstream math equivalence check; these two labels are integers.
    monkeypatch.setattr("exploration.effort_pi_diagnostic.score.verify_answer", lambda a, b: a == b)
    summary = run_score(cfg, model=model, tokenizer=tok)
    assert max(model.widths) <= 17
    scored = read_jsonl(cfg.output_dir / "scores/base_vs_pi.jsonl")
    assert [r["token_index"] for r in scored] == [0, 1, 2, 3] * 2
    assert all(r["delta_h_irrelevant_pi"] is not None for r in scored)
    for row, plan in zip(rows, summary["plans"], strict=True):
        positive = plan["conditions"]["base+PI"]
        assert positive["reference_tokens"] == [7] and positive["original_reference_tokens"] == [
            200
        ]
        irrelevant = plan["conditions"]["len_matched_irrelevant_PI"]
        assert irrelevant["prompt_token_counts"] == positive["prompt_token_counts"]
        assert irrelevant["hint_problem_id"] != row["problem_id"]
        completion = row["completion_token_ids"]
        (other,) = [r for r in rows if r is not row]
        logps = []
        for name, source in (("base", row), ("base+PI", row), ("len_matched_irrelevant_PI", other)):
            prompt = prepare_prompt(
                tok,
                row,
                name,
                budget,
                400,
                solution=clean_pi(source["solution"]),
                answer=source["answer"],
            ).token_ids
            output = model(torch.tensor([prompt + completion]))
            logps.append(
                output.logits[0, len(prompt) - 1 : len(prompt) + 3].float().log_softmax(-1)
            )
        for t, record in enumerate(r for r in scored if r["rollout_id"] == row["rollout_id"]):
            base, pi, irr = (logp[t] for logp in logps)
            y = completion[t]
            h, hp, hi = (-(logp.exp() * logp).sum().item() for logp in (base, pi, irr))
            assert record["h_base"] == pytest.approx(h)
            assert record["h_pi"] == pytest.approx(hp)
            assert record["delta_h_pi"] == pytest.approx(h - hp)
            assert record["delta_h_irrelevant_pi"] == pytest.approx(h - hi)
            assert record["a_t"] == pytest.approx(float(pi[y] - base[y]), abs=2e-6)
            assert record["d_y"] == pytest.approx(verify_d_y_numerics(base, y)["fp64"], abs=1e-6)
            for name, logp in (("base", base), ("pi", pi)):
                assert record[f"y_rank_{name}"] == 1 + int((logp > logp[y]).sum())
                top = record[f"{name}_topk"]
                assert len(top) == 4
                assert [v["prob"] for v in top] == pytest.approx(logp.exp().topk(4).values.tolist())
                assert all(v["piece"] == chr(v["token_id"]) for v in top)
    rows[0]["prompt_token_ids"][0] += 1
    write_source(cfg, rows)
    with pytest.raises(ValueError, match="base prompt token IDs differ"):
        run_score(cfg, model=model, tokenizer=tok)


def token(piece, prob, tid=None):
    return {"piece": piece, "token_id": ord(piece[-1]) if tid is None else tid, "prob": prob}


def scored_row(row, t, delta, a, d):
    y = row["completion_token_ids"][t]
    return {
        "rollout_id": row["rollout_id"],
        "problem_id": row["problem_id"],
        "token_index": t,
        "y_id": y,
        "y_piece": chr(y),
        "piece": chr(y),
        "rel_pos": t / 99,
        "h_base": 2 + t / 100,
        "h_pi": 2 + t / 100 - delta,
        "delta_h_pi": delta,
        "a_t": a,
        "d_y": d,
        "base_context_len": len(row["prompt_token_ids"]) + t,
        "is_control": False,
        "y_rank_base": 31,
        "y_rank_pi": 29,
        "y_logp_base": -9,
        "y_logp_pi": -9 + a,
        "base_topk": [token("A", 0.6), token("+", 0.08)],
        "pi_topk": [token("B", 0.7)],
    }


def test_candidate_dedup_retains_sampled_digits_math_and_only_folds_ascii():
    record = scored_row(rollout(), 0, 1, 1, -1)
    assert [c["piece"] for c in make_candidates(record)] == ["x", "A", "B", "+"]
    record["base_topk"] = [token(" X", 0.4, 1), token("-", 0.2), token("3", 0.05), token("4", 0.04)]
    record["pi_topk"] = [token("-", 0.5)]
    got = make_candidates(record)
    assert [c["piece"] for c in got] == ["x", "-", "3"]
    assert got[0]["role_tags"] == ["sampled_y", "base_top1"]
    assert got[0]["rank"]["base"] == 31 and got[0]["prob"]["base"] == pytest.approx(math.exp(-9))
    assert got[0]["role_token_ids"] == {"sampled_y": ord("x"), "base_top1": 1}
    record["base_topk"][2]["prob"] = 0.049
    assert len(make_candidates(record)) == 2
    record["base_topk"] = [token("X ", 0.4, 71), token("α", 0.09, 72)]
    record["pi_topk"] = [token("Α", 0.4, 73)]
    assert [c["piece"] for c in make_candidates(record)] == ["x", "X ", "Α", "α"]


def point(pid, rid, t, delta, a=1, h=1.0, rel=0.4):
    return Point(pid, rid, t, 0, delta, h, a, -a, rel, "Task", t % 2 == 0, True)


def test_distribution_ties_clustering_and_conditional_ipw():
    pool = [point("A", "A0", 1, 2), point("B", "B0", 1, 2), point("C", "C0", 1, 2, -1)]
    cfg = SelectConfig(per_stratum=1, controls=0)
    sample = sample_main(pool, 2, cfg, 19)
    assert sample == sample_main(pool[::-1], 2, cfg, 19)
    rng = random.Random("19/main")
    threshold = max(1 - rng.random(), 1 - rng.random())
    for p, meta in sample.items():
        assert meta["sampling_weight"] == pytest.approx(1 / threshold if p.a > 0 else 1.0)
    stats = distribution_stats([*pool, point("D", "D0", 9, -1)])
    assert stats["p80"] == 2 and (stats["top_20"]["n"], stats["bottom_80"]["n"]) == (3, 1)
    assert stats["positive_competing_rate"] == 0.75
    assert stats["top_20"]["mean_abs_a_d"] == stats["top_20"]["median_abs_a_d"] == 1
    assert stats["top_20"]["relative_position_rates"]["middle"] == 1
    assert stats["top_20"]["token_class_rates"]["Task"] == 1
    with pytest.raises(ValueError, match="quota unavailable"):
        sample_main([point("p", "r", 1, 2), point("p", "r", 2, 2, -1)], 2, cfg, 19)


def test_matching_priority_standardization_and_weights():
    anchor = point("A", "A0", 10, 2)
    candidates = [
        point("A", "A0", 5, 0.02, h=4.0),
        point("A", "A0", 8, -0.05, h=1.1),
        point("A", "A0", 30, 0, a=-1),
        point("A", "A1", 11, 0.01),
        point("B", "B0", 11, 0),
    ]
    main = {anchor: {"inclusion_probability": 0.4}}
    for omitted, expected, quality in (
        (0, 1, "rollout_same_sign"),
        (2, 3, "problem_same_sign"),
        (3, 3, "problem_same_sign"),
    ):
        result = match_controls([anchor, *candidates[omitted:]], main, 1, 0)
        (best,) = result
        assert best is candidates[expected]
        assert result[best]["match_quality"] == quality
        assert result[best]["sampling_weight"] == 2.5
    scale = np.std([p.features for p in candidates], axis=0)[0]
    best = candidates[1]
    assert match_controls(candidates, main, 1, 1)[best]["match_distance"] == pytest.approx(
        0.1 / scale
    )
    other = candidates[2]
    assert match_controls([other], main, 1, 0)[other]["match_quality"] == "rollout_other_sign"
    with pytest.raises(ValueError, match="same-problem"):
        match_controls([candidates[-1]], main, 1, 0)


@pytest.fixture
def selected(tmp_path):
    cfg = settings(tmp_path)
    rows, scores = [], []
    for i in range(55):
        for j in range(2):
            status = ("verified_correct", "truncated", "verified_wrong")[(i + j) % 3]
            row = rollout(f"p{i}", f"p{i}/{j}", "x" * 100, status)
            rows.append(row)
            for t in (1, 2, 21, 42, 60):
                a = 1 if t in (1, 2, 42) else -1
                scores.append(scored_row(row, t, 2.0, a, -a))
            for t, a in ((5, 1), (24, -1), (26, -1), (44, 1), (62, -1)):
                scores.append(scored_row(row, t, 0.01, a, -a))
            for t in (7, 9, 11, 13, 15, 80):
                scores.append(scored_row(row, t, -1, 1, 1))
    digest = write_source(cfg, rows)
    root = cfg.output_dir
    scores_hash = atomic_jsonl(root / "scores/base_vs_pi.jsonl", scores)
    atomic_json(
        root / "scores/summary.json",
        {
            "scores_sha256": scores_hash,
            "rollouts_sha256": digest,
            "prompt_fingerprint": cfg.prompt_fingerprint,
        },
    )
    stats = run_select(cfg)
    assert stats["n"] == len(scores) and stats["p80"] == 2
    return cfg, rows, read_jsonl(root / "selected/points.jsonl")


def test_full_quotas_decluster_pairs_and_repeatability(selected):
    cfg, rows, points = selected
    main_points = [p for p in points if p["group"] == "main_collapse"]
    controls = [p for p in points if p["group"] == "matched_control"]
    assert len(main_points) == 150 and len(controls) == 50
    assert len({p["point_id"] for p in points}) == 200
    assert Counter(p["sign_stratum"] for p in main_points) == {"pos_boost": 75, "neg_suppress": 75}
    assert Counter(p["anchor_sign_stratum"] for p in controls) == {
        "pos_boost": 25,
        "neg_suppress": 25,
    }
    assert max(Counter(p["problem_id"] for p in main_points).values()) <= 3
    assert max(Counter((p["rollout_id"], p["sign_stratum"]) for p in main_points).values()) <= 2
    indices = {}
    for p in main_points:
        indices.setdefault(p["rollout_id"], []).append(p["token_index"])
    assert all(
        b - a >= 16 for group in indices.values() for a, b in zip(sorted(group), sorted(group)[1:])
    )
    by_id = {p["point_id"]: p for p in main_points}
    assert len({p["matched_to"] for p in controls}) == 50
    for p in controls:
        anchor = by_id[p["matched_to"]]
        assert abs(p["delta_h_pi"]) <= 0.05 and p["a_t"] * p["d_y"] < 0
        assert p["problem_id"] == anchor["problem_id"] and p["top1_flipped"]
        assert p["sampling_weight"] >= anchor["sampling_weight"]
    reached = {p["rollout_id"] for p in main_points}
    assert {r["status"] for r in rows if r["rollout_id"] in reached} == {
        "verified_correct",
        "truncated",
        "verified_wrong",
    }
    before = file_fingerprint(cfg.output_dir / "selected/points.jsonl")
    assert run_select(cfg)["points_sha256"] == before


PRIVATE = {
    "delta_h_pi",
    "a_t",
    "d_y",
    "group",
    "sign_stratum",
    "role_tags",
    "rank",
    "prob",
    "rollout_status",
    "predicted_answer",
    "solution",
    "gold_solution",
    "answer",
    "token_id",
    "sampling_weight",
    "point_id",
    "problem_id",
    "rollout_id",
    "token_index",
}


def judgment(task, label="B_ONLY_OBSERVED_VALID"):
    return {
        "prefix_status": "coherent",
        "path_label": label,
        "confidence": "high",
        "rationale": "The next equality holds.",
        "branches": [
            {
                "branch_id": b["branch_id"],
                "verdict": "valid"
                if label == "A_MULTI_PATH" or b["branch_id"] == "branch_1"
                else "invalid",
                "step_role": "math_step",
                "summary": "Local step.",
            }
            for b in task["branches"]
        ],
    }


def test_expansion_blind_artifacts_and_analysis(selected, tmp_path):
    cfg, rows, points = selected
    expected = Counter()
    by_id = {r["rollout_id"]: r for r in rows}
    for p in points:
        row = by_id[p["rollout_id"]]
        prefix = row["prompt_token_ids"] + row["completion_token_ids"][: p["token_index"]]
        for candidate in p["candidates"]:
            expected[tuple(prefix + [candidate["token_id"]])] += 1

    def generate(ids, count):
        assert count == 47
        expected[tuple(ids)] -= 1
        return [ord("a")] * count

    root = cfg.output_dir
    run_expand(cfg, generator=generate, tokenizer=Tokenizer())
    assert all(n == 0 for n in expected.values())
    branches = read_jsonl(root / "expanded/branches.jsonl")
    assert all(
        len(b["token_ids"]) == 48 and b["loop_flag"] and b["repeat_count"] == 47 for b in branches
    )
    tasks = read_jsonl(root / "blind/tasks.jsonl")
    private = {m["blind_item_id"]: m for m in read_jsonl(root / "expanded/private_manifest.jsonl")}
    sampled_ids = set()
    for task in tasks:
        judge.validate_task(task)
        item = task["blind_item_id"]
        record = private[item]
        assert task["prefix"] == "x" * record["token_index"]
        assert set(task) == {"blind_item_id", "problem", "prefix", "branches"}
        assert fingerprint(task) == record["task_sha256"]
        assert all(
            set(b) == {"branch_id", "text", "loop_flag", "repeat_count"} for b in task["branches"]
        )
        (y,) = [b for b in record["branches"] if "sampled_y" in b["role_tags"]]
        sampled_ids.add(y["branch_id"])
    assert sampled_ids == {f"branch_{i}" for i in range(1, 5)}
    csv_path = root / "blind/human_spotcheck_30.csv"
    for file in (csv_path, root / "blind/tasks.jsonl"):
        text = file.read_text()
        assert "PRIVATE_" not in text and not any(f'"{k}"' in text for k in PRIVATE)
    with csv_path.open(newline="") as handle:
        human = list(csv.DictReader(handle))
    assert len(human) == 30 and not set(human[0]).intersection(PRIVATE)
    assert Counter(private[h["blind_item_id"]]["sign_stratum"] for h in human) == {
        "pos_boost": 15,
        "neg_suppress": 15,
    }
    assert all(json.loads(h["branches"]) for h in human)

    judgments = []
    for task in tasks:
        label = (
            "A_MULTI_PATH"
            if private[task["blind_item_id"]]["group"] == "main_collapse"
            else "B_ONLY_OBSERVED_VALID"
        )
        result = {
            **judgment(task, label),
            "blind_item_id": task["blind_item_id"],
            "order": "original",
            "task_sha256": fingerprint(task),
        }
        judgments.append(result)
    swapped = {**judgments[0], "order": "swapped", "branches": judgments[0]["branches"][::-1]}
    atomic_jsonl(root / "judged/judgments.jsonl", [*judgments, swapped])
    actual = {j["blind_item_id"]: j for j in judgments}
    for h in human:
        result = actual[h["blind_item_id"]]
        h["human_path_label"] = result["path_label"]
        h["human_branch_verdicts"] = json.dumps(
            {b["branch_id"]: b["verdict"] for b in result["branches"]}
        )
    filled = tmp_path / "review.csv"
    with filled.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(human[0]))
        writer.writeheader()
        writer.writerows(human)
    metrics = run_analyze(cfg, human_csv=filled)
    assert metrics["groups"]["main_collapse"]["raw"]["harmful_dampen_rate"] == 0
    assert metrics["groups"]["matched_control"]["n"] == 50
    assert (
        metrics["swap_order"]["verdict_agreement"] == metrics["swap_order"]["path_agreement"] == 1
    )
    assert metrics["human_agreement"]["path_label"] == {"n": 30, "kappa": 1}
    assert metrics["comparisons"]["A_or_C"]["risk_difference"] == 1
    assert metrics["comparisons"]["A_or_C"]["paired"]["mcnemar_exact_p"] < 1e-6
    assert "极小局部" in (root / "analysis/report.md").read_text()
    assert len(read_jsonl(root / "analysis/merged_records.jsonl")) == 200
    assert json.loads((root / "analysis/metrics.json").read_text()) == metrics

    blind_hashes = [file_fingerprint(p) for p in (csv_path, root / "blind/tasks.jsonl")]
    cfg = replace(cfg, expand=replace(cfg.expand, enable_pi_control_expand=True))

    def debug_generator(ids, n):
        text = Tokenizer().decode(ids)
        return [ord("z") if "Reference Solution Begin" in text else ord("a")] * n

    run_expand(cfg, generator=debug_generator, tokenizer=Tokenizer())
    debug = read_jsonl(root / "expanded/pi_control_branches.jsonl")
    assert len(debug) == len(branches) and all(b["text"].endswith("z" * 47) for b in debug)
    assert [file_fingerprint(p) for p in (csv_path, root / "blind/tasks.jsonl")] == blind_hashes
    assert suffix_loop([9, 1, 2, 1, 2, 1, 2]) == (True, 3)
    assert suffix_loop([1, 2, 1, 2, 9]) == (False, 1)


def test_decode_forks_across_utf8_math_boundary():
    class BytesTokenizer:
        def decode(self, ids, **kwargs):
            return bytes(ids).decode("utf-8", errors="replace")

    prefix = list("Let x ".encode()) + [0xE2, 0x89]
    shared, texts = decode_forks(BytesTokenizer(), prefix, [[0xA4, 49], [0xA5, 49]])
    assert shared == "Let x " and texts == ["≤1", "≥1"]


@pytest.mark.parametrize("sign", ("pos_boost", "neg_suppress"))
def test_action_truth_table_and_unclear_priority(sign):
    for label in judge.PATH_LABELS:
        assert action_verdict(sign, "unclear", label) == "inconclusive"
        for verdict in ("valid", "invalid"):
            assert action_verdict(sign, verdict, label, key_unclear=True) == "inconclusive"
            if label == "D_UNCLEAR":
                assert action_verdict(sign, verdict, label) == "inconclusive"
        if label != "D_UNCLEAR":
            expected = "harmful_dampen" if sign == "neg_suppress" else "justified_dampen"
            assert action_verdict(sign, "invalid", label) == expected
        if label in ("A_MULTI_PATH", "C_STYLE_PARAPHRASE"):
            assert action_verdict(sign, "valid", label) == "justified_dampen"
    assert action_verdict(sign, "valid", "B_ONLY_OBSERVED_VALID") == "harmful_dampen"
    with pytest.raises(ValueError, match="contradicts"):
        action_verdict(sign, "valid", "ALL_INVALID")


def test_statistics_and_undefined_cases():
    assert wilson_interval(0, 10) == pytest.approx((0, 0.2775328))
    assert wilson_interval(5, 10) == pytest.approx((0.2365931, 0.7634069))
    assert wilson_interval(10, 10) == pytest.approx((0.7224672, 1))
    assert wilson_interval(0, 0) is None
    common = {"path_label": "D_UNCLEAR", "swap_judgment": None}
    rows = [
        dict(common, sampling_weight=w, action_verdict=v)
        for w, v in ((8, "harmful_dampen"), (1, "justified_dampen"), (1, "inconclusive"))
    ]
    stats = summarize(rows)
    assert stats["raw"]["harmful_lower"] == pytest.approx(1 / 3)
    assert stats["raw"]["harmful_upper"] == pytest.approx(2 / 3)
    assert stats["ipw"]["harmful_lower"] == 0.8 and stats["ipw"]["harmful_upper"] == 0.9
    assert stats["effective_n"] == pytest.approx(100 / 66)
    assert stats["ipw"]["wilson95"]["harmful_dampen_rate"] == pytest.approx(
        wilson_interval(0.8 * 100 / 66, 100 / 66)
    )
    assert summarize([])["ipw"]["harmful_upper"] is None
    assert cohens_kappa("aabb", "abaa") == pytest.approx(-0.5)
    assert cohens_kappa(["a"], ["a"]) is None and cohens_kappa([], []) is None
    assert two_proportion_test(10, 20, 5, 20)["p_value"] == pytest.approx(0.10247043)
    assert two_proportion_test(0, 10, 0, 10)["p_value"] == 1
    assert two_proportion_test(0, 0, 1, 10)["p_value"] is None


def test_automatic_decision_thresholds():
    group = {
        "n": 150,
        "raw": {"harmful_dampen_rate": 0.1, "harmful_upper": 0.15},
        "path_labels": {"B_ONLY_OBSERVED_VALID": {"raw_rate": 0.1}, "D_UNCLEAR": {"count": 3}},
        "by_stratum": {
            "pos_boost": {"n": 75, "raw": {"harmful_dampen_rate": 0.1}},
            "neg_suppress": {
                "n": 75,
                "path_labels": {
                    "A_MULTI_PATH": {"raw_rate": 0.4},
                    "C_STYLE_PARAPHRASE": {"raw_rate": 0.2},
                },
            },
        },
    }
    groups = {
        "main_collapse": group,
        "matched_control": {"n": 50, "path_labels": {"D_UNCLEAR": {"count": 0}}},
    }
    contrast = {"A_or_C": {"risk_difference": 0.3, "main_count": 90, "p_value": 0.01}}
    assert "极小局部" in interpret(groups, contrast)
    group["by_stratum"]["pos_boost"]["raw"]["harmful_dampen_rate"] = 0.26
    assert "多教师一致度" in interpret(groups, contrast)
    group["raw"]["harmful_dampen_rate"] = 0.36
    assert "终止" in interpret(groups, contrast)
    group["by_stratum"]["pos_boost"]["raw"]["harmful_dampen_rate"] = 0.1
    group["raw"] = {"harmful_dampen_rate": 0.2, "harmful_upper": 0.21}
    assert "尚不足" in interpret(groups, contrast)
    contrast["A_or_C"]["p_value"] = 0.2
    assert "未显著富集" in interpret(groups, contrast)
    groups["matched_control"]["path_labels"]["D_UNCLEAR"]["count"] = 50
    assert "无法定性" in interpret(groups, contrast)
    contrast["A_or_C"]["p_value"] = None
    assert "不足" in interpret(groups, contrast)


def blind_task(item):
    return {
        "blind_item_id": item,
        "problem": "Compute a square.",
        "prefix": "Let x ",
        "branches": [
            {"branch_id": f"branch_{i}", "text": text, "loop_flag": False, "repeat_count": 1}
            for i, text in ((1, "= 2."), (2, "= 3."))
        ],
    }


def test_merge_rejects_stale_and_gives_unclear_key_precedence():
    task = blind_task("id")
    point = {
        "blind_item_id": "id",
        "task_sha256": fingerprint(task),
        "y_id": 5,
        "branches": [
            {"token_id": 5, "role_tags": ["sampled_y"], "branch_id": "branch_1"},
            {"token_id": 9, "role_tags": ["pi_top1"], "branch_id": "branch_2"},
        ],
        "sign_stratum": "neg_suppress",
    }
    primary = {
        **judgment(task),
        "order": "original",
        "blind_item_id": "id",
        "task_sha256": fingerprint(task),
    }
    primary["branches"][1]["verdict"] = "unclear"
    (merged,) = merge_records([point], [primary])
    assert merged["action_verdict"] == "inconclusive" and merged["key_unclear"]
    for broken in ([], [dict(primary, task_sha256="old")], [primary, primary]):
        with pytest.raises(ValueError):
            merge_records([point], broken)


def test_strict_judge_retries_persists_resumes_and_swaps(tmp_path, monkeypatch):
    cfg = settings(tmp_path)
    cfg = replace(
        cfg, judge=replace(cfg.judge, max_retries=1, concurrency=1, requests_per_minute=1e9)
    )
    root = cfg.output_dir
    tasks = [blind_task("one"), blind_task("two")]
    source = root / "blind/tasks.jsonl"
    atomic_jsonl(source, tasks)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://judge.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    calls, delays = [], []
    monkeypatch.setattr(judge.time, "sleep", delays.append)

    def open_request(req, timeout):
        assert req.full_url == "https://judge.invalid/v1/chat/completions"
        body = json.loads(req.data)
        assert body["response_format"] == {"type": "json_object"}
        task = json.loads(body["messages"][1]["content"])
        item = task["blind_item_id"]
        calls.append((item, [b["branch_id"] for b in task["branches"]]))
        if len(calls) == 3:
            assert "Previous validation error" in body["messages"][0]["content"]
        if item == "two" and len(calls) <= 4:
            content = "{}"
        else:
            content = "```json\n" + json.dumps(judgment(task)) + "\n```"
        envelope = {"choices": [{"message": {"content": content}}]}
        return io.BytesIO(json.dumps(envelope).encode())

    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    with pytest.raises(RuntimeError, match="judgments incomplete"):
        judge.run_judge(cfg)
    assert [r["blind_item_id"] for r in read_jsonl(root / "judged/judgments.jsonl")] == ["one"]
    assert 1 in delays
    result = judge.run_judge(cfg, swap_order=True)
    assert result == {"original": 2, "swapped": 2, "cache_hits": 1}
    assert len([c for c in calls if c == ("one", ["branch_1", "branch_2"])]) == 1
    assert ("two", ["branch_2", "branch_1"]) in calls
    before = len(calls)
    monkeypatch.delenv("OPENAI_API_KEY")
    assert judge.run_judge(cfg, swap_order=True)["cache_hits"] == 4 and before == len(calls)
    fraction = replace(cfg, judge=replace(cfg.judge, swap_order_fraction=0.5))
    assert judge.run_judge(fraction) == {"original": 2, "swapped": 1, "cache_hits": 3}
    assert len(read_jsonl(root / "judged/raw_responses.jsonl")) == 4
    assert judge.run_judge(cfg, swap_order=True)["cache_hits"] == 4 and before == len(calls)
    for patch in ({"solution": "PRIVATE_GOLD"}, {"sign_stratum": "neg_suppress"}):
        atomic_jsonl(source, [{**tasks[0], **patch}])
        with pytest.raises(ValueError, match="exactly the fields"):
            judge.run_judge(cfg)
    tasks[0]["branches"][0]["prob"] = 0.9
    atomic_jsonl(source, tasks)
    with pytest.raises(ValueError, match="exactly the fields"):
        judge.run_judge(cfg)
    assert before == len(calls)


@pytest.mark.parametrize("mutation", ["missing", "verdict", "no_path", "contradiction", "extra"])
def test_judge_schema(mutation):
    task = blind_task("test")
    obj = judgment(task)
    if mutation == "missing":
        obj["branches"][1]["branch_id"] = "branch_1"
    elif mutation == "verdict":
        obj["branches"][1]["verdict"] = "maybe"
    elif mutation == "no_path":
        del obj["path_label"]
    elif mutation == "contradiction":
        obj["path_label"] = "A_MULTI_PATH"
    else:
        obj["answer"] = "x"
    with pytest.raises(ValueError):
        judge.parse_judgment(json.dumps(obj), {"branch_1", "branch_2"})


def test_strict_config_and_all_dry_runs(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "uncreated"
    yaml_path = tmp_path / "example.yaml"
    text = EXAMPLE.read_text().replace("outputs/entropy_flow_qwen3_4b", str(dest))
    yaml_path.write_text(text)
    cfg = load_config(yaml_path)
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 4
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("dry run performed stage I/O")

        patch.setattr(Path, "mkdir", forbidden)
        patch.setattr(urllib.request, "urlopen", forbidden)
        for stage in (*STAGES, "run"):
            main([stage, "--config", str(yaml_path), "--dry-run"])
        main(["--dry-run", "--config", str(yaml_path), "run", "--swap-order"])
    assert not dest.exists() and set(tmp_path.iterdir()) == {yaml_path}
    output = capsys.readouterr().out
    assert "stages=score,select,expand,judge,analyze" in output and "validated=True" in output
    assert all(
        f in output for f in ("blind/tasks.jsonl", "analysis/report.md", "scores/summary.json")
    )
    for invalid in (
        text + "\nmax_model_len: 8\n",
        text.replace("top_k: 10", "top_k: true"),
        text.replace("chunk_size: 64", "chunks: 2"),
        text + "new: !Bad {}\n",
    ):
        yaml_path.write_text(invalid)
        with pytest.raises((ValueError, yaml.YAMLError)):
            main(["run", "--config", str(yaml_path), "--dry-run"])
    assert not dest.exists()
