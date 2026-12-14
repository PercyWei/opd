"""按题配对重组反事实结果，检验前缀路由的收益与策略特异性。"""

import csv
import io
import json
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime

import numpy as np

from exploration.effort_pi_diagnostic.config import atomic_json, atomic_text
from opd_math.utils.logging import StageLogger

from .config import RoutingConfig
from .intervene import load_results
from .prompts import CONDITIONS

_DECISIONS = {
    "Branch 1": "静态近邻占优，优先改进检索质量。",
    "Branch 2": "离线门控通过，可启动小规模在线 OPSD 验证。",
    "Branch 3": "安慰剂路由也有效，优先检验通用上下文兼容性。",
    "Branch 4": "固定例题占优，优先研究通用解题范式。",
    "Branch 5": "离线验证通过但在线无收益，研究局部干预与参数蒸馏的差距。",
    "Inconclusive": "证据不足，维持预注册方向，暂不启动在线训练。",
}


def _paired_inference(contrasts, draws, signs):
    """同一道题的全部条件、前缀及种子共同重抽。双侧 p 值按题翻转差值符号。"""
    matrix = np.column_stack(list(contrasts.values()))
    point = matrix.mean(axis=0)
    bounds = np.quantile(draws @ matrix / len(matrix), [0.025, 0.975], axis=0)
    null = signs @ matrix / len(matrix)
    extremes = (np.abs(null) >= np.abs(point) - 1e-12).sum(axis=0)
    return {
        name: {
            "estimate": float(point[i]),
            "ci95": bounds[:, i].tolist(),
            "p_value": float((1 + extremes[i]) / (len(signs) + 1)),
        }
        for i, name in enumerate(contrasts)
    }


def _regression(gap, features, signs):
    """控制两套 H−L 协变量差后估计增益差的截距，按题翻转零假设下的残差。"""
    x = np.column_stack(list(features.values()))
    scale = np.linalg.norm(x, axis=0)
    x[:, scale > 0] /= scale[scale > 0]
    # 同时将常数项和响应对控制变量投影。常量位置等零列不影响估计。
    targets = np.column_stack((np.ones(len(gap)), gap))
    coef, _, rank, _ = np.linalg.lstsq(x, targets, rcond=None)
    z, residual = (targets - x @ coef).T
    result = {
        "n_problems": len(gap),
        "covariates": list(features),
        "rank": int(rank),
        "adjusted_gap": None,
        "p_value": None,
    }
    if z @ z <= 1e-20 * len(gap):
        return result  # 控制变量张成常数方向，无法单独识别截距
    weights = z / (z @ z)
    estimate = float(weights @ residual)
    result["adjusted_gap"] = estimate
    if len(gap) > rank + 1:
        null = signs @ (weights * residual)
        extreme = np.count_nonzero(np.abs(null) >= abs(estimate) - 1e-12)
        result["p_value"] = (1 + extreme) / (len(signs) + 1)
    return result


def _diagnostics(records):
    def mean(rows, field):
        return float(np.mean([r[field] for r in rows])) if rows else None

    baseline = np.array([r["correct"] for r in records["B"]], dtype=bool)
    diagnostics = {}
    for condition, rows in records.items():
        correct = np.array([r["correct"] for r in rows], dtype=bool)
        finished = [r for r in rows if r["finished"]]
        truncated = [r for r in rows if r["truncated"]]
        copying = {}
        for ref in ("N", "R"):
            samples = [r["copying"][ref] for r in rows]
            copying[ref] = {
                "number_hit_rate": float(
                    np.mean([s["exemplar_unique_number_hits"] > 0 for s in samples])
                ),
                "copied_answer_rate": mean(samples, "copied_exemplar_answer"),
                "mean_overlap": mean(samples, "max_ngram_overlap_len"),
                "max_overlap": max(s["max_ngram_overlap_len"] for s in samples),
            }
        diagnostics[condition] = {
            "n": len(rows),
            "B_wrong_to_right": float(np.mean(~baseline & correct)),
            "B_right_to_wrong": float(np.mean(baseline & ~correct)),
            "truncation_rate": mean(rows, "truncated"),
            "format_rate": mean(rows, "has_answer_format"),
            "truncated_format_rate": mean(truncated, "has_answer_format"),
            "truncated_accuracy": mean(truncated, "correct"),
            "finished_format_rate": mean(finished, "has_answer_format"),
            "finished_accuracy": mean(finished, "correct"),
            "mean_completion_length": mean(rows, "completion_length"),
            "mean_generated_length": mean(rows, "takeover_length") + mean(rows, "handoff_length"),
            "copying": copying,
        }
    return diagnostics


def _direction(high, low):
    if high > 0 > low:
        return "compatibility"
    if high < 0 < low:
        return "compensation"
    return None


def _position(t, groups, outcomes, config):
    ids = sorted(groups)
    pairs = [groups[pid] for pid in ids]
    n = len(pairs)
    seeds = config.intervene.seeds
    for pair in pairs:
        if len(pair) != 2 or pair[0]["rollout_id"] == pair[1]["rollout_id"]:
            raise ValueError("expected two distinct scored rollouts per problem and position")
        for tag in ("nf", "rf"):
            if pair[0][tag + "_high"] == pair[1][tag + "_high"]:
                raise ValueError(f"invalid {tag} ranking")

    records = {
        c: [
            outcomes[row["problem_id"], row["rollout_id"], t, s, c]
            for pair in pairs
            for row in pair
            for s in seeds
        ]
        for c in CONDITIONS
    }
    y = {
        c: np.array([r["correct"] for r in rows], dtype=float).reshape(n, 2, len(seeds))
        for c, rows in records.items()
    }
    u = {c: values.mean(axis=2) for c, values in y.items()}
    policies = {f"All {c}": values.mean(axis=1) for c, values in u.items()}
    contrasts = {
        f"All {a} - All {b}": policies[f"All {a}"] - policies[f"All {b}"]
        for a, b in ("NB", "FB", "RB", "NF", "NR", "FR")
    }
    features = {}
    cells = {}
    residuals = {}
    by_seed = {}
    idx = np.arange(n)
    for c, tag in (("N", "nf"), ("R", "rf")):
        hi = np.array([int(pair[1][tag + "_high"]) for pair in pairs])
        lo = 1 - hi
        ch, cl = u[c][idx, hi], u[c][idx, lo]
        fh, fl = u["F"][idx, hi], u["F"][idx, lo]
        cells.update(
            {
                f"{tag}_high_{c}": ch,
                f"{tag}_high_F": fh,
                f"{tag}_low_{c}": cl,
                f"{tag}_low_F": fl,
            }
        )
        tau_h, tau_l = ch - fh, cl - fl
        dynamic = (ch + fl) / 2
        reverse = (fh + cl) / 2
        random = (dynamic + reverse) / 2
        gain = dynamic - random
        name = f"Dynamic ({c}/F)"
        policies[name] = dynamic
        policies[f"Reverse ({c}/F)"] = reverse
        policies[f"Random ({c}/F)"] = random
        contrasts[f"tau_H {c}/F"] = tau_h
        contrasts[f"tau_L {c}/F"] = tau_l
        contrasts[f"G_{c}/F"] = gain
        contrasts[f"{name} - Reverse ({c}/F)"] = dynamic - reverse
        for other in CONDITIONS:
            contrasts[f"{name} - All {other}"] = dynamic - policies[f"All {other}"]

        errors = {
            "Random vs static": random - (policies["All F"] + policies[f"All {c}"]) / 2,
            "Random vs cells": random - (ch + cl + fh + fl) / 4,
            "G": gain - (tau_h - tau_l) / 4,
            "Dynamic - All F": dynamic - policies["All F"] - tau_h / 2,
            f"Dynamic - All {c}": dynamic - policies[f"All {c}"] + tau_l / 2,
        }
        for label, error in errors.items():
            key = f"{c}/F {label}"
            residuals[key] = float(np.max(np.abs(error)))
            if not residuals[key] <= 1e-12:
                raise AssertionError(f"{key}: identity residual {residuals[key]}")

        if c == "N":
            tau = y[c] - y["F"]
            for i, seed in enumerate(seeds):
                high = float(tau[idx, hi, i].mean())
                low = float(tau[idx, lo, i].mean())
                by_seed[str(seed)] = {
                    "tau_H": high,
                    "tau_L": low,
                    "direction": _direction(high, low),
                }
        for field in (
            "student_entropy_mean",
            "student_entropy_last",
            "rel_pos",
            f"teacher_entropy_diff_{tag}",
            f"fkl_{c.lower()}_mean",
        ):
            values = np.array([[r[field] for r in pair] for pair in pairs], dtype=float)
            if field.startswith("fkl_"):
                values -= np.array([[r["fkl_f_mean"] for r in pair] for pair in pairs])
                field = "fkl_diff"
            features[f"{tag}_{field}"] = values[idx, hi] - values[idx, lo]

    gap = contrasts["G_N/F"] - contrasts["G_R/F"]
    contrasts["G_N/F - G_R/F"] = gap
    settings = config.analyze
    rng = np.random.default_rng([settings.seed, t])
    draws = rng.multinomial(n, np.full(n, 1 / n), size=settings.bootstrap_replicates)
    signs = rng.choice([-1, 1], size=(settings.permutation_replicates, n))
    result = {
        "n_problems": n,
        "policies": {k: float(v.mean()) for k, v in policies.items()},
        "contrasts": _paired_inference(contrasts, draws, signs),
        "identity_residuals": residuals,
        "regression": _regression(gap, features, signs),
        "direction": _direction(contrasts["tau_H N/F"].mean(), contrasts["tau_L N/F"].mean()),
        "by_seed": by_seed,
        "n_win_rate": float(np.mean((u["N"] > u["F"]) & (u["N"] > u["R"]))),
        "diagnostics": _diagnostics(records),
    }
    columns = {**cells, **policies, **contrasts, **features}
    rows = [
        {"problem_id": pid, "t": t, **{k: float(v[i]) for k, v in columns.items()}}
        for i, pid in enumerate(ids)
    ]
    return result, rows


def _decide(position, positions, sampling, online_gain):
    c, p = position["contrasts"], position["policies"]
    g1 = {"N - F": c["All N - All F"]["estimate"], "N - R": c["All N - All R"]["estimate"]}
    direction = position["direction"]
    seeds = position["by_seed"].values()
    seed_match = (
        sampling.temperature > 0
        and sampling.top_k != 1
        and len(seeds) >= 2
        and all(s["direction"] == direction for s in seeds)
    )
    others = [v for v in positions.values() if v is not position]
    position_match = bool(others) and all(v["direction"] == direction for v in others)
    g2 = direction is not None and (seed_match or position_match)
    g3 = (
        c["G_N/F"]["estimate"] >= 0.02
        and c["G_N/F"]["ci95"][0] > 0
        and p["Dynamic (N/F)"] > max(p["All F"], p["All N"], p["All R"])
    )
    regression = position["regression"]
    gap = c["G_N/F - G_R/F"]
    g4 = (
        gap["estimate"] > 0
        and regression["p_value"] is not None
        and regression["p_value"] <= 0.05
        and regression["adjusted_gap"] > 0
    )
    position["gates"] = {"G1": g1, "G2": g2, "G3": g3, "G4": g4}
    high, low = c["tau_H N/F"]["estimate"], c["tau_L N/F"]["estimate"]
    if g2 and g3 and g4:
        return "Branch 5" if online_gain is not None and online_gain <= 0 else "Branch 2"
    # §4.3 未量化“几乎同等”，以 G3 的两个百分点作为实际差异界限。
    if g3 and not g4 and c["G_R/F"]["estimate"] > 0 and abs(gap["estimate"]) <= 0.02:
        return "Branch 3"
    if min(g1.values()) > 0 and min(high, low) >= 0 and position["n_win_rate"] > 0.5:
        return "Branch 1"
    if max(high, low) <= 0 and p["All F"] > max(p["All N"], p["All R"], p["All B"]):
        return "Branch 4"
    return "Inconclusive"


def analyze(scores, interventions, config: RoutingConfig, online_gain=None):
    """仅在另有阶段 2 的实测准确率增量时传入 online_gain。"""
    groups = defaultdict(lambda: defaultdict(list))
    for row in scores:
        groups[row["t"]][row["problem_id"]].append(row)
    outcomes = {
        (r["problem_id"], r["rollout_id"], r["t"], r["seed"], r["condition"]): r
        for r in interventions
    }
    if len(outcomes) != len(interventions) or len(outcomes) != (
        len(scores) * len(config.intervene.seeds) * len(CONDITIONS)
    ):
        raise ValueError("incomplete or duplicate intervention records")

    positions = {}
    problem_rows = []
    for t in sorted(groups):
        try:
            positions[str(t)], rows = _position(t, groups[t], outcomes, config)
        except KeyError as exc:
            raise ValueError(f"missing paired result or field: {exc}") from exc
        problem_rows.extend(rows)
    for result in positions.values():
        result["branch"] = _decide(result, positions, config.intervene, online_gain)
    metrics = {
        "positions": positions,
        "no_eligible_pairs": sorted(set(config.scoring.intervention_positions) - groups.keys()),
        "score_metric": config.scoring.score_metric,
        "position_coord": config.scoring.position_coord,
        "seeds": list(config.intervene.seeds),
        "analysis": asdict(config.analyze),
        "online_gain": online_gain,
    }
    return metrics, problem_rows


def _report(metrics):
    def percent(value):
        return "—" if value is None else f"{value:.2%}"

    lines = [
        f"# {metrics['created_at'][:8]}_前缀条件下的跨题例题动态路由",
        "",
        f"创建时间 {metrics['created_at']}  ",
        f"最后修订时间 {metrics['revised_at']}",
        "",
        f"按 `{metrics['position_coord']}` 取位置，以 `{metrics['score_metric']}` 独立排序。"
        f"每题先对种子 {metrics['seeds']} 取平均，再对题等权汇总。截断一律计错。",
        f"95% 区间按题配对 bootstrap {metrics['analysis']['bootstrap_replicates']} 次。"
        f"双侧 p 值按题随机翻转符号 {metrics['analysis']['permutation_replicates']} 次。",
        "G2 要求各独立种子或各位置的条件效应同向翻转。G3 要求增益至少 2 个百分点、"
        "区间下界为正且动态路由优于 F、N、R。G4 要求增益差及调整后的估计均为正，"
        "控制协变量后按题翻转残差的双侧 p ≤ 0.05。",
        "离线收益仅用于决定是否启动在线训练，无法单独推断参数蒸馏效果。",
    ]
    if metrics["no_eligible_pairs"]:
        lines += ["", f"位置 {metrics['no_eligible_pairs']} 没有合格配对题目。"]
    for t, result in metrics["positions"].items():
        branch, gates = result["branch"], result["gates"]
        reg = result["regression"]
        p_value = "不可估计" if reg["p_value"] is None else f"{reg['p_value']:.4g}"
        lines += [
            "",
            f"## t = {t}（{result['n_problems']} 题）",
            "",
            f"**{branch}**　{_DECISIONS[branch]}",
            "",
            f"G1 静态 N 相对 F、R 的差值依次为 {percent(gates['G1']['N - F'])}、"
            f"{percent(gates['G1']['N - R'])}。"
            + "，".join(f"{k} {'通过' if gates[k] else '未通过'}" for k in ("G2", "G3", "G4"))
            + "。",
            f"G4 按两套高低分组控制学生平均与末位熵、相对位置、FKL 差及教师熵差后，"
            f"增益差为 {percent(reg['adjusted_gap'])}，p = {p_value}。",
            f"逐题恒等式最大绝对残差为 {max(result['identity_residuals'].values()):.3g}。",
            "",
            "| 策略 | 准确率 |",
            "|---|---:|",
        ]
        for name, value in result["policies"].items():
            lines.append(f"| {name} | {percent(value)} |")
        lines += ["", "| 对比 | 估计 | 95% 区间 | 双侧 p |", "|---|---:|---:|---:|"]
        for name, row in result["contrasts"].items():
            low, high = row["ci95"]
            lines.append(
                f"| {name} | {percent(row['estimate'])} | [{percent(low)}, {percent(high)}] "
                f"| {row['p_value']:.4g} |"
            )
        lines += ["", "| 种子 | N/F τ_H | N/F τ_L |", "|---|---:|---:|"]
        for seed, row in result["by_seed"].items():
            lines.append(f"| {seed} | {percent(row['tau_H'])} | {percent(row['tau_L'])} |")
        lines += [
            "",
            "| 条件 | B 错转对 | B 对转错 | 截断率 | 终答格式率 | 截断时格式率 "
            "| 完成时格式率 | 完成时正确率 "
            "| 平均新增 token |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c, d in result["diagnostics"].items():
            lines.append(
                f"| {c} | {percent(d['B_wrong_to_right'])} | {percent(d['B_right_to_wrong'])} "
                f"| {percent(d['truncation_rate'])} | {percent(d['format_rate'])} "
                f"| {percent(d['truncated_format_rate'])} "
                f"| {percent(d['finished_format_rate'])} | {percent(d['finished_accuracy'])} "
                f"| {d['mean_generated_length']:.1f} |"
            )
        lines += [
            "",
            "状态转移的分母为全部同种子、同前缀样本。抄袭指标只描述表面重合。",
            "",
            "| 条件 | 对照例题 | 独有数字命中率 | 例题答案复用率 | 平均最长重合长度 |",
            "|---|---|---:|---:|---:|",
        ]
        for c, d in result["diagnostics"].items():
            for ref, copy in d["copying"].items():
                lines.append(
                    f"| {c} | {ref} | {percent(copy['number_hit_rate'])} "
                    f"| {percent(copy['copied_answer_rate'])} | {copy['mean_overlap']:.2f} |"
                )
    return "\n".join(lines) + "\n"


def run_analyze(config: RoutingConfig, logger: StageLogger | None = None):
    logger = logger or StageLogger()
    dest = config.paths.output_dir / "analysis"
    scores, interventions = load_results(config)
    metrics, rows = analyze(scores, interventions, config)
    path = dest / "metrics.json"
    stamp = datetime.now().astimezone().strftime("%Y%m%d %H:%M:%S %z")
    metrics["created_at"] = (
        json.loads(path.read_text(encoding="utf-8"))["created_at"] if path.exists() else stamp
    )
    metrics["revised_at"] = stamp
    table = io.StringIO()
    fields = list(rows[0]) if rows else ["problem_id", "t"]
    writer = csv.DictWriter(table, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(dest / "problem_table.tsv", table.getvalue())
    atomic_text(dest / "report.md", _report(metrics))
    atomic_json(path, metrics)
    logger.info(
        "Analyzed interventions",
        interventions=len(interventions),
        pairs=len(rows),
        report=dest / "report.md",
    )
    return metrics
