"""Paired, offline diagnostics for token-level teacher scores."""

import csv
import hashlib
import io
import json
import re
import string
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

import numpy as np

CORE_CONDITIONS = ("base", "base+PI", "LT", "LT+PI", "HT", "HT+PI")
CONTROL_CONDITIONS = ("wrong_PI", "len_matched_irrelevant_PI")
CORE_SIGNALS = ("P_B", "P_L", "P_H", "E_0", "E_1", "I")
CATEGORIES = ("Style", "Task", "Neutral", "Style-Hedge/Deliberation", "Style-Format/Function")
N_FOLDS = 5
TOP_K = 20
KNOWN_BOUNDARIES = {"ok", "token_overlap", "no_think", "unclosed_think"}

# RLCSD v2, Appendix C (https://arxiv.org/html/2606.11709v2#A3).
MATH_PATTERN = re.compile(r"\d|[+\-=*/<>×÷≤≥≠$^_]|\\[a-zA-Z]+|\\\\")
MATH_WORDS = frozenset(
    "mod prime factor gcd lcm log ln sin cos tan exp integral sqrt boxed frac sum prod pi "
    "alpha beta gamma theta delta lambda mu sigma infty leq geq neq cdot times div".split()
)
HEDGES = frozenset(
    "wait maybe perhaps seems okay ok well now first next finally actually alternatively "
    "however".split()
)
FUNCTION_WORDS = frozenset(
    "therefore so thus hence then because since step answer let lets is are us we the a an of "
    "to for in on by at as and or but if yes no this that these those it its be been being have "
    "has had do does did will would should could can may".split()
)
CONTROL_PATTERN = re.compile(r"(?:</?think>|<\|[^<>]+\|>)")


def classify_token(piece):
    """Return the Appendix C category and the optional diagnostic Style subtype."""
    token = piece.lstrip("Ġ").strip().lower()
    if CONTROL_PATTERN.fullmatch(token):
        return "Control", None
    if not token or token in {r"\n", r"\\n", "ċ"}:
        return "Style", "Style-Format/Function"
    if MATH_PATTERN.search(token) or token in MATH_WORDS:
        return "Task", None
    if token in HEDGES:
        return "Style", "Style-Hedge/Deliberation"
    if token in FUNCTION_WORDS or all(
        char in string.punctuation or unicodedata.category(char).startswith("P") for char in token
    ):
        return "Style", "Style-Format/Function"
    return "Neutral", None


def assign_problem_folds(problem_ids, seed=42):
    problem_ids = sorted(set(problem_ids))
    order = np.random.default_rng(seed).permutation(len(problem_ids))
    return {problem_ids[index]: i % N_FOLDS for i, index in enumerate(order)}


def _moments(p_b, e_0):
    return np.stack((np.ones_like(e_0), e_0, p_b, e_0**2, e_0 * p_b, p_b**2), axis=-1)


def _variance(moments):
    weight, x, y, xx, xy, yy = moments
    if weight == 0:
        return np.nan, np.nan, np.nan
    return xx - x * x / weight, xy - x * y / weight, yy - y * y / weight


def _correlation(moments):
    vx, cov, vy = _variance(moments)
    return float(np.clip(cov / np.sqrt(vx * vy), -1, 1)) if vx > 0 and vy > 0 else None


def _oof_slopes(moments, folds, weights):
    slopes = np.full(N_FOLDS, np.nan)
    for fold in range(N_FOLDS):
        train = folds != fold
        vx, cov, _ = _variance(weights[train] @ moments[train])
        if vx > 0:
            slopes[fold] = cov / vx
    return slopes


def crossfit_residuals(problem_ids, p_b, e_0, seed=42):
    """Fit a common slope across trajectories, with held-out problems and equal row weight."""
    assignments = assign_problem_folds(problem_ids, seed)
    folds = np.array([assignments[pid] for pid in problem_ids], dtype=int)
    moments = np.array(
        [_moments(np.asarray(p), np.asarray(e)).mean(axis=0) for p, e in zip(p_b, e_0, strict=True)]
    ).reshape(-1, 6)
    slopes = _oof_slopes(moments, folds, np.ones(len(folds)))
    residuals = [
        np.asarray(p) - slopes[fold] * np.asarray(e)
        for p, e, fold in zip(p_b, e_0, folds, strict=True)
    ]
    return residuals, slopes, assignments


def local_block_residuals(p_b, e_0, positions):
    """Fit outside each of five contiguous token blocks within one trajectory."""
    result = np.full(p_b.shape, np.nan)
    if not len(positions):
        return result
    moments = _moments(p_b[positions], e_0[positions])
    total = moments.sum(axis=0)
    blocks = np.minimum(
        (positions - positions[0]) * N_FOLDS // (positions[-1] - positions[0] + 1), N_FOLDS - 1
    )
    for block in range(N_FOLDS):
        holdout = blocks == block
        vx, cov, _ = _variance(total - moments[holdout].sum(axis=0))
        if vx > 0:
            indices = positions[holdout]
            result[indices] = p_b[indices] - cov / vx * e_0[indices]
    return result


def cluster_bootstrap(problem_ids, statistic, replicates=500, seed=42):
    """Resample problems, with all trajectories and their paired tokens held together."""
    problems, index = np.unique(problem_ids, return_inverse=True)
    if len(problems) < 2 or not replicates:
        return {}
    rng = np.random.default_rng(seed)
    samples = {}
    for _ in range(replicates):
        draws = rng.integers(len(problems), size=len(problems))
        counts = np.bincount(draws, minlength=len(problems))
        for name, value in statistic(counts[index]).items():
            values = samples.setdefault(name, [])
            if value is not None and isfinite(value):
                values.append(value)
    return {
        name: {
            "low": float(np.quantile(values, 0.025)) if values else None,
            "high": float(np.quantile(values, 0.975)) if values else None,
            "valid_replicates": len(values),
        }
        for name, values in samples.items()
    }


def _mean(values, weights=None):
    valid = np.isfinite(values)
    if not np.any(valid):
        return None
    if weights is None:
        return float(np.mean(values[valid]))
    active_weights = weights[valid]
    return (
        float(np.average(values[valid], weights=active_weights)) if active_weights.sum() else None
    )


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _sign_agreement(left, right):
    nonzero = np.isfinite(left) & np.isfinite(right) & (left != 0) & (right != 0)
    return np.where(nonzero, np.sign(left) == np.sign(right), np.nan)


def _gopd_projection(logprobs):
    # docs/G-OPD.pdf §3.4, balanced B/L/H × PI at λ=.5, base supplies medium effort.
    logprobs = np.asarray(logprobs, dtype=float)
    if logprobs.ndim != 2 or logprobs.shape[0] != len(CORE_CONDITIONS):
        raise ValueError("G-OPD expects six condition rows in CORE_CONDITIONS order")
    weights = np.array([0.25, 0.75, 0.50, 1.0, 0.0, 0.50])
    weights -= weights.mean()
    weights /= np.abs(weights).sum() + 1e-4
    centered = logprobs - logprobs.mean(axis=0)
    return np.sum(weights[:, None] * centered, axis=0), np.std(logprobs, axis=0)


def gopd_health(logprobs, categories, epsilon):
    """Check the directional z-score over lexical positions, with effective EOS separately."""
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("G-OPD epsilon must be finite and positive")
    raw, sigma = _gopd_projection(logprobs)
    categories = np.asarray(categories)
    if categories.shape != raw.shape:
        raise ValueError("G-OPD categories must align with condition logprobs")
    output = {}
    for view, eligible in {
        "lexical": ~np.isin(categories, ["Control", "EOS"]),
        "including_eos": categories != "Control",
        "eos_only": categories == "EOS",
    }.items():
        sensitivity = {}
        for eps in (epsilon / 10, epsilon, epsilon * 10):
            ratio = sigma / eps
            advantage = raw / (sigma + eps)
            buckets = {}
            for name, select in {
                "[0,0.1)": ratio < 0.1,
                "[0.1,1)": (ratio >= 0.1) & (ratio < 1),
                "[1,10)": (ratio >= 1) & (ratio < 10),
                "[10,inf)": ratio >= 10,
            }.items():
                mask = eligible & select
                buckets[name] = {
                    "tokens": int(mask.sum()),
                    "neutral_tokens": int(np.count_nonzero(mask & (categories == "Neutral"))),
                    "mean_abs_raw": _mean(np.abs(raw[mask])),
                    "mean_abs_z": _mean(np.abs(advantage[mask])),
                }
            low_neutral = eligible & (ratio < 1) & (categories == "Neutral")
            fraction = _ratio(int(low_neutral.sum()), int(eligible.sum()))
            magnitude = _mean(np.abs(advantage[low_neutral]))
            gain = _ratio(magnitude, _mean(np.abs(raw[low_neutral])))
            sensitivity[str(eps)] = {
                "buckets": buckets,
                "low_variance_neutral_fraction": fraction,
                "low_variance_neutral_mean_abs_z": magnitude,
                "low_variance_neutral_gain": gain,
                "low_variance_neutral_red": bool(
                    fraction is not None
                    and fraction >= 0.05
                    and magnitude is not None
                    and magnitude >= 0.05
                    and gain is not None
                    and gain >= 10
                ),
            }
        output[view] = {
            "tokens": int(eligible.sum()),
            "epsilon": epsilon,
            "primary": sensitivity[str(epsilon)],
            "sensitivity": sensitivity,
        }
    return output


@dataclass
class _Trajectory:
    record: dict
    scores: np.ndarray
    signals: dict
    categories: np.ndarray
    subtypes: np.ndarray

    def mask(self, region="all", category="lexical"):
        if category == "lexical":
            select = ~np.isin(self.categories, ["Control", "EOS"])
        elif category.startswith("Style-"):
            select = self.subtypes == category
        else:
            select = self.categories == category
        if region != "all":
            span = self.record[f"{region}_span"]
            region_mask = np.zeros(len(select), dtype=bool)
            if span is not None and self.record["boundary_status"] in KNOWN_BOUNDARIES:
                region_mask[slice(*span)] = True
            select &= region_mask
        return select


def _token_categories(record):
    labels = [classify_token(piece) for piece in record["token_pieces"]]
    for index in record["control_indices"]:
        labels[index] = "Control", None
    if record["eos_index"] is not None:
        labels[record["eos_index"]] = "EOS", None
    return (
        np.array([label[0] for label in labels], dtype="U7"),
        np.array([label[1] or "" for label in labels], dtype="U24"),
    )


def _prepare_trajectories(rollouts, condition_scores):
    trajectories = []
    for record in rollouts:
        rid = record["rollout_id"]
        if any(rid not in condition_scores.get(name, {}) for name in CORE_CONDITIONS):
            continue
        scores = np.stack([condition_scores[name][rid] for name in CORE_CONDITIONS])
        base, base_pi, low, low_pi, high, high_pi = scores
        p_b, p_l, p_h = base_pi - base, low_pi - low, high_pi - high
        signals = {
            "P_B": p_b,
            "P_L": p_l,
            "P_H": p_h,
            "E_0": low - high,
            "E_1": low_pi - high_pi,
            "I": p_h - p_l,
        }
        for condition in CONTROL_CONDITIONS:
            vector = condition_scores.get(condition, {}).get(rid)
            if vector is not None:
                signals[condition] = vector - base
        categories, subtypes = _token_categories(record)
        trajectories.append(_Trajectory(record, scores, signals, categories, subtypes))
    return trajectories


def _category_moments(trajectories, category):
    packed = np.zeros((len(trajectories), 6))
    centered = packed.copy()
    for index, trajectory in enumerate(trajectories):
        mask = trajectory.mask("think", category)
        if mask.any():
            p_b = trajectory.signals["P_B"][mask]
            e_0 = trajectory.signals["E_0"][mask]
            packed[index] = _moments(p_b, e_0).mean(axis=0)
            centered[index] = _moments(p_b - p_b.mean(), e_0 - e_0.mean()).mean(axis=0)
    return packed, centered


def _per_row_mean(values, rows, size):
    valid = np.isfinite(values)
    totals = np.bincount(rows[valid], weights=values[valid], minlength=size)
    counts = np.bincount(rows[valid], minlength=size)
    return np.divide(totals, counts, out=np.full(size, np.nan), where=counts > 0)


def _think_statistic(trajectories, fold_assignments):
    size = len(trajectories)
    expected = np.empty((size, 6))
    folds = np.array([fold_assignments[t.record["problem_id"]] for t in trajectories], dtype=int)
    for index, trajectory in enumerate(trajectories):
        mask = trajectory.mask("think")
        expected[index] = _moments(
            trajectory.signals["P_B"][mask], trajectory.signals["E_0"][mask]
        ).mean(axis=0)
    by_category = {}
    factorial = {}
    for category in ("Style", "Task", "Neutral"):
        masks = [t.mask("think", category) for t in trajectories]
        for signal in CORE_SIGNALS:
            values = [t.signals[signal][mask] for t, mask in zip(trajectories, masks)]
            prefix = f"{category.lower()}_{signal}"
            factorial[f"{prefix}_mean"] = np.array([_mean(value) for value in values], dtype=float)
            if signal != "P_B" or category == "Neutral":
                factorial[f"{prefix}_mean_abs"] = np.array(
                    [_mean(np.abs(value)) for value in values], dtype=float
                )
    for category in ("Style", "Task"):
        masks = [t.mask("think", category) for t in trajectories]
        rows = np.repeat(np.arange(size), [np.count_nonzero(mask) for mask in masks])
        p_b, e_0 = (
            np.concatenate([t.signals[key][mask] for t, mask in zip(trajectories, masks)])
            if size
            else np.empty(0)
            for key in ("P_B", "E_0")
        )
        controls = {}
        for condition in CONTROL_CONDITIONS:
            controls[condition] = np.array(
                [
                    _mean(_sign_agreement(t.signals["P_B"][mask], t.signals[condition][mask]))
                    if condition in t.signals
                    else None
                    for t, mask in zip(trajectories, masks)
                ],
                dtype=float,
            )
        by_category[category] = (
            rows,
            p_b,
            e_0,
            _per_row_mean(np.abs(p_b), rows, size),
            _category_moments(trajectories, category),
            controls,
        )

    def statistics(weights):
        slopes = _oof_slopes(expected, folds, weights)
        paired_weights = np.where(np.isfinite(slopes[folds]), weights, 0)
        metrics = {name: _mean(values, weights) for name, values in factorial.items()}
        for category, (rows, p_b, e_0, raw, correlations, controls) in by_category.items():
            key = category.lower()
            residual = np.abs(p_b - slopes[folds[rows]] * e_0)
            metrics[f"{key}_raw_abs"] = _mean(raw, weights)
            metrics[f"{key}_paired_raw_abs"] = _mean(raw, paired_weights)
            metrics[f"{key}_oof_abs"] = _mean(_per_row_mean(residual, rows, size), weights)
            metrics[f"{key}_corr"] = _correlation(weights @ correlations[0])
            metrics[f"{key}_corr_centered"] = _correlation(weights @ correlations[1])
            for condition, agreement in controls.items():
                metrics[f"{condition}_{key}_sign_agreement"] = _mean(agreement, weights)
        for suffix in ("", "_centered"):
            style, task = [metrics[f"{key}_corr{suffix}"] for key in ("style", "task")]
            metrics[f"abs_corr_gap{suffix}"] = (
                abs(style) - abs(task) if style is not None and task is not None else None
            )
        metrics["raw_style_task_ratio"] = _ratio(metrics["style_raw_abs"], metrics["task_raw_abs"])
        metrics["paired_raw_style_task_ratio"] = _ratio(
            metrics["style_paired_raw_abs"], metrics["task_paired_raw_abs"]
        )
        metrics["oof_style_task_ratio"] = _ratio(metrics["style_oof_abs"], metrics["task_oof_abs"])
        metrics["style_task_ratio_retention"] = _ratio(
            metrics["oof_style_task_ratio"], metrics["paired_raw_style_task_ratio"]
        )
        for key in ("style", "task"):
            metrics[f"{key}_retention"] = _ratio(
                metrics[f"{key}_oof_abs"], metrics[f"{key}_paired_raw_abs"]
            )
        return metrics

    return statistics, _oof_slopes(expected, folds, np.ones(size))


DECISION_GATES = {
    "abs_corr_gap": ("above", 0.0),
    "abs_corr_gap_centered": ("above", 0.0),
    "style_retention": ("below", 0.80),
    "style_task_ratio_retention": ("below", 1.0),
    "task_retention": ("above", 0.80),
    "wrong_PI_style_sign_agreement": ("above", 0.50),
}


def decide_go_no_go(intervals, n_problems, replicates):
    """Apply the fixed primary gates to paired confidence intervals."""
    results = {}
    for name, (direction, threshold) in DECISION_GATES.items():
        interval = intervals.get(name, {})
        low, high = interval.get("low"), interval.get("high")
        state = "inconclusive"
        if (
            n_problems >= N_FOLDS
            and replicates >= 100
            and interval.get("valid_replicates", 0) >= 0.8 * replicates
            and low is not None
            and high is not None
        ):
            if direction == "above":
                state = "pass" if low > threshold else "fail" if high <= threshold else state
            else:
                state = "pass" if high < threshold else "fail" if low >= threshold else state
        results[name] = {"direction": direction, "threshold": threshold, "state": state}
    states = {criterion["state"] for criterion in results.values()}
    decision = "Go" if states == {"pass"} else "No-Go" if "fail" in states else "Partial"
    return {"outcome": decision, "criteria": results}


def _stratified_metrics(trajectories, oof, local):
    rows = []
    for region, outcome in [
        (segment, status)
        for segment in ("think", "answer")
        for status in ("all", "correct", "incorrect")
    ] + [("all", "all")]:
        if outcome == "all":
            selected = trajectories
        else:
            status = "verified_correct" if outcome == "correct" else "verified_wrong"
            selected = [t for t in trajectories if t.record["status"] == status]
        categories = ("Control", "EOS") if region == "all" else CATEGORIES
        for category in categories:
            values = {}
            selected_tokens = 0
            selected_trajectories = 0
            for trajectory in selected:
                mask = trajectory.mask(region, category)
                count = int(mask.sum())
                if not count:
                    continue
                selected_tokens += count
                selected_trajectories += 1
                rid = trajectory.record["rollout_id"]
                for name, array in (
                    trajectory.signals
                    | {
                        "P_B_oof_residual": oof[rid],
                        "P_B_local_residual": local[rid],
                    }
                ).items():
                    if name == "P_B_local_residual" and region != "think":
                        continue
                    matching = array[mask]
                    matching = matching[np.isfinite(matching)]
                    if len(matching):
                        values.setdefault(name, []).append(
                            (len(matching), float(matching.mean()), float(np.abs(matching).mean()))
                        )
                for control in CONTROL_CONDITIONS:
                    if control in trajectory.signals:
                        agreement = _sign_agreement(
                            trajectory.signals["P_B"][mask], trajectory.signals[control][mask]
                        )
                        agreement = agreement[np.isfinite(agreement)]
                        if len(agreement):
                            values.setdefault(f"{control}_sign_agreement", []).append(
                                (len(agreement), float(agreement.mean()), float(agreement.mean()))
                            )
            for name in (*CORE_SIGNALS, *sorted(values.keys() - set(CORE_SIGNALS))):
                observed = np.array(values.get(name, []), dtype=float).reshape(-1, 3)
                rows.append(
                    {
                        "region": region,
                        "outcome": outcome,
                        "category": category,
                        "signal": name,
                        "selected_tokens": selected_tokens,
                        "selected_trajectories": selected_trajectories,
                        "tokens": int(observed[:, 0].sum()),
                        "trajectories": len(observed),
                        "mean": _mean(observed[:, 1]),
                        "mean_abs": _mean(observed[:, 2]),
                    }
                )
    index = {(row["region"], row["outcome"], row["category"], row["signal"]): row for row in rows}
    for region in ("think", "answer"):
        for outcome in ("all", "correct", "incorrect"):
            for signal in (*CORE_SIGNALS, "P_B_oof_residual", "P_B_local_residual"):
                style = index.get((region, outcome, "Style", signal))
                task = index.get((region, outcome, "Task", signal))
                if style is None or task is None:
                    continue
                ratio = _ratio(style["mean_abs"], task["mean_abs"])
                rows.append(
                    {
                        "region": region,
                        "outcome": outcome,
                        "category": "Style/Task",
                        "signal": signal,
                        "selected_tokens": None,
                        "selected_trajectories": None,
                        "tokens": None,
                        "trajectories": None,
                        "mean": None,
                        "mean_abs": ratio,
                    }
                )
    return rows


def _top_tokens(trajectories, residuals):
    eligible = []
    for trajectory in trajectories:
        rid = trajectory.record["rollout_id"]
        for position in np.flatnonzero(trajectory.mask("think") & np.isfinite(residuals[rid])):
            eligible.append((trajectory, int(position)))
    p_b = np.array([t.signals["P_B"][pos] for t, pos in eligible])
    residual = np.array([residuals[t.record["rollout_id"]][pos] for t, pos in eligible])
    top_lists = {
        "P_B": np.argsort(-np.abs(p_b), kind="stable")[:TOP_K],
        "P_B_oof_residual": np.argsort(-np.abs(residual), kind="stable")[:TOP_K],
    }
    rows = []
    fractions = {}
    for signal, indices in top_lists.items():
        categories = Counter()
        for rank, index in enumerate(indices, 1):
            trajectory, position = eligible[index]
            record = trajectory.record
            category = str(trajectory.categories[position])
            subtype = str(trajectory.subtypes[position])
            categories[category] += 1
            if subtype:
                categories[subtype] += 1
            rows.append(
                {
                    "signal": signal,
                    "rank": rank,
                    "problem_id": record["problem_id"],
                    "rollout_id": record["rollout_id"],
                    "token_index": position,
                    "token_id": record["completion_token_ids"][position],
                    "token_piece": record["token_pieces"][position],
                    "category": category,
                    "style_subtype": subtype,
                    "P_B": float(p_b[index]),
                    "P_B_oof_residual": float(residual[index]),
                    "sign_flip": bool(p_b[index] * residual[index] < 0),
                }
            )
        fractions[signal] = {key: _ratio(categories[key], len(indices)) for key in CATEGORIES}
    raw_set, residual_set = (set(indices.tolist()) for indices in top_lists.values())
    overlap = raw_set & residual_set

    def flip_rate(indices):
        index = sorted(indices)
        return _mean((p_b[index] * residual[index] < 0).astype(float))

    return {
        "k": TOP_K,
        "eligible_positions": len(eligible),
        "intersection": len(overlap),
        "jaccard": _ratio(len(overlap), len(raw_set | residual_set)),
        "category_fractions": fractions,
        "intersection_sign_flip_rate": flip_rate(overlap),
        "raw_top_sign_flip_rate": flip_rate(raw_set),
    }, rows


def _anchor_metrics(trajectories, anchors, residuals):
    if anchors is None:
        return None
    raw_abs, residual_abs = [], []
    covered = 0
    for trajectory in trajectories:
        rid = trajectory.record["rollout_id"]
        eligible = trajectory.mask() & np.isfinite(residuals[rid])
        positions = [p for p in anchors.get(rid, []) if eligible[p]]
        if positions:
            raw_abs.append(np.abs(trajectory.signals["P_B"][positions]).mean())
            residual_abs.append(np.abs(residuals[rid][positions]).mean())
            covered += len(positions)
    raw = _mean(np.array(raw_abs))
    residual = _mean(np.array(residual_abs))
    return {
        "requested": sum(map(len, anchors.values())),
        "paired": covered,
        "trajectories": len(raw_abs),
        "p_b_mean_abs": raw,
        "oof_mean_abs": residual,
        "task_retention": _ratio(residual, raw),
    }


def _analyze_teacher(rollouts, scores, config, anchors):
    trajectories = _prepare_trajectories(rollouts, scores)
    think = [trajectory for trajectory in trajectories if trajectory.mask("think").any()]
    problem_ids = [trajectory.record["problem_id"] for trajectory in think]
    fold_assignments = assign_problem_folds(
        [r["problem_id"] for r in rollouts], config.bootstrap_seed
    )
    fold_assignments.update(assign_problem_folds(problem_ids, config.bootstrap_seed))
    statistic, slopes = _think_statistic(think, fold_assignments)
    primary = statistic(np.ones(len(think)))
    intervals = cluster_bootstrap(
        problem_ids, statistic, config.bootstrap_replicates, config.bootstrap_seed
    )
    oof, local = {}, {}
    for trajectory in trajectories:
        record = trajectory.record
        rid, problem = record["rollout_id"], record["problem_id"]
        p_b, e_0 = (trajectory.signals[name] for name in ("P_B", "E_0"))
        oof[rid] = p_b - slopes[fold_assignments[problem]] * e_0
        local[rid] = local_block_residuals(p_b, e_0, np.flatnonzero(trajectory.mask("think")))
    stratified = _stratified_metrics(trajectories, oof, local)
    top, top_rows = _top_tokens(think, oof)
    logprobs = (
        np.concatenate([t.scores for t in trajectories], axis=1)
        if trajectories
        else (np.empty((len(CORE_CONDITIONS), 0)))
    )
    all_categories = (
        np.concatenate([t.categories for t in trajectories])
        if trajectories
        else np.empty(0, dtype=str)
    )
    empty_pieces = sum(
        sum(
            piece == "" and category == "Style"
            for piece, category in zip(t.record["token_pieces"], t.categories)
        )
        for t in trajectories
    )
    summary = {
        "counts": {
            "rollouts": len(rollouts),
            "complete_six_conditions": len(trajectories),
            "think_trajectories": len(think),
            "think_problems": len(set(problem_ids)),
            "effective_eos_rollouts": sum(r["eos_index"] is not None for r in rollouts),
            "paired_effective_eos": int(np.count_nonzero(all_categories == "EOS")),
            "paired_control_tokens": int(np.count_nonzero(all_categories == "Control")),
            "paired_empty_style_pieces": int(empty_pieces),
            "sample_status": dict(Counter(r["status"] for r in rollouts)),
            "boundary_status": dict(Counter(r["boundary_status"] for r in rollouts)),
        },
        "primary_think": primary,
        "paired_problem_bootstrap_95_ci": intervals,
        "oof": {
            "fold_by_problem": fold_assignments,
            "slopes": [float(value) if isfinite(value) else None for value in slopes],
        },
        "top20": top,
        "blind_task_anchors": _anchor_metrics(trajectories, anchors, oof),
        "gopd_health": gopd_health(logprobs, all_categories, config.epsilon),
        "decision": decide_go_no_go(intervals, len(set(problem_ids)), config.bootstrap_replicates),
    }
    return summary, stratified, top_rows


def _read_jsonl(path, expected_hash=None):
    digest = hashlib.sha256() if expected_hash is not None else None
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            if digest is not None:
                digest.update(line)
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from error
    if digest is not None and digest.hexdigest() != expected_hash:
        raise ValueError(f"{path} SHA-256 differs from its manifest")


def _load_anchors(path, rollout_lengths):
    if path is None:
        return None
    anchors = {}
    for row in _read_jsonl(path):
        if not isinstance(row, dict) or row.keys() != {"rollout_id", "token_index"}:
            raise ValueError("Task anchor rows require rollout_id and token_index")
        rollout_id, position = row["rollout_id"], row["token_index"]
        if (
            not isinstance(rollout_id, str)
            or rollout_id not in rollout_lengths
            or type(position) is not int
            or not 0 <= position < rollout_lengths[rollout_id]
        ):
            raise ValueError(f"Invalid Task anchor at {rollout_id!r}, position {position!r}")
        positions = anchors.setdefault(rollout_id, set())
        if position in positions:
            raise ValueError(f"Duplicate Task anchor at {rollout_id!r}, position {position}")
        positions.add(position)
    return anchors


def _load_scores(output_path, manifest, rollout_lengths):
    scores, counts = {}, {}
    root = output_path.resolve()
    for name, entry in manifest["conditions"].items():
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Score cache path escapes output directory: {path}")
        seen = set()
        condition_scores = scores[name] = {}
        condition_counts = Counter()
        for row in _read_jsonl(path, entry["sha256"]):
            rid = row["rollout_id"]
            if rid in seen or rid not in rollout_lengths:
                raise ValueError(f"Duplicate or unknown rollout {rid!r} in {path}")
            seen.add(rid)
            status = row["status"]
            condition_counts[status] += 1
            if status == "scored":
                vector = np.asarray(row["logprobs"], dtype=float)
                if vector.shape != (rollout_lengths[rid],) or not np.all(np.isfinite(vector)):
                    raise ValueError(f"Misaligned or nonfinite logprobs for {rid!r} in {path}")
                condition_scores[rid] = vector
            elif status not in {"context_overflow", "missing_hint", "empty_completion"}:
                raise ValueError(f"Unknown score status {status!r} in {path}")
        if seen != rollout_lengths.keys() or condition_counts != Counter(entry["counts"]):
            raise ValueError(f"Incomplete condition cache or mismatched counts in {path}")
        counts[name] = dict(condition_counts)
    return scores, counts


def _tsv(rows, columns):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def _display(value):
    return "NA" if value is None else f"{value:.4g}"


def _report(summary):
    counts = summary["counts"]
    decision = summary["decision"]
    metrics = summary["primary_think"]
    intervals = summary["paired_problem_bootstrap_95_ci"]
    created, modified = summary["created_at"], summary["modified_at"]
    lines = [
        f"# {created[:8]}_Effort 与 Privilege-Induced Style Drift 离线诊断",
        "",
        f"创建时间 {created}",
        "",
        f"最后修订时间 {modified}",
        "",
        f"教师 `{summary['teacher']}`。判定 **{decision['outcome']}**。"
        f"共有 {counts['rollouts']} 条轨迹，六个条件均可用的有 "
        f"{counts['complete_six_conditions']} 条。`<think>` 主分析纳入 "
        f"{counts['think_problems']} 道题的 {counts['think_trajectories']} 条轨迹。",
        "",
        "分层中的 correct 和 incorrect 分别使用 `verified_correct` 与 `verified_wrong`。"
        "整体分析使用边界可定位的片段，并保留可定位的未闭合思考片段。"
        "跨越分隔符的词元计入控制标记。",
        "",
        "`P_B`、`P_L`、`P_H` 分别是 base、LT、HT 加入正确 PI 后的 logprob 变化。"
        "`E_0`、`E_1` 分别是在无 PI 和有 PI 时 LT 减 HT 的差值。"
        "交互项 `I=P_H−P_L`。同一轨迹内先求平均，再对轨迹等权平均。"
        "词表采用附录 C 首匹配规则，空解码片段归入 Style。"
        f"六条件配对的轨迹中有 {counts['paired_empty_style_pieces']} 个空片段。"
        "控制标记和有效 EOS 独立统计。"
        " [RLCSD v2 附录 C](https://arxiv.org/html/2606.11709v2#A3)",
        "",
        "OOF 在其余四折的 `<think>` 词元上拟合含截距的加权回归斜率，"
        "在留出题目上计算 `P_B−βE_0`。同一道题的全部轨迹共用一折。"
        "局部参照在每条轨迹内留出连续区块。"
        "95% 置信区间按题整群成对重抽，每次重抽重估 OOF 斜率。",
        "",
        "## 主判定",
        "",
        "至少需要 5 道题、100 次重抽，且每项指标至少 80% 的重抽值有效。"
        "所有区间均位于规定方向时为 Go。"
        "任一区间完全落在规定方向之外时为 No-Go。"
        "其余为 Partial。",
        "",
        "| 指标 | 点估计 | 95% CI | 通过条件 | 状态 |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for name, criterion in decision["criteria"].items():
        interval = intervals.get(name, {})
        ci = f"[{_display(interval.get('low'))}, {_display(interval.get('high'))}]"
        sign = ">" if criterion["direction"] == "above" else "<"
        lines.append(
            f"| `{name}` | {_display(metrics[name])} | {ci} | "
            f"{sign} {criterion['threshold']:g} | {criterion['state']} |"
        )
    lines += [
        "",
        "## 缓存与诊断结果",
        "",
        "| 条件 | 成功打分 | 上下文超限 | 缺少提示 | 空 completion |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, statuses in summary["condition_counts"].items():
        cells = [
            str(statuses.get(status, 0))
            for status in ("scored", "context_overflow", "missing_hint", "empty_completion")
        ]
        lines.append(f"| `{name}` | {' | '.join(cells)} |")
    top = summary["top20"]
    lines += [
        "",
        f"Top-{TOP_K} 按 `|P_B|` 与 OOF 残差绝对值排序，采样位置 Jaccard 为 "
        f"{_display(top['jaccard'])}，交集中符号翻转率为 "
        f"{_display(top['intersection_sign_flip_rate'])}。"
        f"全样本含 {counts['effective_eos_rollouts']} 条有效 EOS，"
        f"其中 {counts['paired_effective_eos']} 条具备六条件评分。",
        "",
        "G-OPD 独立检查采用 B/L/H × PI、λ=0.5 和总体标准差。"
        "低方差 Neutral 红灯要求 `σ<ε` 的 Neutral 占至少 5%，"
        "平均绝对 z-score 投影达到 0.05，且至少为归一化前的 10 倍。"
        "三个口径均报告 `ε/10`、`ε`、`10ε` 的分桶结果。",
    ]
    for view, health in summary["gopd_health"].items():
        red = "触发" if health["primary"]["low_variance_neutral_red"] else "未触发"
        lines += ["", f"- `{view}` 收录 {health['tokens']} 个位置，红灯{red}。"]
    lines += [
        "",
        "分层效应与轨迹、位置计数见 `stratified_metrics.tsv`。"
        "`top_tokens.tsv` 保存两个排名中的原始 token ID、解码片段和差值。"
        "`summary.json` 保存相关性、复打分噪声地板、词元类别占比、"
        "可选盲审锚点和 z-score 敏感度的完整结果。",
        "",
    ]
    return "\n".join(lines)


def run_analyze(config, log, atomic_json, atomic_text):
    output_path = config.output_dir
    rollout_path = output_path / "rollouts.jsonl"
    score_manifest_path = output_path / "score_manifest.json"
    score_manifest = json.loads(score_manifest_path.read_text(encoding="utf-8"))
    sample_manifest = json.loads((output_path / "sample_manifest.json").read_text(encoding="utf-8"))
    rollout_hash = sample_manifest["rollouts_sha256"]
    if (
        score_manifest["rollouts_sha256"] != rollout_hash
        or score_manifest["sample_fingerprint"] != sample_manifest["sample_fingerprint"]
    ):
        raise ValueError("Sample and score manifests must identify the same rollouts.jsonl")
    if config.teacher_name_or_path not in score_manifest["teachers"]:
        raise ValueError(f"No scored conditions for teacher {config.teacher_name_or_path!r}")
    teacher_manifest = score_manifest["teachers"][config.teacher_name_or_path]
    rollouts = list(_read_jsonl(rollout_path, rollout_hash))
    lengths = {row["rollout_id"]: len(row["completion_token_ids"]) for row in rollouts}
    if len(lengths) != len(rollouts):
        raise ValueError(f"Duplicate rollout IDs in {rollout_path}")
    scores, condition_counts = _load_scores(output_path, teacher_manifest, lengths)
    anchors = _load_anchors(config.analysis.task_anchors_path, lengths)
    log.info(
        "Analysis cache loaded",
        rollouts=len(rollouts),
        conditions=len(scores),
        context_overflow=sum(c.get("context_overflow", 0) for c in condition_counts.values()),
        rollouts_path=rollout_path,
        score_manifest=score_manifest_path,
    )
    summary, stratified, top_rows = _analyze_teacher(rollouts, scores, config.analysis, anchors)
    summary_path = output_path / "summary.json"
    modified = datetime.now().astimezone().strftime("%Y%m%d %H:%M:%S %z")
    created = modified
    if summary_path.is_file():
        created = json.loads(summary_path.read_text(encoding="utf-8"))["created_at"]
    summary.update(
        {
            "teacher": config.teacher_name_or_path,
            "created_at": created,
            "modified_at": modified,
            "sample_fingerprint": sample_manifest["sample_fingerprint"],
            "rollouts_sha256": rollout_hash,
            "condition_fingerprints": {
                name: condition["fingerprint"]
                for name, condition in teacher_manifest["conditions"].items()
            },
            "condition_counts": condition_counts,
            "bootstrap_replicates": config.analysis.bootstrap_replicates,
            "bootstrap_seed": config.analysis.bootstrap_seed,
            "noise_floor": {
                name: condition["noise_floor"]
                for name, condition in teacher_manifest["conditions"].items()
                if condition.get("noise_floor") is not None
            },
        }
    )
    atomic_text(
        output_path / "stratified_metrics.tsv",
        _tsv(
            stratified,
            (
                "region",
                "outcome",
                "category",
                "signal",
                "selected_tokens",
                "selected_trajectories",
                "tokens",
                "trajectories",
                "mean",
                "mean_abs",
            ),
        ),
    )
    atomic_text(
        output_path / "top_tokens.tsv",
        _tsv(
            top_rows,
            (
                "signal",
                "rank",
                "problem_id",
                "rollout_id",
                "token_index",
                "token_id",
                "token_piece",
                "category",
                "style_subtype",
                "P_B",
                "P_B_oof_residual",
                "sign_flip",
            ),
        ),
    )
    atomic_text(output_path / "report.md", _report(summary))
    atomic_json(summary_path, summary)
    log.info(
        "Analysis outputs written",
        summary=summary_path,
        paired=summary["counts"]["complete_six_conditions"],
        outcome=summary["decision"]["outcome"],
    )
    return summary
