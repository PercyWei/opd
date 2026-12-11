"""全量分布、带去聚类约束的随机抽样、同题近零配对。"""

import hashlib
import json
import math
import random
import string
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import fmean, median
from typing import BinaryIO

import numpy as np

from exploration.effort_pi_diagnostic.analyze import classify_token
from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    fingerprint,
)
from opd_math.utils.logging import StageLogger

from .config import SelectConfig, SpotcheckConfig

STRATA = ("pos_boost", "neg_suppress")
_ASCII_CASE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


@dataclass(frozen=True, slots=True, eq=False)
class Point:
    problem: str
    rollout: str
    t: int
    offset: int
    delta: float
    h: float
    a: float
    d: float
    rel_pos: float
    category: str
    flipped: bool
    eligible: bool

    @property
    def sign(self) -> str | None:
        if self.a > 0 and self.d < 0:
            return "pos_boost"
        if self.a < 0 and self.d > 0:
            return "neg_suppress"
        return None

    @property
    def key(self) -> tuple[str, str, int]:
        return self.problem, self.rollout, self.t

    @property
    def features(self) -> tuple[float, float, float]:
        return self.h, math.log(abs(self.a) + 1e-6), self.rel_pos


def _index(handle: BinaryIO, config: SpotcheckConfig) -> tuple[list[Point], str]:
    # Top-K dominates the file. Keep a byte offset and fetch the vectors only for selected points.
    points = []
    offset = 0
    digest = hashlib.sha256()
    for line in handle:
        digest.update(line)
        row = json.loads(line)
        piece = row["piece"]
        category, _ = classify_token(piece)
        room = config.max_model_len - row["base_context_len"]
        points.append(
            Point(
                sys.intern(row["problem_id"]),
                sys.intern(row["rollout_id"]),
                row["token_index"],
                offset,
                row["delta_h_pi"],
                row["h_base"],
                row["a_t"],
                row["d_y"],
                row["rel_pos"],
                category,
                row["base_topk"][0]["token_id"] != row["pi_topk"][0]["token_id"],
                bool(piece.strip())
                and category != "Control"
                and not row["is_control"]
                and room >= config.expand.max_continuation_tokens,
            )
        )
        offset += len(line)
    return points, digest.hexdigest()


def _bucket(points: list[Point]) -> dict:
    n = len(points)
    categories = Counter(p.category for p in points)
    positions = Counter(
        "early" if p.rel_pos < 0.25 else "middle" if p.rel_pos < 0.75 else "late" for p in points
    )
    products = [abs(p.a * p.d) for p in points]
    return {
        "n": n,
        "token_class_rates": {
            k: categories[k] / n if n else None for k in ("Control", "Style", "Task", "Neutral")
        },
        "relative_position_rates": {
            k: positions[k] / n if n else None for k in ("early", "middle", "late")
        },
        "top1_flipped_rate": fmean(p.flipped for p in points) if n else None,
        "positive_delta_rate": fmean(p.delta > 0 for p in points) if n else None,
        "positive_competing_rate": fmean(p.delta > 0 and p.sign is not None for p in points)
        if n
        else None,
        "mean_abs_delta_h_pi": fmean(abs(p.delta) for p in points) if n else None,
        "mean_abs_a_d": fmean(products) if n else None,
        "median_abs_a_d": median(products) if n else None,
    }


def distribution_stats(points: list[Point]) -> dict:
    if not points:
        raise ValueError("no scored think_span tokens")
    p80 = float(np.quantile([p.delta for p in points], 0.8))
    competing = sum(p.delta > 0 and p.sign is not None for p in points)
    return {
        "n": len(points),
        "p80": p80,
        "positive_competing_count": competing,
        "positive_competing_rate": competing / len(points),
        "top_20": _bucket([p for p in points if p.delta >= p80]),
        "bottom_80": _bucket([p for p in points if p.delta < p80]),
    }


def _priority_draw(
    order: list[tuple[float, Point]], settings: SelectConfig, omitted: Point | None = None
) -> tuple[list[Point], float]:
    strata: Counter = Counter()
    problems: Counter = Counter()
    per_rollout: Counter = Counter()
    positions: dict[str, list[int]] = defaultdict(list)
    chosen = []

    def available(p: Point) -> bool:
        return (
            strata[p.sign] < settings.per_stratum
            and problems[p.problem] < settings.max_per_problem
            and per_rollout[p.rollout, p.sign] < settings.max_per_rollout
            and all(abs(p.t - t) >= settings.min_token_gap for t in positions[p.rollout])
        )

    for priority, point in order:
        if point is omitted or not available(point):
            continue
        chosen.append(point)
        strata[point.sign] += 1
        problems[point.problem] += 1
        per_rollout[point.rollout, point.sign] += 1
        positions[point.rollout].append(point.t)
        if omitted is not None and not available(omitted):
            return chosen, priority
        if len(chosen) == 2 * settings.per_stratum:
            break
    return chosen, 1.0


def sample_main(points: list[Point], p80: float, settings: SelectConfig, seed: int) -> dict:
    pool = sorted(
        (p for p in points if p.eligible and p.delta >= p80 and p.delta > 0 and p.sign is not None),
        key=lambda p: p.key,
    )
    rng = random.Random(f"{seed}/main")
    order = sorted(((1 - rng.random(), p) for p in pool), key=lambda pair: pair[0])
    chosen, _ = _priority_draw(order, settings)
    if len(chosen) != 2 * settings.per_stratum:
        counts = dict(Counter(p.sign for p in chosen))
        raise ValueError(f"main quota unavailable under clustering constraints: {counts}")
    result = {}
    for p in chosen:
        # Holding every other independent priority fixed, p is admitted iff U_p < first blocker.
        _, probability = _priority_draw(order, settings, omitted=p)
        result[p] = {
            "group": "main_collapse",
            "inclusion_probability": probability,
            "sampling_weight": 1 / probability,
        }
    return result


def _balanced_sizes(sizes: list[int], target: int) -> tuple[int, int]:
    first = min(sizes[0], max((target + 1) // 2, target - sizes[1]))
    return first, target - first


def match_controls(
    points: list[Point], main: dict[Point, dict], target: int, seed: int
) -> dict[Point, dict]:
    if not target:
        return {}
    pool: dict[str, list[Point]] = defaultdict(list)
    for p in points:
        if p.eligible and p.sign and abs(p.delta) <= 0.05 and p not in main:
            pool[p.problem].append(p)
    by_problem: dict[str, list[Point]] = defaultdict(list)
    for p in main:
        by_problem[p.problem].append(p)
    rng = random.Random(f"{seed}/anchors")
    eligible: dict[str, list[tuple[Point, float]]] = {s: [] for s in STRATA}
    for pid, anchors in sorted(by_problem.items()):
        # Reserve enough distinct controls for every candidate anchor in this problem.
        capacity = min(len(pool[pid]), len(anchors))
        for p in rng.sample(sorted(anchors, key=lambda p: p.key), capacity):
            eligible[p.sign].append((p, capacity / len(anchors)))
    sizes = [len(eligible[s]) for s in STRATA]
    if sum(sizes) < target:
        raise ValueError(f"only {sum(sizes)} distinct same-problem pairs for {target} controls")
    chosen = []
    for sign, n in zip(STRATA, _balanced_sizes(sizes, target), strict=True):
        anchors = eligible[sign]
        for p, prob in rng.sample(anchors, n):
            chosen.append((p, prob * n / len(anchors)))
    rng.shuffle(chosen)
    scales = np.std([p.features for options in pool.values() for p in options], axis=0)
    scales = tuple(float(x) if x else 1.0 for x in scales)
    result = {}
    for anchor, anchor_prob in chosen:
        features = anchor.features

        def distance(p: Point) -> float:
            return math.sqrt(
                sum(
                    ((x - y) / s) ** 2 for x, y, s in zip(p.features, features, scales, strict=True)
                )
            )

        options = pool[anchor.problem]
        best = min(
            options,
            key=lambda p: (p.sign != anchor.sign, p.rollout != anchor.rollout, distance(p), p.key),
        )
        options.remove(best)
        scope = "rollout" if best.rollout == anchor.rollout else "problem"
        sign = "same_sign" if best.sign == anchor.sign else "other_sign"
        probability = main[anchor]["inclusion_probability"] * anchor_prob
        result[best] = {
            "group": "matched_control",
            "matched_to": fingerprint(anchor.key),
            "anchor_sign_stratum": anchor.sign,
            "match_quality": f"{scope}_{sign}",
            "match_distance": distance(best),
            "anchor_selection_probability": anchor_prob,
            "inclusion_probability": probability,
            "sampling_weight": 1 / probability,
        }
    return result


def make_candidates(row: dict) -> list[dict]:
    base, pi = row["base_topk"], row["pi_topk"]
    y = row["y_id"]
    ranks = {
        name: {token["token_id"]: (i, token["prob"]) for i, token in enumerate(items, 1)}
        for name, items in (("base", base), ("pi", pi))
    }
    for name, table in ranks.items():
        table[y] = (row[f"y_rank_{name}"], math.exp(row[f"y_logp_{name}"]))
    result: list[dict] = []
    by_id: dict[int, dict] = {}
    by_piece: dict[str, dict] = {}

    def add(token: dict, role: str) -> bool:
        tid, piece = token["token_id"], token["piece"]
        normalized = piece.lstrip().translate(_ASCII_CASE)
        candidate = by_id.get(tid) or by_piece.get(normalized)
        if candidate is not None:
            if role != "base_alt":
                candidate["role_tags"].append(role)
                candidate["role_token_ids"][role] = tid
                by_id[tid] = candidate
            return False
        stats = {name: table.get(tid, (None, None)) for name, table in ranks.items()}
        candidate = {
            "token_id": tid,
            "piece": piece,
            "role_tags": [role],
            "role_token_ids": {role: tid},
            "rank": {k: v[0] for k, v in stats.items()},
            "prob": {k: v[1] for k, v in stats.items()},
        }
        result.append(candidate)
        by_id[tid] = by_piece[normalized] = candidate
        return True

    add({"token_id": y, "piece": row["y_piece"]}, "sampled_y")
    add(base[0], "base_top1")
    add(pi[0], "pi_top1")
    for token in base:
        if token["prob"] < 0.05 or add(token, "base_alt"):
            break
    return result


def run_select(config: SpotcheckConfig, logger: StageLogger | None = None) -> dict:
    logger = logger or StageLogger()
    root = config.output_dir
    scores = root / "scores/base_vs_pi.jsonl"
    summary = json.loads((scores.parent / "summary.json").read_text(encoding="utf-8"))
    dest = root / "selected"
    with scores.open("rb") as handle:
        points, digest = _index(handle, config)
        if digest != summary["scores_sha256"]:
            raise ValueError("score file differs from its summary")
        stats = distribution_stats(points)
        stats.update(
            {
                key: summary[key]
                for key in ("scores_sha256", "rollouts_sha256", "prompt_fingerprint")
            }
        )
        atomic_json(dest / "distribution_stats.json", stats)
        main = sample_main(points, stats["p80"], config.select, config.seed)
        controls = match_controls(points, main, config.select.controls, config.seed)

        def records() -> Iterable[dict]:
            for p, meta in (main | controls).items():
                handle.seek(p.offset)
                row = json.loads(handle.readline())
                candidates = make_candidates(row)
                del row["base_topk"], row["pi_topk"]
                yield {
                    **row,
                    **meta,
                    "point_id": fingerprint(p.key),
                    "sign_stratum": p.sign,
                    "top1_flipped": p.flipped,
                    "candidates": candidates,
                }

        stats["points_sha256"] = atomic_jsonl(dest / "points.jsonl", records())
    stats["main_counts"] = dict(Counter(p.sign for p in main))
    stats["control_counts"] = dict(Counter(p.sign for p in controls))
    stats["match_quality_counts"] = dict(Counter(m["match_quality"] for m in controls.values()))
    atomic_json(dest / "distribution_stats.json", stats)
    logger.info(
        "Selected points",
        think_tokens=len(points),
        main=len(main),
        controls=len(controls),
        p80=stats["p80"],
        path=dest,
    )
    return stats
