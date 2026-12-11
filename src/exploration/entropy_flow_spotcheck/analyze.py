"""解盲、动作归因与主样本/配对对照的统计报告。"""

import csv
import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    atomic_text,
    read_jsonl,
)
from opd_math.utils.logging import StageLogger

from .config import SpotcheckConfig
from .judge import PATH_LABELS, VERDICTS
from .select import STRATA

ACTIONS = ("harmful_dampen", "justified_dampen", "inconclusive")
ALTERNATIVES = ("A_MULTI_PATH", "C_STYLE_PARAPHRASE")


def action_verdict(
    sign_stratum: str, y_verdict: str, path_label: str, key_unclear: bool = False
) -> str:
    if sign_stratum not in STRATA or path_label not in PATH_LABELS or y_verdict not in VERDICTS:
        raise ValueError("unknown sign stratum, path label or sampled verdict")
    if key_unclear or y_verdict == "unclear" or path_label == "D_UNCLEAR":
        return "inconclusive"
    if y_verdict == "invalid":
        return "harmful_dampen" if sign_stratum == "neg_suppress" else "justified_dampen"
    if path_label == "B_ONLY_OBSERVED_VALID":
        return "harmful_dampen"
    if path_label in ALTERNATIVES:
        return "justified_dampen"
    raise ValueError("a valid sampled branch contradicts ALL_INVALID")


def merge_records(private: list[dict], judgments: list[dict]) -> list[dict]:
    by_id = {p["blind_item_id"]: p for p in private}
    indexed = {(j["blind_item_id"], j["order"]): j for j in judgments}
    if len(by_id) != len(private) or len(indexed) != len(judgments):
        raise ValueError("duplicate manifest or judgment keys")
    originals = {i for i, order in indexed if order == "original"}
    if not by_id or originals != set(by_id):
        raise ValueError("incomplete or stale judgments: review every current blind item first")
    for (i, order), j in indexed.items():
        if (
            i not in by_id
            or order not in ("original", "swapped")
            or by_id[i]["task_sha256"] != j["task_sha256"]
        ):
            raise ValueError("judgment does not match the current manifest")
    records = []
    for i, point in by_id.items():
        primary = indexed[i, "original"]
        verdicts = {b["branch_id"]: b for b in primary["branches"]}
        if set(verdicts) != {b["branch_id"] for b in point["branches"]}:
            raise ValueError(f"{i}: branch ID mismatch")
        branches = [{**b, **verdicts[b["branch_id"]]} for b in point["branches"]]
        (sampled,) = [b for b in branches if "sampled_y" in b["role_tags"]]
        if sampled["token_id"] != point["y_id"]:
            raise ValueError(f"{i}: sampled_y token mismatch")
        label = primary["path_label"]
        # The two top-1 alternatives define the update contrast. An unresolved extra alternative
        # also prevents establishing that the sampled route is the only observed valid one.
        unclear = any(
            b["verdict"] == "unclear"
            and (
                label == "B_ONLY_OBSERVED_VALID"
                or {"base_top1", "pi_top1"}.intersection(b["role_tags"])
            )
            for b in branches
        )
        action = action_verdict(point["sign_stratum"], sampled["verdict"], label, unclear)
        swap = indexed.get((i, "swapped"))
        if swap and {b["branch_id"] for b in swap["branches"]} != set(verdicts):
            raise ValueError(f"{i}: swapped branch ID mismatch")
        records.append(
            {
                **point,
                **primary,
                "branches": branches,
                "y_verdict": sampled["verdict"],
                "key_unclear": unclear,
                "action_verdict": action,
                "swap_judgment": swap,
            }
        )
    return records


def wilson_interval(successes: float, n: float) -> list[float] | None:
    if not n:
        return None
    rate = successes / n
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z * z / n
    center = rate + z * z / (2 * n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    return [max(0.0, (center - half) / denominator), min(1.0, (center + half) / denominator)]


def _rates(masses: dict, total: float, effective_n: float) -> dict:
    rates = {f"{a}_rate": masses[a] / total if total else None for a in ACTIONS}
    intervals = {
        key: wilson_interval(rate * effective_n, effective_n) if rate is not None else None
        for key, rate in rates.items()
    }
    return {
        **rates,
        "harmful_lower": rates["harmful_dampen_rate"],
        "harmful_upper": (masses["harmful_dampen"] + masses["inconclusive"]) / total
        if total
        else None,
        "wilson95": intervals,
    }


def swap_agreement(rows: list[dict]) -> dict:
    subset = [r for r in rows if r["swap_judgment"]]
    labels = branch_agree = branch_n = 0
    for row in subset:
        swapped = row["swap_judgment"]
        labels += row["path_label"] == swapped["path_label"]
        verdicts = {b["branch_id"]: b["verdict"] for b in swapped["branches"]}
        for b in row["branches"]:
            branch_agree += verdicts[b["branch_id"]] == b["verdict"]
            branch_n += 1
    return {
        "items": len(subset),
        "path_agree": labels,
        "path_agreement": labels / len(subset) if subset else None,
        "branches": branch_n,
        "verdict_agree": branch_agree,
        "verdict_agreement": branch_agree / branch_n if branch_n else None,
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    weights = [r["sampling_weight"] for r in rows]
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("sampling weights must be positive and finite")
    counts = Counter(r["action_verdict"] for r in rows)
    total = math.fsum(weights)
    effective = total**2 / math.fsum(w * w for w in weights) if n else 0
    masses = {
        a: math.fsum(w for w, r in zip(weights, rows, strict=True) if r["action_verdict"] == a)
        for a in ACTIONS
    }
    paths = {}
    for label in PATH_LABELS:
        group = [r for r in rows if r["path_label"] == label]
        paths[label] = {
            "count": len(group),
            "raw_rate": len(group) / n if n else None,
            "ipw_rate": math.fsum(r["sampling_weight"] for r in group) / total if n else None,
        }
    return {
        "n": n,
        "effective_n": effective,
        "weight_sum": total,
        "counts": {a: counts[a] for a in ACTIONS},
        "raw": _rates(counts, n, n),
        "ipw": _rates(masses, total, effective),
        "path_labels": paths,
        "swap_order": swap_agreement(rows),
    }


def cohens_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    n = len(first)
    if n != len(second):
        raise ValueError("kappa requires paired ratings")
    if not n:
        return None
    a, b = Counter(first), Counter(second)
    expected = sum(count * b[k] for k, count in a.items())
    agree = sum(x == y for x, y in zip(first, second, strict=True))
    return (n * agree - expected) / (n * n - expected) if expected < n * n else None


def human_agreement(path: Path, rows: list[dict]) -> dict:
    indexed = {r["blind_item_id"]: r for r in rows}
    seen = set()
    labels, branches = [], []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"blind_item_id", "human_path_label", "human_branch_verdicts"} <= set(
            reader.fieldnames or ()
        ):
            raise ValueError("missing human annotation columns")
        for entry in reader:
            i = entry["blind_item_id"]
            if i not in indexed or i in seen:
                raise ValueError(f"unknown or repeated human blind_item_id: {i}")
            seen.add(i)
            row = indexed[i]
            label = entry["human_path_label"].strip()
            if label:
                if label not in PATH_LABELS:
                    raise ValueError(f"{i}: invalid human path label")
                labels.append((row["path_label"], label))
            cell = entry["human_branch_verdicts"].strip()
            if cell:
                human = json.loads(cell)
                actual = {b["branch_id"]: b["verdict"] for b in row["branches"]}
                if not isinstance(human, dict) or any(
                    bid not in actual or verdict not in VERDICTS for bid, verdict in human.items()
                ):
                    raise ValueError(f"{i}: invalid human branch verdicts")
                branches.extend((actual[bid], v) for bid, v in human.items())
    return {
        name: {"n": len(pairs), "kappa": cohens_kappa([a for a, _ in pairs], [b for _, b in pairs])}
        for name, pairs in (("path_label", labels), ("branch_verdict", branches))
    }


def two_proportion_test(k1: int, n1: int, k0: int, n0: int) -> dict:
    result = {"main_count": k1, "main_n": n1, "control_count": k0, "control_n": n0}
    if not n1 or not n0:
        return {**result, "risk_difference": None, "p_value": None}
    diff = k1 / n1 - k0 / n0
    pooled = (k1 + k0) / (n1 + n0)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    return {
        **result,
        "risk_difference": diff,
        "p_value": math.erfc(abs(diff) / (se * math.sqrt(2))) if se else 1.0,
    }


def _comparisons(main: list[dict], controls: list[dict]) -> dict:
    by_id = {r["point_id"]: r for r in main}
    pairs = [(by_id[r["matched_to"]], r) for r in controls]
    if len({a["point_id"] for a, _ in pairs}) != len(pairs):
        raise ValueError("matched controls must have distinct main anchors")

    def compare(event: Callable[[dict], bool]) -> dict:
        test = two_proportion_test(
            sum(map(event, main)), len(main), sum(map(event, controls)), len(controls)
        )
        up = sum(event(a) and not event(c) for a, c in pairs)
        down = sum(not event(a) and event(c) for a, c in pairs)
        discordant = up + down
        tail = sum(math.comb(discordant, j) for j in range(min(up, down) + 1))
        test["paired"] = {
            "n": len(pairs),
            "main_only": up,
            "control_only": down,
            "risk_difference": (up - down) / len(pairs) if pairs else None,
            "mcnemar_exact_p": min(1.0, 2 * tail / 2**discordant) if pairs else None,
        }
        return test

    results = {label: compare(lambda r: r["path_label"] == label) for label in PATH_LABELS[:3]}
    results["A_or_C"] = compare(lambda r: r["path_label"] in ALTERNATIVES)
    results["harmful_dampen"] = compare(lambda r: r["action_verdict"] == "harmful_dampen")
    return results


def interpret(groups: dict, contrast: dict) -> str:
    main = groups["main_collapse"]
    test = contrast["A_or_C"]
    if not main["n"] or test["p_value"] is None:
        return "主样本或配对对照不足，无法判定定位假设。"
    if any(g["path_labels"]["D_UNCLEAR"]["count"] == g["n"] for g in groups.values()):
        return "至少一组的全部路径均无法定性，现有盲审不足以检验定位假设。"
    primary = main["raw"]
    unique = main["path_labels"]["B_ONLY_OBSERVED_VALID"]["raw_rate"]
    if unique > 0.60 or primary["harmful_dampen_rate"] > 0.35:
        return "唯一有效修正或衰减误伤占比超过预设阈值，终止按全部熵收缩点实施软衰减的设计。"
    positive, negative = (main["by_stratum"][s] for s in STRATA)
    if positive["n"] and negative["n"]:
        neg_alt = sum(negative["path_labels"][k]["raw_rate"] for k in ALTERNATIVES)
        if neg_alt >= 0.5 and positive["raw"]["harmful_dampen_rate"] > 0.25:
            return (
                "正优势层的误伤率超过 25%，负优势层多路径或风格等价占至少一半。"
                "应分符号门控，并验证多教师一致度能否识别唯一有效修正。"
            )
    enriched = test["risk_difference"] > 0 and test["p_value"] < 0.05
    if (enriched or test["main_count"] / main["n"] >= 0.5) and primary["harmful_upper"] < 0.20:
        return "定位和误伤上界满足预设条件，支持在极小局部实验中验证软衰减门控。"
    if not enriched:
        return "主集的多路径与风格等价未显著富集，按预设判据终止仅凭熵收缩定位的软衰减设计。"
    return "观察到定位富集，但误伤上界尚不足以支持局部门控实验。"


def _report(metrics: dict) -> str:
    def pct(v: float | None) -> str:
        return "—" if v is None else f"{v:.1%}"

    def num(v: float | None) -> str:
        return "—" if v is None else f"{v:.4g}"

    rows = [
        f"# {metrics['created_at'][:8]}_特权信息熵流机制抽检",
        "",
        f"创建时间 {metrics['created_at']}  ",
        f"最后修订时间 {metrics['revised_at']}",
        "",
        metrics["interpretation"],
        "",
        "## 衰减动作",
        "",
        "| 组别 | 子层 | 点数 | 估计 | 有害率 [Wilson 95% CI] | 合理率 | 未定率 | 有害下界–上界 |",
        "|---|---|---:|---|---|---:|---:|---|",
    ]
    sections = []
    for group, overall in metrics["groups"].items():
        sections.extend(
            (group, s, part) for s, part in [("全组", overall), *overall["by_stratum"].items()]
        )
    for group, s, part in sections:
        for method in ("raw", "ipw"):
            rates = part[method]
            ci = rates["wilson95"]["harmful_dampen_rate"]
            interval = f"[{pct(ci[0])}, {pct(ci[1])}]" if ci else "—"
            rows.append(
                f"| {group} | {s} | {part['n']} | {method} | "
                f"{pct(rates['harmful_dampen_rate'])} {interval} | "
                f"{pct(rates['justified_dampen_rate'])} | {pct(rates['inconclusive_rate'])} | "
                f"{pct(rates['harmful_lower'])}–{pct(rates['harmful_upper'])} |"
            )
    rows += [
        "",
        "IPW 按抽样权重归一化。加权 Wilson 区间采用 Kish 有效样本量近似。"
        "敏感性下界将未定点计为无害，上界将其计为有害。判据使用原始样本率与敏感性上界。",
        "",
        "## 局部路径",
        "",
        "表中每格依次列出原始占比与 IPW 占比。",
        "",
        "| 组别 | 子层 | " + " | ".join(PATH_LABELS) + " |",
        "|---|---|" + "---:|" * 5,
    ]
    for group, s, part in sections:
        paths = part["path_labels"]
        values = [f"{pct(paths[k]['raw_rate'])} / {pct(paths[k]['ipw_rate'])}" for k in PATH_LABELS]
        rows.append(f"| {group} | {s} | " + " | ".join(values) + " |")
    rows += [
        "",
        "## 主集与近零对照",
        "",
        "| 事件 | 主集 | 对照 | 比例差 | 双侧双比例 p | 配对比例差 | McNemar 精确 p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, test in metrics["comparisons"].items():
        paired = test["paired"]
        rows.append(
            f"| {name} | {test['main_count']}/{test['main_n']} | "
            f"{test['control_count']}/{test['control_n']} | {pct(test['risk_difference'])} | "
            f"{num(test['p_value'])} | {pct(paired['risk_difference'])} | "
            f"{num(paired['mcnemar_exact_p'])} |"
        )
    swap = metrics["swap_order"]
    rows += [
        "",
        "双比例检验使用合并方差的正态近似。配对检验仅使用有近零对照的主点。",
        "对照 IPW 描述可匹配主点的近零对应分支。",
        "",
        "## 复评一致性",
        "",
        f"顺序反转复评 {swap['items']} 个点、{swap['branches']} 条分支。"
        f"路径标签一致率 {pct(swap['path_agreement'])}，分支 verdict 一致率 "
        f"{pct(swap['verdict_agreement'])}。",
    ]
    if swap["items"]:
        rows += [
            "",
            "| 组别 | 子层 | 复评点数 | 路径一致率 | 分支一致率 |",
            "|---|---|---:|---:|---:|",
        ]
        for group, s, part in sections:
            agreement = part["swap_order"]
            rows.append(
                f"| {group} | {s} | {agreement['items']} | "
                f"{pct(agreement['path_agreement'])} | "
                f"{pct(agreement['verdict_agreement'])} |"
            )
        rows.append("")
    for name, result in (metrics["human_agreement"] or {}).items():
        rows.append(f"人工 {name} 共 {result['n']} 对，Cohen’s κ 为 {num(result['kappa'])}。")
    return "\n".join(rows) + "\n"


def run_analyze(
    config: SpotcheckConfig, logger: StageLogger | None = None, human_csv: Path | None = None
) -> dict:
    logger = logger or StageLogger()
    root = config.output_dir
    records = merge_records(
        read_jsonl(root / "expanded/private_manifest.jsonl"),
        read_jsonl(root / "judged/judgments.jsonl"),
    )
    groups = {}
    for name in ("main_collapse", "matched_control"):
        rows = [r for r in records if r["group"] == name]
        groups[name] = {
            **summarize(rows),
            "by_stratum": {
                s: summarize([r for r in rows if r["sign_stratum"] == s]) for s in STRATA
            },
        }
    contrast = _comparisons(
        [r for r in records if r["group"] == "main_collapse"],
        [r for r in records if r["group"] == "matched_control"],
    )
    dest = root / "analysis"
    path = dest / "metrics.json"
    stamp = datetime.now().astimezone().strftime("%Y%m%d %H:%M:%S %z")
    created = json.loads(path.read_text(encoding="utf-8"))["created_at"] if path.exists() else stamp
    metrics = {
        "created_at": created,
        "revised_at": stamp,
        "groups": groups,
        "comparisons": contrast,
        "swap_order": swap_agreement(records),
        "human_agreement": human_agreement(human_csv, records) if human_csv else None,
        "interpretation": interpret(groups, contrast),
    }
    atomic_jsonl(dest / "merged_records.jsonl", records)
    atomic_json(path, metrics)
    atomic_text(dest / "report.md", _report(metrics))
    logger.info("Analyzed blind judgments", points=len(records), report=dest / "report.md")
    return metrics
