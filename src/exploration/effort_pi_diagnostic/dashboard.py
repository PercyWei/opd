"""浏览 Effort 与 PI 风格漂移诊断的本地产物。"""

import argparse
import csv
import json
from datetime import datetime
from os import walk
from pathlib import Path

import streamlit as st

from exploration.dashboard_charts import (
    ci_forest_chart_spec,
    dashboard_section,
    grouped_bar_chart_spec,
    render_vega_chart,
)
from exploration.effort_pi_diagnostic.analyze import (
    CONTROL_CONDITIONS,
    CORE_CONDITIONS,
    CORE_SIGNALS,
    DECISION_GATES,
)
from exploration.effort_pi_diagnostic.config import read_jsonl

MANIFESTS = ("sample_manifest.json", "score_manifest.json")
RUN_MARKERS = ("summary.json", *MANIFESTS)
ARTIFACTS = (*RUN_MARKERS, "stratified_metrics.tsv", "top_tokens.tsv")
VIEWS = ("总览与主判定", "分层效应与残差对比", "G-OPD 敏感度检查", "Top-20 漂移与轨迹检视")
CATEGORIES = ("Style", "Style-Hedge/Deliberation", "Style-Format/Function", "Task", "Neutral")
RESIDUALS = ("P_B_oof_residual", "P_B_local_residual")
CONTROLS = CONTROL_CONDITIONS[::-1]
SIGNALS = (*CORE_SIGNALS, *RESIDUALS, *CONTROLS)
SIGNAL_COLORS = {
    "P_B": "#3069ad",
    "P_L": "#43a9c9",
    "P_H": "#227f88",
    "E_0": "#a555ac",
    "E_1": "#7f61b3",
    "I": "#833743",
    "P_B_oof_residual": "#d28126",
    "P_B_local_residual": "#ad592e",
    "len_matched_irrelevant_PI": "#5b8238",
    "wrong_PI": "#706f65",
}
STATUS_COLORS = {"pass": "#288257", "fail": "#c34d4d", "inconclusive": "#8a7152"}
BUCKETS = ("[0,0.1)", "[0.1,1)", "[1,10)", "[10,inf)")
CORRELATION_GATES = ("abs_corr_gap", "abs_corr_gap_centered", "wrong_PI_style_sign_agreement")
RETENTION_GATES = ("style_retention", "style_task_ratio_retention", "task_retention")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("outputs"),
        help="运行的上级目录、单次运行目录或 summary.json 文件",
    )
    return parser.parse_args(argv)


def _discover_runs(root: Path) -> list[Path]:
    if root.is_file():
        return [root.parent] if root.name == "summary.json" else []
    runs = []
    for directory, children, files in walk(root):
        path = Path(directory)
        markers = {name for name in RUN_MARKERS if name in files and (path / name).is_file()}
        if markers:
            runs.append(path)
        if markers.intersection(MANIFESTS):
            children.clear()
    return sorted(runs)


def _file_signature(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _dir_signature(run: Path, filenames=ARTIFACTS):
    return tuple(
        (name, *signature)
        for name in filenames
        if (signature := _file_signature(run / name)) is not None
    )


def _read_tsv(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@st.cache_data(show_spinner=False, max_entries=32)
def _load_run(run: Path, signature):
    result = {}
    for filename, _, _ in signature:
        path = run / filename
        if path.suffix == ".tsv":
            result[path.stem] = _read_tsv(path)
        else:
            result[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return result


@st.cache_data(show_spinner=False, max_entries=4)
def _load_rollouts(path: Path, signature):
    return read_jsonl(path)


def _run_summaries(root):
    runs = {}
    for run in _discover_runs(root):
        signature = _dir_signature(run, RUN_MARKERS)
        summary_signature = tuple(item for item in signature if item[0] == "summary.json")
        try:
            summary = _load_run(run, summary_signature).get("summary")
        except (OSError, ValueError) as error:
            st.warning(f"读取摘要失败 · {error}")
            summary = None
        # outputs 也可能包含 MATH-500 等任务的 summary.json。
        if not isinstance(summary, dict) or "gopd_health" not in summary:
            summary = None
        if summary is not None or any(name in MANIFESTS for name, _, _ in signature):
            runs[run] = summary
    return runs


def _format(value):
    return "—" if value is None else f"{value:.4g}"


def _style_task_ratio(summary):
    primary = summary["primary_think"]
    return (
        f"{_format(primary['raw_style_task_ratio'])} → {_format(primary['oof_style_task_ratio'])}"
    )


def _sidebar_metadata(run, artifacts, signature):
    summary = artifacts.get("summary")
    st.sidebar.caption(f"产物路径 · {run}")
    if summary is not None:
        counts = summary["counts"]
        st.sidebar.caption(
            f"教师模型 · {summary['teacher']}　判定 · {summary['decision']['outcome']}"
        )
        st.sidebar.caption(f"配对轨迹数 · {counts['complete_six_conditions']}")
        st.sidebar.caption(f"时间 · {summary['modified_at']}")
    else:
        teachers = artifacts.get("score_manifest", {}).get("teachers", {})
        teacher_label = "、".join(teachers) or "—"
        updated = datetime.fromtimestamp(max(item[2] for item in signature) / 1e9).astimezone()
        st.sidebar.caption(f"教师模型 · {teacher_label}　判定 · 待分析")
        st.sidebar.caption("配对轨迹数 · —")
        st.sidebar.caption(f"时间 · {updated:%Y%m%d %H:%M:%S %z}")


def _incomplete_banner(artifacts):
    sample = "已生成" if "sample_manifest" in artifacts else "缺失"
    score = "已生成" if "score_manifest" in artifacts else "缺失"
    st.info(f"分析尚未完成。sample_manifest.json {sample}，score_manifest.json {score}。")


def _criteria(summary):
    intervals = summary["paired_problem_bootstrap_95_ci"]
    primary = summary["primary_think"]
    criteria = summary["decision"]["criteria"]
    rows, chart_rows = [], []
    for name in DECISION_GATES:
        criterion = criteria[name]
        interval = intervals.get(name, {})
        low, high = interval.get("low"), interval.get("high")
        estimate = primary[name]
        sign = ">" if criterion["direction"] == "above" else "<"
        rows.append(
            {
                "指标": name,
                "点估计": estimate,
                "95% CI": f"[{_format(low)}, {_format(high)}]",
                "有效重抽": f"{interval.get('valid_replicates', 0)} / {summary['bootstrap_replicates']}",
                "通过条件": f"{sign} {criterion['threshold']:g}",
                "状态": criterion["state"],
            }
        )
        chart_rows.append(
            {
                "metric": name,
                "estimate": estimate,
                "low": low,
                "high": high,
                "status": criterion["state"],
            }
        )

    with dashboard_section("预注册判定条件"):
        st.dataframe(rows, hide_index=True)
        for column, title, group, references in zip(
            st.columns(2),
            ("相关性差与方向一致率", "幅度保留率"),
            (CORRELATION_GATES, RETENTION_GATES),
            ((0, 0.5), (0.8, 1.0)),
            strict=True,
        ):
            with column:
                st.markdown(f"**{title}**")
                render_vega_chart(
                    [row for row in chart_rows if row["metric"] in group],
                    ci_forest_chart_spec(
                        y_field="metric",
                        estimate_field="estimate",
                        low_field="low",
                        high_field="high",
                        status_field="status",
                        status_colors=STATUS_COLORS,
                        x_title="点估计与 95% CI",
                        y_order=group,
                        x_references=references,
                        tooltip=[
                            {"field": "metric", "type": "nominal"},
                            {"field": "estimate", "type": "quantitative", "format": ".4g"},
                            {"field": "low", "type": "quantitative", "format": ".4g"},
                            {"field": "high", "type": "quantitative", "format": ".4g"},
                            {"field": "status", "type": "nominal"},
                        ],
                    ),
                )


def _sample_diagnostics(statuses, boundaries):
    with dashboard_section("采样状态与边界"):
        st.dataframe(
            [
                {"范围": label, "状态": state, "轨迹数": count}
                for label, counts in (("采样", statuses), ("边界", boundaries))
                for state, count in counts.items()
            ],
            hide_index=True,
        )


def _score_diagnostics(counts, noise, *, teacher=None):
    title = "打分覆盖与 noise_floor"
    with dashboard_section(f"{title} · {teacher}" if teacher else title):
        conditions = dict.fromkeys((*CORE_CONDITIONS, *CONTROL_CONDITIONS, *counts))
        st.dataframe(
            [
                {
                    "条件": name,
                    **{
                        status: counts[name].get(status, 0) if name in counts else None
                        for status in (
                            "scored",
                            "context_overflow",
                            "missing_hint",
                            "empty_completion",
                        )
                    },
                }
                for name in conditions
            ],
            hide_index=True,
        )
        if noise:
            st.dataframe(
                [{"条件": name, **noise[name]} for name in conditions if name in noise],
                hide_index=True,
            )
        else:
            st.caption("没有重复打分噪声数据。")


def _render_overview(artifacts):
    summary = artifacts.get("summary")
    if summary is None:
        _incomplete_banner(artifacts)
        sample = artifacts.get("sample_manifest")
        if sample is not None:
            _sample_diagnostics(sample["statuses"], sample["boundary_statuses"])
        for teacher, entry in artifacts.get("score_manifest", {}).get("teachers", {}).items():
            conditions = entry["conditions"]
            _score_diagnostics(
                {name: condition["counts"] for name, condition in conditions.items()},
                {
                    name: condition["noise_floor"]
                    for name, condition in conditions.items()
                    if condition["noise_floor"] is not None
                },
                teacher=teacher,
            )
        return

    counts, verdict = summary["counts"], summary["decision"]["outcome"]
    banner = {"Go": st.success, "Partial": st.warning, "No-Go": st.error}
    banner[verdict](f"主判定 · {verdict}")
    metrics = (
        ("判定结果", verdict),
        ("配对轨迹/题目数", f"{counts['think_trajectories']} / {counts['think_problems']}"),
        ("Style/Task 幅度比（原始 → OOF）", _style_task_ratio(summary)),
        ("style_retention", _format(summary["primary_think"]["style_retention"])),
    )
    for column, (label, value) in zip(st.columns(4), metrics, strict=True):
        column.metric(label, value)

    _criteria(summary)
    st.caption(
        f"采样 {counts['rollouts']} 条，六条件配对 {counts['complete_six_conditions']} 条。"
        "主判定的配对轨迹数以具有可用思考片段的轨迹计。"
    )
    _sample_diagnostics(counts["sample_status"], counts["boundary_status"])
    _score_diagnostics(summary["condition_counts"], summary["noise_floor"])
    with dashboard_section("五折 OOF 斜率"):
        slopes = summary["oof"]["slopes"]
        if all(slope is None for slope in slopes):
            st.caption("各折均无可用斜率。")
            return
        render_vega_chart(
            [{"fold": fold, "slope": slope} for fold, slope in enumerate(slopes)],
            {
                "height": 240,
                "mark": {"type": "bar", "color": "#3069ad"},
                "encoding": {
                    "x": {"field": "fold", "type": "ordinal", "title": "留出折"},
                    "y": {"field": "slope", "type": "quantitative", "title": "斜率 β"},
                    "tooltip": [
                        {"field": "fold", "type": "ordinal"},
                        {"field": "slope", "type": "quantitative", "format": ".4g"},
                    ],
                },
            },
        )


def _render_comparison(runs, root):
    rows = []
    for run, entry in runs.items():
        if entry is None:
            continue
        counts = entry["counts"]
        rows.append(
            {
                "运行": str(run.relative_to(root)),
                "教师模型": entry["teacher"],
                "判定": entry["decision"]["outcome"],
                "配对轨迹": counts["think_trajectories"],
                "配对题目": counts["think_problems"],
                "Style/Task 幅度比（原始 → OOF）": _style_task_ratio(entry),
                "style_retention": entry["primary_think"]["style_retention"],
                "时间": entry["modified_at"],
            }
        )
    if len(rows) > 1:
        with dashboard_section("多运行对比"):
            st.dataframe(rows, hide_index=True)


def _effect_chart(title, rows, categories, signals, metric, reference):
    st.markdown(f"**{title}**")
    data = [
        row
        for row in rows
        if row["signal"] in signals and row["category"] in categories and row[metric] is not None
    ]
    if not data:
        st.caption("当前筛选没有可用估计。")
        return
    colors = {name: SIGNAL_COLORS[name.removesuffix("_sign_agreement")] for name in signals}
    render_vega_chart(
        data,
        grouped_bar_chart_spec(
            x={"field": "category", "type": "nominal", "title": None, "sort": list(categories)},
            y={
                "field": metric,
                "type": "quantitative",
                "title": "一致率" if reference == 0.5 else metric,
            },
            series_field="signal",
            colors=colors,
            y_references=(reference,),
            tooltip=[
                {"field": "category", "type": "nominal"},
                {"field": "signal", "type": "nominal"},
                {"field": metric, "type": "quantitative", "format": ".4g"},
                {"field": "tokens", "type": "quantitative"},
                {"field": "trajectories", "type": "quantitative"},
            ],
        ),
    )


def _style_task_rows(rows, signals):
    by_category = {(row["category"], row["signal"]): row["mean_abs"] for row in rows}
    output = []
    for signal in signals:
        ratio = by_category.get(("Style/Task", signal))
        if ("Style/Task", signal) not in by_category:
            style = by_category.get(("Style", signal))
            task = by_category.get(("Task", signal))
            ratio = style / task if style is not None and task else None
        if ratio is not None:
            output.append({"signal": signal, "ratio": ratio})
    return output


def _render_stratified(raw_rows):
    if not raw_rows:
        st.info("没有可用的 stratified_metrics.tsv 数据。")
        return

    with dashboard_section("分层筛选"):
        region, outcome, metric = st.columns(3)
        region = region.selectbox("region", ("think", "answer", "all"))
        outcome = outcome.selectbox("outcome", ("all", "correct", "incorrect"))
        metric = metric.selectbox("metric", ("mean", "mean_abs"), index=1)
        signals = st.multiselect("信号", SIGNALS, default=("P_B", "E_0", "P_B_oof_residual"))
        categories = ("Control", "EOS") if region == "all" else CATEGORIES
        if region == "all":
            st.caption("region=all 收录 Control 和 EOS，outcome 使用 all。")

    numbers = {
        "selected_tokens": int,
        "selected_trajectories": int,
        "tokens": int,
        "trajectories": int,
        "mean": float,
        "mean_abs": float,
    }
    rows = [
        {
            **row,
            **{
                name: convert(row[name]) if row[name] else None for name, convert in numbers.items()
            },
        }
        for row in raw_rows
        if row["region"] == region and row["outcome"] == outcome
    ]
    if not rows:
        st.info("当前分层没有记录。")
        return

    with dashboard_section("分层效应与对照"):
        _effect_chart("分层效应", rows, categories, signals, metric, 0)
        _effect_chart("对照与残差", rows, categories, ("P_B", RESIDUALS[0], *CONTROLS), metric, 0)
        _effect_chart(
            "与 P_B 的方向一致率",
            rows,
            categories,
            tuple(f"{name}_sign_agreement" for name in CONTROLS),
            "mean",
            0.5,
        )
        st.markdown("**Style/Task 幅度比**")
        ratio_rows = _style_task_rows(rows, signals)
        if ratio_rows:
            render_vega_chart(
                ratio_rows,
                {
                    "height": 240,
                    "mark": "bar",
                    "encoding": {
                        "x": {"field": "signal", "type": "nominal", "sort": signals, "title": None},
                        "y": {"field": "ratio", "type": "quantitative", "title": "Style/Task"},
                        "color": {
                            "field": "signal",
                            "type": "nominal",
                            "scale": {
                                "domain": signals,
                                "range": [SIGNAL_COLORS[name] for name in signals],
                            },
                            "legend": None,
                        },
                        "tooltip": [
                            {"field": "signal", "type": "nominal"},
                            {"field": "ratio", "type": "quantitative", "format": ".4g"},
                        ],
                    },
                },
            )
        else:
            st.caption("当前筛选没有可用的 Style/Task 幅度比。")

    with dashboard_section("分层统计表"):
        sign_signals = {f"{name}_sign_agreement" for name in signals if name in CONTROLS}
        filtered = [
            row for row in rows if row["signal"] in signals or row["signal"] in sign_signals
        ]
        if filtered:
            st.dataframe(filtered, hide_index=True)
        else:
            st.caption("当前信号筛选没有记录。")


def _render_gopd(summary):
    with dashboard_section("G-OPD 阈值敏感度"):
        scope = st.selectbox("口径", ("including_eos", "lexical", "eos_only"))
        health = summary["gopd_health"][scope]
        epsilon = health["epsilon"]
        sensitivity = {
            label: health["sensitivity"][str(value)]
            for label, value in (("ε/10", epsilon / 10), ("ε", epsilon), ("10ε", epsilon * 10))
        }
        st.caption(f"{health['tokens']} 个位置，ε = {epsilon:g}")
        st.dataframe(
            [
                {
                    "阈值": label,
                    "低方差 Neutral 占比": entry["low_variance_neutral_fraction"],
                    "平均绝对 z-score": entry["low_variance_neutral_mean_abs_z"],
                    "放大倍数": entry["low_variance_neutral_gain"],
                    "红灯状态": "触发" if entry["low_variance_neutral_red"] else "未触发",
                }
                for label, entry in sensitivity.items()
            ],
            hide_index=True,
        )

    with dashboard_section("标准差分桶"):
        threshold = st.selectbox("阈值", tuple(sensitivity), index=1)
        log_scale = st.checkbox("对数 y 轴")
        buckets = sensitivity[threshold]["buckets"]
        for column, title, series in zip(
            st.columns(2),
            ("词元数", "平均绝对投影"),
            (("tokens", "neutral_tokens"), ("mean_abs_raw", "mean_abs_z")),
            strict=True,
        ):
            with column:
                st.markdown(f"**{title}**")
                data = [
                    {"bucket": bucket, "series": name, "value": entry[name]}
                    for bucket, entry in buckets.items()
                    for name in series
                    if entry[name] is not None
                ]
                y = {"field": "value", "type": "quantitative", "title": title}
                if log_scale and series[0] == "mean_abs_raw":
                    data = [row for row in data if row["value"] > 0]
                    if data:
                        y["scale"] = {
                            "type": "log",
                            "domainMin": min(row["value"] for row in data) / 10,
                        }
                if not data:
                    st.caption("当前口径与坐标范围没有可绘制的投影值。")
                    continue
                render_vega_chart(
                    data,
                    grouped_bar_chart_spec(
                        x={
                            "field": "bucket",
                            "type": "nominal",
                            "title": "σ/ε",
                            "sort": list(BUCKETS),
                        },
                        y=y,
                        series_field="series",
                        colors=dict(zip(series, ("#3069ad", "#d28126"), strict=True)),
                        tooltip=[
                            {"field": "bucket", "type": "nominal"},
                            {"field": "series", "type": "nominal"},
                            {"field": "value", "type": "quantitative", "format": ".4g"},
                        ],
                    ),
                )


def _render_top_scatter(rows):
    unique = {(row["rollout_id"], row["token_index"]): row for row in rows}
    points = list(unique.values())
    raw, residual = "P_B", "P_B_oof_residual"
    values = [row[name] for row in points for name in (raw, residual)]
    lo, hi = min(values), max(values)
    if lo == hi:
        padding = abs(lo) * 0.1 or 0.1
        lo, hi = lo - padding, hi + padding
    quantitative = {"type": "quantitative", "scale": {"domain": [lo, hi]}}
    render_vega_chart(
        points,
        {
            "height": 300,
            "layer": [
                {
                    "data": {"values": [{"min": lo, "max": hi}]},
                    "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#888888"},
                    "encoding": {
                        "x": {"field": "min", **quantitative, "title": raw},
                        "y": {"field": "min", **quantitative, "title": residual},
                        "x2": {"field": "max"},
                        "y2": {"field": "max"},
                    },
                },
                {
                    "mark": {"type": "circle", "size": 75, "opacity": 0.8, "clip": True},
                    "encoding": {
                        "x": {"field": raw, **quantitative},
                        "y": {"field": residual, **quantitative},
                        "color": {"field": "category", "type": "nominal", "title": "词元类别"},
                        "tooltip": [
                            {"field": "rollout_id", "type": "nominal"},
                            {"field": "token_index", "type": "quantitative"},
                            {"field": "token_piece", "type": "nominal"},
                            {"field": raw, "type": "quantitative", "format": ".4g"},
                            {"field": residual, "type": "quantitative", "format": ".4g"},
                        ],
                    },
                },
            ],
        },
    )


def _render_rollouts(run):
    with dashboard_section("轨迹检视"):
        path = run / "rollouts.jsonl"
        signature = _file_signature(path)
        if signature is None:
            st.info("未找到 rollouts.jsonl。复制该文件后可检视单条轨迹。")
            return
        rollouts = _load_rollouts(path, signature)
        if not rollouts:
            st.info("rollouts.jsonl 没有轨迹记录。")
            return
        status, boundary = st.columns(2)
        statuses = sorted({row["status"] for row in rollouts})
        boundaries = sorted({row["boundary_status"] for row in rollouts})
        status = status.selectbox("轨迹状态", ("全部", *statuses))
        boundary = boundary.selectbox("边界状态", ("全部", *boundaries))
        matches = {
            row["rollout_id"]: row
            for row in rollouts
            if (status == "全部" or row["status"] == status)
            and (boundary == "全部" or row["boundary_status"] == boundary)
        }
        if not matches:
            st.info("没有符合状态筛选的轨迹。")
            return
        row = matches[st.selectbox("rollout_id", tuple(matches))]
        st.caption(f"{row['status']} · {row['boundary_status']} · {row['problem_id']}")
        st.markdown("**题目**")
        st.code(row["problem"], language=None, wrap_lines=True)
        for column, label, value in zip(
            st.columns(2),
            ("参考答案", "预测答案"),
            (row["answer"], row["predicted_answer"]),
            strict=True,
        ):
            column.markdown(f"**{label}**")
            column.code(value if value is not None else "—", language=None, wrap_lines=True)
        st.caption(
            f"think_span = {row['think_span']}　answer_span = {row['answer_span']}　"
            f"eos_index = {row['eos_index']}（从 0 起计，区间右端不含）"
        )
        st.markdown("**Completion**")
        st.code(row["text"], language=None, wrap_lines=True)


def _render_top20(summary, raw_rows, run):
    top = summary["top20"]
    colors = {name: SIGNAL_COLORS[name] for name in ("P_B", RESIDUALS[0])}
    with dashboard_section(f"Top-{top['k']} 漂移"):
        metrics = (
            ("Jaccard", _format(top["jaccard"])),
            ("交集数", top["intersection"]),
            ("交集符号翻转率", _format(top["intersection_sign_flip_rate"])),
            ("原始符号翻转率", _format(top["raw_top_sign_flip_rate"])),
        )
        for column, (label, value) in zip(st.columns(4), metrics, strict=True):
            column.metric(label, value)
        fractions = top["category_fractions"]
        render_vega_chart(
            [
                {"signal": signal, "category": category, "fraction": fractions[signal][category]}
                for signal in colors
                for category in CATEGORIES
            ],
            grouped_bar_chart_spec(
                x={"field": "category", "type": "nominal", "title": None, "sort": list(CATEGORIES)},
                y={
                    "field": "fraction",
                    "type": "quantitative",
                    "title": "类别占比",
                    "axis": {"format": "%"},
                    "scale": {"domain": [0, 1]},
                },
                series_field="signal",
                colors=colors,
                tooltip=[
                    {"field": "signal", "type": "nominal"},
                    {"field": "category", "type": "nominal"},
                    {"field": "fraction", "type": "quantitative", "format": ".1%"},
                ],
            ),
        )
        if not top["eligible_positions"]:
            st.caption("没有符合 Top-20 排名条件的词元。")

    with dashboard_section(f"Top-{top['k']} 词元"):
        if raw_rows:
            signal, category = st.columns(2)
            signal = signal.selectbox("signal", ("全部", *colors))
            category = category.selectbox("category", ("全部", *CATEGORIES))
            rows = [
                {
                    **row,
                    **{field: int(row[field]) for field in ("rank", "token_index", "token_id")},
                    "token_piece": repr(row["token_piece"]),
                    "P_B": float(row["P_B"]),
                    "P_B_oof_residual": float(row["P_B_oof_residual"]),
                    "sign_flip": row["sign_flip"] == "True",
                }
                for row in raw_rows
                if (signal == "全部" or row["signal"] == signal)
                and (category == "全部" or category in (row["category"], row["style_subtype"]))
            ]
            if rows:
                st.dataframe(rows, hide_index=True)
                _render_top_scatter(rows)
            else:
                st.info("当前筛选没有 Top-20 词元。")
        else:
            st.info("没有可用的 top_tokens.tsv 数据。")

    if summary["blind_task_anchors"] is not None:
        with dashboard_section("盲审 Task 锚点"):
            st.dataframe([summary["blind_task_anchors"]], hide_index=True)

    _render_rollouts(run)


def main(argv=None):
    root = parse_args(argv).input_root.expanduser().resolve()
    title = "Effort 与 PI 风格漂移诊断"
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    if st.sidebar.button("刷新最新磁盘数据"):
        _load_run.clear()
        _load_rollouts.clear()

    runs = _run_summaries(root)
    if not runs:
        st.info(f"未找到诊断运行。扫描路径 · {root}")
        return

    run = next(iter(runs))
    if len(runs) > 1:
        choices = {str(path.relative_to(root)): path for path in runs}
        run = choices[st.sidebar.selectbox("运行", tuple(choices))]
    summary = runs[run]
    signature = _dir_signature(run, ARTIFACTS[1:])
    if summary is None and not signature:
        st.info(f"未找到可读取的产物 · {run}")
        return
    try:
        artifacts = _load_run(run, signature)
        if summary is not None:
            artifacts["summary"] = summary
        _sidebar_metadata(run, artifacts, signature)
        view = st.sidebar.radio("看板视图", VIEWS)
        if view == VIEWS[0]:
            _render_overview(artifacts)
            if len(runs) > 1:
                _render_comparison(runs, root)
        elif summary is None:
            _incomplete_banner(artifacts)
            if view == VIEWS[3]:
                _render_rollouts(run)
        elif view == VIEWS[1]:
            _render_stratified(artifacts.get("stratified_metrics", ()))
        elif view == VIEWS[2]:
            _render_gopd(summary)
        else:
            _render_top20(summary, artifacts.get("top_tokens", ()), run)
    except (OSError, ValueError) as error:
        st.error(f"读取看板数据失败 · {error}")


if __name__ == "__main__":
    main()
