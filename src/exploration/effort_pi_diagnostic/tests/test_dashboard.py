import hashlib
import json
import os
import re
import shutil
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import jsonschema
import pytest
from streamlit.testing.v1 import AppTest

from exploration.dashboard_charts import (
    ci_forest_chart_spec,
    grouped_bar_chart_spec,
    line_chart_spec,
    reference_rule_layer,
    stamp_vega_spec,
)
from exploration.effort_pi_diagnostic.analyze import (
    CONTROL_CONDITIONS,
    CORE_CONDITIONS,
    DECISION_GATES,
    run_analyze,
)
from exploration.effort_pi_diagnostic.conditions import HIGH_EFFORT, LOW_EFFORT
from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    atomic_text,
    load_config,
    read_jsonl,
)
from exploration.effort_pi_diagnostic.dashboard import (
    _dir_signature,
    _discover_runs,
    _load_run,
    _read_tsv,
    parse_args,
)
from exploration.effort_pi_diagnostic.sample import run_sample
from exploration.effort_pi_diagnostic.score import run_score
from opd_math.utils.logging import StageLogger

EXPERIMENT = Path(__file__).resolve().parents[1]
VIEWS = (
    "总览与主判定",
    "分层效应与残差对比",
    "G-OPD 敏感度检查",
    "Top-20 漂移与轨迹检视",
)
LIGHTWEIGHT_ARTIFACTS = (
    "summary.json",
    "sample_manifest.json",
    "score_manifest.json",
    "stratified_metrics.tsv",
    "top_tokens.tsv",
)
COLORS = {"P_B": "#4477AA", "P_B_oof_residual": "#EE6677"}


class FixtureTokenizer:
    eos_token_id = 0
    all_special_ids = (eos_token_id,)

    def __init__(self):
        self.tokens = ["<|im_end|>"]
        self.ids = {self.tokens[0]: self.eos_token_id}

    def encode(self, text, **kwargs):
        pieces = re.findall(r"\?\n\n|</?think>|<\|[^<>]+\|>|[A-Za-z]+|.", text, re.DOTALL)
        for piece in pieces:
            if piece not in self.ids:
                self.ids[piece] = len(self.tokens)
                self.tokens.append(piece)
        return [self.ids[piece] for piece in pieces]

    def decode(self, ids, **kwargs):
        return "".join(self.tokens[token] for token in ids)

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n"
        return self.encode(text)


@pytest.fixture(scope="module")
def diagnostic_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("diagnostic") / "qwen3-4b"
    _produce_run(run)
    return run


def _produce_run(run, *, paired=True):
    anchors = run / "anchors.jsonl"
    config = load_config(EXPERIMENT / "config.example.yaml")
    config = replace(
        config,
        output_dir=run,
        sample=replace(config.sample, n_problems=6, max_new_tokens=64),
        score=replace(
            config.score,
            noise_repeats=1,
            conditions=config.score.conditions if paired else ("base",),
        ),
        analysis=replace(config.analysis, bootstrap_replicates=100, task_anchors_path=anchors),
    )
    tokenizer = FixtureTokenizer()

    class Sampler:
        def sample(self, prompts):
            outputs = []
            for index, prompt in enumerate(prompts):
                correct = re.search(r"Compute (\d)\+0", tokenizer.decode(prompt))[1]
                answer = "9" if index % 2 else correct
                text = "Wait?\n\nPerhaps 1 apples 2 therefore 3.</think>\n" + rf"\boxed{{{answer}}}"
                completion = tokenizer.encode(text)
                if paired:
                    completion.append(tokenizer.eos_token_id)
                outputs.append(
                    {
                        "prompt_token_ids": prompt,
                        "completion_token_ids": completion,
                        "finish_reason": "stop",
                    }
                )
            return outputs

    class Scorer:
        def score(self, prompts, completions):
            scores = []
            for prompt, completion in zip(prompts, completions, strict=True):
                text = tokenizer.decode(prompt)
                ref = re.search(r"Correct final answer: (\d)", text)
                correct = re.search(r"Compute (\d)\+0", text)[1]
                pi_weight = 1.0 if ref and ref[1] == correct else -0.3 if ref else 0.0
                effort_weight = 0.5 * ((LOW_EFFORT in text) - (HIGH_EFFORT in text))
                row = []
                for position, token in enumerate(completion):
                    effort = 0.09 * (position % 7 - 3)
                    amplitude = 1.2 if tokenizer.tokens[token] == "?\n\n" else 0.05
                    pi = effort + amplitude * (position % 4 - 1.5)
                    row.append(-3.0 + effort_weight * effort + pi_weight * pi)
                scores.append(row)
            return scores

    run_sample(
        config,
        tokenizer=tokenizer,
        sampler=Sampler(),
        rows=[
            {
                "problem": f"Compute {number}+0.",
                "solution": rf"Adding zero gives \boxed{{{number}}}.",
                "type": "Algebra",
                "level": "Level 1",
            }
            for number in range(1, 7)
        ],
        held_out=[],
    )
    first = read_jsonl(run / "rollouts.jsonl")[0]
    atomic_jsonl(anchors, [{"rollout_id": first["rollout_id"], "token_index": 4}])
    run_score(config, tokenizer=tokenizer, scorer=Scorer())
    return run_analyze(config, StageLogger(), atomic_json, atomic_text)


@pytest.fixture(scope="module")
def vega_lite_schema():
    return json.loads(
        files("altair.vegalite.v6.schema").joinpath("vega-lite-schema.json").read_text()
    )


def test_stamp_vega_spec_uses_content_addressed_dataset():
    rows = [{"series": "甲", "score": 2}]
    spec = {"mark": "point", "datasets": {"empty": []}, "usermeta": {"detail": "example"}}
    digest = hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    stamped = stamp_vega_spec(rows, spec)
    assert stamped == stamp_vega_spec([{"score": 2, "series": "甲"}], spec)
    assert stamped["data"] == {"name": f"ds_{digest[:16]}"}
    assert stamped["datasets"] == {"empty": [], f"ds_{digest[:16]}": rows}
    assert stamped["usermeta"] == {"detail": "example", "data_hash": digest[:16]}
    assert stamped["mark"] == "point"
    assert stamp_vega_spec([{"score": 3}], spec)["data"] != stamped["data"]
    assert "data" not in spec and spec["datasets"] == {"empty": []}


@pytest.mark.parametrize("axis", ["x", "y"])
def test_reference_rule_layer(axis):
    layer = reference_rule_layer(axis, 0.5, color="#123456", stroke_dash=(3, 2))
    assert layer["mark"] == {"type": "rule", "color": "#123456", "strokeDash": [3, 2]}
    assert layer["encoding"] == {axis: {"datum": 0.5, "type": "quantitative"}}


def _mark_type(layer):
    mark = layer["mark"]
    return mark if isinstance(mark, str) else mark["type"]


@pytest.mark.parametrize(
    ("make_spec", "mark", "x_type"),
    [(grouped_bar_chart_spec, "bar", "nominal"), (line_chart_spec, "line", "quantitative")],
)
def test_series_chart_specs(make_spec, mark, x_type, vega_lite_schema):
    tooltip = [{"field": "series", "type": "nominal"}]
    spec = make_spec(
        x={"field": "step", "type": x_type},
        y={"field": "score", "type": "quantitative"},
        series_field="series",
        colors=COLORS,
        tooltip=tooltip,
        y_references=(0, 0.5),
    )
    jsonschema.validate(stamp_vega_spec([], spec), vega_lite_schema)
    plot = next(layer for layer in spec["layer"] if _mark_type(layer) == mark)
    if mark == "bar":
        assert plot["encoding"]["xOffset"]["field"] == "series"
    assert plot["encoding"]["color"]["scale"] == {
        "domain": list(COLORS),
        "range": list(COLORS.values()),
    }
    assert plot["encoding"]["tooltip"] == tooltip
    assert "condition" in plot["encoding"]["opacity"]
    params = [*spec.get("params", []), *plot.get("params", [])]
    assert any(param.get("bind") == "legend" for param in params)
    assert any(param.get("select", {}).get("on") == "pointerover" for param in params)
    assert [
        layer["encoding"]["y"]["datum"] for layer in spec["layer"] if _mark_type(layer) == "rule"
    ] == [0, 0.5]


def test_ci_forest_chart_spec_draws_intervals_caps_and_estimates(vega_lite_schema):
    spec = ci_forest_chart_spec(
        y_field="criterion",
        estimate_field="estimate",
        low_field="low",
        high_field="high",
        status_field="status",
        status_colors={"pass": "#228833", "fail": "#CC3311"},
        x_title="95% CI",
        y_order=["style", "task"],
        x_references=(0.8, 1.0),
    )
    jsonschema.validate(stamp_vega_spec([], spec), vega_lite_schema)
    layers = spec["layer"]
    rules = [layer["encoding"] for layer in layers if _mark_type(layer) == "rule"]
    assert [rule["x"]["datum"] for rule in rules if "datum" in rule["x"]] == [0.8, 1.0]
    interval = next(rule for rule in rules if "x2" in rule)
    assert (interval["x"]["field"], interval["x2"]["field"]) == ("low", "high")
    caps = [layer["encoding"]["x"]["field"] for layer in layers if _mark_type(layer) == "tick"]
    assert caps == ["low", "high"]
    point = next(layer["encoding"] for layer in layers if _mark_type(layer) == "point")
    assert point["x"]["field"] == "estimate"
    assert point["y"]["sort"] == ["style", "task"]
    assert point["color"]["field"] == "status"


def test_parse_args_accepts_paths():
    assert parse_args([]).input_root == Path("outputs")
    assert parse_args(["--input-root", "run/summary.json"]).input_root == Path("run/summary.json")


def test_discover_runs(tmp_path):
    assert _discover_runs(tmp_path / "missing") == []
    assert _discover_runs(tmp_path) == []
    (tmp_path / "empty").mkdir()
    for name, artifact in (
        ("analyzed", "summary.json"),
        ("sampled", "sample_manifest.json"),
        ("scored", "score_manifest.json"),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / artifact).write_text("{}", encoding="utf-8")
    complete = tmp_path / "analyzed"
    assert _discover_runs(tmp_path) == [complete, tmp_path / "sampled", tmp_path / "scored"]
    assert _discover_runs(complete) == [complete]
    assert _discover_runs(complete / "summary.json") == [complete]
    assert _discover_runs(tmp_path / "summary.json") == []


def test_read_tsv_preserves_quoted_multiline_token_pieces(tmp_path):
    path = tmp_path / "top_tokens.tsv"
    path.write_bytes(b'signal\ttoken_piece\trank\r\nP_B\t"?\n\n"\t1\r\nP_B\t"x\t\r\ny"\t2\r\n')
    assert _read_tsv(path) == [
        {"signal": "P_B", "token_piece": "?\n\n", "rank": "1"},
        {"signal": "P_B", "token_piece": "x\t\r\ny", "rank": "2"},
    ]


def test_dir_signature_includes_artifact_size_and_mtime_ns(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text("{}", encoding="utf-8")
    stat = path.stat()
    present = _dir_signature(tmp_path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert _dir_signature(tmp_path) != present
    path.write_text("{ }", encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert _dir_signature(tmp_path) != present


def _copy_artifacts(source, dest, filenames=LIGHTWEIGHT_ARTIFACTS):
    dest.mkdir()
    for filename in filenames:
        shutil.copyfile(source / filename, dest / filename)
    return dest


def _launch_dashboard(path, root):
    import runpy
    import sys
    from unittest.mock import patch

    with patch.object(sys, "argv", [path, "--input-root", root]):
        runpy.run_path(path, run_name="__main__")


def _app(root):
    return AppTest.from_function(
        _launch_dashboard, args=(str(EXPERIMENT / "dashboard.py"), str(root)), default_timeout=15
    ).run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _select_view(at, view):
    _widget(at.sidebar.radio, "看板视图").set_value(view).run()
    assert not at.exception


def _table(at, *fields):
    return next(table.value for table in at.dataframe if set(fields) <= set(table.value.columns))


def _charts(at):
    return [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]


def test_load_and_render_incomplete_run(tmp_path, diagnostic_run):
    run = _copy_artifacts(
        diagnostic_run,
        tmp_path / "incomplete",
        ("sample_manifest.json", "score_manifest.json"),
    )
    snapshot = _load_run(run, _dir_signature(run))
    assert set(snapshot) == {"sample_manifest", "score_manifest"}
    assert snapshot["sample_manifest"]["rollout_count"] == 12
    assert "Qwen/Qwen3-4B" in snapshot["score_manifest"]["teachers"]
    at = _app(run)
    assert not at.exception
    assert any("分析尚未完成" in element.value for element in at.info)


def test_dashboard_all_views_and_rollout_filters(diagnostic_run):
    at = _app(diagnostic_run)
    assert not at.exception
    assert tuple(_widget(at.sidebar.radio, "看板视图").options) == VIEWS
    assert len(at.metric) == 4
    assert _widget(at.metric, "判定结果").value == "No-Go"
    assert any("No-Go" in banner.value for banner in at.error)
    criteria = _table(at, "指标", "点估计", "95% CI", "有效重抽", "通过条件", "状态")
    assert set(criteria["指标"]) == set(DECISION_GATES)
    coverage = _table(at, "条件", "scored", "missing_hint", "context_overflow")
    assert set(coverage["条件"]) == {*CORE_CONDITIONS, *CONTROL_CONDITIONS}
    assert set(_table(at, "条件", "atol", "repeats")["status"]) == {"passed"}
    assert len(_charts(at)) == 3

    _select_view(at, VIEWS[1])
    assert len(_charts(at)) == 4
    _widget(at.selectbox, "region").set_value("answer")
    _widget(at.selectbox, "outcome").set_value("incorrect")
    _widget(at.selectbox, "metric").set_value("mean_abs")
    _widget(at.multiselect, "信号").set_value(["P_B"]).run()
    assert not at.exception
    strata = _table(at, "region", "outcome", "signal", "mean_abs")
    assert set(strata["region"]) == {"answer"}
    assert set(strata["outcome"]) == {"incorrect"}
    assert set(strata["signal"]) == {"P_B"}

    _select_view(at, VIEWS[2])
    assert len(_charts(at)) == 2
    _widget(at.selectbox, "口径").set_value("eos_only")
    _widget(at.selectbox, "阈值").set_value("10ε")
    _widget(at.checkbox, "对数 y 轴").check().run()
    assert not at.exception
    sensitivity = _table(at, "低方差 Neutral 占比", "平均绝对 z-score", "放大倍数", "红灯状态")
    assert sensitivity["阈值"].tolist() == ["ε/10", "ε", "10ε"]
    assert any(
        layer.get("encoding", {}).get("y", {}).get("scale", {}).get("type") == "log"
        for spec in _charts(at)
        for layer in spec["layer"]
    )

    _select_view(at, VIEWS[3])
    assert len(at.metric) == 4
    assert len(_charts(at)) == 2
    assert any("盲审 Task 锚点" == header.value for header in at.subheader)
    _widget(at.selectbox, "signal").set_value("P_B")
    _widget(at.selectbox, "category").set_value("Style")
    _widget(at.selectbox, "轨迹状态").set_value("verified_wrong").run()
    assert not at.exception
    top = _table(at, "token_piece", "category", "signal")
    assert set(top["signal"]) == {"P_B"} and set(top["category"]) == {"Style"}
    assert any(r"?\n\n" in piece for piece in top["token_piece"])
    wrong = [
        row
        for row in read_jsonl(diagnostic_run / "rollouts.jsonl")
        if row["status"] == "verified_wrong"
    ]
    _widget(at.selectbox, "边界状态").set_value(wrong[0]["boundary_status"]).run()
    assert set(_widget(at.selectbox, "rollout_id").options) == {row["rollout_id"] for row in wrong}
    _widget(at.selectbox, "rollout_id").set_value(wrong[-1]["rollout_id"]).run()
    assert not at.exception
    assert {wrong[-1][field] for field in ("text", "problem", "answer", "predicted_answer")} <= {
        code.value for code in at.code
    }
    assert any(
        "think_span" in caption.value and "answer_span" in caption.value for caption in at.caption
    )


def test_dashboard_lightweight_copy_all_views(tmp_path, diagnostic_run):
    run = _copy_artifacts(diagnostic_run, tmp_path / "lightweight")
    at = _app(run / "summary.json")
    for view, count in zip(VIEWS, (3, 4, 2, 2), strict=True):
        _select_view(at, view)
        assert len(_charts(at)) == count
    assert any("rollouts.jsonl" in element.value for element in at.info)
    assert all(widget.label != "rollout_id" for widget in at.selectbox)


def test_dashboard_unpaired_run_without_eos(tmp_path):
    run = tmp_path / "unpaired"
    summary = _produce_run(run, paired=False)
    assert summary["counts"]["complete_six_conditions"] == 0
    assert summary["counts"]["effective_eos_rollouts"] == 0

    at = _app(run)
    assert not at.exception
    assert any("Partial" in banner.value for banner in at.warning)
    for view in VIEWS[1:]:
        _select_view(at, view)
        assert not at.error
        if view == VIEWS[2]:
            _widget(at.selectbox, "口径").set_value("eos_only").run()
            assert not at.exception and not at.error


@pytest.mark.parametrize(("verdict", "banner"), [("Go", "success"), ("Partial", "warning")])
def test_dashboard_verdict_banners(tmp_path, diagnostic_run, verdict, banner):
    run = _copy_artifacts(diagnostic_run, tmp_path / "verdict", ("summary.json",))
    path = run / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["decision"]["outcome"] = verdict
    atomic_json(path, summary)
    at = _app(path)
    assert not at.exception
    assert any(verdict in element.value for element in at.get(banner))


def test_dashboard_does_not_read_rollouts_for_other_views(tmp_path, diagnostic_run):
    run = _copy_artifacts(diagnostic_run, tmp_path / "lightweight")
    (run / "rollouts.jsonl").write_text("invalid JSONL", encoding="utf-8")
    at = _app(run)
    for view, count in zip(VIEWS[:3], (3, 4, 2), strict=True):
        _select_view(at, view)
        assert len(_charts(at)) == count


def test_dashboard_multi_run_comparison_and_refresh(tmp_path, diagnostic_run):
    first = _copy_artifacts(diagnostic_run, tmp_path / "run-a")
    second = _copy_artifacts(diagnostic_run, tmp_path / "run-b")
    unrelated = tmp_path / "math500-eval"
    unrelated.mkdir()
    atomic_json(unrelated / "summary.json", {"accuracy": 0.9, "samples": 500})
    atomic_json(tmp_path / "summary.json", {"accuracy": 0.8, "samples": 500})
    summary_path = second / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    data["teacher"] = "test/second-teacher"
    atomic_json(summary_path, data)
    at = _app(tmp_path)
    assert not at.exception
    assert any(header.value == "多运行对比" for header in at.subheader)
    assert set(_widget(at.sidebar.selectbox, "运行").options) == {first.name, second.name}
    comparison = _table(at, "运行", "教师模型", "配对轨迹")
    assert comparison.set_index("运行")["教师模型"].to_dict() == {
        first.name: "Qwen/Qwen3-4B",
        second.name: data["teacher"],
    }
    _widget(at.sidebar.selectbox, "运行").select(second.name).run()
    assert not at.exception
    assert any(data["teacher"] in caption.value for caption in at.sidebar.caption)

    before = _dir_signature(second)
    data["teacher"] = "test/changed-teacher"
    atomic_json(summary_path, data)
    assert _dir_signature(second) != before
    _widget(at.sidebar.button, "刷新最新磁盘数据").click().run()
    assert not at.exception
    assert any(data["teacher"] in caption.value for caption in at.sidebar.caption)


def test_dashboard_empty_directory(tmp_path):
    at = _app(tmp_path)
    assert not at.exception
    assert any("未找到" in element.value for element in at.info)
