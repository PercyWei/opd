"""探索性分析看板共用的 Vega-Lite 图表。"""

import hashlib
import json
from collections.abc import Sequence
from contextlib import contextmanager

import streamlit as st


def stamp_vega_spec(data, spec) -> dict:
    """用数据内容命名数据集，区分规格相同、数据不同的图表。"""
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    name = f"ds_{digest}"
    return {
        **spec,
        "data": {"name": name},
        "datasets": {**spec.get("datasets", {}), name: data},
        "usermeta": {**spec.get("usermeta", {}), "data_hash": digest},
    }


def render_vega_chart(data, spec) -> None:
    st.vega_lite_chart(stamp_vega_spec(data, spec), width="stretch")


@contextmanager
def dashboard_section(title: str | None = None, *, caption: str | None = None):
    with st.container(border=True):
        if title:
            st.subheader(title)
        if caption:
            st.caption(caption)
        yield


def reference_rule_layer(
    axis: str,
    value: float | int,
    *,
    color: str = "#888888",
    stroke_dash: Sequence[int] = (4, 4),
) -> dict:
    return {
        "data": {"values": [{}]},
        "mark": {"type": "rule", "strokeDash": list(stroke_dash), "color": color},
        "encoding": {axis: {"datum": value, "type": "quantitative"}},
    }


def _series_color(field, colors):
    return {
        "field": field,
        "type": "nominal",
        "scale": {"domain": list(colors), "range": list(colors.values())},
        "legend": {"title": None, "orient": "top", "columns": 2, "labelLimit": 220},
    }


def _series_chart_spec(mark, encoding, series_field, colors, tooltip, height, y_references):
    encoding = {
        **encoding,
        "color": _series_color(series_field, colors),
        "opacity": {
            "condition": {
                "test": {"and": [{"param": "series_legend"}, {"param": "series_hover"}]},
                "value": 1,
            },
            "value": 0.2,
        },
    }
    if tooltip is not None:
        encoding["tooltip"] = tooltip
    layer = {
        "mark": mark,
        "params": [
            {
                "name": "series_legend",
                "select": {"type": "point", "fields": [series_field]},
                "bind": "legend",
            },
            {
                "name": "series_hover",
                "select": {
                    "type": "point",
                    "fields": [series_field],
                    "on": "pointerover",
                    "clear": "pointerout",
                    "toggle": False,
                },
            },
        ],
        "encoding": encoding,
    }
    return {
        "height": height,
        "layer": [*(reference_rule_layer("y", value) for value in y_references), layer],
        "config": {"view": {"stroke": None}},
    }


def grouped_bar_chart_spec(
    *, x, y, series_field, colors, tooltip=None, height=280, y_references=()
) -> dict:
    """生成带图例选择和图内悬停高亮的分组柱状图。"""
    x_offset = {
        "field": series_field,
        "type": "nominal",
        "sort": list(colors),
        "scale": {"paddingInner": 0.15, "paddingOuter": 0.075},
    }
    spec = _series_chart_spec(
        {"type": "bar"},
        {"x": x, "y": {"stack": None, **y}, "xOffset": x_offset},
        series_field,
        colors,
        tooltip,
        height,
        y_references,
    )
    spec["config"]["bar"] = {"discreteBandSize": {"band": 1}}
    return spec


def ci_forest_chart_spec(
    *,
    y_field,
    estimate_field,
    low_field,
    high_field,
    status_field,
    status_colors,
    x_title,
    y_order=None,
    x_references=(),
    tooltip=None,
    height=260,
) -> dict:
    """生成带置信区间端点和判定状态的水平森林图。"""
    y = {"field": y_field, "type": "nominal", "title": None}
    if y_order is not None:
        y["sort"] = list(y_order)
    color = _series_color(status_field, status_colors)
    layers = [reference_rule_layer("x", value) for value in x_references]
    for mark, field in (
        ({"type": "rule", "strokeWidth": 2}, low_field),
        ({"type": "tick", "orient": "vertical", "size": 12}, low_field),
        ({"type": "tick", "orient": "vertical", "size": 12}, high_field),
        ({"type": "point", "filled": True, "size": 70}, estimate_field),
    ):
        encoding = {
            "x": {
                "field": field,
                "type": "quantitative",
                "title": x_title,
                "scale": {"zero": False},
            },
            "y": y,
            "color": color,
        }
        if mark["type"] == "rule":
            encoding["x2"] = {"field": high_field}
        if tooltip is not None:
            encoding["tooltip"] = tooltip
        layers.append({"mark": mark, "encoding": encoding})
    return {"height": height, "layer": layers, "config": {"view": {"stroke": None}}}


def line_chart_spec(
    *, x, y, series_field, colors, tooltip=None, height=260, y_references=()
) -> dict:
    """生成带图例选择和图内悬停高亮的折线图。"""
    return _series_chart_spec(
        {"type": "line", "point": True, "strokeWidth": 2},
        {"x": x, "y": y},
        series_field,
        colors,
        tooltip,
        height,
        y_references,
    )
