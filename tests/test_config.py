from pathlib import Path

import pytest
import yaml

from opd_math.cli import main
from opd_math.config import (
    EVAL_DATASET,
    STUDENT_MODEL,
    TRAIN_DATASET,
    is_local_dataset_path,
    load_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_all_example_configs_load():
    paths = sorted(CONFIGS.glob("*.yaml"))
    assert len(paths) == 8
    for path in paths:
        config = load_config(path)
        assert config.data.train_source == TRAIN_DATASET
        assert config.data.eval_source == EVAL_DATASET
        assert config.generation.top_k == 20

    assert (
        load_config(CONFIGS / "opd_qwen3_4b_lora.yaml").opd.teacher_name_or_path == "Qwen/Qwen3-8B"
    )
    assert (
        load_config(CONFIGS / "opd_qwen3_4b_full.yaml").opd.teacher_name_or_path == "Qwen/Qwen3-14B"
    )


def test_non_thinking_defaults_and_overrides(tmp_path):
    path = tmp_path / "eval.yaml"
    path.write_text("stage: eval\nmodel:\n  enable_thinking: false\n", encoding="utf-8")
    config = load_config(path, "eval", "finetuned/model", "custom_outputs")
    assert config.model.name_or_path == "finetuned/model"
    assert config.evaluation.output_dir == "custom_outputs"
    assert config.generation.temperature == 0.7
    assert config.generation.top_p == 0.8


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"data": {"unknown_field": "arbitrary"}}, "Unknown data fields"),
        ({"data": {"eval_source": "arbitrary"}}, "MATH-500"),
        ({"data": {"eval_source": TRAIN_DATASET}}, "MATH-500"),
        ({"data": {"train_source": EVAL_DATASET}}, "supported Hendrycks MATH source"),
        ({"model": {"enable_thinking": "true"}}, "model.enable_thinking"),
        ({"generation": {"top_p": 2}}, "generation.top_p"),
        ({"opd": {"teacher_name_or_path": STUDENT_MODEL}}, "distinct from the student"),
        ({"opd": {"teacher_name_or_path": ""}}, "distinct from the student"),
        ({"opd": {"backend": "unsupported"}}, "opd.backend"),
    ],
)
def test_config_rejects_invalid_contract(tmp_path, updates, message):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"stage": "opd", **updates}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize(
    ("train_source", "eval_source"),
    [
        ("train.PARQUET", "test.jsonl"),
        ("data/raw/DigitalLearningGmbH-MATH-lighteval", "data/benchmarks/math-500"),
        ("./training", "~/benchmarks/math-500"),
        ("/datasets/training", "../benchmarks/math-500"),
    ],
)
def test_config_accepts_local_dataset_sources(tmp_path, train_source, eval_source):
    path = tmp_path / "config.yaml"
    data = {"train_source": train_source, "eval_source": eval_source}
    path.write_text(yaml.safe_dump({"stage": "sft", "data": data}), encoding="utf-8")
    config = load_config(path)
    assert config.data.train_source == train_source
    assert config.data.eval_source == eval_source


def test_local_dataset_path_recognizes_existing_relative_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "snapshot").mkdir()
    assert is_local_dataset_path("snapshot")
    for source in (EVAL_DATASET, "arbitrary", "", "  ", None):
        assert not is_local_dataset_path(source)


@pytest.mark.parametrize("eval_source", [EVAL_DATASET, "data/benchmarks/math-500"])
def test_dry_run_skips_training_and_logs_data(tmp_path, capsys, monkeypatch, eval_source):
    def unexpected_run(*args):
        pytest.fail("dry-run entered training")

    monkeypatch.setattr("opd_math.cli._run_training", unexpected_run)
    config = tmp_path / "config.yaml"
    config.write_text(f"stage: opd\ndata:\n  eval_source: {eval_source}\n", encoding="utf-8")
    assert main(["opd", "--config", str(config), "--dry-run"]) == 0
    log = capsys.readouterr().out
    assert f"dataset={TRAIN_DATASET}" in log
    assert f"dedup_against={eval_source}:test" in log
    assert "elapsed_seconds=" in log


def test_eval_dry_run_logs_local_dataset(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("stage: eval\ndata:\n  eval_source: test.jsonl\n", encoding="utf-8")
    assert main(["eval", "--config", str(config), "--dry-run"]) == 0
    assert "dataset=test.jsonl" in capsys.readouterr().out
