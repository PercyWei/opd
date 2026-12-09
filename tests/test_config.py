from pathlib import Path

import pytest
import yaml

from opd_math.cli import main
from opd_math.config import EVAL_DATASET, STUDENT_MODEL, TRAIN_DATASET, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_all_example_configs_load():
    paths = sorted(CONFIGS.glob("*.yaml"))
    assert len(paths) == 8
    for path in paths:
        config = load_config(path)
        assert config.data.train_source == TRAIN_DATASET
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
        ({"data": {"eval_source": "arbitrary"}}, "Unknown data fields"),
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


def test_dry_run_skips_training_and_logs_data(capsys, monkeypatch):
    def unexpected_run(*args):
        pytest.fail("dry-run entered training")

    monkeypatch.setattr("opd_math.cli._run_training", unexpected_run)
    config = CONFIGS / "opd_qwen3_4b_lora.yaml"
    assert main(["opd", "--config", str(config), "--dry-run"]) == 0
    log = capsys.readouterr().out
    assert f"dataset={TRAIN_DATASET}" in log
    assert f"dedup_against={EVAL_DATASET}:test" in log
    assert "elapsed_seconds=" in log
