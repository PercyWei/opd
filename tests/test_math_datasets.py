import json

import datasets
import pytest

from opd_math.config import EVAL_DATASET, HENDRYCKS_DATASET, TRAIN_DATASET
from opd_math.data import math_datasets
from opd_math.utils.logging import StageLogger


def test_deduplication_uses_normalized_problem_and_exclusive_counts():
    training = [
        {"problem": problem} for problem in ("Ｆoo\nbar", "foo bar", "  Ｂ  c", "B\tc", "d")
    ]
    kept, counts = math_datasets.deduplicate_training_rows(training, [{"problem": " FOO   BAR "}])
    assert kept == [training[2], training[4]]
    assert counts == {
        "raw": 5,
        "held_out_duplicates": 2,
        "internal_duplicates": 1,
        "dedup_removed": 3,
        "dedup_remaining": 2,
    }


def test_remote_dataset_calls_never_load_training_test_split(monkeypatch):
    calls = []

    def fake_load_dataset(source, name=None, split=None):
        calls.append((source, name, split))
        if source == EVAL_DATASET:
            return [{"problem": f"MATH-500 row {i}"} for i in range(500)]
        return datasets.Dataset.from_list([{"problem": name}])

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    assert math_datasets._load_training_rows(TRAIN_DATASET)[0]["problem"] == "default"
    assert len(math_datasets._load_training_rows(HENDRYCKS_DATASET)) == 7
    assert len(math_datasets.load_math500()) == 500
    assert calls == [
        (TRAIN_DATASET, "default", "train"),
        *((HENDRYCKS_DATASET, subject, "train") for subject in math_datasets.MATH_SUBJECTS),
        (EVAL_DATASET, None, "test"),
    ]


@pytest.mark.parametrize("suffix", ["json", "jsonl", "parquet"])
def test_local_sources_use_same_held_out_filter(suffix, tmp_path, monkeypatch, capsys):
    source = tmp_path / f"train.{suffix}"
    rows = [
        {"problem": " leAk ", "solution": r"\boxed{0}"},
        {"problem": "Train", "solution": r"Derivation. \boxed{1}"},
        {"problem": "train ", "solution": r"\boxed{1}"},
        {"problem": "No box", "solution": "Unscorable for GRPO."},
    ]
    if suffix == "parquet":
        datasets.Dataset.from_list(rows).to_parquet(source)
    elif suffix == "json":
        source.write_text(json.dumps(rows), encoding="utf-8")
    else:
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(math_datasets, "load_math500", lambda: [{"problem": "Leak"}])

    logger = StageLogger()
    sft = math_datasets.load_training_dataset(str(source), "sft", logger)
    grpo = math_datasets.load_training_dataset(str(source), "grpo", logger)
    opd = math_datasets.load_training_dataset(str(source), "opd", logger)
    assert len(sft) == len(opd) == 2
    assert sft[0]["messages"][-1]["content"] == rows[1]["solution"]
    assert len(grpo) == 1
    assert grpo[0]["answer"] == "1"
    assert grpo[0]["prompt"] == opd[0]["prompt"] == sft[0]["messages"][:-1]
    assert opd.column_names == ["prompt"]
    assert "raw=4 held_out_duplicates=1 internal_duplicates=1" in capsys.readouterr().out
