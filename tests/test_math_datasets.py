import json

import datasets
import pytest

from opd_math.config import EVAL_DATASET, HENDRYCKS_DATASET, TRAIN_DATASET
from opd_math.data import math_datasets
from opd_math.utils.logging import StageLogger


@pytest.fixture
def local_dataset_calls(monkeypatch):
    calls = []
    load_dataset = datasets.load_dataset

    def load_local(builder, data_files, split):
        assert builder in {"json", "parquet"}
        calls.append((builder, data_files, split))
        return load_dataset(builder, data_files=data_files, split=split)

    monkeypatch.setattr(datasets, "load_dataset", load_local)
    return calls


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


def test_load_training_rows_from_local_hf_snapshot(tmp_path, local_dataset_calls):
    shard = tmp_path / "data" / "train-00000-of-00001.parquet"
    shard.parent.mkdir()
    rows = [{"problem": "Local training problem", "solution": "Local solution"}]
    datasets.Dataset.from_list(rows).to_parquet(shard)

    assert list(math_datasets._load_training_rows(str(tmp_path))) == rows
    assert local_dataset_calls == [("parquet", {"train": [str(shard)]}, "train")]


def test_load_math500_from_local_file_and_symlinked_directory(
    tmp_path, monkeypatch, local_dataset_calls
):
    source = tmp_path / "raw" / "HuggingFaceH4-MATH-500" / "test.jsonl"
    source.parent.mkdir(parents=True)
    rows = [{"problem": "Held out", "answer": "1"}]
    datasets.Dataset.from_list(rows).to_json(source)
    benchmark = tmp_path / "benchmarks" / "math-500"
    benchmark.mkdir(parents=True)
    symlink = benchmark / "test.jsonl"
    symlink.symlink_to("../../raw/HuggingFaceH4-MATH-500/test.jsonl")
    monkeypatch.setattr(math_datasets, "EVAL_SIZE", len(rows))

    assert list(math_datasets.load_math500(str(source))) == rows
    assert list(math_datasets.load_math500(str(benchmark))) == rows
    assert local_dataset_calls == [
        ("json", {"test": [str(source)]}, "test"),
        ("json", {"test": [str(symlink)]}, "test"),
    ]

    monkeypatch.setattr(math_datasets, "EVAL_SIZE", 500)
    with pytest.raises(ValueError, match="expected 500 rows, found 1"):
        math_datasets.load_math500(str(benchmark))


def test_local_training_deduplicates_against_local_math500(
    tmp_path, monkeypatch, capsys, local_dataset_calls
):
    train = tmp_path / "train.jsonl"
    held_out = tmp_path / "test.jsonl"
    datasets.Dataset.from_list(
        [
            {"problem": " LEAK ", "solution": "Excluded problem."},
            {"problem": "Keep", "solution": "Kept solution."},
        ]
    ).to_json(train)
    datasets.Dataset.from_list([{"problem": "leak"}]).to_json(held_out)
    monkeypatch.setattr(math_datasets, "EVAL_SIZE", 1)

    result = math_datasets.load_training_dataset(
        str(train), "sft", StageLogger(), eval_source=str(held_out)
    )

    assert len(result) == 1
    assert result[0]["messages"][-1]["content"] == "Kept solution."
    assert local_dataset_calls == [
        ("json", {"train": [str(train)]}, "train"),
        ("json", {"test": [str(held_out)]}, "test"),
    ]
    log = capsys.readouterr().out
    assert f"held_out={held_out}" in log
    assert "raw=2 held_out_duplicates=1 internal_duplicates=0" in log


@pytest.mark.parametrize(
    ("split", "groups"),
    [
        (
            "train",
            [
                ("parquet", ["data/train-1.parquet", "data/train-2.parquet"]),
                ("parquet", ["train-1.parquet", "train-2.parquet"]),
                ("json", ["train.jsonl"]),
                ("json", ["train.json"]),
                ("json", ["train-1.jsonl", "train-2.jsonl"]),
            ],
        ),
        (
            "test",
            [
                ("json", ["test.jsonl"]),
                ("json", ["test.json"]),
                ("parquet", ["data/test-1.parquet", "data/test-2.parquet"]),
                ("parquet", ["test-1.parquet", "test-2.parquet"]),
                ("json", ["test-1.jsonl", "test-2.jsonl"]),
            ],
        ),
    ],
)
def test_resolve_local_dataset_directory_prioritizes_and_sorts_files(tmp_path, split, groups):
    (tmp_path / "data").mkdir()
    for _, names in reversed(groups):
        for name in reversed(names):
            (tmp_path / name).touch()

    for builder, names in groups:
        paths = [tmp_path / name for name in names]
        assert math_datasets._resolve_local_dataset_files(str(tmp_path), split) == (
            builder,
            [str(path) for path in paths],
        )
        for path in paths:
            path.unlink()

    with pytest.raises(FileNotFoundError, match=f"no {split} dataset files found under"):
        math_datasets._resolve_local_dataset_files(str(tmp_path), split)


def test_resolve_local_dataset_file_errors(tmp_path):
    unsupported = tmp_path / "train.csv"
    unsupported.touch()
    with pytest.raises(ValueError):
        math_datasets._resolve_local_dataset_files(str(unsupported), "train")
    with pytest.raises(ValueError):
        math_datasets._resolve_local_dataset_files("arbitrary", "train")
    with pytest.raises(FileNotFoundError):
        math_datasets._resolve_local_dataset_files(str(tmp_path / "missing.jsonl"), "train")
