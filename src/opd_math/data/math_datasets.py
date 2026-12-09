import unicodedata
from pathlib import Path

from opd_math.config import (
    EVAL_DATASET,
    HENDRYCKS_DATASET,
    TRAIN_DATASET,
    TRAIN_STAGES,
    is_local_dataset_path,
)
from opd_math.data.prompts import build_prompt
from opd_math.rewards.math_verifier import extract_boxed_answer

TRAIN_SPLIT = "train"
EVAL_SPLIT = "test"
EVAL_SIZE = 500
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
_FILE_BUILDERS = {".json": "json", ".jsonl": "json", ".parquet": "parquet"}


def normalize_problem(problem: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", problem).casefold().split())


def _problem_key(row, location: str) -> str:
    problem = row.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(f"{location}: expected a nonempty string in 'problem'")
    return normalize_problem(problem)


def deduplicate_training_rows(training_rows, held_out_rows):
    held_out = {
        _problem_key(row, f"MATH-500 row {index}") for index, row in enumerate(held_out_rows)
    }
    seen = set()
    kept = []
    held_out_duplicates = 0
    internal_duplicates = 0
    for index, row in enumerate(training_rows):
        key = _problem_key(row, f"training row {index}")
        if key in held_out:
            held_out_duplicates += 1
        elif key in seen:
            internal_duplicates += 1
        else:
            seen.add(key)
            kept.append(row)
    return kept, {
        "raw": len(kept) + held_out_duplicates + internal_duplicates,
        "held_out_duplicates": held_out_duplicates,
        "internal_duplicates": internal_duplicates,
        "dedup_removed": held_out_duplicates + internal_duplicates,
        "dedup_remaining": len(kept),
    }


def _resolve_local_dataset_files(source: str, split: str) -> tuple[str, list[str]]:
    path = Path(source).expanduser()
    if path.is_file():
        builder = _FILE_BUILDERS.get(path.suffix.lower())
        if builder is None:
            raise ValueError(f"unsupported dataset file format: {path}")
        return builder, [str(path)]
    if path.is_dir():
        patterns = {
            TRAIN_SPLIT: (
                "data/train*.parquet",
                "train*.parquet",
                "train.jsonl",
                "train.json",
                "train*.jsonl",
            ),
            EVAL_SPLIT: (
                "test.jsonl",
                "test.json",
                "data/test*.parquet",
                "test*.parquet",
                "test*.jsonl",
            ),
        }
        for pattern in patterns.get(split, ()):
            if "*" in pattern:
                matched = sorted(path.glob(pattern))
            else:
                file = path / pattern
                matched = [file] if file.is_file() else []
            if matched:
                return _FILE_BUILDERS[Path(pattern).suffix], [str(file) for file in matched]
        raise FileNotFoundError(f"no {split} dataset files found under {path}")
    if is_local_dataset_path(source):
        raise FileNotFoundError(path)
    raise ValueError(
        f"dataset source must be a local JSON/JSONL/Parquet file or directory: {source}"
    )


def load_math500(source: str = EVAL_DATASET):
    from datasets import disable_progress_bars, load_dataset

    disable_progress_bars()
    if source == EVAL_DATASET:
        dataset = load_dataset(EVAL_DATASET, split=EVAL_SPLIT)
    else:
        builder, files = _resolve_local_dataset_files(source, EVAL_SPLIT)
        dataset = load_dataset(builder, data_files={EVAL_SPLIT: files}, split=EVAL_SPLIT)
    if len(dataset) != EVAL_SIZE:
        raise ValueError(
            f"{EVAL_DATASET}/{EVAL_SPLIT}: expected {EVAL_SIZE} rows, found {len(dataset)}"
        )
    return dataset


def _load_training_rows(source: str):
    from datasets import concatenate_datasets, disable_progress_bars, load_dataset

    disable_progress_bars()
    if source == TRAIN_DATASET:
        return load_dataset(source, name="default", split=TRAIN_SPLIT)
    if source == HENDRYCKS_DATASET:
        return concatenate_datasets(
            [load_dataset(source, name=subject, split=TRAIN_SPLIT) for subject in MATH_SUBJECTS]
        )
    builder, files = _resolve_local_dataset_files(source, TRAIN_SPLIT)
    return load_dataset(builder, data_files={TRAIN_SPLIT: files}, split=TRAIN_SPLIT)


def load_training_dataset(source: str, stage: str, logger, eval_source: str = EVAL_DATASET):
    from datasets import Dataset

    if stage not in TRAIN_STAGES:
        raise ValueError(f"unknown training stage: {stage}")
    with logger.stage(
        "Load training and held-out problems",
        source=source,
        split=TRAIN_SPLIT,
        held_out=eval_source,
        held_out_split=EVAL_SPLIT,
    ):
        training_rows = _load_training_rows(source)
        held_out_rows = load_math500() if eval_source == EVAL_DATASET else load_math500(eval_source)
    with logger.stage("Deduplicate and prepare training rows", stage_name=stage):
        rows, counts = deduplicate_training_rows(training_rows, held_out_rows)
        prepared = []
        missing_answers = 0
        for index, row in enumerate(rows):
            prompt = build_prompt(row["problem"])
            if stage == "sft":
                solution = row.get("solution")
                if not isinstance(solution, str) or not solution.strip():
                    raise ValueError(
                        f"deduplicated training row {index}: expected a nonempty 'solution' for SFT"
                    )
                prepared.append(
                    {"messages": [*prompt, {"role": "assistant", "content": solution.strip()}]}
                )
            elif stage == "grpo":
                answer = row.get("answer")
                if answer is not None and not isinstance(answer, str):
                    raise ValueError(
                        f"deduplicated training row {index}: 'answer' must be a string"
                    )
                answer = (answer or "").strip() or extract_boxed_answer(row.get("solution") or "")
                if answer:
                    prepared.append({"prompt": prompt, "answer": answer})
                else:
                    missing_answers += 1
            else:
                prepared.append({"prompt": prompt})
        logger.info("Training rows", **counts, missing_answers=missing_answers, final=len(prepared))
        if not prepared:
            raise ValueError("no usable training rows remain")
        return Dataset.from_list(prepared)
