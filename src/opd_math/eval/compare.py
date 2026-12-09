import json
from pathlib import Path
from tempfile import TemporaryDirectory

from opd_math.config import EVAL_DATASET
from opd_math.data.math_datasets import EVAL_SIZE, EVAL_SPLIT


def _read_predictions(path: Path, expected_samples: int) -> dict:
    predictions = {}
    with (path / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            problem_id = row["id"]
            samples = row["samples"]
            if problem_id in predictions:
                raise ValueError(f"{path}: duplicate problem ID {problem_id}")
            if len(samples) != expected_samples:
                raise ValueError(f"{path}: expected {expected_samples} samples for {problem_id}")
            predictions[problem_id] = (
                row["problem"],
                row["answer"],
                sum(sample["correct"] for sample in samples),
            )
    return predictions


def run_compare(left, right, output_dir, logger) -> dict:
    left, right, output_dir = (Path(path).expanduser() for path in (left, right, output_dir))
    with logger.stage("Load MATH-500 evaluation results", left=left, right=right):
        left_summary = json.loads((left / "summary.json").read_text(encoding="utf-8"))
        right_summary = json.loads((right / "summary.json").read_text(encoding="utf-8"))
        protocol = left_summary["protocol"]
        if protocol != right_summary["protocol"]:
            raise ValueError(
                "evaluation protocols differ; use the same dataset, prompt and sampling settings"
            )
        if (protocol["dataset"], protocol["split"]) != (EVAL_DATASET, EVAL_SPLIT):
            raise ValueError(f"expected evaluation on {EVAL_DATASET}/{EVAL_SPLIT}")
        num_samples = protocol["sampling"]["n"]
        left_rows = _read_predictions(left, num_samples)
        right_rows = _read_predictions(right, num_samples)
    with logger.stage("Compare paired MATH-500 problems", problems=len(left_rows)):
        if len(left_rows) != EVAL_SIZE or left_rows.keys() != right_rows.keys():
            raise ValueError(f"comparison requires {EVAL_SIZE} matching MATH-500 problem IDs")
        left_counts, right_counts = [], []
        for problem_id, (left_problem, left_answer, left_correct) in left_rows.items():
            right_problem, right_answer, right_correct = right_rows[problem_id]
            if (left_problem, left_answer) != (right_problem, right_answer):
                raise ValueError(f"problem or reference answer differs for {problem_id}")
            left_counts.append(left_correct)
            right_counts.append(right_correct)

        sample_count = len(left_rows) * num_samples
        left_wins = sum(a > b for a, b in zip(left_counts, right_counts, strict=True))
        right_wins = sum(a < b for a, b in zip(left_counts, right_counts, strict=True))
        result = {
            "protocol": protocol,
            "left": {
                "path": str(left),
                "model": left_summary["model"],
                "accuracy": sum(left_counts) / sample_count,
            },
            "right": {
                "path": str(right),
                "model": right_summary["model"],
                "accuracy": sum(right_counts) / sample_count,
            },
            "problems": len(left_rows),
            "samples_per_model": sample_count,
            "accuracy_delta_right_minus_left": (sum(right_counts) - sum(left_counts))
            / sample_count,
            "left_wins": left_wins,
            "right_wins": right_wins,
            "ties": len(left_rows) - left_wins - right_wins,
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "comparison.json"
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary) / path.name
        staging.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staging.replace(path)
    logger.info(
        "Comparison results",
        output=path,
        problems=result["problems"],
        delta=result["accuracy_delta_right_minus_left"],
    )
    return result
