import json
from pathlib import Path
from tempfile import TemporaryDirectory

from opd_math.config import EVAL_DATASET
from opd_math.data.math_datasets import EVAL_SPLIT, load_math500
from opd_math.data.prompts import PROMPT_INSTRUCTION, build_prompt
from opd_math.rewards.math_verifier import extract_final_answer, has_answer_format, verify_answer
from opd_math.utils.peft_utils import is_adapter_checkpoint


def _evaluate_samples(rows, outputs, num_samples: int):
    for row, output in zip(rows, outputs, strict=True):
        completions = sorted(output.outputs, key=lambda completion: completion.index)
        if [completion.index for completion in completions] != list(range(num_samples)):
            raise ValueError(f"vLLM returned unexpected sample indices for {row['unique_id']}")
        samples = []
        for completion in completions:
            answer = extract_final_answer(completion.text)
            samples.append(
                {
                    "completion": completion.text,
                    "prediction": answer,
                    "correct": verify_answer(answer, row["answer"]),
                    "format_ok": has_answer_format(completion.text),
                    "finish_reason": completion.finish_reason,
                }
            )
        yield {
            "id": row["unique_id"],
            "problem": row["problem"],
            "answer": row["answer"],
            "subject": row["subject"],
            "level": row["level"],
            "samples": samples,
        }


def _summarize(predictions, num_samples: int) -> dict:
    problems = len(predictions)
    correct_counts = [sum(sample["correct"] for sample in row["samples"]) for row in predictions]
    samples = problems * num_samples
    return {
        "problems": problems,
        "samples": samples,
        "correct": sum(correct_counts),
        "accuracy": sum(correct_counts) / samples,
        "pass_at_n": sum(count > 0 for count in correct_counts) / problems,
        "format_rate": sum(sample["format_ok"] for row in predictions for sample in row["samples"])
        / samples,
    }


def run_eval(config, logger) -> dict:
    model = config.model
    evaluation = config.evaluation
    generation = config.generation
    eval_source = config.data.eval_source
    output_dir = Path(evaluation.output_dir).expanduser()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"evaluation output directory must be empty: {output_dir}")

    with logger.stage("Load evaluation problems", dataset=eval_source, split=EVAL_SPLIT):
        rows = load_math500() if eval_source == EVAL_DATASET else load_math500(eval_source)
        ids = set()
        for row in rows:
            if any(
                not isinstance(row[key], str) or not row[key].strip()
                for key in ("unique_id", "problem", "answer")
            ):
                raise ValueError(
                    "MATH-500 rows require nonempty 'unique_id', 'problem' and 'answer' fields"
                )
            if row["unique_id"] in ids:
                raise ValueError(f"MATH-500 contains duplicate unique_id: {row['unique_id']}")
            ids.add(row["unique_id"])

    with logger.stage("Initialize vLLM", model=model.name_or_path, output=output_dir):
        if is_adapter_checkpoint(model.name_or_path):
            raise ValueError(
                "merge the LoRA adapter with opd-math merge-lora before running vLLM evaluation"
            )

        from vllm import LLM, SamplingParams

        dtype = "bfloat16" if config.training.bf16 else "float16"
        engine = LLM(
            model=model.name_or_path,
            dtype=dtype,
            tensor_parallel_size=evaluation.tensor_parallel_size,
            gpu_memory_utilization=evaluation.gpu_memory_utilization,
            max_model_len=evaluation.max_model_length,
            seed=config.training.seed,
            use_tqdm_on_load=False,
        )
        sampling = {
            "n": evaluation.num_samples,
            "temperature": generation.temperature,
            "top_p": generation.top_p,
            "top_k": generation.top_k,
            "max_tokens": generation.max_completion_length,
            "seed": config.training.seed,
        }
        sampling_params = SamplingParams(**sampling)

    with logger.stage(
        "Generate completions", problems=len(rows), samples=len(rows) * evaluation.num_samples
    ):
        outputs = engine.chat(
            [build_prompt(row["problem"]) for row in rows],
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": model.enable_thinking},
            use_tqdm=False,
        )

    with logger.stage("Grade completions"):
        predictions = list(_evaluate_samples(rows, outputs, evaluation.num_samples))
        summary = {
            "model": model.name_or_path,
            "protocol": {
                "dataset": EVAL_DATASET,
                "split": EVAL_SPLIT,
                "instruction": PROMPT_INSTRUCTION,
                "enable_thinking": model.enable_thinking,
                "dtype": dtype,
                "max_model_length": evaluation.max_model_length,
                "sampling": sampling,
            },
            **_summarize(predictions, evaluation.num_samples),
        }

    with logger.stage("Save evaluation results", output=output_dir):
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
            staging = Path(temporary)
            with (staging / "predictions.jsonl").open("w", encoding="utf-8") as file:
                for row in predictions:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            (staging / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(output_dir)
    logger.info(
        "MATH-500 results",
        problems=summary["problems"],
        samples=summary["samples"],
        accuracy=summary["accuracy"],
    )
    return summary
