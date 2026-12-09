"""Command line entry points. Import training engines only in their commands."""

import argparse
import os

import yaml

from opd_math.config import STAGES, TRAIN_STAGES, load_config
from opd_math.utils.logging import StageLogger


def _run_training(command, config, logger):
    from opd_math.data.math_datasets import load_training_dataset

    dataset = load_training_dataset(
        config.data.train_source, command, logger, eval_source=config.data.eval_source
    )
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    if command == "sft":
        from opd_math.trainers.sft import train_sft

        return train_sft(config, dataset, logger)
    if command == "grpo":
        from opd_math.trainers.grpo import train_grpo

        return train_grpo(config, dataset, logger)

    from opd_math.trainers.opd import train_opd

    return train_opd(config, dataset, logger)


def _run_configured(args, logger):
    config = load_config(args.config, args.command, args.model, args.output_dir)
    is_training = args.command in TRAIN_STAGES
    fields = {
        "config": args.config,
        "model": config.model.name_or_path,
        "enable_thinking": config.model.enable_thinking,
        "dry_run": args.dry_run,
    }
    if is_training:
        fields.update(
            dataset=config.data.train_source,
            split="train",
            dedup_against=f"{config.data.eval_source}:test",
            output_dir=config.training.output_dir,
            peft=config.peft.enabled,
            epochs=config.training.num_train_epochs,
        )
        if args.command != "sft":
            fields.update(use_vllm=config.vllm.use_vllm, vllm_mode=config.vllm.vllm_mode)
        if args.command == "opd":
            fields.update(teacher=config.opd.teacher_name_or_path, backend=config.opd.backend)
    else:
        fields.update(
            dataset=config.data.eval_source,
            split="test",
            output_dir=config.evaluation.output_dir,
            samples_per_problem=config.evaluation.num_samples,
        )

    with logger.stage(args.command, **fields):
        if args.dry_run:
            return
        if is_training:
            model_path = _run_training(args.command, config, logger)
            logger.info("Model saved", model=model_path)
        else:
            from opd_math.eval.math500_eval import run_eval

            run_eval(config, logger)


def _run_compare(args, logger):
    with logger.stage(
        "compare",
        left=args.left,
        right=args.right,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    ):
        if not args.dry_run:
            from opd_math.eval.compare import run_compare

            run_compare(args.left, args.right, args.output_dir, logger)


def _run_merge(args, logger):
    with logger.stage(
        "merge-lora",
        adapter=args.adapter,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    ):
        if not args.dry_run:
            from opd_math.utils.peft_utils import merge_lora

            merge_lora(args.adapter, args.output_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="opd-math", description="Train and compare Qwen3 models on held-out MATH-500."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "sft": "Supervised fine-tuning on Hendrycks MATH train",
        "grpo": "GRPO with answer accuracy and format rewards",
        "opd": "Independent reverse-KL on-policy distillation",
        "eval": "Evaluate on the MATH-500 test split",
    }
    for command in STAGES:
        sub = commands.add_parser(command, help=descriptions[command])
        sub.add_argument("--config", required=True, help="Stage configuration YAML")
        sub.add_argument("--model", help="Override the model name or checkpoint path")
        sub.add_argument("--output-dir", help="Override the stage output directory")
        sub.set_defaults(run=_run_configured)
    compare = commands.add_parser("compare", help="Compare paired MATH-500 evaluations")
    compare.add_argument("--left", required=True, help="First evaluation output directory")
    compare.add_argument("--right", required=True, help="Second evaluation output directory")
    compare.add_argument("--output-dir", default="outputs/compare")
    compare.set_defaults(run=_run_compare)
    merge = commands.add_parser("merge-lora", help="Export a standalone model from a LoRA adapter")
    merge.add_argument("--adapter", required=True, help="Local LoRA adapter directory")
    merge.add_argument("--output-dir", required=True, help="Standalone model output directory")
    merge.set_defaults(run=_run_merge)
    for sub in commands.choices.values():
        sub.add_argument("--dry-run", action="store_true", help="Print the plan without executing")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and args.command != "compare":
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        args.run(args, StageLogger())
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(2, f"{parser.prog} {args.command}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
