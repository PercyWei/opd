"""CLI for the five-stage entropy-flow spot check."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from opd_math.utils.logging import StageLogger

from .config import SpotcheckConfig, load_config

STAGES = ("score", "select", "expand", "judge", "analyze")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="特权信息熵流机制抽检")
    parser.add_argument("--config", help="实验 YAML")
    parser.add_argument("--dry-run", action="store_true", help="校验配置并打印执行计划")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (*STAGES, "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", default=argparse.SUPPRESS)
        command.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS)
        if name in ("judge", "run"):
            command.add_argument("--swap-order", action="store_true", help="启用分支反序复评")
        if name in ("analyze", "run"):
            command.add_argument("--human-csv", type=Path, help="已填写的盲审 CSV")
    return parser


def _dry_plan(
    config: SpotcheckConfig,
    stages: tuple[str, ...],
    swap: bool,
    human: Path | None,
    logger: StageLogger,
) -> None:
    root = config.output_dir
    inputs = {
        "score": [config.sample_dir / f for f in ("rollouts.jsonl", "sample_manifest.json")],
        "select": [root / f for f in ("scores/base_vs_pi.jsonl", "scores/summary.json")],
        "expand": [config.sample_dir / f for f in ("rollouts.jsonl", "sample_manifest.json")]
        + [root / f for f in ("selected/points.jsonl", "selected/distribution_stats.json")],
        "judge": [root / "blind/tasks.jsonl"],
        "analyze": [root / f for f in ("expanded/private_manifest.jsonl", "judged/judgments.jsonl")]
        + ([human] if human else []),
    }
    outputs = {
        "score": ["scores/base_vs_pi.jsonl", "scores/summary.json"],
        "select": ["selected/points.jsonl", "selected/distribution_stats.json"],
        "expand": [
            "expanded/branches.jsonl",
            "expanded/private_manifest.jsonl",
            "blind/tasks.jsonl",
            "blind/human_spotcheck_30.csv",
        ]
        + (
            ["expanded/pi_control_branches.jsonl"] if config.expand.enable_pi_control_expand else []
        ),
        "judge": ["judged/judgments.jsonl", "judged/raw_responses.jsonl"],
        "analyze": ["analysis/metrics.json", "analysis/merged_records.jsonl", "analysis/report.md"],
    }
    logger.info(
        "Dry run",
        stages=",".join(stages),
        validated=True,
        config=json.dumps(asdict(config), ensure_ascii=False, default=str),
        effective_swap_fraction=config.judge.swap_order_fraction or float(swap),
    )
    for stage in stages:
        logger.info(
            stage,
            inputs=", ".join(map(str, inputs[stage])),
            outputs=", ".join(str(root / p) for p in outputs[stage]),
        )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("--config is required")
    config = load_config(args.config)
    stages = STAGES if args.command == "run" else (args.command,)
    swap, human = getattr(args, "swap_order", False), getattr(args, "human_csv", None)
    logger = StageLogger()
    if args.dry_run:
        _dry_plan(config, stages, swap, human, logger)
        return
    for stage in stages:
        with logger.stage(stage, output_dir=config.output_dir):
            if stage == "score":
                from .score import run_score

                run_score(config, logger)
            elif stage == "select":
                from .select import run_select

                run_select(config, logger)
            elif stage == "expand":
                from .expand import run_expand

                run_expand(config, logger)
            elif stage == "judge":
                from .judge import run_judge

                run_judge(config, logger, swap)
            else:
                from .analyze import run_analyze

                run_analyze(config, logger, human)
