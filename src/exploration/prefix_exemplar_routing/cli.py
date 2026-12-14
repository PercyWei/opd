"""Exp03 逐阶段运行或全流程执行。"""

import argparse
import gc
from collections import Counter
from pathlib import Path

from opd_math.utils.logging import StageLogger

from .analyze import run_analyze
from .ceiling import run_ceiling
from .config import RoutingConfig, read_samples
from .hard_pool import prepare_hard_datasets, screen_hard_rollouts
from .intervene import run_intervene
from .prompts import CONDITIONS
from .retrieve import run_retrieve
from .score import eligible_positions, rollout_pairs, run_score

_STAGES = {
    "retrieve": (run_retrieve, "exemplars.jsonl"),
    "score": (run_score, "routing_scores.jsonl"),
    "intervene": (run_intervene, "interventions.jsonl"),
    "analyze": (run_analyze, "analysis/report.md"),
}
_HARD_DIR = Path("data/processed/exp03_hard")


def _dry_plan(config, stages, logger):
    root = config.paths.sample_dir
    if stages == ("ceiling",):
        logger.info(
            "Dry run ceiling",
            sample_dir=root,
            output=config.paths.output_dir / "ceiling",
            backend=config.intervene.backend,
            budget=config.intervene.total_budget,
        )
        if (root / "sample_manifest.json").exists() or (root / "rollouts.jsonl").exists():
            rows, _ = read_samples(config)
            n = len({row["problem_id"] for row in rows})
            logger.info(
                "Before retrieval and context checks",
                problems=n,
                max_generations=n * len(CONDITIONS) * len(config.intervene.seeds),
            )
        return
    logger.info(
        "Dry run",
        sample_dir=root,
        backend=config.retrieval.embedding_backend,
        metric=config.scoring.score_metric,
        generation=config.intervene.backend,
        coord=config.scoring.position_coord,
        positions=config.scoring.intervention_positions,
        seeds=config.intervene.seeds,
    )
    if not any((root / name).exists() for name in ("rollouts.jsonl", "sample_manifest.json")):
        logger.info("Synthetic plan only, samples missing", path=root)
    else:
        rows, _ = read_samples(config)
        counts = Counter(
            t for _, pair in rollout_pairs(rows) for t in eligible_positions(pair, config)
        )
        tasks_per_pair = 2 * len(CONDITIONS) * len(config.intervene.seeds)
        logger.info(
            "Before retrieval and teacher context checks",
            rollouts=len(rows),
            eligible_pairs={t: counts[t] for t in config.scoring.intervention_positions},
            max_interventions=sum(counts.values()) * tasks_per_pair,
        )
    for stage in stages:
        logger.info("Planned", stage=stage, output=config.paths.output_dir / _STAGES[stage][1])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Exp03 前缀条件下的跨题例题路由")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-hard", help="准备竞赛候选题与例题池")
    prepare.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    prepare.add_argument("--output-dir", type=Path, default=_HARD_DIR)
    prepare.add_argument("--math500-path", type=Path, help="默认使用 raw-dir/math-500/test.jsonl")
    screen = commands.add_parser("screen-hard", help="按整层基线统计筛选竞赛题")
    screen.add_argument(
        "--candidates", dest="candidates_path", type=Path, default=_HARD_DIR / "candidates.jsonl"
    )
    screen.add_argument("--output-dir", type=Path, default=Path("outputs/exp03_hard_screen"))
    screen.add_argument("--model", dest="model_name_or_path", default="Qwen/Qwen3-4B")
    screen.add_argument("--max-new-tokens", type=int, default=8192)
    screen.add_argument("--batch-size", type=int, default=256)
    screen.add_argument("--target-problems", type=int, default=150)
    screen.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    for command in (prepare, screen):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--dry-run", action="store_true", help="只列出数据路径和参数")
    for name in (*_STAGES, "run", "ceiling"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, type=Path, help="实验 YAML")
        command.add_argument("--dry-run", action="store_true", help="只校验配置与样本资格")
    args = parser.parse_args(argv)
    logger = StageLogger()
    if args.command in ("prepare-hard", "screen-hard"):
        options = vars(args).copy()
        del options["command"], options["dry_run"]
        if args.dry_run:
            logger.info("Dry run", stage=args.command, **options)
            return
        run_stage = (
            prepare_hard_datasets if args.command == "prepare-hard" else screen_hard_rollouts
        )
        with logger.stage(args.command, **options):
            run_stage(**options, logger=logger)
        return

    config = RoutingConfig.from_yaml(args.config)
    stages = tuple(_STAGES) if args.command == "run" else (args.command,)
    if args.dry_run:
        with logger.stage("Validate", config=args.config):
            _dry_plan(config, stages, logger)
        return

    for stage in stages:
        with logger.stage(
            stage, sample_dir=config.paths.sample_dir, output=config.paths.output_dir
        ):
            run_stage = run_ceiling if stage == "ceiling" else _STAGES[stage][0]
            run_stage(config, logger)
        if args.command == "run" and stage == "score":
            # 在 vLLM 估算剩余显存前释放 HF 评分和检索保留的缓存。
            import torch

            gc.collect()
            torch.cuda.empty_cache()
