"""Exp03 逐阶段运行或全流程执行。"""

import argparse
import gc
from collections import Counter
from pathlib import Path

from opd_math.utils.logging import StageLogger

from .analyze import run_analyze
from .config import RoutingConfig, read_samples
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


def _dry_plan(config, stages, logger):
    root = config.paths.sample_dir
    logger.info(
        "Dry run",
        sample_dir=root,
        backend=config.retrieval.embedding_backend,
        metric=config.scoring.score_metric,
        generation=config.intervene.backend,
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
    for name in (*_STAGES, "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, type=Path, help="实验 YAML")
        command.add_argument("--dry-run", action="store_true", help="只校验配置与样本资格")
    args = parser.parse_args(argv)
    config = RoutingConfig.from_yaml(args.config)
    logger = StageLogger()
    stages = tuple(_STAGES) if args.command == "run" else (args.command,)
    if args.dry_run:
        with logger.stage("Validate", config=args.config):
            _dry_plan(config, stages, logger)
        return

    for stage in stages:
        with logger.stage(
            stage, sample_dir=config.paths.sample_dir, output=config.paths.output_dir
        ):
            _STAGES[stage][0](config, logger)
        if args.command == "run" and stage == "score":
            # 在 vLLM 估算剩余显存前释放 HF 评分和检索保留的缓存。
            import torch

            gc.collect()
            torch.cuda.empty_cache()
