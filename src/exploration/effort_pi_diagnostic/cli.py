"""Command entry points for the three experiment stages."""

import argparse

from opd_math.utils.logging import StageLogger

_STAGES = ("sample", "score", "analyze")


def build_parser():
    parser = argparse.ArgumentParser(description="Effort vs. PI-induced style drift diagnostic")
    parser.add_argument("--config", help="Experiment YAML path")
    parser.add_argument("--dry-run", action="store_true", help="Print stages without opening files")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (*_STAGES, "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", default=argparse.SUPPRESS, help="Experiment YAML path")
        command.add_argument("--dry-run", default=argparse.SUPPRESS, action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("--config is required")
    logger = StageLogger()
    stages = _STAGES if args.command == "run" else (args.command,)
    if args.dry_run:
        logger.info("Dry run", stages=",".join(stages), config=args.config)
        return

    from .config import load_config

    config = load_config(args.config)
    if (
        args.command == "run"
        and config.verl.colocate_rollout_and_ref
        and config.verl.scoring_backend == "verl_ref"
    ):
        from .verl_backend import VerlSession

        with VerlSession(config) as session:
            _run(stages, config, logger, session)
    else:
        _run(stages, config, logger, None)


def _run(stages, config, logger, session):
    for stage in stages:
        with logger.stage(stage, output_dir=config.output_dir):
            if stage == "sample":
                from .sample import run_sample

                run_sample(config, logger, session=session)
            elif stage == "score":
                from .score import run_score

                run_score(config, logger, session=session)
            else:
                from .analyze import run_analyze
                from .config import atomic_json, atomic_text

                run_analyze(config, logger, atomic_json, atomic_text)
