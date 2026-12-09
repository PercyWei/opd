"""Rank-zero, plain-text logs for command stages."""

import os
import shlex
from contextlib import contextmanager
from time import perf_counter


class StageLogger:
    def __init__(self):
        self.enabled = os.environ.get("RANK", "0") in ("0", "-1")

    def info(self, message, **fields):
        if self.enabled:
            details = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in fields.items())
            print(f"{message} {details}".rstrip(), flush=True)

    @contextmanager
    def stage(self, name, **fields):
        start = perf_counter()
        self.info(f"{name} started", **fields)
        try:
            yield
        except BaseException:
            self.info(f"{name} failed", elapsed_seconds=f"{perf_counter() - start:.2f}")
            raise
        else:
            self.info(f"{name} finished", elapsed_seconds=f"{perf_counter() - start:.2f}")
