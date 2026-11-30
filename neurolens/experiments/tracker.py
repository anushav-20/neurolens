"""Experiment tracking. Uses MLflow when installed *and* enabled, otherwise appends JSON lines under ``runs/``."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path


class Tracker:
    def __init__(self, experiment: str = "neurolens", root: str | os.PathLike = "runs", use_mlflow: bool | None = None):
        self.experiment, self.root = experiment, Path(root)
        want = use_mlflow if use_mlflow is not None else os.getenv("NEUROLENS_MLFLOW", "0") == "1"
        self._mlflow = None
        if want:
            try:
                import mlflow

                mlflow.set_experiment(experiment)
                self._mlflow = mlflow
            except ImportError:  # optional extra
                pass

    def log_run(self, name: str, params: dict, metrics: dict, tags: dict | None = None) -> dict:
        run = {"id": uuid.uuid4().hex[:8], "experiment": self.experiment, "name": name, "time": time.time(),
               "params": params, "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))}, "tags": tags or {}}
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / f"{self.experiment}.jsonl", "a") as f:
            f.write(json.dumps(run) + "\n")
        if self._mlflow:
            with self._mlflow.start_run(run_name=name):
                self._mlflow.log_params({k: str(v) for k, v in params.items()})
                self._mlflow.log_metrics(run["metrics"])
        return run

    def load(self) -> list[dict]:
        f = self.root / f"{self.experiment}.jsonl"
        return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []
