# /// script
# requires-python = ">=3.12"
# dependencies = ["torch"]
# ///
# How to run:
#   PYTHONPATH=. .venv/bin/python -m fractal_v2.train_causal_lm --config fractal_v2/configs/smoke_synthetic.json --data-dir /tmp/fractal-v2-data --run-dir /tmp/fractal-v2-run

from __future__ import annotations

import argparse
import os
from pathlib import Path

from fractal_v2.training_config import (
    LONG_TRAINING_TOKEN_LIMIT,
    LongTrainingNotAllowedError,
    TrainingConfigError,
    load_training_config,
)
from fractal_v2.training_runtime import (
    RunDirectoryAlreadyExistsError,
    TrainingRequest,
    TrainingRuntimeError,
    TrainingSummary,
    run_training,
)

__all__ = (
    "LONG_TRAINING_TOKEN_LIMIT",
    "LongTrainingNotAllowedError",
    "RunDirectoryAlreadyExistsError",
    "TrainingConfigError",
    "TrainingRequest",
    "TrainingRuntimeError",
    "TrainingSummary",
    "build_argument_parser",
    "load_training_config",
    "main",
    "run_training",
)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the torchrun-compatible causal-LM command-line parser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--allow-long-training", action="store_true")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--warm-start-model", type=Path)
    resume_group.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int)
    return parser


def main() -> None:
    """Run a local causal-LM training slice without tokenizer or dataset downloads."""
    arguments = build_argument_parser().parse_args()
    config = load_training_config(arguments.config)
    summary = run_training(
        TrainingRequest(
            config=config,
            config_path=arguments.config,
            run_directory=arguments.run_dir,
            data_root=arguments.data_dir,
            allow_long_training=arguments.allow_long_training,
            warm_start_model_path=arguments.warm_start_model,
            resume_checkpoint_path=arguments.resume_checkpoint,
        )
    )
    if os.environ.get("RANK", "0") == "0":
        print(
            " ".join(
                (
                    f"step={summary.step}",
                    f"tokens_seen={summary.tokens_seen}",
                    f"train_loss={summary.train_loss:.6f}",
                    f"validation_loss={summary.validation_loss:.6f}",
                    f"validation_perplexity={summary.validation_perplexity:.6f}",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
