import os
import socket
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fractal_v2.fractal_lm.megatron_index import MegatronIndex, MegatronLogicalReader
from fractal_v2.fractal_lm.rank_strided_pile_loader import RankStridedPileLoader
from fractal_v2.fractal_lm.sequential_pile_loader import SequentialPileLoader
from fractal_v2.tools.make_synthetic_indexed_dataset import (
    SyntheticDatasetRequest,
    write_synthetic_indexed_dataset,
)
from fractal_v2.train_causal_lm import build_argument_parser
from fractal_v2.training_config import load_training_config
from fractal_v2.training_distributed import GlobalTokenAccounting
from fractal_v2.training_helpers import TrainingRuntimeError
from fractal_v2.training_runtime import TrainingRequest, run_training

_CONFIG_PATH = Path("fractal_v2/configs/smoke_synthetic.json")
_DDP_CONFIG_PATH = Path("fractal_v2/configs/smoke_synthetic_ddp_4steps.json")


def test_rank_strided_loader_assigns_disjoint_global_samples_to_each_rank(
    tmp_path: Path,
) -> None:
    # Given: a shared logical stream and two rank-local loaders of two samples each
    paths = write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=tmp_path,
            train_token_count=65,
            validation_token_count=17,
        )
    )
    reader = MegatronLogicalReader(
        index=MegatronIndex.from_path(paths.train_index_path),
        shard_paths=(paths.train_shard_path,),
        vocab_size=64,
    )
    rank_zero = RankStridedPileLoader(
        reader,
        batch_size=2,
        context_length=4,
        rank=0,
        world_size=2,
    )
    rank_one = RankStridedPileLoader(
        reader,
        batch_size=2,
        context_length=4,
        rank=1,
        world_size=2,
    )
    sequential = SequentialPileLoader(reader, batch_size=4, context_length=4)

    # When: every rank consumes its first local batch
    rank_zero_batch = rank_zero.next_batch()
    rank_one_batch = rank_one.next_batch()
    sequential_batch = sequential.next_batch()

    # Then: interleaving rank rows exactly reconstructs the global stream once
    merged_inputs = torch.stack(
        (
            rank_zero_batch.input_ids[0],
            rank_one_batch.input_ids[0],
            rank_zero_batch.input_ids[1],
            rank_one_batch.input_ids[1],
        )
    )
    merged_labels = torch.stack(
        (
            rank_zero_batch.labels[0],
            rank_one_batch.labels[0],
            rank_zero_batch.labels[1],
            rank_one_batch.labels[1],
        )
    )
    assert torch.equal(merged_inputs, sequential_batch.input_ids)
    assert torch.equal(merged_labels, sequential_batch.labels)
    assert rank_zero.state == sequential.state
    assert rank_one.state == sequential.state


def test_global_token_accounting_uses_every_rank_and_requires_full_windows() -> None:
    # Given: a two-rank batch with gradient accumulation
    config = load_training_config(_CONFIG_PATH)
    accounting = GlobalTokenAccounting(
        local_batch_tokens=(
            config.optimization.batch_size * config.model.context_length
        ),
        accumulation_steps=1,
        world_size=2,
    )

    # When: its update window is calculated and validated against two budgets
    accounting.require_complete_windows(max_input_tokens=512, warmup_input_tokens=0)

    # Then: each update accounts for every local microbatch across both ranks
    assert accounting.tokens_per_optimizer_step == 256
    with pytest.raises(TrainingRuntimeError, match="complete distributed optimizer"):
        accounting.require_complete_windows(
            max_input_tokens=513,
            warmup_input_tokens=0,
        )


def test_cli_parser_rejects_warm_start_and_resume_together() -> None:
    # Given: the causal-LM CLI parser
    parser = build_argument_parser()

    # When/Then: model-only warm start and full-run resume are mutually exclusive
    with pytest.raises(SystemExit):
        parser.parse_args(
            (
                "--config",
                "config.json",
                "--run-dir",
                "run",
                "--warm-start-model",
                "model.pt",
                "--resume-checkpoint",
                "resume.pt",
            )
        )


def test_cli_parser_accepts_both_torchrun_local_rank_spellings() -> None:
    # Given: the causal-LM CLI parser
    parser = build_argument_parser()

    # When: torchrun supplies either supported local-rank spelling
    hyphenated = parser.parse_args(
        ("--config", "config.json", "--run-dir", "run", "--local-rank", "1")
    )
    underscored = parser.parse_args(
        ("--config", "config.json", "--run-dir", "run", "--local_rank", "2")
    )

    # Then: both forms are accepted without changing the parsed destination
    assert hyphenated.local_rank == 1
    assert underscored.local_rank == 2


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _gloo_smoke_worker(
    rank: int,
    world_size: int,
    port: int,
    data_root_text: str,
    run_directory_text: str,
    max_input_tokens: int = 128,
    resume_checkpoint_text: str | None = None,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = load_training_config(_DDP_CONFIG_PATH)
    config = replace(
        config,
        optimization=replace(config.optimization, max_input_tokens=max_input_tokens),
    )
    run_training(
        TrainingRequest(
            config=config,
            config_path=_DDP_CONFIG_PATH,
            run_directory=Path(run_directory_text),
            data_root=Path(data_root_text),
            allow_long_training=False,
            resume_checkpoint_path=(
                Path(resume_checkpoint_text)
                if resume_checkpoint_text is not None
                else None
            ),
        )
    )


def test_two_process_gloo_smoke_writes_rank_zero_artifacts_once(tmp_path: Path) -> None:
    # Given: enough deterministic data for four two-rank optimizer updates
    data_root = tmp_path / "data"
    run_directory = tmp_path / "run"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            train_token_count=129,
            validation_token_count=17,
        )
    )

    # When: two CPU workers train through torchrun-compatible environment variables
    torch.multiprocessing.spawn(
        _gloo_smoke_worker,
        args=(2, _free_local_port(), str(data_root), str(run_directory)),
        nprocs=2,
        join=True,
    )

    # Then: the global budget is complete and only the coordinated rank-zero run exists
    summary = (run_directory / "manifest.json").read_text(encoding="utf-8")
    assert '"tokens_seen": 128' in summary
    assert (
        len((run_directory / "curve.csv").read_text(encoding="utf-8").splitlines()) == 5
    )
    model_checkpoint = run_directory / "checkpoints" / "model_tokens_000000000128.pt"
    assert model_checkpoint.is_file()
    checkpoint_payload = torch.load(model_checkpoint, weights_only=True)
    assert all(
        not key.startswith("module.") for key in checkpoint_payload["model_state"]
    )
