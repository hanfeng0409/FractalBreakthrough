import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fractal_v2.fractal_lm.validation import ValidationResult
from fractal_v2.tools.make_synthetic_indexed_dataset import (
    SyntheticDatasetRequest,
    write_synthetic_indexed_dataset,
)
from fractal_v2.train_causal_lm import (
    LONG_TRAINING_TOKEN_LIMIT,
    LongTrainingNotAllowedError,
    RunDirectoryAlreadyExistsError,
    TrainingRequest,
    load_training_config,
    run_training,
)
from fractal_v2.training_artifacts import checkpoint_metadata
from fractal_v2.training_config import resolve_dataset_paths
from fractal_v2.training_full_resume import FullResumeCheckpointError

_V2_DIRECTORY = Path(__file__).parents[1]
_CONFIG_DIRECTORY = _V2_DIRECTORY / "configs"
_PILE_DATASET_REPOSITORY = "EleutherAI/pile-deduped-pythia-preshuffled"
_PILE_DATASET_REVISION = "4647773ea142ab1ff5694602fa104bbf49088408"


def test_real_config_parses_the_n12_d768_shape_without_constructing_it() -> None:
    # Given: the production N=12, d=768 JSON configuration
    config = load_training_config(_CONFIG_DIRECTORY / "k16_l4_n12_d768.json")

    # When: its typed configuration is inspected without allocating a model
    model = config.model

    # Then: it preserves the requested K16/L4 architecture and scale thresholds
    assert model.vocab_size == 50_432
    assert model.context_length == 2_048
    assert model.d_model == 768
    assert model.layers == 12
    assert model.n_ops == 16
    assert model.levels == 4
    assert config.checkpoints.thresholds == (
        500_000_000,
        1_000_000_000,
        2_000_000_000,
        4_000_000_000,
        8_000_000_000,
    )
    assert config.data.repository == _PILE_DATASET_REPOSITORY
    assert config.data.revision == _PILE_DATASET_REVISION
    assert config.optimization.parameter_dtype == "float32"


def test_pure_bf16_config_selects_bfloat16_parameter_storage() -> None:
    config = load_training_config(
        _CONFIG_DIRECTORY
        / "experiments"
        / "static_lib_mix1t3_m8_n24_d1024_h100recipe_purebf16_7p493b_ddp8.json"
    )

    assert config.optimization.use_bf16 is True
    assert config.optimization.parameter_dtype == "bfloat16"


@pytest.mark.parametrize(
    ("config_name", "d_model", "layers"),
    (
        ("k16_l4_n12_d768.json", 768, 12),
        ("k16_l4_n24_d1024.json", 1_024, 24),
    ),
)
def test_real_configs_resolve_relative_data_paths_against_the_supplied_root(
    config_name: str,
    d_model: int,
    layers: int,
    tmp_path: Path,
) -> None:
    # Given: a real dataset config and an explicit data root
    config_path = _CONFIG_DIRECTORY / config_name
    config = load_training_config(config_path)

    # When: the runtime resolves its input files
    paths = resolve_dataset_paths(config, config_path, tmp_path)

    # Then: the files stay rooted at the supplied data directory without a nested data/ prefix
    assert config.model.d_model == d_model
    assert config.model.layers == layers
    assert paths.train_index_path == tmp_path / "document.idx"
    assert paths.train_shard_paths == tuple(
        tmp_path / f"document-{index:05d}-of-00020.bin" for index in range(21)
    )
    assert paths.validation_index_path == tmp_path / "validation.idx"
    assert paths.validation_shard_paths == (tmp_path / "validation-00000.bin",)


def test_checkpoint_metadata_records_the_pinned_dataset_revision() -> None:
    # Given: the real production dataset configs
    config_n12 = load_training_config(_CONFIG_DIRECTORY / "k16_l4_n12_d768.json")
    config_n24 = load_training_config(_CONFIG_DIRECTORY / "k16_l4_n24_d1024.json")

    # When: checkpoint provenance is built for each config
    n12_metadata = checkpoint_metadata(
        config_n12,
        _CONFIG_DIRECTORY / "k16_l4_n12_d768.json",
        ValidationResult(loss=1.0, perplexity=2.0, input_token_count=3),
    )
    n24_metadata = checkpoint_metadata(
        config_n24,
        _CONFIG_DIRECTORY / "k16_l4_n24_d1024.json",
        ValidationResult(loss=1.0, perplexity=2.0, input_token_count=3),
    )

    # Then: both run metadata payloads pin the same dataset revision
    assert n12_metadata.run_metadata["dataset_revision"] == _PILE_DATASET_REVISION
    assert n24_metadata.run_metadata["dataset_revision"] == _PILE_DATASET_REVISION


def test_trainer_rejects_long_runs_without_the_explicit_confirmation_flag(
    tmp_path: Path,
) -> None:
    # Given: a smoke configuration whose requested token budget exceeds the safe default
    config = load_training_config(_CONFIG_DIRECTORY / "smoke_synthetic.json")
    long_config = replace(
        config,
        optimization=replace(
            config.optimization,
            max_input_tokens=LONG_TRAINING_TOKEN_LIMIT + 1,
        ),
    )
    request = TrainingRequest(
        config=long_config,
        config_path=_CONFIG_DIRECTORY / "smoke_synthetic.json",
        run_directory=tmp_path / "long-run",
        data_root=None,
        allow_long_training=False,
    )

    # When: training is started without the acknowledgement flag
    # Then: the process stops before it creates a run directory or touches data
    with pytest.raises(LongTrainingNotAllowedError):
        run_training(request)
    assert not request.run_directory.exists()


def test_trainer_smoke_writes_finite_metrics_and_threshold_checkpoints(
    tmp_path: Path,
) -> None:
    # Given: deterministic local uint16 train/validation shards and a reduced smoke budget
    data_root = tmp_path / "synthetic-data"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            vocab_size=64,
            train_token_count=512,
            validation_token_count=257,
        )
    )
    config_path = _CONFIG_DIRECTORY / "smoke_synthetic.json"
    config = load_training_config(config_path)
    smoke_config = replace(
        config,
        optimization=replace(config.optimization, max_input_tokens=256),
        checkpoints=replace(config.checkpoints, thresholds=(128, 256)),
    )
    request = TrainingRequest(
        config=smoke_config,
        config_path=config_path,
        run_directory=tmp_path / "training-run",
        data_root=data_root,
        allow_long_training=False,
    )

    # When: the real model, Megatron reader, sequential loader, validator, and checkpoint path run together
    summary = run_training(request)

    # Then: successful optimizer steps account only for input tokens and persist finite evaluation metadata
    assert summary.tokens_seen == 256
    assert math.isfinite(summary.train_loss)
    assert math.isfinite(summary.validation_loss)
    assert math.isfinite(summary.validation_perplexity)
    assert summary.validation_perplexity > 0.0

    manifest = json.loads((request.run_directory / "manifest.json").read_text())
    assert manifest["result"]["tokens_seen"] == 256
    assert math.isfinite(manifest["result"]["validation_loss"])
    assert manifest["data"]["dataset_revision"] == "none"

    with (request.run_directory / "curve.csv").open(newline="") as curve_file:
        curve_rows = tuple(csv.DictReader(curve_file))
    assert curve_rows[-1]["tokens_seen"] == "256"
    assert math.isfinite(float(curve_rows[-1]["validation_loss"]))
    assert math.isfinite(float(curve_rows[-1]["validation_perplexity"]))

    checkpoint_directory = request.run_directory / "checkpoints"
    model_payload = torch.load(
        checkpoint_directory / "model_tokens_000000000256.pt",
        weights_only=True,
    )
    resume_payload = torch.load(
        checkpoint_directory / "resume_tokens_000000000256.pt",
        weights_only=True,
    )
    assert model_payload["actual_tokens"] == 256
    assert math.isfinite(model_payload["validation_metadata"]["loss"])
    assert resume_payload["tokens_seen"] == 256
    assert resume_payload["loader_state"]["sequence_index"] >= 0
    assert resume_payload["run_metadata"]["dataset_revision"] == "none"


def test_full_resume_continues_state_in_a_fresh_run_directory(tmp_path: Path) -> None:
    # Given: a first CPU run that saves a full-resume checkpoint at 128 tokens
    data_root = tmp_path / "synthetic-data"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            vocab_size=64,
            train_token_count=768,
            validation_token_count=257,
        )
    )
    config_path = _CONFIG_DIRECTORY / "smoke_synthetic.json"
    config = load_training_config(config_path)
    first_config = replace(
        config,
        # The source checkpoint must belong to the same complete schedule as the
        # resumed run; it is an intermediate checkpoint, not a shortened run.
        optimization=replace(config.optimization, max_input_tokens=256),
        checkpoints=replace(config.checkpoints, thresholds=(128, 256)),
    )
    first_request = TrainingRequest(
        config=first_config,
        config_path=config_path,
        run_directory=tmp_path / "first-run",
        data_root=data_root,
        allow_long_training=False,
    )
    first_summary = run_training(first_request)
    source_checkpoint = (
        first_request.run_directory / "checkpoints" / "resume_tokens_000000000128.pt"
    )
    source_payload = torch.load(source_checkpoint, weights_only=True)

    # When: a new run resumes from that checkpoint and trains one more threshold
    resume_config = replace(
        config,
        optimization=replace(config.optimization, max_input_tokens=256),
        checkpoints=replace(config.checkpoints, thresholds=(128, 256)),
    )
    resume_request = TrainingRequest(
        config=resume_config,
        config_path=config_path,
        run_directory=tmp_path / "resume-run",
        data_root=data_root,
        allow_long_training=False,
        resume_checkpoint_path=source_checkpoint,
    )
    resume_summary = run_training(resume_request)

    # Then: step/tokens/loader/RNG state resume, old threshold is not re-saved, and next threshold is saved
    assert first_summary.step == 2
    assert first_summary.tokens_seen == 256
    assert resume_summary.step == 2
    assert resume_summary.tokens_seen == 256
    assert resume_request.run_directory.exists()
    assert not (
        resume_request.run_directory / "checkpoints" / "model_tokens_000000000128.pt"
    ).exists()
    next_resume = (
        resume_request.run_directory / "checkpoints" / "resume_tokens_000000000256.pt"
    )
    next_payload = torch.load(next_resume, weights_only=True)
    assert next_payload["step"] == 2
    assert next_payload["tokens_seen"] == 256
    assert next_payload["next_threshold_index"] == 2
    assert next_payload["loader_state"] != source_payload["loader_state"]
    with (resume_request.run_directory / "curve.csv").open(newline="") as curve_file:
        rows = tuple(csv.DictReader(curve_file))
    assert rows[0]["step"] == "2"
    assert rows[0]["tokens_seen"] == "256"
    assert rows[0]["checkpoint_targets"] == "256"


def test_full_resume_rejects_mismatched_model_config(tmp_path: Path) -> None:
    # Given: a valid resume checkpoint for the smoke model
    data_root = tmp_path / "synthetic-data"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            vocab_size=64,
            train_token_count=512,
            validation_token_count=257,
        )
    )
    config_path = _CONFIG_DIRECTORY / "smoke_synthetic.json"
    config = load_training_config(config_path)
    source_config = replace(
        config,
        optimization=replace(config.optimization, max_input_tokens=128),
        checkpoints=replace(config.checkpoints, thresholds=(128,)),
    )
    source_request = TrainingRequest(
        config=source_config,
        config_path=config_path,
        run_directory=tmp_path / "source-run",
        data_root=data_root,
        allow_long_training=False,
    )
    run_training(source_request)
    source_checkpoint = (
        source_request.run_directory / "checkpoints" / "resume_tokens_000000000128.pt"
    )

    # When/Then: changing the requested architecture refuses resume before creating the new run
    mismatched_config = replace(
        source_config,
        model=replace(source_config.model, d_model=64),
        optimization=replace(source_config.optimization, max_input_tokens=256),
    )
    resume_request = TrainingRequest(
        config=mismatched_config,
        config_path=config_path,
        run_directory=tmp_path / "bad-resume-run",
        data_root=data_root,
        allow_long_training=False,
        resume_checkpoint_path=source_checkpoint,
    )
    with pytest.raises(FullResumeCheckpointError, match="model_config"):
        run_training(resume_request)
    assert not resume_request.run_directory.exists()


def test_trainer_refuses_an_existing_run_directory(tmp_path: Path) -> None:
    # Given: an already claimed run directory
    config_path = _CONFIG_DIRECTORY / "smoke_synthetic.json"
    occupied_directory = tmp_path / "occupied-run"
    occupied_directory.mkdir()
    request = TrainingRequest(
        config=load_training_config(config_path),
        config_path=config_path,
        run_directory=occupied_directory,
        data_root=None,
        allow_long_training=False,
    )

    # When: a new training request targets that directory
    # Then: it refuses before opening any configured data path
    with pytest.raises(RunDirectoryAlreadyExistsError):
        run_training(request)
