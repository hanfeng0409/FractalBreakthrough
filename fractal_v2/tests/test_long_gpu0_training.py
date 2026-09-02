import csv
import json
import math
import struct
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.optim import AdamW

from fractal_v2.fractal_lm.model_k16_l4 import IFSParamOrbitNet
from fractal_v2.tools.make_synthetic_indexed_dataset import (
    SyntheticDatasetRequest,
    write_synthetic_indexed_dataset,
)
from fractal_v2.train_causal_lm import (
    TrainingRequest,
    TrainingRuntimeError,
    load_training_config,
    run_training,
)
from fractal_v2.training_helpers import build_scheduler
from fractal_v2.training_preflight import DataCapacityError
from fractal_v2.training_runtime import TokenValidationSchedule
from fractal_v2.training_warm_start import (
    apply_model_only_warm_start,
    load_model_only_warm_start,
)

_V2_DIRECTORY = Path(__file__).parents[1]
_CONFIG_DIRECTORY = _V2_DIRECTORY / "configs"
_LONG_CONFIG_PATH = (
    _CONFIG_DIRECTORY
    / "experiments"
    / "k8_l4_n12_d768_pile1b_head8_chunk32_opgroup4_ctx512_checkpointed_b16_accum10.json"
)


def test_long_gpu0_config_parses_the_exact_1b_token_contract() -> None:
    # Given: the staged-data long GPU0 experiment configuration
    config = load_training_config(_LONG_CONFIG_PATH)

    # When: its schedule and architecture controls are inspected without allocation
    model = config.model
    optimization = config.optimization

    # Then: it preserves the requested K8/L4 model and exact optimizer-token budget
    assert model.context_length == 512
    assert model.d_model == 768
    assert model.layers == 12
    assert model.n_ops == 8
    assert model.levels == 4
    assert model.scan_heads == 8
    assert model.scan_chunk_size == 32
    assert model.operator_group_size == 4
    assert model.scan_algorithm == "checkpointed_prefix_product"
    assert optimization.batch_size == 16
    assert optimization.gradient_accumulation_steps == 10
    assert optimization.max_input_tokens == 1_000_079_360
    assert optimization.max_input_tokens // (16 * 512 * 10) == 12_208
    assert optimization.warmup_input_tokens == 30_064_640
    assert optimization.warmup_input_tokens // (16 * 512 * 10) == 367
    assert optimization.validation_interval_tokens == 500_000
    assert optimization.progress_interval_steps == 10
    assert optimization.use_bf16 is True
    assert config.checkpoints.thresholds == (500_000_000, 1_000_000_000)
    assert config.checkpoints.save_full_resume is True
    assert config.data.repository == "EleutherAI/pile-deduped-pythia-preshuffled"
    assert config.data.revision == "4647773ea142ab1ff5694602fa104bbf49088408"
    assert config.data.train_index_path == Path("pile_prefix_1b/document.idx")
    assert config.data.train_shard_paths == (
        Path("pile_prefix_1b/document-00000-of-00020.bin"),
    )
    assert config.data.validation_index_path == Path("validation/validation.idx")
    assert config.data.validation_shard_paths == (
        Path("validation/validation-00000.bin"),
    )


def test_legacy_config_derives_token_and_progress_defaults() -> None:
    # Given: an existing config without the long-run fields
    config = load_training_config(_CONFIG_DIRECTORY / "smoke_synthetic.json")

    # When: the compatible defaults are resolved
    optimization = config.optimization

    # Then: old step cadence maps to complete optimizer windows
    assert optimization.warmup_input_tokens == 0
    assert optimization.validation_interval_tokens == 2_048
    assert optimization.progress_interval_steps == 16


def test_runtime_rejects_a_budget_that_cuts_an_optimizer_window(tmp_path: Path) -> None:
    # Given: an otherwise valid long config with one extra input token
    raw_config = json.loads(_LONG_CONFIG_PATH.read_text())
    raw_config["optimization"]["max_input_tokens"] += 1
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps(raw_config))

    # When: training starts from the parsed schedule
    config = load_training_config(invalid_path)
    request = TrainingRequest(
        config=config,
        config_path=invalid_path,
        run_directory=tmp_path / "run",
        data_root=None,
        allow_long_training=True,
    )

    # Then: runtime rejects the partial accumulation window before any allocation
    with pytest.raises(
        TrainingRuntimeError, match="complete gradient accumulation windows"
    ):
        run_training(request)
    assert not request.run_directory.exists()


def test_optimizer_update_schedule_uses_warmup_then_closed_form_cosine() -> None:
    # Given: five accumulated optimizer updates with two warmup updates
    config = load_training_config(_LONG_CONFIG_PATH)
    small_config = replace(
        config,
        optimization=replace(
            config.optimization,
            batch_size=2,
            gradient_accumulation_steps=2,
            max_input_tokens=320,
            warmup_input_tokens=128,
            learning_rate=0.1,
            cosine_min_learning_rate=0.01,
        ),
    )
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = AdamW([parameter], lr=small_config.optimization.learning_rate)
    scheduler = build_scheduler(small_config, optimizer, tokens_per_batch=32)

    # When: each optimizer window asks for its learning rate before stepping
    assert scheduler is not None
    learning_rates = tuple(scheduler.set_for_update(update) for update in range(1, 6))

    # Then: warmup is linear and update T lands exactly on the configured minimum
    assert learning_rates[0] == pytest.approx(0.05)
    assert learning_rates[1] == pytest.approx(0.1)
    assert learning_rates[2] == pytest.approx(0.0775)
    assert learning_rates[-1] == pytest.approx(0.01)
    assert scheduler.state_dict()["current_update"] == 5


def test_token_validation_schedule_reports_every_crossed_target() -> None:
    # Given: a validation cadence shorter than one optimizer update
    schedule = TokenValidationSchedule(interval_tokens=30)

    # When: an update crosses two cadence targets
    targets = schedule.crossed_targets(tokens_seen=64, next_target_tokens=30)

    # Then: the runtime can evaluate each missed target rather than silently skipping it
    assert targets == (30, 60)


def test_runtime_records_token_validation_lr_flushes_curve_and_prints_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: local indexed train and separate validation streams for two accumulated updates
    data_root = tmp_path / "data"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            train_token_count=256,
            validation_token_count=65,
        )
    )
    config = load_training_config(_CONFIG_DIRECTORY / "smoke_synthetic.json")
    runtime_config = replace(
        config,
        optimization=replace(
            config.optimization,
            batch_size=2,
            gradient_accumulation_steps=2,
            max_input_tokens=128,
            warmup_input_tokens=64,
            validation_batches=1,
            validation_interval_steps=99,
            validation_interval_tokens=30,
            progress_interval_steps=1,
        ),
        checkpoints=replace(config.checkpoints, thresholds=(64, 128)),
    )
    request = TrainingRequest(
        config=runtime_config,
        config_path=_CONFIG_DIRECTORY / "smoke_synthetic.json",
        run_directory=tmp_path / "run",
        data_root=data_root,
        allow_long_training=False,
    )

    # When: the real trainer completes both optimizer windows
    summary = run_training(request)

    # Then: each curve row has the update LR and only fresh token-threshold validation
    assert summary.step == 2
    with (request.run_directory / "curve.csv").open(newline="") as curve_file:
        rows = tuple(csv.DictReader(curve_file))
    assert len(rows) == 2
    assert tuple(row["validation_targets"] for row in rows) == ("30;60", "90;120")
    assert tuple(float(row["learning_rate"]) for row in rows) == pytest.approx(
        (0.001, 0.0001)
    )
    assert all(math.isfinite(float(row["validation_loss"])) for row in rows)
    assert all(row["event"] == "validation" for row in rows)

    output = capsys.readouterr().out
    assert output.count("event=optimizer_progress") == 2
    assert output.count("event=validation") == 4
    assert "checkpoint_target=64" in output
    assert "checkpoint_actual_tokens=128" in output
    assert "event=final_state" in output


def test_preflight_rejects_a_16_7m_token_stream_before_run_directory_creation(
    tmp_path: Path,
) -> None:
    # Given: a sparse local index describing the current 16.7M-token bounded stream
    data_root = tmp_path / "data"
    data_root.mkdir()
    _write_sparse_split(data_root, "train", 16_777_216)
    _write_sparse_split(data_root, "validation", 32_769)
    config = load_training_config(_LONG_CONFIG_PATH)
    local_config = replace(
        config,
        data=replace(
            config.data,
            train_index_path=Path("train.idx"),
            train_shard_paths=(Path("train-00000.bin"),),
            validation_index_path=Path("validation.idx"),
            validation_shard_paths=(Path("validation-00000.bin"),),
        ),
        optimization=replace(config.optimization, device="cpu"),
    )
    request = TrainingRequest(
        config=local_config,
        config_path=_LONG_CONFIG_PATH,
        run_directory=tmp_path / "run",
        data_root=data_root,
        allow_long_training=True,
    )

    # When: the long run is prepared against insufficient staged data
    with pytest.raises(DataCapacityError) as error:
        run_training(request)

    # Then: it reports the required causal capacity before creating a run or model
    assert error.value.split_name == "train"
    assert error.value.required_token_count == 1_000_079_361
    assert error.value.available_token_count == 16_777_216
    assert not request.run_directory.exists()


def test_model_only_warm_start_loads_weights_but_starts_a_fresh_run(
    tmp_path: Path,
) -> None:
    # Given: a same-architecture model-only source checkpoint with prior token metadata
    config = load_training_config(_CONFIG_DIRECTORY / "smoke_synthetic.json")
    source_model = IFSParamOrbitNet(config.model)
    with torch.no_grad():
        for parameter in source_model.parameters():
            parameter.fill_(0.125)
    source_path = tmp_path / "model_tokens_000000819200.pt"
    torch.save(
        {
            "format": "fractal_v2.model_only.v1",
            "target_tokens": 819_200,
            "actual_tokens": 819_200,
            "model_state": source_model.state_dict(),
        },
        source_path,
    )
    warm_start = load_model_only_warm_start(source_path)
    loaded_model = IFSParamOrbitNet(config.model)
    apply_model_only_warm_start(loaded_model, warm_start)
    assert all(
        torch.equal(expected, actual)
        for expected, actual in zip(
            source_model.state_dict().values(),
            loaded_model.state_dict().values(),
            strict=True,
        )
    )

    data_root = tmp_path / "data"
    write_synthetic_indexed_dataset(
        SyntheticDatasetRequest(
            output_directory=data_root,
            train_token_count=128,
            validation_token_count=33,
        )
    )
    runtime_config = replace(
        config,
        optimization=replace(
            config.optimization,
            batch_size=2,
            max_input_tokens=32,
            validation_batches=1,
            validation_interval_steps=1,
            validation_interval_tokens=32,
            progress_interval_steps=1,
        ),
        checkpoints=replace(config.checkpoints, thresholds=(32,)),
    )
    request = TrainingRequest(
        config=runtime_config,
        config_path=_CONFIG_DIRECTORY / "smoke_synthetic.json",
        run_directory=tmp_path / "run",
        data_root=data_root,
        allow_long_training=False,
        warm_start_model_path=source_path,
    )

    # When: a new run starts from that model-only source
    summary = run_training(request)

    # Then: optimizer and loader counters begin at zero while provenance is persisted
    assert summary.step == 1
    assert summary.tokens_seen == 32
    manifest = json.loads((request.run_directory / "manifest.json").read_text())
    assert manifest["data"]["warm_start"]["source_checkpoint_path"] == str(
        source_path.resolve()
    )
    resume_payload = torch.load(
        request.run_directory / "checkpoints" / "resume_tokens_000000000032.pt",
        weights_only=True,
    )
    model_payload = torch.load(
        request.run_directory / "checkpoints" / "model_tokens_000000000032.pt",
        weights_only=True,
    )
    assert resume_payload["step"] == 1
    assert resume_payload["tokens_seen"] == 32
    assert (
        resume_payload["run_metadata"]["warm_start"]["source_target_tokens"] == 819_200
    )
    assert (
        model_payload["run_metadata"]["warm_start"]["source_actual_tokens"] == 819_200
    )


def _write_sparse_split(directory: Path, prefix: str, token_count: int) -> None:
    index_path = directory / f"{prefix}.idx"
    shard_path = directory / f"{prefix}-00000.bin"
    index_path.write_bytes(
        b"".join(
            (
                b"MMIDIDX\x00\x00",
                struct.pack("<Q", 1),
                struct.pack("<B", 8),
                struct.pack("<Q", 1),
                struct.pack("<Q", 1),
                struct.pack("<i", token_count),
                struct.pack("<q", 0),
                struct.pack("<q", 0),
            )
        )
    )
    with shard_path.open("xb") as shard_file:
        shard_file.truncate(token_count * 2)
