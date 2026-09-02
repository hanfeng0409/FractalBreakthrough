from pathlib import Path

import pytest
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from fractal_v2.fractal_lm.checkpointing import (
    DEFAULT_TOKEN_THRESHOLDS,
    CheckpointAlreadyExistsError,
    CheckpointConfiguration,
    CheckpointMetadata,
    CheckpointRequest,
    TokenThresholdSchedule,
    TrainingCheckpointState,
    save_after_optimizer_step,
)
from fractal_v2.fractal_lm.sequential_pile_loader import SequentialPileLoaderState


def make_request(
    directory: Path,
    *,
    tokens_seen: int,
    next_threshold_index: int = 0,
    optimizer_step_succeeded: bool = True,
    save_full_resume: bool = True,
) -> CheckpointRequest:
    model = nn.Linear(2, 1)
    optimizer = SGD(model.parameters(), lr=0.1)
    scheduler = StepLR(optimizer, step_size=2)
    optimizer.step()
    return CheckpointRequest(
        configuration=CheckpointConfiguration(
            directory=directory,
            schedule=TokenThresholdSchedule((5, 10, 20)),
            save_full_resume=save_full_resume,
        ),
        metadata=CheckpointMetadata(
            model_config={"architecture": "tiny-linear", "input_features": 2},
            validation_metadata={"validation_loss": 1.25},
            run_metadata={"run_name": "checkpoint-test"},
        ),
        state=TrainingCheckpointState(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=17,
            tokens_seen=tokens_seen,
            next_threshold_index=next_threshold_index,
            loader_state=SequentialPileLoaderState(3, 4),
            rng_state=torch.tensor((7, 8), dtype=torch.uint8),
        ),
        optimizer_step_succeeded=optimizer_step_succeeded,
    )


def test_default_schedule_uses_the_selected_doubling_token_thresholds() -> None:
    # Given: the default production threshold schedule
    schedule = TokenThresholdSchedule()

    # When: its deterministic thresholds are inspected
    thresholds = schedule.thresholds

    # Then: model-only evaluations occur at 0.5B tokens and each doubling after it
    assert thresholds == (
        500_000_000,
        1_000_000_000,
        2_000_000_000,
        4_000_000_000,
        8_000_000_000,
    )
    assert thresholds == DEFAULT_TOKEN_THRESHOLDS


def test_checkpointing_saves_each_crossed_model_threshold_and_the_latest_resume(
    tmp_path: Path,
) -> None:
    # Given: a successful step that crosses three fake token thresholds
    request = make_request(tmp_path, tokens_seen=22)

    # When: checkpointing records the completed optimizer step
    result = save_after_optimizer_step(request)

    # Then: every model-only checkpoint is saved while one full-resume checkpoint records the latest target
    assert result.next_threshold_index == 3
    assert tuple(
        checkpoint.target_tokens for checkpoint in result.model_only_checkpoints
    ) == (
        5,
        10,
        20,
    )
    assert tuple(
        checkpoint.path.name for checkpoint in result.model_only_checkpoints
    ) == (
        "model_tokens_000000000005.pt",
        "model_tokens_000000000010.pt",
        "model_tokens_000000000020.pt",
    )
    assert result.full_resume_checkpoint is not None
    assert result.full_resume_checkpoint.path.name == "resume_tokens_000000000020.pt"

    model_payload = torch.load(
        result.model_only_checkpoints[-1].path,
        weights_only=True,
    )
    resume_payload = torch.load(result.full_resume_checkpoint.path, weights_only=True)
    assert model_payload["target_tokens"] == 20
    assert model_payload["actual_tokens"] == 22
    assert "optimizer_state" not in model_payload
    assert model_payload["model_config"] == {
        "architecture": "tiny-linear",
        "input_features": 2,
    }
    assert model_payload["validation_metadata"] == {"validation_loss": 1.25}
    assert set(model_payload["model_state"]) == {"weight", "bias"}
    assert resume_payload["target_tokens"] == 20
    assert resume_payload["actual_tokens"] == 22
    assert resume_payload["tokens_seen"] == 22
    assert resume_payload["step"] == 17
    assert resume_payload["next_threshold_index"] == 3
    assert resume_payload["loader_state"] == {
        "sequence_index": 3,
        "offset_within_sequence": 4,
    }
    assert resume_payload["run_metadata"] == {"run_name": "checkpoint-test"}
    assert "optimizer_state" in resume_payload
    assert resume_payload["scheduler_state"] is not None
    assert torch.equal(
        resume_payload["rng_state"], torch.tensor((7, 8), dtype=torch.uint8)
    )


def test_checkpointing_does_not_save_before_optimizer_step_succeeds(
    tmp_path: Path,
) -> None:
    # Given: a batch that crossed a threshold before its optimizer step succeeded
    request = make_request(tmp_path, tokens_seen=5, optimizer_step_succeeded=False)

    # When: the failed step is reported to checkpointing
    result = save_after_optimizer_step(request)

    # Then: no threshold is consumed and no checkpoint artifact is written
    assert result.next_threshold_index == 0
    assert result.model_only_checkpoints == ()
    assert result.full_resume_checkpoint is None
    assert tuple(tmp_path.iterdir()) == ()


def test_checkpointing_can_save_model_only_artifacts_without_a_resume_file(
    tmp_path: Path,
) -> None:
    # Given: a successful threshold crossing configured for scaling-evaluation artifacts only
    request = make_request(tmp_path, tokens_seen=5, save_full_resume=False)

    # When: checkpointing records the completed optimizer step
    result = save_after_optimizer_step(request)

    # Then: the model-only artifact is saved without any full-resume payload
    assert tuple(
        checkpoint.target_tokens for checkpoint in result.model_only_checkpoints
    ) == (5,)
    assert result.full_resume_checkpoint is None
    assert tuple(path.name for path in tmp_path.iterdir()) == (
        "model_tokens_000000000005.pt",
    )


def test_checkpointing_refuses_to_overwrite_an_existing_artifact(
    tmp_path: Path,
) -> None:
    # Given: the target model-only path is already occupied
    existing_path = tmp_path / "model_tokens_000000000005.pt"
    existing_path.write_bytes(b"existing")
    request = make_request(tmp_path, tokens_seen=5)

    # When: a successful step attempts to checkpoint at the same target
    with pytest.raises(CheckpointAlreadyExistsError) as error:
        save_after_optimizer_step(request)

    # Then: the existing artifact is preserved and no resume artifact is created
    assert error.value.path == existing_path
    assert existing_path.read_bytes() == b"existing"
    assert not (tmp_path / "resume_tokens_000000000005.pt").exists()
