import math

import numpy as np
import pytest
import torch

from noeon_core.data import NoeonTokenDataset
from noeon_core.nn import NoeonDenseConfig
from noeon_core.train import (
    ColabT4Config,
    NoeonTrainer,
    causal_sanity_check,
    evaluate_loss,
)


def _dataset(train: bool, n: int = 2048, seq_len: int = 32) -> NoeonTokenDataset:
    tokens = np.random.default_rng(0).integers(0, 256, size=n, dtype=np.uint16)
    return NoeonTokenDataset(tokens, seq_len, train=train, seed=0)


def test_memory_estimate_fits_t4():
    config = ColabT4Config()
    estimate = config.estimate_memory()
    assert estimate.fits
    assert estimate.total_gib < 15.0
    assert estimate.headroom_gib > 0
    assert estimate.params == 135_834_496
    assert any("analytic" in a or "fp32" in a for a in estimate.assumptions)


def test_report_is_honest_about_measurement():
    report = ColabT4Config().report(train_tokens=1_000_000)
    assert report["measured_on_t4"] is False
    assert report["tokens_per_step"] == 32768
    assert report["steps_per_epoch"] == 31
    assert report["memory"]["fits"] is True


def test_olmo_train_module_bridge_builds():
    config = ColabT4Config().to_olmo_train_module_config()
    assert config.rank_microbatch_size == 8
    assert config.max_sequence_length == 1024
    assert config.optim.lr == pytest.approx(3e-4)
    assert config.scheduler is not None


def test_tiny_trainer_runs_two_steps_and_changes_weights():
    model_config = NoeonDenseConfig.tiny(vocab_size=256, max_seq_len=32)
    model = model_config.build()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    config = ColabT4Config(
        model=model_config,
        seq_len=32,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=2,
        warmup_steps=1,
        eval_interval=1,
        eval_batches=1,
        activation_checkpointing=True,
    )
    trainer = NoeonTrainer(model, config, _dataset(True), _dataset(False), device="cpu")
    history = trainer.fit(max_steps=2)
    assert len(history) == 2
    assert all(math.isfinite(record["loss"]) for record in history)
    assert trainer.state.tokens_seen == 2 * 2 * 32 * 2
    assert any(
        not torch.equal(before[k], v) for k, v in model.state_dict().items()
    )


def test_checkpoint_round_trip(tmp_path):
    model_config = NoeonDenseConfig.tiny(vocab_size=256, max_seq_len=32)
    model = model_config.build()
    config = ColabT4Config(
        model=model_config,
        seq_len=32,
        micro_batch_size=1,
        grad_accum_steps=1,
        max_steps=1,
        warmup_steps=0,
        activation_checkpointing=False,
    )
    trainer = NoeonTrainer(model, config, _dataset(True), device="cpu")
    trainer.fit(max_steps=1)
    path = trainer.save_checkpoint(tmp_path / "checkpoint.pt")
    assert path.is_file()

    restored = NoeonTrainer(
        model_config.build(), config, _dataset(True), device="cpu"
    )
    restored.load_checkpoint(path)
    assert restored.state.step == trainer.state.step
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[key])


def test_evaluate_loss_and_causal_check():
    model = NoeonDenseConfig.tiny(vocab_size=256, max_seq_len=32).build()
    dataset = _dataset(False)
    result = evaluate_loss(model, dataset, batch_size=2, max_batches=1)
    assert result.tokens == 2 * 32
    assert math.isfinite(result.loss)
    assert result.perplexity > 0
    assert result.bits_per_token == pytest.approx(result.loss / math.log(2.0))

    sanity = causal_sanity_check(model, batch_size=1, seq_len=8, seed=1)
    assert sanity["earlier_max_abs_diff"] == pytest.approx(0.0, abs=1e-6)
    assert sanity["final_max_abs_diff"] > 0
