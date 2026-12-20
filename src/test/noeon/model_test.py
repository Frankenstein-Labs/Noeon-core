import pytest
import torch

from noeon_core.nn import (
    Attention,
    NoeonCausalLMOutput,
    NoeonDenseConfig,
    NoeonEngineer,
    RMSNorm,
    Transformer,
)
from noeon_core.tokenizer import NoeonTokenizer
from noeon_core.train import causal_sanity_check


@pytest.fixture(scope="module")
def tiny_model() -> NoeonEngineer:
    return NoeonDenseConfig.tiny().build()


def _labels(input_ids: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [input_ids[:, 1:], torch.full((input_ids.shape[0], 1), -100, dtype=torch.long)],
        dim=1,
    )


def test_random_initialization_is_non_trivial(tiny_model: NoeonEngineer):
    tensors = [p.detach() for p in tiny_model.parameters()]
    assert tensors
    assert all(torch.isfinite(t).all() for t in tensors)
    assert any(t.abs().sum().item() > 0 for t in tensors)
    assert not hasattr(NoeonEngineer, "from_pretrained")


def test_same_seed_is_reproducible_and_different_seed_differs():
    first = NoeonDenseConfig.tiny(init_seed=11).build()
    second = NoeonDenseConfig.tiny(init_seed=11).build()
    third = NoeonDenseConfig.tiny(init_seed=12).build()

    first_state = first.state_dict()
    second_state = second.state_dict()
    third_state = third.state_dict()
    assert all(torch.equal(first_state[k], second_state[k]) for k in first_state)
    assert any(not torch.equal(first_state[k], third_state[k]) for k in first_state)


def test_reset_parameters_changes_weights():
    model = NoeonDenseConfig.tiny().build()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.reset_parameters(seed=123)
    after = model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_forward_logits_shape(tiny_model: NoeonEngineer):
    input_ids = torch.randint(0, tiny_model.vocab_size, (2, 9))
    logits = tiny_model(input_ids)
    assert logits.shape == (2, 9, tiny_model.vocab_size)
    assert torch.isfinite(logits).all()


def test_causal_loss_is_finite_and_backward_flows(tiny_model: NoeonEngineer):
    input_ids = torch.randint(0, tiny_model.vocab_size, (2, 9))
    output = tiny_model(input_ids, labels=_labels(input_ids))
    assert isinstance(output, NoeonCausalLMOutput)
    assert output.logits is not None
    assert output.logits.shape == (2, 9, tiny_model.vocab_size)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.ce_loss)
    assert output.loss.item() > 0

    tiny_model.zero_grad(set_to_none=True)
    output.loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in tiny_model.parameters()
    )


def test_causality_future_tokens_do_not_change_past_logits(tiny_model: NoeonEngineer):
    result = causal_sanity_check(tiny_model, batch_size=1, seq_len=12, seed=7)
    assert result["earlier_max_abs_diff"] == pytest.approx(0.0, abs=1e-6)
    assert result["final_max_abs_diff"] > 0


def test_parameter_report(tiny_model: NoeonEngineer):
    report = tiny_model.parameter_report()
    assert report["total"] == tiny_model.num_params
    assert report["embedding"] + report["non_embedding"] == report["total"]
    assert report["trainable"] == report["total"]


def test_forward_text_with_attached_tokenizer():
    tokenizer = NoeonTokenizer.train(
        ["hello world\n"] * 100, vocab_size=512, min_frequency=1
    )
    model = NoeonDenseConfig.tiny(vocab_size=512).build(tokenizer=tokenizer)
    logits = model.forward_text("hello world")
    assert logits.shape[0] == 1
    assert logits.shape[-1] == 512
    with pytest.raises(RuntimeError, match="No tokenizer"):
        NoeonDenseConfig.tiny().build().forward_text("hello")


def test_preserved_engine_primitives_are_exposed():
    for cls in (Transformer, Attention, RMSNorm):
        assert issubclass(cls, torch.nn.Module)
