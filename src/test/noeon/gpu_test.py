import math

import pytest
import torch

from noeon_core.nn import NoeonDenseConfig
from noeon_core.train import ColabT4Config

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_engineer_fp16_forward_backward_on_gpu():
    config = NoeonDenseConfig()
    model = config.build(init_device="cuda")
    model.to("cuda")
    model.train()

    input_ids = torch.randint(0, config.vocab_size, (1, 64), device="cuda")
    labels = torch.cat(
        [input_ids[:, 1:], torch.full((1, 1), -100, dtype=torch.long, device="cuda")],
        dim=1,
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        output = model(input_ids, labels=labels)
    output.loss.backward()

    assert torch.isfinite(output.loss)
    assert math.isfinite(float(output.loss))
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    assert peak_gib < 15.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_colab_estimate_is_not_below_actual_weights():
    estimate = ColabT4Config().estimate_memory()
    weights_gib = NoeonDenseConfig().num_params * 4 / 1024**3
    assert estimate.weights_gib == pytest.approx(weights_gib)
    assert estimate.total_gib > estimate.weights_gib
