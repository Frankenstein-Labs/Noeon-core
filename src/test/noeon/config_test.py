import pytest

from noeon_core.nn import NoeonDenseConfig, NoeonMoEConfig
from noeon_core.train import ColabT4Config


def test_default_engineer_parameter_count_is_in_target_range():
    config = NoeonDenseConfig()
    assert config.num_params == 135_834_496
    assert 100_000_000 <= config.num_params <= 150_000_000
    assert config.num_non_embedding_params == 128_494_464


def test_default_engineer_shape():
    config = NoeonDenseConfig()
    assert config.d_model == 896
    assert config.n_layers == 12
    assert config.n_heads == 14
    assert config.head_dim == 64
    assert config.vocab_size == 8192
    assert config.max_seq_len == 1024
    assert config.ffn_hidden_size is None  # resolved by the OLMo-core factory


def test_describe_is_json_safe():
    import json

    info = NoeonDenseConfig().describe()
    json.dumps(info)
    assert info["num_params"] == 135_834_496
    assert info["head_dim"] == 64


def test_invalid_head_dimension_is_rejected():
    with pytest.raises(ValueError, match="divisible by n_heads"):
        NoeonDenseConfig(d_model=100, n_heads=7)


def test_invalid_init_std_is_rejected():
    with pytest.raises(ValueError, match="init_std"):
        NoeonDenseConfig(init_std=0.0)


def test_moe_config_is_buildable_and_counted():
    config = NoeonMoEConfig.tiny_moe()
    assert config.num_params > 0
    assert config.num_active_params <= config.num_params
    transformer_config = config.to_transformer_config()
    assert str(transformer_config.name) == "moe"
    model = config.build()
    assert model.num_params == config.num_params


def test_moe_top_k_is_validated():
    with pytest.raises(ValueError, match="top_k"):
        NoeonMoEConfig.tiny_moe(top_k=3)


def test_moe_active_preset_and_dense_preset_guard():
    config = NoeonMoEConfig.active_135m()
    assert config.num_active_params == 135_920_512
    assert config.num_params == 383_646_592
    with pytest.raises(TypeError, match="active_135m"):
        NoeonMoEConfig.engineer_135m()


def test_colab_config_defaults_and_train_module_bridge():
    config = ColabT4Config()
    assert config.tokens_per_step == 8 * 1024 * 4
    assert config.effective_batch_size == 32
    assert config.min_lr == pytest.approx(3e-5)
    assert config.steps_for_tokens(1_000_000) == 31

    train_module_config = config.to_olmo_train_module_config()
    assert train_module_config.rank_microbatch_size == 8
    assert train_module_config.max_sequence_length == 1024
    assert train_module_config.max_grad_norm == 1.0
    assert train_module_config.ac_config is not None


def test_colab_config_rejects_bf16_on_t4():
    with pytest.raises(ValueError, match="bfloat16"):
        ColabT4Config(precision="bf16")


def test_colab_config_rejects_sequence_longer_than_model():
    with pytest.raises(ValueError, match="seq_len"):
        ColabT4Config(seq_len=2048)


def test_colab_config_rejects_invalid_eval_settings():
    with pytest.raises(ValueError, match="eval_interval"):
        ColabT4Config(eval_interval=0)
