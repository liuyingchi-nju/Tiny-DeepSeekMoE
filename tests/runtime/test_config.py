from pathlib import Path

import pytest
import yaml

from tinymoe.runtime.config import load_experiment_specs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
COMMON = CONFIGS / "common.yaml"
DENSE = CONFIGS / "groups/dense.yaml"


def test_frozen_yaml_files_load_to_typed_model_and_training_specs():
    fingerprints = set()
    for path in (CONFIGS / "groups").glob("*.yaml"):
        specs = load_experiment_specs(COMMON, path, pilot_learning_rate=0.0006)
        model, t = specs.model, specs.training
        assert (model.num_layers, model.d_model, model.num_attention_heads, model.head_dim) == (
            6,
            384,
            6,
            64,
        )
        assert (model.vocab_size, model.context_length) == (50257, 256)
        assert specs.tokens_per_step == 8192 and t.planned_steps * specs.tokens_per_step == 39993344
        assert (t.learning_rate, t.monitor_tokens, t.latest_checkpoint_every_steps) == (
            0.0006,
            262144,
            500,
        )
        f = model.feed_forward
        assert f.expert_width * (f.routed_top_k + f.shared_experts or 1) == 1024
        assert f.expert_width * (f.routed_experts + f.shared_experts or 1) == (
            1024 if f.kind == "dense" else 4096
        )
        assert specs.group_name == path.stem
        fingerprints.add(specs.config_fingerprint)
    assert len(fingerprints) == 5


def test_formal_config_rejects_missing_pilot_selected_learning_rate(tmp_path):
    config = yaml.safe_load(COMMON.read_text())
    path = tmp_path / "common.yaml"
    for lr in (None, 0.02, 0.0003):
        config["training"]["selected_learning_rate"] = lr
        path.write_text(yaml.safe_dump(config))
        if lr != 0.0003:
            with pytest.raises(ValueError, match="selected_learning_rate"):
                load_experiment_specs(path, DENSE)
    assert load_experiment_specs(path, DENSE).training.learning_rate == lr
    config["training"]["tokens_per_step"] -= 1
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="tokens_per_step"):
        load_experiment_specs(path, DENSE)
