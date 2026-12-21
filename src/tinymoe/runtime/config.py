"""Configuration shared by Pilot measurements and registered runs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from tinymoe.contracts import FeedForwardSpec, ModelSpec


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    seeds: tuple[int, ...]
    micro_batch_size: int
    gradient_accumulation_steps: int
    planned_steps: int
    learning_rate: float
    warmup_steps: int
    minimum_lr_ratio: float
    weight_decay: float
    betas: tuple[float, float]
    gradient_clip_norm: float
    precision: str
    latest_checkpoint_every_steps: int
    monitor_tokens: int = 262144
    monitor_interval_steps: int = 500
    keep_best: bool = True


@dataclass(frozen=True, slots=True)
class ExperimentSpecs:
    model: ModelSpec
    training: TrainingSpec
    group_name: str
    config_fingerprint: str
    stream_lengths: tuple[int, int, int] = ()
    expected_python: str = ""

    @property
    def tokens_per_step(self) -> int:
        t = self.training
        return self.model.context_length * t.micro_batch_size * t.gradient_accumulation_steps


# Group names have fixed semantics even if a modified YAML is internally consistent.
GROUPS = {
    "dense": FeedForwardSpec("dense", 1024, 0, 0, 0, 0.0),
    "standard_moe": FeedForwardSpec("routed_moe", 512, 0, 8, 2, 0.01),
    "fine_grained_only": FeedForwardSpec("routed_moe", 256, 0, 16, 4, 0.01),
    "deepseekmoe_full": FeedForwardSpec("shared_and_routed_moe", 256, 1, 15, 3, 0.01),
    "deepseekmoe_no_balance": FeedForwardSpec("shared_and_routed_moe", 256, 1, 15, 3, 0.0),
}


def _require(values, **expected):
    for name, value in expected.items():
        if values.get(name) != value:
            raise ValueError(f"{name} must be {value!r}, got {values.get(name)!r}")


def load_experiment_specs(
    common_path: Path,
    group_path: Path,
    *,
    pilot_learning_rate: float | None = None,
) -> ExperimentSpecs:
    """A Pilot must explicitly supply a candidate. Formal runs require a selection."""
    common, group = (
        yaml.safe_load(Path(p).read_text(encoding="utf-8")) for p in (common_path, group_path)
    )
    m, t, f = common["model"], common["training"], group["ffn"]
    c, e, data = common["checkpointing"], common["evaluation"], common["data"]
    name = group["run_group"]
    if name not in GROUPS:
        raise ValueError(f"Unknown run_group {name}")
    ff = GROUPS[name]
    _require(
        f,
        kind="dense_swiglu" if ff.kind == "dense" else ff.kind,
        expert_width=ff.expert_width,
        shared_experts=ff.shared_experts,
        activated_shared_experts=ff.shared_experts,
        routed_experts=ff.routed_experts,
        routed_top_k=ff.routed_top_k,
        balance_alpha=ff.balance_alpha,
        balance_loss_enabled=ff.balance_alpha > 0,
        activated_ffn_width=1024,
        total_ffn_width=1024 if ff.kind == "dense" else 4096,
    )
    if any(
        f.get(k)
        for k in (
            "shared_expert_weighted",
            "shared_expert_in_router_softmax",
            "device_level_balance_loss",
        )
    ):
        raise ValueError("Unsupported expert routing settings")
    _require(
        m,
        architecture="decoder_only_transformer",
        attention="causal_multi_head_self_attention",
        position_encoding="rope",
        normalization="pre_rmsnorm",
        ffn_activation="swiglu",
        ffn_bias=False,
        tie_input_output_embeddings=True,
        dropout=0.0,
        vocabulary_size=50257,
        num_layers=6,
        d_model=384,
        head_dim=64,
        num_attention_heads=6,
        context_length=256,
    )
    model = ModelSpec(
        m["vocabulary_size"],
        m["d_model"],
        m["num_layers"],
        m["num_attention_heads"],
        m["head_dim"],
        m["context_length"],
        m["dropout"],
        ff,
    )
    _require(
        t,
        optimizer="adamw",
        seeds=[1337, 2025, 2026],
        precision="fp16_amp_with_grad_scaler",
        router_and_aux_compute_dtype="fp32",
        lr_schedule_after_warmup="cosine",
        auxiliary_loss_aggregation="arithmetic_mean_over_moe_layers",
        learning_rate_candidates=[0.0003, 0.0006, 0.001],
        early_stopping_for_primary_results=False,
    )
    _require(
        c,
        overwrite_latest=True,
        keep_best_by_validation_dev_loss=True,
        primary_final_checkpoint="fixed_budget_final",
    )
    _require(data, storage_dtype="uint16", packed_stream=True)
    lr = t["selected_learning_rate"] if pilot_learning_rate is None else pilot_learning_rate
    if lr not in t["learning_rate_candidates"]:
        raise ValueError("Set selected_learning_rate after Pilot or supply a valid Pilot candidate")
    lengths = tuple(
        data[k] for k in ("train_tokens", "validation_dev_tokens", "validation_test_tokens")
    )
    training = TrainingSpec(
        tuple(t["seeds"]),
        t["micro_batch_size"],
        t["gradient_accumulation_steps"],
        t["planned_steps"],
        lr,
        t["warmup_steps"],
        t["minimum_lr_ratio"],
        t["weight_decay"],
        tuple(t["betas"]),
        t["gradient_clip_norm"],
        t["precision"],
        c["latest_every_steps"],
        e["pilot_monitor_tokens"],
        e["pilot_monitor_interval_steps"],
        c["keep_best_by_validation_dev_loss"],
    )
    counts = (
        *lengths,
        training.micro_batch_size,
        training.gradient_accumulation_steps,
        training.planned_steps,
        training.latest_checkpoint_every_steps,
        training.monitor_tokens,
        training.monitor_interval_steps,
    )
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Token, batch and step counts must be positive integers")
    if not (
        0 <= training.warmup_steps < training.planned_steps
        and 0 <= training.minimum_lr_ratio <= 1
        and len(training.betas) == 2
        and all(0 <= b < 1 for b in training.betas)
        and 0 <= training.weight_decay < math.inf
        and 0 < training.gradient_clip_norm < math.inf
    ):
        raise ValueError("Invalid optimizer or schedule parameters")
    encoded = json.dumps([common, group, lr], sort_keys=True, allow_nan=False).encode()
    specs = ExperimentSpecs(
        model,
        training,
        name,
        hashlib.sha256(encoded).hexdigest(),
        lengths,
        common["environment"]["expected_python"],
    )
    budget = specs.tokens_per_step * training.planned_steps
    _require(t, tokens_per_step=specs.tokens_per_step, planned_tokens_consumed=budget)
    if (
        budget >= lengths[0]
        or training.monitor_tokens >= lengths[1]
        or training.monitor_tokens % model.context_length
    ):
        raise ValueError("Invalid stream budget for complete next-token windows")
    return specs
