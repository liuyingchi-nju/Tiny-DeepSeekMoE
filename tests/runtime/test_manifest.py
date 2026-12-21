from pathlib import Path

import pytest

from tinymoe.cli.main import main
from tinymoe.runtime.manifest import (
    build_run_manifest,
    load_experiment_matrix,
    verify_run_manifest,
    write_run_manifest,
)

MATRIX = Path(__file__).resolve().parents[2] / "configs/experiment_matrix.csv"


def initial():
    return build_run_manifest(
        registered=load_experiment_matrix(MATRIX)[0],
        config_fingerprint="c" * 64,
        code_commit="d" * 40,
        code_dirty=False,
        data_fingerprints={"train_bin_sha256": "e" * 64},
        environment={"torch_version": "2.1"},
    )


def test_registry_loads_exactly_fifteen_unique_registered_runs(tmp_path):
    rows = load_experiment_matrix(MATRIX)
    assert len({r.run_id for r in rows}) == 15
    assert len({r.run_group for r in rows}) == 5
    assert {r.seed for r in rows} == {1337, 2025, 2026}
    assert all(r.planned_tokens == 39993344 for r in rows)
    broken = tmp_path / "matrix.csv"
    broken.write_text(MATRIX.read_text().replace("dense_s1337", "dense_s2025"))
    with pytest.raises(ValueError, match="unique"):
        load_experiment_matrix(broken)


def test_manifest_does_not_claim_unmeasured_metrics_or_completion(tmp_path):
    m = initial()
    assert m["run"]["status"] == "planned" and m["data"]["consumed_tokens"] is None
    assert not any(m["training"].values()) and m["outcome"]["completed_as_planned"] is None
    assert m["environment"]["torch"] == "2.1"
    path = tmp_path / "manifest.json"
    write_run_manifest(m, path)
    first = path.read_bytes()
    write_run_manifest(initial(), path)
    assert first == path.read_bytes()


def test_verification_detects_missing_hash_artifact_budget_or_terminal_state(tmp_path):
    m = initial()
    m["configuration"]["config_sha256"] = ""
    m["data"]["consumed_tokens"] = 12
    path = tmp_path / "manifest.json"
    write_run_manifest(m, path)
    problems = " ".join(verify_run_manifest(path))
    for key in ("config_sha256", "final_checkpoint", "consumed_tokens", "status"):
        assert key in problems
    assert main(["verify-run", str(path)]) == 1
    path.write_text("{")
    assert verify_run_manifest(path)


def test_complete_synthetic_run_checks_registry_checkpoints_and_csv(tmp_path):
    import shutil
    import torch
    import yaml
    from tinymoe.runtime.checkpoint import CheckpointMetadata, save_checkpoint
    from tinymoe.runtime.config import load_experiment_specs

    configs = tmp_path / "configs"
    shutil.copytree(MATRIX.parent, configs)
    matrix = configs / MATRIX.name
    common = configs / "common.yaml"
    config = yaml.safe_load(common.read_text())
    config["training"].update(
        selected_learning_rate=0.0006, planned_steps=2, warmup_steps=1, planned_tokens_consumed=16384
    )
    common.write_text(yaml.safe_dump(config))
    matrix.write_text(matrix.read_text().replace("39993344", "16384"))
    spec = load_experiment_specs(common, configs / "groups/dense.yaml")
    manifest = initial()
    manifest["configuration"]["config_sha256"] = spec.config_fingerprint
    manifest["run"]["status"] = "completed"
    manifest["outcome"]["completed_as_planned"] = True
    manifest["data"].update(
        planned_tokens=16384,
        consumed_tokens=16384,
        dataset_version="test",
        tokenizer_version="test",
        validation_dev_sha256="a" * 64,
        validation_test_sha256="b" * 64,
    )
    manifest["training"].update(
        planned_steps=2, completed_steps=2, overflow_skipped_steps=0, learning_rate_peak=0.0006
    )
    manifest["environment"].update(
        dependency_lock_sha256="f" * 64, gpu_name="test", os="test", python="test"
    )
    manifest["artifacts"].update(training_metrics_csv="metrics.csv", main_result_row="main.csv")
    model = torch.nn.Linear(2, 2)
    for name in ("final_checkpoint", "latest_checkpoint", "best_dev_checkpoint"):
        manifest["artifacts"][name] = name + ".pt"
        save_checkpoint(
            tmp_path / (name + ".pt"),
            model=model,
            optimizer=torch.optim.AdamW(model.parameters()),
            scaler=None,
            metadata=CheckpointMetadata(
                "dense_s1337", 2, 16384, spec.config_fingerprint, "d" * 40, "e" * 64
            ),
            extra_state={"seed": 1337},
        )
    (tmp_path / "metrics.csv").write_text(
        "run_id,step,tokens_seen,split,language_loss,overflow_skipped\n"
        "dense_s1337,1,8192,train,3,0\ndense_s1337,2,16384,train,2,0\n"
        "dense_s1337,2,16384,validation_dev,1,\n"
    )
    (tmp_path / "main.csv").write_text(
        "run_id,run_group,seed,val_dev_nll,val_dev_ppl,val_test_nll,val_test_ppl\n"
        "dense_s1337,dense,1337,1,2.718,1,2.718\n"
    )
    path = tmp_path / "manifest.json"
    write_run_manifest(manifest, path)
    assert verify_run_manifest(path, matrix=matrix) == ()
    assert main(["verify-run", str(path), "--matrix", str(matrix)]) == 0
    manifest["run"]["seed"] = 2025
    write_run_manifest(manifest, path)
    (tmp_path / "final_checkpoint.pt").write_bytes(b"broken")
    issues = " ".join(verify_run_manifest(path, matrix=matrix))
    assert "seed" in issues and "final_checkpoint" in issues and "main_result_row" in issues


def test_train_dispatch_rejects_unregistered_run_before_model_or_data(tmp_path):
    with pytest.raises(ValueError, match="Unregistered"):
        main(
            [
                "train",
                "--matrix",
                str(MATRIX),
                "--run-id",
                "smoke",
                "--output-dir",
                str(tmp_path),
                "--train-bin",
                "train",
                "--dev-bin",
                "dev",
                "--test-bin",
                "test",
                "--environment",
                "env",
                "--dataset-version",
                "test",
                "--tokenizer-version",
                "test",
                "--monitor-start",
                "0",
                "--decision",
                "test",
            ]
        )
    assert not list(tmp_path.iterdir())
