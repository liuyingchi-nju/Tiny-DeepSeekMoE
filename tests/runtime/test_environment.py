import json

import pytest

from tinymoe.runtime.environment import (
    capture_environment,
    validate_environment,
    write_environment_snapshot,
)


def test_snapshot_captures_required_fields_without_training(tmp_path):
    snapshot = capture_environment()
    assert snapshot.os_name and snapshot.python_version and snapshot.torch_version
    assert len(snapshot.dependency_lock_sha256) == 64
    path = tmp_path / "env.json"
    write_environment_snapshot(snapshot, path)
    first = path.read_bytes()
    validate_environment(snapshot, expected=json.loads(first))
    write_environment_snapshot(snapshot, path)
    assert first == path.read_bytes()


def test_environment_mismatch_is_reported_before_a_formal_run():
    with pytest.raises(ValueError, match="gpu_name.*torch_version"):
        validate_environment(
            capture_environment(), expected={"gpu_name": "Other", "torch_version": "0.0"}
        )
