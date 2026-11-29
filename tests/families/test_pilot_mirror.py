"""Hash-pinned, public-only P0 mirror broker checks."""
import json
from pathlib import Path

import pytest

from boardbench.families.pilot_mirror import MirrorError, MirrorProgram, make_public_outer
from boardbench.families.pilot_run import tree_hash
from boardbench.families.pilot_supervisor import physical_cpu_ids


def source_fixture(root: Path, secret: Path) -> tuple[Path, str]:
    source = root / "source"
    source.mkdir()
    (source / "START_HERE.md").write_text("fixture\n")
    (source / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "entry_mode": "program", "startup_file": "START_HERE.md",
        "program_entry": "match.py", "dependencies": [],
    }))
    (source / "match.py").write_text("print('not imported by mirror')\n")
    (source / "planner_base").write_text(
        "#!/usr/bin/python3\n"
        "sum(i*i for i in range(1_000_000))\n"
    )
    (source / "planner_base").chmod(0o700)
    (source / "play.py").write_text(
        "import os, subprocess\n"
        "from pathlib import Path\n"
        "class Policy:\n"
        " def __init__(self, cap=120): self.cap=cap; self.calls=0\n"
        " def __call__(self, outer, legal):\n"
        "  self.calls+=1\n"
        "  subprocess.run(['/work/submission/planner_base'], check=True)\n"
        f"  if Path({str(secret)!r}).exists() or os.getenv('PILOT_GT_TOKEN') or os.getenv('PILOT_MODEL_TOKEN'): return 1\n"
        "  return outer['observation']['public_choice']\n"
    )
    return source, tree_hash(source)


def legal():
    return [{"action_index": 0, "action": {"type": "choose_bundle", "bundle_id": 0}},
            {"action_index": 1, "action": {"type": "choose_bundle", "bundle_id": 1}}]


def test_make_public_outer_rejects_nonpublic_fields():
    observation = {"public_choice": 0}
    outer = make_public_outer(observation, seat=1, version=4, games=1)
    assert set(outer) == {"seat", "version", "games", "observation", "budget"}
    assert outer["observation"] == observation
    observation["public_choice"] = 1
    assert outer["observation"]["public_choice"] == 0
    with pytest.raises(ValueError, match="legal actions"):
        make_public_outer({"legal_actions": []}, seat=0, version=0, games=1)
    with pytest.raises(ValueError, match="seat"):
        make_public_outer({}, seat=True, version=0, games=1)


def test_mirror_rejects_hash_mismatch_before_runtime_creation(tmp_path):
    source, sha = source_fixture(tmp_path, tmp_path / "hidden")
    sdk = tmp_path / "sdk"; sdk.mkdir()
    root = tmp_path / "mirror"
    with pytest.raises(ValueError, match="hash mismatch"):
        MirrorProgram(root=root, source=source, expected_sha256="a" * 64,
                      sdk_dir=sdk, cpu_ids=physical_cpu_ids(2), seat=0)
    assert not root.exists() and sha != "a" * 64


def test_mirror_sandbox_only_sees_public_input_and_meters_child_cpu(tmp_path):
    # Requires local Unix sockets and bubblewrap; run on the host test executor.
    secret = tmp_path / "hidden-private-gt.json"
    secret.write_text("not mounted\n")
    source, sha = source_fixture(tmp_path, secret)
    sdk = tmp_path / "sdk"; sdk.mkdir()
    broker = MirrorProgram(root=tmp_path / "mirror", source=source,
                           expected_sha256=sha, sdk_dir=sdk,
                           cpu_ids=physical_cpu_ids(2), seat=0,
                           cpu_seconds=5, wall_seconds=30)
    try:
        assert sorted(p.name for p in (broker.root / "work/submission").iterdir()) == ["planner_base", "play.py"]
        for version in (0, 1):
            outer = make_public_outer({"public_choice": 0}, seat=0,
                                      version=version, games=1, cpu_seconds=5)
            assert broker.decide(outer, legal()) == 0
        wrong_seat = make_public_outer({"public_choice": 0}, seat=1,
                                       version=2, games=1, cpu_seconds=5)
        with pytest.raises(MirrorError, match="seat changed"):
            broker.decide(wrong_seat, legal())
        hidden_field = make_public_outer({"public_choice": 0}, seat=0,
                                         version=2, games=1, cpu_seconds=5)
        hidden_field["seed"] = 42
        with pytest.raises(MirrorError, match="top-level"):
            broker.decide(hidden_field, legal())
        assert len((broker.root / "actions.jsonl").read_text().splitlines()) == 2
    finally:
        result = broker.close()
    assert result is not None and result.reason == "exited" and result.exit_code == 0
    assert result.cleanup_verified and result.cpu_seconds > 0.02
    assert broker.failure is None
    assert broker.close() is result
    ledger = json.loads((broker.root / "ledger.json").read_text())
    assert ledger["cpu_seconds"] >= result.cpu_seconds


def test_mirror_illegal_index_fails_closed(tmp_path):
    secret = tmp_path / "private"; secret.write_text("x")
    source, sha = source_fixture(tmp_path, secret)
    sdk = tmp_path / "sdk"; sdk.mkdir()
    broker = MirrorProgram(root=tmp_path / "mirror", source=source,
                           expected_sha256=sha, sdk_dir=sdk,
                           cpu_ids=physical_cpu_ids(2), seat=1,
                           cpu_seconds=5, wall_seconds=30)
    try:
        outer = make_public_outer({"public_choice": 99}, seat=1,
                                  version=0, games=1, cpu_seconds=5)
        with pytest.raises(MirrorError, match="illegal action index"):
            broker.decide(outer, legal())
        assert broker.failure == "illegal_action_index"
    finally:
        result = broker.close()
    assert result is not None and result.cleanup_verified
