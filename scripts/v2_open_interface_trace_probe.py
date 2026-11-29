"""Compare frozen Harmonies proposals on archived public match observations.

No environment is stepped and no model service is called. Each policy instance is
kept for one seat across that seat's full archived sequence. A differing proposal
does not alter the archived continuation, so these are action-disagreement and
replay diagnostics, not counterfactual game results.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import time

from boardbench.families.joint_pool import load_opponent, verify_pool


CANDIDATES = ("legacy", "progress")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def probe_trace(path: Path, pool: Path, manifest: dict) -> dict:
    started = time.monotonic()
    with gzip.open(path, "rt") as stream:
        archive = json.load(stream)
    result = archive["result"]
    job = result["job"]
    if job["game"] != "harmonies" or len(job["names"]) != 2:
        raise ValueError("Expected a two-seat Harmonies trajectory")
    if result["pool_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Trace and frozen pool identities differ")
    if any(name not in CANDIDATES for name in job["names"]):
        raise ValueError("Recorded policy must be legacy or progress")

    # The archived rows contain the acting seat's public observation and legal
    # actions. Never pass another seat's row or a saved private engine snapshot.
    policies = {
        seat: {
            name: load_opponent(pool, "harmonies", name, seat, job["seed"], manifest)
            for name in CANDIDATES
        }
        for seat in (0, 1)
    }
    seats = {
        seat: dict(
            recorded_policy=job["names"][seat],
            decisions=0,
            contested_decisions=0,
            disagreements=0,
            contested_disagreements=0,
            turn_starts=0,
            turn_start_disagreements=0,
            recorded_replay_matches=0,
            errors=[],
        )
        for seat in (0, 1)
    }
    last_turn_index = {0: None, 1: None}
    for trace_index, row in enumerate(archive["trajectory"]):
        seat = row["player"]
        if seat not in (0, 1):
            raise ValueError(f"Invalid seat at trace index {trace_index}")
        observation = row["observation"]
        legal = row["legal_actions"]
        recorded = row["action"]
        if (observation["active_player"] != seat
                or observation["player"] != seat
                or observation["current_player"] != seat):
            raise ValueError(f"Observation seat mismatch at trace index {trace_index}")
        if observation["legal_actions"] != legal or recorded not in legal:
            raise ValueError(f"Archived legal-action mismatch at trace index {trace_index}")

        outputs = {
            name: policies[seat][name].decide(observation, deepcopy(legal))
            for name in CANDIDATES
        }
        for name, action in outputs.items():
            if action not in legal:
                raise ValueError(f"{name} proposed illegal action at trace index {trace_index}")

        record = seats[seat]
        record["decisions"] += 1
        contested = len(legal) > 1
        record["contested_decisions"] += contested
        different = outputs["legacy"] != outputs["progress"]
        record["disagreements"] += different
        record["contested_disagreements"] += different and contested
        turn_index = observation["players"][seat]["turn_index"]
        if turn_index != last_turn_index[seat]:
            record["turn_starts"] += 1
            record["turn_start_disagreements"] += different
            last_turn_index[seat] = turn_index

        replay_match = outputs[record["recorded_policy"]] == recorded
        record["recorded_replay_matches"] += replay_match
        if not replay_match and len(record["errors"]) < 3:
            record["errors"].append(dict(
                trace_index=trace_index,
                decision_index=observation["decision_index"],
                expected=recorded,
                replayed=outputs[record["recorded_policy"]],
            ))

    for record in seats.values():
        record.update(
            disagreement_rate=ratio(record["disagreements"], record["decisions"]),
            contested_disagreement_rate=ratio(
                record["contested_disagreements"], record["contested_decisions"]
            ),
            turn_start_disagreement_rate=ratio(
                record["turn_start_disagreements"], record["turn_starts"]
            ),
            recorded_replay_match_rate=ratio(
                record["recorded_replay_matches"], record["decisions"]
            ),
        )
    return dict(
        trajectory=str(path.resolve()),
        trajectory_sha256=sha256(path),
        job_id=job.get("id"),
        seed=job["seed"],
        status=result["status"],
        recorded_names=job["names"],
        rows=len(archive["trajectory"]),
        seats={str(seat): record for seat, record in seats.items()},
        wall_seconds=time.monotonic() - started,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve previous probe artifacts")

    import torch

    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = verify_pool(args.pool)
    traces = [probe_trace(path, args.pool, manifest) for path in args.trajectory]
    report = dict(
        format="boardbench_open_interface_trace_probe_v1",
        pool_manifest=str((args.pool / "manifest.json").resolve()),
        pool_manifest_file_sha256=sha256(args.pool / "manifest.json"),
        pool_sha256=manifest["manifest_sha256"],
        candidate_policy_ids={
            name: manifest["games"]["harmonies"]["members"][name]["policy_id"]
            for name in CANDIDATES
        },
        traces=traces,
        wall_seconds=time.monotonic() - started,
        interpretation="Archived public-state action disagreement only; no branch outcomes or online LM calls.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    with temporary.open("w") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(args.output)
    print(json.dumps(dict(output=str(args.output), traces=len(traces),
                          decisions=sum(s["decisions"] for t in traces for s in t["seats"].values()),
                          wall_seconds=report["wall_seconds"])))


if __name__ == "__main__":
    main()
