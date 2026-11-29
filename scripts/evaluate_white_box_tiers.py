"""Run seed-paired white-box calibration for the formal duel games."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

from boardbench.families.evaluate import code_identity, file_hash, pair_statistics
from boardbench.families.joint_pool import verify_pool
from boardbench.families.joint_report import interval
from boardbench.families.registry import game_class
from boardbench.families.simulation import terminated
from boardbench.families.white_box_harmonies_tiers import HarmoniesTierArtifacts, P0_HASHES, WEAK_SHA256


def make_jobs(schedule, games):
    if not isinstance(schedule, list) or not schedule:
        raise ValueError('Schedule must be a nonempty list of matchups')
    jobs = []
    seen = set()
    for panel in schedule:
        if not isinstance(panel, dict) or set(panel) != {'game', 'a', 'b', 'pairs', 'seed_start'}:
            raise ValueError('Each matchup needs game, a, b, pairs and seed_start')
        game, a, b, pairs, start = (panel[key] for key in ('game', 'a', 'b', 'pairs', 'seed_start'))
        if not isinstance(game, str) or game not in games:
            raise ValueError(f'Unsupported calibration game: {game}')
        if not all(isinstance(name, str) and name.strip() for name in (a, b)) or a == b:
            raise ValueError('Each matchup needs two distinct candidate names')
        if type(pairs) is not int or type(start) is not int or pairs < 1 or start < 0:
            raise ValueError('Use positive pair counts and nonnegative seed starts')
        for seed in range(start, start + pairs):
            identity = (game, frozenset((a, b)), seed)
            if identity in seen:
                raise ValueError(f'Repeated matchup seed for {game}, {a}, {b}: {seed}')
            seen.add(identity)
            for orientation in (0, 1):
                jobs.append(dict(game=game, a=a, b=b, seed=seed, orientation=orientation,
                                 seat_names=[a, b] if orientation == 0 else [b, a]))
    return jobs


def initialize(pool, manifest, max_actions, wall_limit, harmonies_paths):
    global POOL, MANIFEST, MAX_ACTIONS, WALL_LIMIT, HARMONIES
    POOL, MANIFEST, MAX_ACTIONS, WALL_LIMIT = pool, manifest, max_actions, wall_limit
    HARMONIES = HarmoniesTierArtifacts(*harmonies_paths) if harmonies_paths else None
    import torch
    torch.set_num_threads(1)


def match(job):
    from boardbench.families.white_box_tiers import make_calibration_policy

    game, seed = job['game'], job['seed']
    env = game_class(game)()
    env.reset(seed, first_player=0)
    cpu, wall = [0., 0.], [0., 0.]
    started = time.monotonic()
    policies = []
    decisions = 0
    status, error = 'decision_limit', None
    try:
        for seat, name in enumerate(job['seat_names']):
            cpu_start, wall_start = time.process_time(), time.monotonic()
            policy = (HARMONIES.make_policy(name, seat) if game == 'harmonies' else
                      make_calibration_policy(game, name, seat, seed, POOL, MANIFEST))
            policies.append(policy)
            cpu[seat] += time.process_time() - cpu_start
            wall[seat] += time.monotonic() - wall_start
        for _ in range(MAX_ACTIONS):
            outcome = env.outcome()
            if outcome.get('unresolved') or outcome.get('unresolved_rule'):
                status = 'unresolved_rule'
                break
            if terminated(env):
                break
            if time.monotonic() - started > WALL_LIMIT:
                status = 'wall_limit'
                break
            seat = env.current_player
            legal = env.legal_actions(seat)
            if not legal:
                status = 'unresolved_rule' if env.observe(seat).get('blocked_reason') else 'no_legal_action'
                break
            cpu_start, wall_start = time.process_time(), time.monotonic()
            try:
                action = policies[seat](env)
            finally:
                cpu[seat] += time.process_time() - cpu_start
                wall[seat] += time.monotonic() - wall_start
            if action not in legal:
                status = 'illegal_action'
                error = f'Seat {seat} ({job["seat_names"][seat]}) returned {action!r}'
                break
            env.step(action)
            decisions += 1
    except Exception as exc:
        status = 'error'
        error = f'{type(exc).__name__}: {exc}'
    if game == 'harmonies':
        for seat, policy in enumerate(policies):
            cpu[seat] = policy.cpu_seconds  # Includes the external planner's child CPU.
            events = set(policy.events) - {'plan'}
            if events and status == 'decision_limit':
                status, error = 'planner_degraded', f'Seat {seat}: {sorted(events)}'
    outcome = env.outcome()
    rewards = None
    if status == 'decision_limit':
        if outcome.get('unresolved') or outcome.get('unresolved_rule'):
            status = 'unresolved_rule'
        elif time.monotonic() - started > WALL_LIMIT:
            status = 'wall_limit'
    if status == 'decision_limit' and outcome['terminated']:
        winners = outcome['winners']
        if winners in ([0], [1], [0, 1], [1, 0]):
            rewards = [0., 0.] if len(winners) == 2 else [1. if p in winners else -1. for p in (0, 1)]
            status = 'complete'
        else:
            status, error = 'invalid_terminal', f'Invalid winners: {winners!r}'
    return dict(**job, result=dict(status=status, outcome=outcome, rewards=rewards, error=error),
                decisions=decisions, policy_cpu=cpu, policy_wall=wall,
                wall_seconds=time.monotonic() - started)


def summarize(rows):
    panels = defaultdict(list)
    for row in rows:
        panels[row['game'], row['a'], row['b']].append(row)
    summary = []
    for (game, a, b), panel in sorted(panels.items()):
        stats = pair_statistics(panel, a)
        completed = [row for row in panel if row['result']['status'] == 'complete']
        points = defaultdict(list)
        for row in completed:
            reward = row['result']['rewards'][row['seat_names'].index(a)]
            points[row['seed']].append((1 + reward) / 2)
        paired_interval = interval([sum(pair) / 2 for pair in points.values() if len(pair) == 2])
        mean_cpu = {name: sum(row['policy_cpu'][row['seat_names'].index(name)] for row in completed)
                    / len(completed) if completed else None for name in (a, b)}
        summary.append(dict(game=game, a=a, b=b, **stats, paired_interval=paired_interval,
                            statuses=dict(sorted(Counter(row['result']['status'] for row in panel).items())),
                            mean_policy_cpu=mean_cpu))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=Path, help='V1.7.4 frozen pool used for legacy reference policies')
    parser.add_argument('schedule', type=Path, help='JSON array of {game, a, b, pairs, seed_start} objects')
    parser.add_argument('out', type=Path, help='Create this new result directory')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--max-actions', type=int, default=4000)
    parser.add_argument('--wall-limit', type=int, default=180)
    parser.add_argument('--harmonies-p0', type=Path, help='Directory with pinned P0 and public bridge')
    parser.add_argument('--harmonies-weak', type=Path, help='Pinned weak Harmonies binary')
    args = parser.parse_args()
    if min(args.workers, args.max_actions, args.wall_limit) < 1:
        parser.error('Worker count, decision cap and wall limit must be positive')
    try:
        manifest = verify_pool(args.pool)
        schedule = json.loads(args.schedule.read_text())
        jobs = make_jobs(schedule, manifest['games'])
        harmony_names = {name for job in jobs if job['game'] == 'harmonies' for name in job['seat_names']}
        if harmony_names and not (harmony_names <= {'strong', 'middle', 'weak'} and args.harmonies_p0
                                  and ('weak' not in harmony_names or args.harmonies_weak)):
            raise ValueError('Harmonies requires valid tier names and their frozen planner artifacts')
        harmonies_paths = (args.harmonies_p0, args.harmonies_weak) if harmony_names else None
        if harmonies_paths:
            HarmoniesTierArtifacts(*harmonies_paths)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True)
    identity = dict(pool=manifest['manifest_sha256'], code=code_identity(),
                    runner_sha256=file_hash(Path(__file__)), schedule=schedule, jobs=jobs,
                    workers=args.workers, max_actions=args.max_actions, wall_limit=args.wall_limit)
    if harmonies_paths:
        identity['harmonies_artifacts'] = dict(P0_HASHES)
        if args.harmonies_weak is not None:
            identity['harmonies_artifacts']['weak'] = WEAK_SHA256
    (args.out/'manifest.json').write_text(json.dumps(identity, indent=2)+'\n')
    rows = []
    with (args.out/'games.jsonl').open('w', buffering=1) as stream, ProcessPoolExecutor(
            args.workers, initializer=initialize,
            initargs=(args.pool, manifest, args.max_actions, args.wall_limit, harmonies_paths)) as executor:
        pending = {executor.submit(match, job): job for job in jobs}
        for future in as_completed(pending):
            try:
                row = future.result()
            except Exception as exc:
                row = dict(**pending[future], result=dict(status='error', error=f'{type(exc).__name__}: {exc}'))
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            if row['result']['status'] != 'complete':
                print(row['game'], row['a'], row['b'], row['seed'], row['orientation'],
                      row['result']['status'], row['result'].get('error') or '', flush=True)
    panels = summarize(rows)
    (args.out/'summary.json').write_text(json.dumps(panels, indent=2, allow_nan=False)+'\n')
    print(f'Completed {sum(row["completed"] for row in panels)}/{len(jobs)} games in {len(panels)} panels.')


if __name__ == '__main__':
    main()
