"""Paired evaluation of rule-based planners against a frozen policy pool."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

from boardbench.families.evaluate import code_identity
from boardbench.families.joint_pool import load_opponent, verify_pool
from boardbench.families.play import policy_seed
from boardbench.families.public_planner import PROFILES, PublicPlanner
from boardbench.families.registry import game_class


def initialize(pool, options, manifest):
    global POOL, OPTIONS, MANIFEST
    POOL, OPTIONS, MANIFEST = pool, options, manifest
    import torch
    torch.set_num_threads(1)


def match(job):
    game, seed, seat = job['game'], job['seed'], job['seat']
    cls = game_class(game)
    env = cls()
    env.reset(seed, first_player=0)
    planner = PublicPlanner(cls, seat, policy_seed(seed, seat), **OPTIONS)
    name = job['opponent']
    other = load_opponent(POOL, game, name, 1-seat, seed, MANIFEST)
    other_search = MANIFEST['games'][game]['members'][name]['spec']['kind'] == 'terminal_search'
    began = time.monotonic()
    wall = [[], []]
    status = 'decision_limit'
    for _ in range(4000):
        if env.outcome()['terminated']:
            status = 'complete'
            break
        if time.monotonic()-began > 180 + (other.seconds if other_search else 0):
            status = 'wall_limit'
            break
        actor = env.current_player
        legal = env.legal_actions(actor)
        if not legal:
            status = 'no_legal_action'
            break
        t = time.monotonic()
        if actor == seat:
            action = planner.decide(env)
        elif other_search:
            action = other.decide(env)
        else:
            action = other.decide(env.observe(actor), legal)
        wall[actor].append(time.monotonic()-t)
        if action not in legal:
            raise ValueError('Planner or opponent returned illegal policy action')
        env.step(action)
    result = env.outcome()
    if result['terminated']:
        status = 'complete'
    if status == 'complete' and planner.spent > planner.seconds:
        status = 'planner_budget_exceeded'
    if status == 'complete' and other_search and other.spent > other.seconds:
        status = 'opponent_budget_exceeded'
    return dict(**job, status=status, outcome=result, score_breakdown=env.score_breakdown(),
                wall_seconds=time.monotonic()-began, policy_wall=wall, planner_cpu=planner.spent,
                search_rounds=planner.total_rounds, search_steps=planner.total_steps,
                searched_decisions=planner.searched, rejected_worlds=planner.rejected_worlds)


def summarize(jobs, rows):
    panels = defaultdict(list)
    for row in rows:
        panels[row['game'], row['opponent']].append(row)
    result = []
    for game, opponent in sorted({(j['game'], j['opponent']) for j in jobs}):
        items = panels[game, opponent]
        complete = [x for x in items if x['status'] == 'complete']
        pairs = defaultdict(list)
        for row in complete:
            pairs[row['seed']].append(row)
        paired = [row for pair in pairs.values() if len(pair) == 2 for row in pair]
        wins = sum(.5 if len(x['outcome']['winners']) == 2
                   else float(x['seat'] in x['outcome']['winners']) for x in paired)
        latencies = sorted(t for row in complete for t in row['policy_wall'][row['seat']])
        result.append(dict(game=game, opponent=opponent,
                           scheduled=sum(j['game'] == game and j['opponent'] == opponent for j in jobs),
                           completed=len(complete), paired_games=len(paired), paired_win_points=wins,
                           statuses={key: sum(x['status'] == key for x in items)
                                     for key in sorted({x['status'] for x in items})},
                           mean_planner_cpu=sum(x['planner_cpu'] for x in complete)/len(complete)
                           if complete else None,
                           planner_wall_p95=latencies[int(.95*(len(latencies)-1))] if latencies else None,
                           mean_rounds=sum(x['search_rounds'] for x in complete)/len(complete)
                           if complete else None,
                           rejected_worlds=sum(x.get('rejected_worlds', 0) for x in items)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--games', nargs='+', choices=sorted(PROFILES), default=sorted(PROFILES))
    parser.add_argument('--opponents', nargs='+', default=['legacy'])
    parser.add_argument('--pairs', type=int, default=4)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--seconds', type=float, default=24.)
    parser.add_argument('--decision-seconds', type=float, default=.14)
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1 or args.seed_start < 0:
        parser.error('Use positive pair/worker counts and nonnegative seed start')
    manifest = verify_pool(args.pool)
    jobs = [dict(game=game, opponent=opponent, seed=seed, seat=seat)
            for seed in range(args.seed_start, args.seed_start+args.pairs)
            for opponent in args.opponents for game in args.games for seat in (0,1)]
    if len({tuple(job.values()) for job in jobs}) != len(jobs):
        parser.error('Duplicate games or opponents')
    for job in jobs:
        if job['opponent'] not in manifest['games'][job['game']]['members']:
            parser.error(f'Unknown frozen opponent for {job["game"]}: {job["opponent"]}')
    options = dict(seconds=args.seconds, decision_seconds=args.decision_seconds)
    args.out.mkdir(parents=True)
    identity = dict(pool=manifest['manifest_sha256'], code=code_identity(), options=options,
                    jobs=jobs, workers=args.workers)
    (args.out/'manifest.json').write_text(json.dumps(identity, indent=2)+'\n')
    rows = []
    with (args.out/'games.jsonl').open('w', buffering=1) as stream, ProcessPoolExecutor(
            args.workers, initializer=initialize, initargs=(args.pool, options, manifest)) as pool:
        pending = {pool.submit(match, job): job for job in jobs}
        for future in as_completed(pending):
            try:
                row = future.result()
            except Exception as exc:
                row = dict(**pending[future], status='error', error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            print(row['game'], row['opponent'], row['seed'], row['seat'], row['status'],
                  row.get('error',''), flush=True)
    (args.out/'summary.json').write_text(json.dumps(summarize(jobs, rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
