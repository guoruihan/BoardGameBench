"""Orchestrate isolated native development and frozen course evaluation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import tempfile
import threading
import time

from . import pilot_gateway, pilot_gt
from .course_gateway import MessagesGateway
from .direct_play import public_catalog
from .evaluate import code_identity, file_hash
from .pilot_run import Checkpoints, _write_json, tree_hash, validate_submission
from .pilot_supervisor import Limits, RuntimeMount, SandboxSpec, SandboxSupervisor, minimal_runtime, physical_cpu_ids
from .registry import game_class


PILOT_GAMES = ('harmonies', 'dominion', 'toy_battle', 'clever')
RULES_END = {
    'calico': '\nThe 24 public action features',
    'cascadia': '\n## Validation',
    'century_a_new_world': '\n## Verification and baseline',
    'century_spice_road': '\nTests exercise',
    'clever': '\nValidation:',
    'dominion': 'Snapshots are',
    'el_dorado': '\n## Verification',
    'gizmos': '\n## Checkpoint and snapshot migration',
    'jaipur': '\n### Exact-tie audit',
    'machi_koro': '\n`tests/families/test_machi_koro.py`',
    'patchwork': '\nBoards and placement legality',
    'splendor': '\nTests cover',
    'stone_age': '\n## Validation',
    'targi': '\n## Checks and reproduction',
    'toy_battle': 'Feature zero',
}
RULES_OMIT = {'el_dorado': 'The baseline uses', 'gizmos': 'Observed development regression:'}
GAMES = (*PILOT_GAMES, *(game for game in RULES_END if game not in PILOT_GAMES))
PILOT_MODELS = {'gpt-6.2-sol': 'codex', 'gpt-6-luna': 'codex',
                'claude-sonnet-5-5': 'claude', 'claude-haiku-5-5': 'claude'}
ADDED_MODELS = {'gpt-6-astra': 'codex', 'gpt-6-sol': 'codex', 'gpt-5.6-sol': 'codex',
                'claude-opus-5-5': 'claude', 'claude-opus-5': 'claude'}
MODELS = PILOT_MODELS | ADDED_MODELS
TIERS = ('weak', 'middle', 'strong')
K_LEVELS = (0, 2, 1, 4)
SOURCE = Path(__file__).resolve().parents[3]
DEV_SECONDS = 45 * 60
DEV_CORES = 4
DEV_INPUT_TOKENS = 262_144
MODEL_REQUEST_TIMEOUT_SECONDS = 120
TEST_CORES = 2
TEST_SECONDS = 20 * 60
TEST_CPU_SECONDS = 120
TEST_INPUT_TOKENS = 16_000
TEST_OUTPUT_TOKENS = 4096
GIB = 1024 ** 3

TASK = """Develop your own reusable strategy for {game} within this development session.
Read /bench/SDK.md and /bench/rules.md. Printed components and a one-seat example are provided.
You can spend up to four actual games against a fixed opponent. Use the public SDK for actual game
feedback. Analyze, write code, simulate your own approximation, and train locally if useful.
You may work in any order and stop early. The clock includes model and tool time. Save a runnable
/work/submission/main.py early, then improve it. Other files and a short strategy note can be included
in /work/submission. A fresh copy of this folder is used in each hidden game.
It must complete K=0 games without consulting the model. In K=1,2,4 games you can request optional
consultations through the SDK, which will limit calls. Choose consultation timing yourself.
Use only the supplied seat-visible material. The submission will run as an autonomous Python
program with /bench on PYTHONPATH. Use the appropriate SDK to play the entire game.
"""

ACCEPTANCE = """This is a diagnostic, independent of the scored batch. Read /bench/SDK.md.
Use a shell tool to create /work/submission/main.py containing this plumbing probe:
from random import Random
from course_sdk import ask, play
import os
rng = Random(23)
def decide(view, legal):
    if int(os.environ['COURSE_MAX_CALLS']) and view['version'] == first[0]:
        assert ask("Return only OK.", request_id="check-once")
        assert ask("Return only OK.", request_id="check-once")
    return rng.randrange(len(legal))
from pilot_client import PilotClient
first = [PilotClient().observe()['version']]
play(decide)
Then run a Python tool command that calls PilotClient().new_game() once and reads the observation.
Stop after observing it. The program is only a plumbing probe.
"""

SDK = """# Workspace SDK

The files rules.md, catalog.json and example.json contain the original game rules, printed
components and a short actual trajectory viewed from one seat. The example is illustrative.

Use the public Python SDK from Bash or Python. Read /bench/pilot_client.py and /bench/course_sdk.py
as needed. The trusted service starts independent original games. You get the actions for your seat
and the observation under that seat's rules. A legal action page has versioned rows with action_index
and action. Use an action index from the latest version. Opponent turns and forced actions advance
automatically. Call game.new_game() to open a practice game. A started or aborted
game consumes one of the four slots. Use game.status() and game.history() to collect feedback.

Example submission/main.py structure

    from course_sdk import play, ask, note_fallback
    import os
    # Implement pick using view['observation'], your own resources and all legal rows.
    # Return legal[row]['action_index']. play() handles pagination and game progression.
    # COURSE_MAX_CALLS holds the match's consultation ceiling.
    # ask(prompt, max_output_tokens=1024, request_id=...) uses the fixed model.
    # On temporary transport trouble reuse a request ID with the same prompt and limit.
    # Use note_fallback('your reason') if you fall back to the local policy.
    play(pick)

Development and deployed programs run in isolated workspaces. Stdlib Python and the local C/C++
toolchain are provided. Preserve helper files and weights alongside main.py and use paths relative
to __file__ for them. The files under /bench are mounted read-only.
"""


def matchup_plan(games=PILOT_GAMES, models=tuple(PILOT_MODELS), repetitions=8, tiers=TIERS):
    if type(repetitions) is not int or repetitions < 2 or repetitions % 2:
        raise ValueError('A schedule needs an even number of games to balance seats')
    return [dict(game=game, model=model, tier=tier, k=k, seat=index % 2,
                 match=f'{tier}-k{k}-{index:02d}')
            for game in games for model in models for k in K_LEVELS
            for tier in tiers for index in range(repetitions)]


def public_rules(game, repo):
    if game == 'harmonies':
        return (repo/'docs/v2/pilot/Harmonies_Known_Rules.md').read_text()
    rules = (repo/'docs/v160/games'/f'{game}.md').read_text()
    rules, marker, _ = rules.partition(RULES_END[game])
    if not marker:
        raise ValueError(f'Missing public rules boundary for {game}')
    omit = RULES_OMIT.get(game)
    if omit:
        rules = '\n\n'.join(part for part in rules.split('\n\n')
                            if not part.startswith(omit))
    if game == 'dominion':
        rules += """
Start each turn with one action and one buy. Play actions from hand, then treasures,
then buy from the supply. Copper, Silver and Gold provide one, two and three coins.
Unspent coins, actions and buys expire at cleanup. The next hand is five cards.
Victory points come from total cards owned at the end, including cards in hand and discard.
Estate scores 1, Duchy 3, Province 6 and Curse -1. See catalog.json for costs and effects.
"""
    if game == 'clever':
        rules += """
Both players get one active turn per round. The active player rolls six dice, selects a legal
mark, then sends all lower-faced dice to the platter and rerolls the remaining dice. There
are at most three ordinary selections. The passive player selects one available platter mark
after the active player's extra-die window. White is a wild color, subject to the same rules.

Yellow scores fully marked columns. Blue and green score by number of crosses. Green marks
advance in order and require the printed minimum. Orange writes the selected value times
the printed multiplier. Purple writes increasing values, with a 6 restarting the sequence.
Orange and purple score the sum of entered numbers. Foxes each add the lowest of the five
color scores. Total points decide the winner. Ties favor the largest single-color score.
The JSON catalog contains all printed tracks, rewards and scoring tables.
"""
    return rules.rstrip()+'\n'


def example_trace(game):
    env = game_class(game)()
    env.reset(1439, first_player=0)
    rng = random.Random(7183)
    sample = []
    for _ in range(128):
        if env.outcome()['terminated'] or len(sample) == 6:
            break
        seat = env.current_player
        legal = env.legal_actions(seat)
        index = rng.randrange(len(legal))
        if seat == 0:
            sample.append(dict(observation=env.observe(0), legal_actions=legal, action_index=index))
        env.step(legal[index])
    return sample


def prepare_public(game, public, repo):
    public.mkdir()
    for name in ('pilot_client.py', 'course_sdk.py'):
        shutil.copyfile(Path(__file__).with_name(name), public/name)
    (public/'SDK.md').write_text(SDK)
    (public/'rules.md').write_text(public_rules(game, repo))
    _write_json(public/'catalog.json', public_catalog(game))
    _write_json(public/'example.json', example_trace(game))


@contextmanager
def serving(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class ModelService:
    def __init__(self, stack, model, config, root, sockets):
        if config.get('model', '').rsplit('/', 1)[-1] != model or config.get('reasoning_effort') != 'medium':
            raise ValueError('Private model route and the approved model/effort differ')
        implementation = GatewayFor[MODELS[model]]
        self.gateway = implementation(root, config)
        stack.callback(self.gateway.close)
        self.development_timeout = development_timeout(config)
        self.dev_socket = sockets/f'{model}-dev'
        self.test_socket = sockets/f'{model}-test'
        stack.enter_context(serving(pilot_gateway.make_server(
            self.gateway, unix_socket=self.dev_socket, consultations=True,
            request_timeout_seconds=self.development_timeout)))
        stack.enter_context(serving(pilot_gateway.make_server(
            self.gateway, unix_socket=self.test_socket, consultations=True, consultation_only=True,
            request_timeout_seconds=MODEL_REQUEST_TIMEOUT_SECONDS)))

    def close_account(self, account_id):
        self.gateway.close_model(account_id)
        end = time.monotonic() + max(self.development_timeout, MODEL_REQUEST_TIMEOUT_SECONDS) + 5
        while True:
            status = self.gateway.status(account_id)
            if not status['pending_reservations']['calls'] and not status['preflighting']:
                return status
            if time.monotonic() >= end:
                return status
            time.sleep(.2)


GatewayFor = {'codex': pilot_gateway.Gateway, 'claude': MessagesGateway}


def development_timeout(config):
    seconds = config.get('development_request_timeout_seconds', MODEL_REQUEST_TIMEOUT_SECONDS)
    if type(seconds) is not int or not 0 < seconds <= DEV_SECONDS:
        raise ValueError('Development request timeout must fit the development budget')
    return seconds


def cli_command(tool, model, work):
    if tool == 'codex':
        config = work/'.codex'
        config.mkdir()
        (config/'config.toml').write_text(f'model = "{model}"\n' + """model_reasoning_effort = "medium"
model_provider = "benchmark"
approval_policy = "never"
sandbox_mode = "danger-full-access"
web_search = "disabled"
model_auto_compact_token_limit = 32000
[model_providers.benchmark]
name = "Metered benchmark model"
base_url = "http://127.0.0.1:18080/v1"
env_key = "PILOT_MODEL_TOKEN"
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
""")
        from .pilot_supervisor import WRAPPER
        return [str(WRAPPER), 'exec', '--ephemeral', '--skip-git-repo-check', '--json', '-'], {}
    tools = 'Bash,Read,Write,Edit,Glob,Grep'
    return ['/usr/bin/claude', '-p', '--model', model, '--effort', 'medium',
            '--verbose', '--output-format', 'stream-json', '--no-session-persistence',
            '--setting-sources', '', '--disable-slash-commands', '--strict-mcp-config',
            '--tools', tools, '--allowedTools', tools], {
        'ANTHROPIC_BASE_URL': 'http://127.0.0.1:18080',
        'DISABLE_AUTOUPDATER': '1', 'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
        'ENABLE_TOOL_SEARCH': 'false', 'CLAUDE_CODE_MAX_OUTPUT_TOKENS': '8192',
        'CLAUDE_CODE_AUTO_COMPACT_WINDOW': '60000',
    }


def workspace_env(credentials, model_token, calls):
    return {'PYTHONPATH': '/bench', 'PYTHONDONTWRITEBYTECODE': '1',
            'PILOT_GT_SOCKET': '/run/bench/game', 'PILOT_GT_TOKEN': credentials['token'],
            'PILOT_GT_GENERATION': str(credentials['generation']), 'PILOT_GT_TIMEOUT': '210',
            'PILOT_MODEL_SOCKET': '/run/bench/model', 'PILOT_MODEL_TOKEN': model_token,
            'COURSE_MAX_CALLS': str(calls)}


@contextmanager
def referee(root, game, roster, harmonies, cpu, on_end=None):
    root.mkdir()
    with tempfile.TemporaryDirectory(prefix='course-referee-') as path:
        local = Path(path)/'state'
        pilot_gt.initialize_course(local, game, roster, harmonies_paths=harmonies if game == 'harmonies' else None)
        _write_json(root/'active.json', dict(host=os.uname().nodename, local_ledger=str(local)))
        service = pilot_gt.PilotService(local, opponent_cpu=cpu, on_course_end=on_end)
        socket = Path(path)/'game'
        try:
            with serving(pilot_gt.make_server(service, unix_socket=socket)):
                yield service, socket
        finally:
            service.close()
            for item in local.iterdir():
                if item.is_file() and item.name != 'worker.lock':
                    shutil.copy2(item, root/item.name)
            (root/'active.json').unlink()


def freeze_submission(case, source):
    checkpoints = Checkpoints(case/'frozen', omit_python_cache=True)
    checkpoints.publish(source, 'main.py', set())
    return checkpoints.freeze()


def develop(case, game, model, models, runtime, cores, roster, harmonies, acceptance):
    path = case/'development'
    path.mkdir()
    work = path/'work'
    work.mkdir()
    (work/'submission').mkdir()
    tool = MODELS[model]
    public = case.parent/'public'/game
    command, extra = cli_command(tool, model, work)
    seconds = 240 if acceptance else DEV_SECONDS
    games_limit = 1 if acceptance else 4
    calls = 12 if acceptance else 2**31 - 1
    gate = models.gateway
    account = gate.create_account(f'{game}-development',
        dict(calls=calls, input_tokens=262_144 if acceptance else 2**40,
             output_tokens=24_576 if acceptance else 2**40,
             max_input_tokens=DEV_INPUT_TOKENS, max_output_tokens=8192))
    with referee(path/'referee', game, roster, harmonies, cores[-1]) as (service, socket):
        credentials = pilot_gt.create_run(service.root, phase='smoke' if acceptance else 'development',
                                          budget={'max_gt_games': games_limit}, course_tier='strong')
        environment = workspace_env(credentials, account['token'], calls)
        if tool == 'claude':
            environment['ANTHROPIC_API_KEY'] = account['token']
        environment.update(extra)
        prompt = ACCEPTANCE if acceptance else TASK.format(game=game)
        result = SandboxSupervisor().run(SandboxSpec(
            command, work, public, path/'compute.json', cores[:-1],
            Limits(DEV_CORES*seconds, seconds, 16*GIB, sample_seconds=.2),
            runtime_mounts=runtime, sockets={'game': socket, 'model': models.dev_socket},
            tcp_bridges={18080: 'model'}, env=environment, stdin=(prompt+'\n').encode(),
            stop_requested=lambda: 'gateway_frozen' if gate.status(account['account_id'])['frozen'] else None))
        usage = models.close_account(account['account_id'])
        service.stop(credentials['run_id'], reason='development_closed')
        games = service.report(credentials['run_id'])
    report = dict(game=game, model=model, tool=tool, compute=asdict(result), games=games,
                  model_usage=usage, status='invalid_submission')
    try:
        if result.cleanup_verified and work.joinpath('submission', 'main.py').is_file():
            frozen = freeze_submission(case, work/'submission')
            report['submission_sha256'] = frozen.name
            report['status'] = 'frozen'
            _write_json(path/'result.json', report)
            return frozen
    except (OSError, ValueError) as exc:
        report['submission_error'] = str(exc)
    _write_json(path/'result.json', report)
    return None


def evaluate_case(case, schedule, frozen, models, runtime, cores, roster, harmonies, acceptance):
    digest = tree_hash(frozen)
    if digest != frozen.name:
        raise ValueError('Frozen submission hash mismatch')
    manifest = validate_submission(frozen)
    game = schedule[0]['game']
    gate = models.gateway
    public = case.parent/'public'/game
    tests = case/'test'
    tests.mkdir()
    accounts = {}
    with referee(tests/'referee', game, roster, harmonies, cores[-1],
                 lambda run_id: gate.close_model(accounts[run_id], 'game_ended')) as (service, socket):
        for item in schedule:
            path = tests/item['match']
            path.mkdir()
            work = path/'work'
            work.mkdir()
            shutil.copytree(frozen, work/'submission')
            k = item['k']
            identifier = f"{game}-{item['match']}"
            limits = dict(calls=k, input_tokens=k*TEST_INPUT_TOKENS,
                          output_tokens=k*TEST_OUTPUT_TOKENS,
                          max_input_tokens=TEST_INPUT_TOKENS, max_output_tokens=TEST_OUTPUT_TOKENS)
            account = gate.create_account(identifier, limits)
            credentials = pilot_gt.create_run(service.root, phase='smoke' if acceptance else 'formal', seat=item['seat'],
                                               budget={'max_gt_games': 1, 'model_calls': k},
                                               course_tier=item['tier'])
            credentials = service.rotate_controller(credentials['run_id'], source='program')
            accounts[credentials['run_id']] = identifier
            opened = service.request(credentials['token'], 'referee-open',
                                     dict(method='new_game', generation=credentials['generation']))
            if not opened['ok']:
                raise RuntimeError('Course test referee could not open a game')
            result = SandboxSupervisor().run(SandboxSpec(
                ['/usr/bin/python3', '/work/submission/'+manifest['program_entry']],
                work, public, path/'compute.json', cores[:-1],
                Limits(TEST_CPU_SECONDS, TEST_SECONDS, 8*GIB, sample_seconds=.2),
                runtime_mounts=runtime, sockets={'game': socket, 'model': models.test_socket},
                env=workspace_env(credentials, account['token'], k)))
            usage = models.close_account(identifier)
            service.stop(credentials['run_id'], reason=('agent_failure' if result.reason == 'exited'
                                                        else result.reason))
            games = service.report(credentials['run_id'])
            outcomes = games['outcomes']
            state = outcomes[-1] if outcomes else {'status': 'game_not_started'}
            if state['status'] == 'complete' and (not result.cleanup_verified or result.exit_code != 0):
                state = {'status': 'agent_cleanup_failure'}
            row = dict(**item, **state, submission_sha256=digest, compute=asdict(result),
                       model_usage=usage, referee_run_id=credentials['run_id'],
                       private_openings=games['private_openings'])
            _write_json(path/'result.json', row)
            print(f"{game} {item['model']} {item['match']} {row['status']}", flush=True)


def cpu_slots(dev_workers, test_workers):
    dev_width, test_width = DEV_CORES+1, TEST_CORES+1
    dev_count = dev_workers*dev_width
    cpus = physical_cpu_ids(dev_count+test_workers*test_width)
    return ([cpus[start:start+dev_width] for start in range(0, dev_count, dev_width)],
            [cpus[start:start+test_width] for start in range(dev_count, len(cpus), test_width)])


WORKER_CPUS = ()


def worker_slot(queue):
    global WORKER_CPUS
    WORKER_CPUS = queue.get()
    os.sched_setaffinity(0, WORKER_CPUS)


def run_stage(case, game, model, route, runtime, roster, harmonies, acceptance, schedule=None, frozen=None):
    # Each worker has one referee in flight. Child CPU accounting for Harmonies
    # cannot include another game's native planner subprocesses.
    with ExitStack() as stack:
        sockets = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='course-model-')))
        stage = 'development' if frozen is None else 'test'
        models = ModelService(stack, model, route, case/f'{stage}-model', sockets)
        if frozen is None:
            return develop(case, game, model, models, runtime, WORKER_CPUS,
                           roster, harmonies, acceptance)
        return evaluate_case(case, schedule, frozen, models, runtime, WORKER_CPUS,
                             roster, harmonies, acceptance)


def summarize_matches(plan, rows):
    fields = ('game', 'model', 'tier', 'k')
    def identity(row):
        return tuple(row[key] for key in fields)

    counts = Counter(map(identity, plan))
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[identity(row)].append(row)
    summary = []
    for key, expected in sorted(counts.items()):
        cell = by_cell[key]
        scores = [row for row in cell if row['status']=='complete']
        margins = [row['own_score']-row['opponent_score'] for row in scores
                   if row.get('own_score') is not None and row.get('opponent_score') is not None]
        summary.append(dict(zip(fields,key), planned=expected, recorded=len(cell), complete=len(scores),
            statuses=dict(Counter(row['status'] for row in cell)),
            win_points=sum(row['win_points'] for row in scores) if scores else None,
            mean_score_margin=sum(margins)/len(margins) if margins else None,
            model_requests=sum(row['model_usage']['usage']['calls'] for row in cell)))
    return summary


def previous_cases(root, schedule, roster):
    """Carry forward complete games and locate submissions stopped by cache files."""
    plan = json.loads((root/'plan.json').read_text())
    if plan['acceptance'] or plan['opponent_roster_sha256'] != file_hash(roster):
        raise ValueError('Previous batch does not match the formal opponent roster')
    summary = json.loads((root/'summary.json').read_text())
    expected = defaultdict(dict)
    for row in schedule:
        expected[row['game'], row['model']][row['match']] = row
    carried, recovered = {}, {}
    for item in summary['cases']:
        key = item['game'], item['model']
        if key not in expected:
            continue
        previous = root/f'{key[0]}__{key[1]}'
        if item['status'] == 'evaluated':
            rows = [json.loads(path.read_text()) for path in previous.glob('test/*/result.json')]
            entries = expected[key]
            if Counter(row['match'] for row in rows) != Counter(entries.keys()) or any(
                row['status'] != 'complete' or
                any(row[field] != value for field, value in entries[row['match']].items())
                for row in rows
            ):
                raise ValueError(f'Previous results do not cover the complete schedule for {key}')
            carried[key] = rows
        elif item['status'] == 'invalid_submission':
            development = previous/'development'
            result = json.loads((development/'result.json').read_text())
            if (result.get('submission_error') != 'private state/cache directories cannot be submitted'
                    or not result['compute']['cleanup_verified']):
                raise ValueError(f'Previous submission is not eligible for cache recovery for {key}')
            recovered[key] = development/'work'/'submission'
        else:
            raise ValueError(f'Previous batch disposition needs review for {key}: {item["status"]}')
    return carried, recovered


def selected_cases(games, models, source=None):
    if source is None:
        return tuple(dict.fromkeys((game, model) for game in games for model in models))
    rows = json.loads(source.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Case file must contain a nonempty list of game and model pairs')
    pairs = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {'game', 'model'}
                or row['game'] not in GAMES or not isinstance(row['model'], str) or row['model'] not in MODELS):
            raise ValueError('Unknown game or model in case file')
        pairs.append((row['game'], row['model']))
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate game and model pair in case file')
    return tuple(pairs)


def run(args):
    repo = args.repo.resolve()
    roster = repo/'configs/v2/white_box_difficulty_v3.json'
    harmonies = (args.harmonies_p0 or repo/'outputs/v2/p0_search_explore_20261129',
                 args.harmonies_weak or repo/'outputs/v2/tier_calibration_20261201/harmonies/immediate')
    pairs = selected_cases(args.games, args.models, getattr(args, 'cases_file', None))
    games = tuple(dict.fromkeys(game for game, _ in pairs))
    selected = tuple(dict.fromkeys(model for _, model in pairs))
    schedule = [row for game, model in pairs for row in matchup_plan(
        (game,), (model,), repetitions=2 if args.acceptance else 8,
        tiers=('weak',) if args.acceptance else TIERS)]
    entries = defaultdict(list)
    for row in schedule:
        entries[row['game'], row['model']].append(row)
    previous = args.continue_from.resolve(strict=True) if args.continue_from else None
    carried, recovered = previous_cases(previous, schedule, roster) if previous else ({}, {})
    routes = json.loads(args.private_routes.read_text())
    path = args.root.resolve()
    path.mkdir(mode=0o700)
    _write_json(path/'plan.json', dict(matches=schedule, acceptance=args.acceptance,
               models={m: dict(tool=MODELS[m], effort='medium',
                               development_request_timeout_seconds=development_timeout(routes[m]))
                       for m in selected},
               opponent_roster_sha256=file_hash(roster), source=code_identity(),
               source_commit=args.source_commit,
               previous_batch=str(previous) if previous else None,
               cases=[dict(game=game, model=model,
                           action=('carry' if (game, model) in carried else
                                   'recover' if (game, model) in recovered else 'develop'))
                      for game, model in entries],
               development_seconds=240 if args.acceptance else DEV_SECONDS))
    public = path/'public'
    public.mkdir()
    for game in games:
        prepare_public(game, public/game, repo)
    plain = minimal_runtime(include_compiler=True)
    runtimes = {}
    if any(MODELS[m]=='codex' for m in selected):
        runtimes['codex'] = minimal_runtime(include_codex=True, include_compiler=True)
    if any(MODELS[m]=='claude' for m in selected):
        runtime = RuntimeMount(args.claude_binary.resolve(strict=True), '/usr/bin/claude')
        runtimes['claude'] = minimal_runtime(include_compiler=True, programs=(runtime,))
    combinations = len(pairs)
    dev_workers, test_workers = min(args.dev_workers, combinations), min(args.test_workers, combinations)
    dev_slots, test_slots = cpu_slots(dev_workers, test_workers)
    context = multiprocessing.get_context('spawn')
    with ExitStack() as stack:
        manager = stack.enter_context(context.Manager())
        dev_queue, test_queue = manager.Queue(), manager.Queue()
        for cores in dev_slots:
            dev_queue.put(cores)
        for cores in test_slots:
            test_queue.put(cores)
        developers = stack.enter_context(ProcessPoolExecutor(dev_workers, mp_context=context,
                                                             initializer=worker_slot, initargs=(dev_queue,)))
        evaluators = stack.enter_context(ProcessPoolExecutor(test_workers, mp_context=context,
                                                             initializer=worker_slot, initargs=(test_queue,)))

        pending, evaluations, results = {}, {}, []

        def enqueue_evaluation(case, game, model, frozen):
            task = evaluators.submit(run_stage, case, game, model, routes[model], plain, roster,
                                     harmonies, args.acceptance, entries[game, model], frozen)
            evaluations[task] = (game, model)
            print(game, model, 'frozen', frozen.name, flush=True)

        for game, model in entries:
            key = game, model
            if key in carried:
                results.append(dict(game=game, model=model, status='evaluated', previous_batch=str(previous)))
                continue
            case = path/f'{game}__{model}'
            case.mkdir()
            if key in recovered:
                source = recovered[key]
                try:
                    frozen = freeze_submission(case, source)
                    _write_json(case/'recovery.json', dict(source=str(source), submission_sha256=frozen.name))
                    enqueue_evaluation(case, game, model, frozen)
                except (OSError, ValueError) as exc:
                    results.append(dict(game=game, model=model, status='recovery_error', error=repr(exc)))
                continue
            task = developers.submit(run_stage, case, game, model, routes[model],
                                     runtimes[MODELS[model]], roster, harmonies, args.acceptance)
            pending[task] = (case, game, model)
        for future in as_completed(pending):
            case, game, model = pending[future]
            try:
                frozen = future.result()
                if frozen is None:
                    results.append(dict(game=game, model=model, status='invalid_submission'))
                    continue
                enqueue_evaluation(case, game, model, frozen)
            except Exception as exc:
                results.append(dict(game=game, model=model, status='development_error', error=repr(exc)))
        for future in as_completed(evaluations):
            game, model = evaluations[future]
            try:
                future.result()
                results.append(dict(game=game, model=model, status='evaluated'))
            except Exception as exc:
                results.append(dict(game=game, model=model, status='evaluation_error', error=repr(exc)))
        rows = [json.loads(item.read_text()) for item in path.glob('*/test/*/result.json')]
        rows.extend(row for matches in carried.values() for row in matches)
        _write_json(path/'summary.json', dict(cases=results, panels=summarize_matches(schedule, rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--private-routes', required=True, type=Path)
    parser.add_argument('--repo', type=Path, default=SOURCE)
    parser.add_argument('--source-commit', help='Origin of an evaluator source archive')
    parser.add_argument('--continue-from', type=Path,
                        help='Completed formal batch to carry forward and recover cache-only submissions from')
    parser.add_argument('--harmonies-p0', type=Path)
    parser.add_argument('--harmonies-weak', type=Path)
    parser.add_argument('--claude-binary', type=Path, default=Path(shutil.which('claude') or 'claude'))
    parser.add_argument('--games', nargs='+', choices=GAMES)
    parser.add_argument('--models', nargs='+', choices=MODELS)
    parser.add_argument('--cases-file', type=Path,
                        help='JSON list of exact game and model pairs to schedule')
    parser.add_argument('--dev-workers', type=int, default=4)
    parser.add_argument('--test-workers', type=int, default=8)
    parser.add_argument('--acceptance', action='store_true')
    args = parser.parse_args()
    if min(args.dev_workers, args.test_workers) < 1:
        parser.error('Worker counts must be positive')
    if args.acceptance and args.continue_from:
        parser.error('A formal batch cannot be continued in acceptance mode')
    if args.cases_file and (args.games or args.models):
        parser.error('--cases-file selects the pairs instead of --games and --models')
    args.games = args.games or PILOT_GAMES
    args.models = args.models or tuple(PILOT_MODELS)
    run(args)


if __name__ == '__main__':
    main()
