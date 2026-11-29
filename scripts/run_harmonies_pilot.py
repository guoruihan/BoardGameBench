#!/usr/bin/env python3
"""Run the calibrated isolated native-agent pilot. Private routing stays external."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

from boardbench.families import pilot_gt, pilot_gateway
from boardbench.families.pilot_run import (
    NativePilotAdapter, PilotConfig, PilotRunner, PhaseContext, Budget, Checkpoints,
    DEVELOPMENT_BUDGET, blank_submission, prepare_public_material, export_known_catalog, gateway_callbacks,
    DOSE_PROFILES, tree_hash, validate_submission,
)


def development_budget_for_minutes(minutes, input_tokens=None, output_tokens=None):
    limits = {}
    if minutes is not None:
        if type(minutes) is not int or not 1 <= minutes <= DEVELOPMENT_BUDGET.active_wall_seconds // 60:
            raise ValueError('development minutes must be between 1 and 120')
        limits['active_wall_seconds'] = minutes * 60
    for name, value in (('input', input_tokens), ('output', output_tokens)):
        ceiling = getattr(DEVELOPMENT_BUDGET, f'max_{name}_tokens')
        if value is not None:
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f'development {name} tokens must be between 1 and {ceiling}')
            limits[f'max_{name}_tokens'] = value
    return replace(DEVELOPMENT_BUDGET, **limits)


def read_private_seed_key(path: Path) -> str:
    """Read a private shared cohort key without copying it into public config."""
    raw = Path(path).read_bytes()
    if raw.endswith(b'\n'):
        raw = raw[:-1]
    if len(raw) != 64 or any(byte not in b'0123456789abcdef' for byte in raw):
        raise ValueError('private seed key must be exactly 64 lowercase hex characters')
    return raw.decode('ascii')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--opponent-id', default='legacy',
                        help='Frozen Harmonies pool member, or mirror_p0 with a fixed submission')
    parser.add_argument('--private-upstream', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--acceptance', action='store_true')
    parser.add_argument('--managed-acceptance', action='store_true', help='Force a one-call native quota exit while a managed job publishes')
    parser.add_argument('--frozen-submission', type=Path,
                        help='Evaluate this existing trusted frozen checkpoint without development')
    parser.add_argument('--fixed-submission', type=Path,
                        help='Evaluator-selected program directory for a fresh hash-pinned cohort')
    parser.add_argument('--fixed-submission-sha256',
                        help='Required SHA256 tree hash for --fixed-submission')
    parser.add_argument('--private-seed-key-file', type=Path,
                        help='Private evaluator key file shared by independent paired cohorts')
    parser.add_argument('--control-only', action='store_true', help='Calibrate direct model play without development')
    parser.add_argument('--no-controls', action='store_true', help='Skip the separate direct-model control arm')
    parser.add_argument('--control-profile', choices=('L10', 'L20', 'L40', 'L80'), default='L20')
    parser.add_argument('--calibration-pairs', type=int, default=5)
    parser.add_argument('--test-concurrency', type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument('--development-minutes', type=int, help='Cap active Agent development wall time; default is the existing two hours')
    parser.add_argument('--development-input-tokens', type=int, help='Cap total Agent development input tokens')
    parser.add_argument('--development-output-tokens', type=int, help='Cap total Agent development output tokens')
    parser.add_argument('--development-guidance-file', type=Path, help='Optional L2 development guidance, recorded in the run config')
    parser.add_argument('--starter-submission', type=Path, help='Optional validated L2 submission to revise during development')
    parser.add_argument('--calibration-seats', type=int, nargs='+', choices=(0, 1), default=(0, 1))
    parser.add_argument('--deployment-profiles', nargs='+', choices=('L10', 'L20', 'L40', 'L80', 'L2', *DOSE_PROFILES),
                        default=('L10', 'L20', 'L40'))
    parser.add_argument('--protocol-version')
    parser.add_argument('--model-id', choices=('gpt-6-astra','gpt-5.6-sol','gpt-6.2-astra'), default='gpt-6-astra')
    args = parser.parse_args()
    if args.managed_acceptance:
        args.acceptance = True
    if sum(bool(value) for value in (args.acceptance, args.frozen_submission, args.fixed_submission)) > 1:
        parser.error('--acceptance, --frozen-submission and --fixed-submission are mutually exclusive')
    if bool(args.fixed_submission) != bool(args.fixed_submission_sha256):
        parser.error('--fixed-submission requires --fixed-submission-sha256 and vice versa')
    if args.private_seed_key_file and not args.fixed_submission:
        parser.error('--private-seed-key-file is for fixed evaluator-only cohorts')
    if args.opponent_id == 'mirror_p0' and (not args.fixed_submission or not args.no_controls
                                            or any(profile not in DOSE_PROFILES for profile in args.deployment_profiles)):
        parser.error('mirror_p0 requires fixed P0/P1/P2/P4 program evaluation without controls')
    if args.opponent_id == 'mirror_p0' and args.test_concurrency != 1:
        parser.error('mirror_p0 requires one match per referee; use separate paired referee roots for parallel arms')
    if args.control_only and (args.acceptance or args.frozen_submission or args.fixed_submission):
        parser.error('--control-only cannot combine with acceptance or fixed/frozen evaluation')
    if args.control_only and args.no_controls:
        parser.error('--control-only and --no-controls are mutually exclusive')
    if (args.acceptance or args.control_only or args.frozen_submission or args.fixed_submission) and (args.development_guidance_file or args.starter_submission):
        parser.error('starter submission and guidance require developed-program evaluation')
    if (args.development_guidance_file or args.starter_submission) and args.deployment_profiles != ['L2']:
        parser.error('starter submission and guidance require standalone L2 deployment')
    if len(set(args.deployment_profiles)) != len(args.deployment_profiles):
        parser.error('--deployment-profiles must be unique')
    if any(profile in DOSE_PROFILES for profile in args.deployment_profiles) and not args.no_controls:
        parser.error('P profiles require --no-controls')
    try:
        development_budget = development_budget_for_minutes(
            args.development_minutes, args.development_input_tokens, args.development_output_tokens)
    except ValueError as error:
        parser.error(str(error))
    try:
        guidance = args.development_guidance_file.read_bytes().decode('utf-8') if args.development_guidance_file else ''
        starter = args.starter_submission.resolve(strict=True) if args.starter_submission else None
        if starter is not None:
            validate_submission(starter)
        starter_sha256 = tree_hash(starter) if starter is not None else ''
        if args.fixed_submission:
            validate_submission(args.fixed_submission)
            if tree_hash(args.fixed_submission) != args.fixed_submission_sha256:
                raise ValueError('fixed submission hash mismatch')
        private_seed_key = read_private_seed_key(args.private_seed_key_file) if args.private_seed_key_file else None
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(f'invalid guidance, submission or private seed key: {error}')
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    if time.time() >= args.deadline:
        raise RuntimeError('deadline already reached')
    from boardbench.families.evaluate import archive_source
    from boardbench.families.pilot_supervisor import WRAPPER, runtime_inventory
    provenance = archive_source(root)
    (root/"source_identity.json").write_text(json.dumps(provenance, indent=2))
    identity = pilot_gt.initialize(root/'gt', args.pool, opponent=args.opponent_id,
                                   seed_key=private_seed_key,
                                   mirror_source=args.fixed_submission if args.opponent_id == 'mirror_p0' else None,
                                   mirror_sha256=args.fixed_submission_sha256 if args.opponent_id == 'mirror_p0' else None)
    gt = pilot_gt.PilotService(root/'gt', mirror_sdk_dir=root/'public')
    upstream = json.loads(args.private_upstream.read_text())
    if upstream['model'].split('/')[-1] != args.model_id or upstream.get('reasoning_effort','medium') != 'medium':
        raise ValueError('private route and public model configuration differ')
    gateway = pilot_gateway.Gateway(root/'gateway', upstream)
    servers = []
    with tempfile.TemporaryDirectory(prefix='pilot-sockets-') as sockets:
        gt_socket, model_socket = Path(sockets)/'gt.sock', Path(sockets)/'model.sock'
        servers = [pilot_gt.make_server(gt, unix_socket=gt_socket),
                   pilot_gateway.make_server(gateway, unix_socket=model_socket)]
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        sdk = root/'public'
        prepare_public_material(sdk, Path(pilot_gt.__file__).with_name('pilot_client.py'), [args.rules],
                                two_consultations=args.deployment_profiles == ['L2'] and not args.control_only,
                                program_profiles=tuple(profile for profile in args.deployment_profiles
                                                       if profile in DOSE_PROFILES))
        export_known_catalog(sdk/'rules')
        account, status = gateway_callbacks(gateway)
        adapter = NativePilotAdapter(gt_service=gt, gt_socket=gt_socket, gateway_socket=model_socket,
                                     sdk_dir=sdk, gateway_account=account, gateway_status=status, gateway_close=gateway.close_model,
                                     development_phase='smoke' if args.acceptance else 'development', model_id=args.model_id)
        (root/"runtime_inventory.json").write_text(json.dumps(runtime_inventory(adapter.runtime), indent=2))
        try:
            if args.acceptance:
                base = root/'acceptance'
                work, home = base/'work', base/'home'
                work.mkdir(parents=True); home.mkdir()
                blank_submission(work/'submission')
                budget = Budget(10, 12, 300000, 32000, 8192, 600, 2, 240, 4)
                prompt = (
                    'This is an isolated infrastructure acceptance test, not strategy development. '
                    'Read /bench/SDK.md and inspect the SDK source if needed. Use the Python SDK '
                    'to start one game. Write a Python program that takes at least five legal real '
                    'actions in one execution, always getting the current observation before each action. '
                    'Use any simple legal choices; playing strength is irrelevant. Run it. '
                    'Then write brief infrastructure-only notes in submission/START_HERE.md, keep the '
                    'existing manifest valid, call pilot_control.checkpoint() and pilot_control.finish(). '
                    'Do not open extra games or run more than ten chosen actions. '
                    'The Python executable is python3 and SDK PYTHONPATH is preconfigured.'
                )
                if args.managed_acceptance:
                    budget = Budget(1, 1, 30000, 8192, 8192, 180, 2, 60, 4)
                    (work/'finalize_gate.py').write_text(
                        "import time,pathlib,submission\n"
                        "from pilot_client import PilotClient\n"
                        "time.sleep(5)\n"
                        "client=PilotClient();client.new_game()\n"
                        "client.run(lambda obs,actions: 0,max_actions=5)\n"
                        "p=pathlib.Path('candidate');p.mkdir()\n"
                        "(p/'play.py').write_text('print(42)\\n')\n"
                        "print(submission.publish(directory='candidate',entrypoint='play.py'),flush=True)\n")
                    prompt = ("Infrastructure fault injection only. Execute exactly this command using your shell tool now: "
                              "python3 -c \"import jobs; print(jobs.start(['python3','finalize_gate.py']))\". "
                              "Do not inspect or edit files, do not wait, do not add any other commands. "
                              "The prewritten script performs the authorized smoke checks. "
                              "After that tool returns, say launched. A one-call model quota deliberately refuses the next request.")
                (work/'task_config.json').write_text(json.dumps({'phase':'acceptance','budget':asdict(budget)}))
                context = PhaseContext('acceptance',work,home,base/'ledger.json',budget,
                                       min(args.deadline,time.time()+600),prompt,Checkpoints(base/'checkpoints'))
                result = adapter.run_development(context,None)
                record = adapter.sessions['acceptance']
                report = gt.report(record['gt']['run_id'])
                output = {'controller':asdict(result),'gt':report,'model':gateway.status('acceptance'),
                          'checkpoint':str(context.checkpoints.freeze() or '')}
                (root/'acceptance.json').write_text(json.dumps(output,indent=2))
                print(json.dumps({'acceptance':asdict(result),'steps':report['steps'],'sources':report['sources'],
                                  'model':output['model']['usage'],'checkpoint':bool(output['checkpoint'])}),flush=True)
                if args.managed_acceptance:
                    events = [json.loads(line) for line in (base/'jobs-0/events.jsonl').read_text().splitlines()]
                    exited = [e for e in events if e['event']=='controller_exit']
                    completed = [e for e in events if e['event']=='job_exit' and e['exit_code']==0]
                    latest = json.loads((base/'checkpoints/latest.json').read_text())
                    if (not exited or not completed or completed[-1]['time'] <= exited[-1]['time']
                            or latest['published_unix'] <= exited[-1]['time']
                            or output['model']['usage']['calls'] != 1):
                        raise RuntimeError('managed quota-exit publication gate failed')
                if (not args.managed_acceptance and not result.finished) or report['sources'].get('agent',0)+report['sources'].get('program',0)<5 or not output['checkpoint']:
                    raise RuntimeError('native acceptance did not meet all gates')
            else:
                codex_version = subprocess.check_output(
                    [str(WRAPPER), '--version'], text=True, timeout=15).strip()
                config = PilotConfig(opponent_id=identity['policy_id'],opponent_sha256=identity['opponent_sha256'],
                                     environment_revision=identity['environment_source_sha256'],codex_version=codex_version,
                                     deadline_unix=args.deadline, model_id=args.model_id,
                                     deployment_profiles=tuple(args.deployment_profiles),
                                     include_controls=not args.no_controls,
                                     control_only=args.control_only, control_profile=args.control_profile,
                                     test_concurrency=args.test_concurrency,
                                     calibration_pairs=args.calibration_pairs,
                                     calibration_seats=tuple(args.calibration_seats),
                                     development_budget=development_budget,
                                     development_guidance=guidance,
                                     starter_submission_sha256=starter_sha256,
                                     **({'protocol_version': args.protocol_version} if args.protocol_version else {}),
                                     calibration_seeds=tuple(
                                         pilot_gt.private_seed(gt.config['seed_key'],'calibration',i) for i in range(args.calibration_pairs)))
                print(json.dumps({'event':'pilot_start','deadline_unix':args.deadline,'opponent_id':identity['policy_id']}),flush=True)
                runner = PilotRunner(root/'experiment',config,adapter,initial_submission=starter)
                result = (runner.run_control_only() if args.control_only else
                          runner.run_frozen(args.frozen_submission) if args.frozen_submission else
                          runner.run_fixed_submission(args.fixed_submission, args.fixed_submission_sha256)
                          if args.fixed_submission else runner.run())
                print(json.dumps(result),flush=True)
                from report_harmonies_pilot import summarize
                rows, summary = summarize(root/"experiment")
                (root/"experiment/summary.json").write_text(json.dumps(summary, indent=2))
        finally:
            for server in servers:
                server.shutdown(); server.server_close()
            gt.close(); gateway.close()


if __name__ == '__main__':
    main()
