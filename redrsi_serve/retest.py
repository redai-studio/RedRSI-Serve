"""Independent cold-start replay of an accepted engine against its source baseline.

No LLM, no optimization, no candidate-generated oracle. Raw repetitions and the
fixed reference pack are retained. This validates one outcome, not search superiority.
"""
import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import time
from redrsi_serve.source_control import clone_independent
from redrsi_serve.measurement import require_complete_measurement

from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.process_ownership import enable_child_subreaper, reap_zombie_children


def _live(pid, run_dir):
    p = pathlib.Path('/proc') / str(pid)
    try:
        stat = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return False
        cmd = (p / 'cmdline').read_bytes()
        if str(run_dir).encode() not in cmd or b'redrsi_serve.run' not in cmd:
            raise RuntimeError('PID identity no longer matches the source controller')
        return True
    except FileNotFoundError:
        return False


def _git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def _json_at(repo, commit, filename, default=None):
    r = subprocess.run(['git', '-C', str(repo), 'show', f'{commit}:{filename}'], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else default


def summarize(rows):
    valid = [r for r in rows if r['result']['error_rate'] == 0]
    if len(valid) != len(rows):
        return {'qualified': False, 'reason': 'Any request error invalidates comparison'}
    per_cycle = []
    for cycle in sorted({r['cycle'] for r in rows}):
        by_arm = {arm: [r['result']['output_tok_s'] for r in rows if r['cycle'] == cycle and r['arm'] == arm]
                  for arm in ('baseline', 'candidate')}
        if not all(by_arm.values()):
            return {'qualified': False, 'reason': 'Missing matched arm'}
        b, c = (statistics.median(by_arm[a]) for a in ('baseline', 'candidate'))
        per_cycle.append({'cycle': cycle, 'baseline_median_tok_s': b, 'candidate_median_tok_s': c,
                          'speedup': c/b})
    if not per_cycle:
        return {'qualified': False, 'reason': 'No measurements'}
    return {'qualified': True, 'scope': 'repeated performance plus frozen numerical screen; end-task quality pending',
            'cycles': per_cycle, 'median_speedup': statistics.median(c['speedup'] for c in per_cycle),
            'all_cycles_improved': all(c['speedup'] > 1 for c in per_cycle)}


def main():
    enable_child_subreaper()
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-run', required=True)
    ap.add_argument('--baseline-launch', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--python-bin', default='')
    ap.add_argument('--cold-repeats', type=int, default=3)
    ap.add_argument('--timed-repeats', type=int, default=3)
    ap.add_argument('--requests', type=int, default=48)
    ap.add_argument('--concurrency', type=int, default=48)
    ap.add_argument('--decode-host', default='')
    ap.add_argument('--ssh-port', type=int, default=2345)
    ap.add_argument('--resident-prefill-capacity', type=int, default=0)
    ap.add_argument('--wait', action='store_true')
    args = ap.parse_args()
    if min(args.cold_repeats, args.timed_repeats, args.requests, args.concurrency) < 1:
        ap.error('Repetition and workload sizes must be positive')
    source = pathlib.Path(args.source_run).resolve()
    output = pathlib.Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output/'validator.pid').write_text(str(os.getpid()))
    def status(state, **extra):
        doc = {'state': state, 'ts': time.time(), **extra}
        tmp = output/'status.tmp'; tmp.write_text(json.dumps(doc, indent=2)); tmp.replace(output/'status.json')
    try:
        pid = int((source/'daemon.pid').read_text())
        while _live(pid, source):
            if not args.wait:
                raise RuntimeError('Source experiment still live; no concurrent verification allowed')
            status('waiting_for_source', source_pid=pid)
            time.sleep(5)
        with open('/tmp/redrsi-serve-accelerator.lock', 'a+') as lease:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            board = json.loads((source/'shared_board.json').read_text())
            if not board.get('accepted_ledger'):
                raise RuntimeError('No accepted candidate to retest')
            source_repo = source/'engine'
            baseline_commit = board['base_commit']
            candidate_commit = board['current_commit']
            launches = {'baseline': json.loads(pathlib.Path(args.baseline_launch).read_text()),
                        'candidate': _json_at(source_repo, candidate_commit, 'orsi_accepted_launch.json')}
            if not launches['candidate']:
                raise RuntimeError('Accepted launch not committed; cannot reproduce')
            model = pathlib.Path(launches['baseline'].get('model_path') or launches['baseline'].get('model'))
            stages = _json_at(source_repo, candidate_commit, 'orsi_accepted_stage_overrides.json', {})
            seeds = {}
            for arm, commit in [('baseline', baseline_commit), ('candidate', candidate_commit)]:
                seed = output / f'{arm}_seed'
                if seed.exists():
                    raise RuntimeError('Retest output already contains a seed; use a new result identity')
                clone_independent(source_repo,seed)
                subprocess.run(['git', 'checkout', '--detach', commit], cwd=seed, check=True, capture_output=True)
                seeds[arm] = seed
            manifest = {'baseline_commit': baseline_commit, 'candidate_commit': candidate_commit,
                        'source_run': str(source), 'launches': launches, 'cold_repeats': args.cold_repeats,
                        'timed_repeats': args.timed_repeats, 'order': 'AB, BA, AB alternating',
                        'requests': args.requests, 'concurrency': args.concurrency,
                        'decode_host': args.decode_host, 'resident_prefill_capacity': args.resident_prefill_capacity,
                        'profiling_during_validation':False,
                        'scope': 'matched replay workload; actual graph coverage, capacity saturation and end-task quality require separate evidence'}
            (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
            (output/'accepted.patch').write_text(_git(source_repo, 'diff', baseline_commit, candidate_commit))
            reference = None
            rows = []
            for cycle in range(args.cold_repeats):
                for arm in (['baseline','candidate'] if cycle % 2 == 0 else ['candidate','baseline']):
                    run = output / f'cycle{cycle}-{arm}'
                    status('starting', cycle=cycle, arm=arm)
                    engine = ResidentSGLangEngine(run, model, seeds[arm], python_bin=args.python_bin,
                        initial_launch_overrides=launches[arm], reference_pack=str(reference) if reference else '',
                        strict_measurement=True, speed_requests=args.requests, speed_concurrency=args.concurrency,
                        decode_host=args.decode_host, ssh_port=args.ssh_port,
                        resident_prefill_capacity=args.resident_prefill_capacity)
                    if arm == 'candidate':
                        engine.prefill_overrides = stages.get('prefill') or {}
                        engine.decode_overrides = stages.get('decode') or {}
                        engine.env_overrides = stages.get('env') or {}
                    try:
                        info = engine.setup_workspace_and_start(collect_profile=False,calibrate_performance=False)
                        if reference is None:
                            reference = run/'reference_pack.json'
                            manifest['reference_pack_sha256'] = engine.reference_pack_sha256
                            manifest['workload'] = engine.slo_contract
                            (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
                        (run/'initialization.json').write_text(json.dumps(info, indent=2))
                        # The full shape distribution is warmed outside every measured window.
                        warmup=engine._run_speed_once()
                        (run/'untimed_warmup.json').write_text(json.dumps(warmup,indent=2))
                        require_complete_measurement(warmup,'independent replay warmup')
                        for repeat in range(args.timed_repeats):
                            status('measuring', cycle=cycle, arm=arm, repeat=repeat)
                            t0 = time.time()
                            result = engine._run_speed_once()
                            row = {'cycle':cycle, 'arm':arm, 'repeat':repeat, 'start_ts':t0, 'end_ts':time.time(),
                                   'reference_pack_sha256':engine.reference_pack_sha256, 'result':result}
                            rows.append(row)
                            with (output/'measurements.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                            if result['error_rate'] != 0:
                                raise RuntimeError('Request error during independent performance validation')
                    finally:
                        engine.stop_server()
                        reap_zombie_children()
            summary = summarize(rows)
            (output/'summary.json').write_text(json.dumps(summary, indent=2))
            status('completed', summary=summary)
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
