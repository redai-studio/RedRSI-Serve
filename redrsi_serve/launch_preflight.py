"""Native SGLang configuration validation without allocating accelerator tensors.

Uses the installed engine's resolver and a recorded hardware view. This is a
CPU rejection filter, not proof that a candidate will launch or run correctly.
Unknown imports/unsupported resolver paths remain unknown, never a GPU pass.
"""
import argparse
import json
import pathlib
import sys
import time
import traceback
import types
import hashlib
import os
import subprocess
import threading
from redrsi_serve.source_control import clone_independent


class NativeLaunchPreflight:
    """Validate a candidate against an immutable accepted-source snapshot on CPU."""
    def __init__(self, engine, board):
        self.engine, self.board = engine, board
        self._snapshot_lock = threading.Lock()
        self._baseline_lock = threading.Lock()
        self._base_env = engine.build_env() if hasattr(engine, 'build_env') else os.environ.copy()

    def check(self, request):
        engine = self.engine
        if engine.engine_kind != 'sglang' or request.all_edits() or request.env_updates or request.cuda_extension:
            return {'status':'unavailable', 'reason':'CPU launch filter applies to pure SGLang launch changes'}
        with self.board._lock:
            commit = self.board.current_commit
            baseline = dict(self.board.current_launch)
        root = engine.run_dir / 'native_preflight'
        snapshot = root / 'source' / commit
        root.mkdir(parents=True, exist_ok=True)
        with self._snapshot_lock:
            if not (snapshot / '.git').is_dir():
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                clone_independent(engine.engine_dir,snapshot,no_checkout=True)
                subprocess.run(['git','checkout','--detach',commit],cwd=snapshot,check=True,capture_output=True,timeout=30)
        stages_file = snapshot / 'orsi_accepted_stage_overrides.json'
        stages = json.loads(stages_file.read_text()) if stages_file.exists() else {}
        cases = []
        if engine.decode_host:
            from redrsi_serve.engine import _PREFILL_ONLY_KEYS, _DECODE_ONLY_KEYS
            for stage, excluded in [('prefill',_DECODE_ONLY_KEYS),('decode',_PREFILL_ONLY_KEYS)]:
                previous = {**baseline, **(stages.get(stage) or {})}
                proposed = {**baseline, **request.launch_updates, **(stages.get(stage) or {}),
                            **getattr(request, stage+'_launch_updates')}
                for config in (previous,proposed):
                    for key in excluded:
                        config.pop(key,None)
                    config.update(disaggregation_mode=stage,disaggregation_transfer_backend='mooncake')
                if previous != proposed:
                    cases.append((stage,previous,proposed))
        else:
            cases.append(('single',baseline,{**baseline,**request.launch_updates}))
        env = {**self._base_env, **(stages.get('env') or {})}
        env.pop('OPEN_RSI_V12_CMD_DIR',None)
        env.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH='', OPEN_RSI_V12_HOT_HOOK='0')
        results = []
        def run(config):
            document={'engine_root':str(snapshot),'hardware':engine.accelerator_profile,'config':config}
            key=hashlib.sha256(json.dumps(document,sort_keys=True).encode()).hexdigest()
            cache=root/'checks'/key;cache.mkdir(parents=True,exist_ok=True)
            inp=cache/'input.json';out=cache/'result.json'
            if not out.exists():
                inp.write_text(json.dumps(document))
                with (cache/'native.log').open('w') as log:
                    subprocess.run([engine.python_bin,str(pathlib.Path(__file__).resolve()),'--input',str(inp),'--output',str(out)],
                                   env=env,cwd=snapshot,stdout=log,stderr=log,timeout=45,check=True)
            return json.loads(out.read_text())
        for stage, previous, proposed in cases:
            # At most one baseline import runs per controller at a time; the
            # immutable result is shared across concurrent candidate checks.
            with self._baseline_lock:
                accepted_result=run(previous)
            if accepted_result['status']!='valid':
                results.append({'stage':stage,'status':'unavailable','baseline':accepted_result})
                continue
            result=run(proposed);results.append({'stage':stage,**result})
        status='invalid' if any(r['status']=='invalid' for r in results) else 'valid'
        if any(r['status']=='unavailable' for r in results) and status!='invalid':
            status='unavailable'
        with self.board._lock:
            if self.board.current_commit!=commit:
                status='unavailable'
        record={'status':status,'source_commit':commit,'stages':results,
                'reason':next((r.get('reason','') for r in results if r['status']=='invalid'),'')}
        (root / (hashlib.sha256(request.req_id.encode()).hexdigest()[:20]+'.json')).write_text(json.dumps(record,indent=2))
        return record


class AcceleratorAccessBlocked(RuntimeError):
    pass


def cli_flags(config):
    result = []
    for key, value in config.items():
        if key.startswith('_') or value is None or value is False:
            continue
        result.append('--' + key.replace('_', '-'))
        if value is not True:
            if isinstance(value, list):
                result.extend(map(str, value))
            elif isinstance(value, dict):
                result.append(json.dumps(value))
            else:
                result.append(str(value))
    return result


def validate(document):
    root = pathlib.Path(document['engine_root'])
    sys.path.insert(0, str(root / 'python' if (root / 'python/sglang').is_dir() else root))
    hardware = document['hardware']
    if hardware.get('vendor') != 'nvidia':
        return {'status': 'unavailable', 'reason': 'No validated CPU device view for this vendor yet'}
    import torch
    def blocked(*args, **kwargs):
        raise AcceleratorAccessBlocked('Native resolver requested accelerator initialization; CPU filter abstains')
    arch = str(hardware.get('torch_cuda_arch', '')).rstrip('a')
    if '.' not in arch:
        return {'status': 'unavailable', 'reason': 'Recorded compute capability missing'}
    major, minor = map(int, arch.split('.')[:2])
    memory = int(float(hardware['mem_gb']) * 1024**3)
    props = types.SimpleNamespace(name=hardware['name'], major=major, minor=minor,
                                  total_memory=memory)
    torch.cuda._lazy_init = blocked
    torch.cuda.init = blocked
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: int(hardware['count'])
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda *a, **k: (major, minor)
    torch.cuda.get_device_properties = lambda *a, **k: props
    torch.cuda.get_device_name = lambda *a, **k: hardware['name']
    torch.cuda.mem_get_info = blocked
    from sglang.srt.server_args import prepare_server_args
    try:
        args = prepare_server_args(cli_flags(document['config']))
        if callable(getattr(args, 'resolve_once', None)):
            args.resolve_once()
        if callable(getattr(args, 'check_server_args', None)):
            args.check_server_args()
        return {'status': 'valid', 'reason': 'Native configuration resolver completed without accelerator initialization'}
    except AcceleratorAccessBlocked as exc:
        return {'status': 'unavailable', 'reason': str(exc)}
    except (ValueError, AssertionError, NotImplementedError, SystemExit) as exc:
        return {'status': 'invalid', 'reason': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()[-6000:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    try:
        result = validate(json.loads(pathlib.Path(args.input).read_text()))
    except Exception as exc:
        result = {'status': 'unavailable', 'reason': f'{type(exc).__name__}: {exc}',
                  'traceback': traceback.format_exc()[-6000:]}
    result.update(cpu_sec=round(time.monotonic()-started, 4),
                  scope='native CPU config filter with recorded device capabilities; no GPU execution')
    pathlib.Path(args.output).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
