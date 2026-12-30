"""External hardware sampling across NVIDIA GPU, Huawei Ascend NPU, Kunlunxin XPU, and PPU.

Run beside an experiment; raw JSONL samples preserve missing observations as missing.
Idle fraction is device-samples with compute utilization <=5%, not wall-clock kernel occupancy.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
import csv
import json
import os
import pathlib
import re
import shutil
import subprocess
import time


_BUCKETS = {
    "idle": "idle", "bootstrap": "setup", "initial_load": "setup",
    "accuracy": "accuracy", "reference": "accuracy",
    "probe_1": "screen", "probe_2": "screen", "wave_1": "screen", "wave_2": "screen",
    "operator_probe": "screen", "fast_probe": "screen", "matched_wave_screen": "screen",
    "full_1": "calibration", "full_2": "calibration",
    "untimed_warmup": "warmup", "full_untimed_warmup": "warmup",
    "wave_untimed_warmup": "warmup", "full_workload_warmup": "warmup",
    "refresh_profile": "profile", "compile": "compile",
    "formal_window": "pending_measurement", "hot_apply": "switch", "cold_restart": "switch",
    "recover_accepted_service": "restore", "rollback": "restore",
    "resume_service": "restore", "cleanup": "cleanup",
}


class DeviceTimeline:
    """Partition dedicated capacity on one monotonic clock, including nested teardown."""

    def __init__(self, cards, lock):
        self.cards = cards
        self.lock = lock
        self._origin = self._since = time.monotonic()
        self._previous_wall = self._previous_capacity = self._lock_card_sec = 0.0
        self._seconds = Counter()
        self._entries = Counter()
        buckets = set(_BUCKETS.values()) | {"control", "measurement", "failed_measurement"}
        self._buckets = Counter(dict.fromkeys(sorted(buckets), 0.0))
        self._phase = "bootstrap"
        self._locked = self._finished = False

    def resume(self, saved, wall, previous_cards):
        # No wall time between processes is allocated. Do not infer the phase
        # or lock ownership of a pre-instrumentation run.
        self._origin = self._since = time.monotonic()
        self._previous_wall = saved.get("wall_sec", wall)
        self._previous_capacity = saved.get("capacity_card_sec", wall * previous_cards)
        self._lock_card_sec = saved.get("lock_card_sec", 0.0)
        self._buckets.update(saved.get("card_sec", {"unknown": self._previous_capacity}))
        self._settle(False)
        self._seconds.update(saved.get("phase_sec", {}))
        self._entries.update(saved.get("phase_entries", {}))
        self._phase = "idle"

    def _advance(self):
        if self._finished:
            return
        now = time.monotonic()
        delta = now - self._since
        self._since = now
        self._seconds[self._phase] += delta
        self._buckets[_BUCKETS.get(self._phase, "control")] += delta * self.cards
        if self._locked:
            self._lock_card_sec += delta * self.cards

    def enter(self, phase, *, locked=None, count=True):
        with self.lock:
            if self._finished:
                return
            self._advance()
            if locked is not None:
                self._locked = locked
            if count and phase != self._phase:
                self._entries[phase] += 1
            self._phase = phase

    @contextmanager
    def span(self, phase):
        with self.lock:
            previous = self._phase
            self.enter(phase)
        try:
            yield
        finally:
            self.enter(previous, count=False)

    def finish(self):
        self._advance()
        self._settle(False)
        self._finished = True

    def _settle(self, valid):
        bucket = "measurement" if valid else "failed_measurement"
        self._buckets[bucket] += self._buckets["pending_measurement"]
        self._buckets["pending_measurement"] = 0.0

    def finish_candidate(self, valid):
        with self.lock:
            self.enter("decision")
            self._settle(valid)

    def snapshot(self):
        self._advance()
        elapsed = self._since - self._origin
        return {
            "wall_sec": self._previous_wall + elapsed,
            "capacity_card_sec": self._previous_capacity + elapsed * self.cards,
            "card_sec": dict(self._buckets),
            "lock_card_sec": self._lock_card_sec,
            "phase_entries": dict(self._entries),
            "phase_sec": dict(self._seconds),
            "pool_allocation_pct": None,  # no pool leases in the original Red path
        }


def runtime_span(engine, phase):
    timeline = getattr(engine, "device_timeline", None)
    return timeline.span(phase) if timeline is not None else nullcontext()


def timed_cleanup(stop):
    @wraps(stop)
    def wrapped(engine, *args, **kwargs):
        with runtime_span(engine, "cleanup"):
            return stop(engine, *args, **kwargs)
    return wrapped


def sample_kunlun():
    xbin = shutil.which('xpu-smi') or '/usr/local/xpu/bin/xpu-smi'
    p = subprocess.run([xbin], capture_output=True, text=True, timeout=4, env={**os.environ, 'LD_LIBRARY_PATH': ''})
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[:200])
    rows = re.findall(r'\|\s*([^|]*?)\s*\|\s*(\d+)\s*MiB\s*/\s*(\d+)\s*MiB\s*\|\s*(\d+)%', p.stdout or '')
    devices = []
    for idx, (col1, mu, mt, util) in enumerate(rows):
        pm = re.search(r'(\d+(?:\.\d+)?)\s*W\s*/', col1)
        devices.append(dict(
            uuid=f'xpu-{idx}',
            sm_util_pct=float(util),
            memory_used_mib=float(mu),
            memory_total_mib=float(mt),
            power_w=float(pm.group(1)) if pm else None,
        ))
    if not devices:
        raise RuntimeError('No Kunlunxin XPU device samples returned')
    return devices


def sample_ascend():
    nbin = shutil.which('npu-smi') or '/usr/local/Ascend/driver/tools/npu-smi'
    p = subprocess.run([nbin, 'info'], capture_output=True, text=True, timeout=4)
    if p.returncode or 'Ascend' not in (p.stdout or ''):
        raise RuntimeError((p.stderr or p.stdout or 'npu-smi failed').strip()[:200])
    rows = re.findall(r'\|\s*(?:[0-9A-Fa-f]{4}:[^\n|]+|NA)\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)', p.stdout or '')
    devices = []
    for idx, (util, mu, mt) in enumerate(rows):
        devices.append(dict(
            uuid=f'npu-{idx}',
            sm_util_pct=float(util),
            memory_used_mib=float(mu),
            memory_total_mib=float(mt),
            power_w=None,
        ))
    if not devices:
        raise RuntimeError('No Ascend NPU device samples returned')
    return devices


def sample_nvidia(smi_bin: str = 'nvidia-smi'):
    p = subprocess.run([smi_bin, '--query-gpu=uuid,utilization.gpu,memory.used,power.draw',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[:200])
    devices = []
    for row in csv.reader(p.stdout.splitlines()):
        if len(row) != 4:
            continue
        def number(value):
            try:
                return float(value.strip())
            except ValueError:
                return None
        devices.append(dict(uuid=row[0].strip(), sm_util_pct=number(row[1]), memory_used_mib=number(row[2]),
                            power_w=number(row[3])))
    if not devices:
        raise RuntimeError('No device samples returned')
    return devices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--duration-sec', type=float, default=3600)
    ap.add_argument('--interval-sec', type=float, default=5)
    ap.add_argument('--owner-pid', type=int, default=0)
    args = ap.parse_args()
    root = pathlib.Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + args.duration_sec
    valid = idle = 0
    samples = failed_samples = 0
    observer_sec = 0.0
    util_sum = 0.0
    owner_birth = None
    if args.owner_pid:
        stat = pathlib.Path('/proc') / str(args.owner_pid) / 'stat'
        if not stat.exists():
            return
        owner_birth = stat.read_text().rsplit(')',1)[1].split()[19]
    while time.monotonic() < end:
        if args.owner_pid:
            try:
                fields = (pathlib.Path('/proc') / str(args.owner_pid) / 'stat').read_text().rsplit(')',1)[1].split()
                if fields[0] == 'Z' or fields[19] != owner_birth:
                    break
            except FileNotFoundError:
                break
        start = time.monotonic()
        samples += 1
        has_xpu = bool(shutil.which('xpu-smi') or pathlib.Path('/usr/local/xpu/bin/xpu-smi').is_file())
        has_ppu = bool(shutil.which('ppu-smi'))
        has_npu = bool(shutil.which('npu-smi') or pathlib.Path('/usr/local/Ascend/driver/tools/npu-smi').is_file())
        src_name = 'xpu-smi' if has_xpu else ('ppu-smi' if has_ppu else ('npu-smi' if has_npu else 'nvidia-smi'))
        record = dict(ts=time.time(), source=src_name, devices=[], error=None)
        try:
            board = json.loads((root/'shared_board.json').read_text())
            lock = board.get('gpu_lock') or {}
            record['scheduler'] = {key: lock.get(key) for key in ('locked','holder','stage','ready_queue_depth')}
        except (OSError, ValueError):
            record['scheduler'] = None
        try:
            if has_xpu:
                record['devices'] = sample_kunlun()
            elif has_ppu:
                record['devices'] = sample_nvidia('ppu-smi')
            elif has_npu:
                record['devices'] = sample_ascend()
            else:
                record['devices'] = sample_nvidia('nvidia-smi')
            for d in record['devices']:
                u = d['sm_util_pct']
                if u is not None:
                    valid += 1
                    idle += int(u <= 5)
                    util_sum += u
        except Exception as exc:
            record['error'] = str(exc)
            failed_samples += 1
        record['observer_sec'] = round(time.monotonic() - start, 4)
        observer_sec += record['observer_sec']
        with (root / 'hardware_samples.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        summary = dict(ts=record['ts'], source=record['source'], valid_device_samples=valid,
                       observer_sec=round(observer_sec, 4),
                       samples=samples, failed_samples=failed_samples,
                       mean_sm_util_pct=util_sum/valid if valid else None,
                       idle_device_sample_fraction=idle/valid if valid else None, idle_threshold_pct=5,
                       measurement='sampled hardware utilization; includes startup, recovery and profiling',
                       latest=record)
        tmp = root / 'hardware_utilization.tmp'
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(root / 'hardware_utilization.json')
        time.sleep(max(0.1, args.interval_sec - (time.monotonic() - start)))


if __name__ == '__main__':
    main()
