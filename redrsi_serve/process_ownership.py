"""Process identity checks for the lifetime of an isolated engine run."""
import os
import pathlib
import signal
import time
import json
import sys


def enable_child_subreaper():
    """Keep orphaned engine grandchildren with their controller, not PID 1."""
    if sys.platform != 'linux':
        return False
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0)!=0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(),'Cannot enable child subreaper')
    return True


def reap_zombie_children(identities=None, proc_root='/proc'):
    """Reap only this process's exited children; never signal a live process.

    During engine transactions pass known engine identities. An unrestricted
    drain is only appropriate after all managed subprocess jobs have joined.
    """
    allowed=dict(identities) if identities is not None else None
    reaped=0
    for p in pathlib.Path(proc_root).iterdir():
        if not p.name.isdigit():
            continue
        pid=int(p.name)
        try:
            fields=(p/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z' or int(fields[1])!=os.getpid():
                continue
            if allowed is not None and allowed.get(pid)!=fields[19]:
                continue
            child,_=os.waitpid(pid,os.WNOHANG)
            reaped+=int(child>0)
        except (OSError,IndexError):
            continue
    return reaped


def owned_processes(run_dir, proc_root='/proc'):
    marker = ('OPEN_RSI_V12_CMD_DIR=' + str(run_dir)).encode()
    result = []
    processes = {}
    roots = set()
    root = pathlib.Path(proc_root)
    if not root.is_dir():
        return result
    for p in root.iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
            processes[int(p.name)] = (int(fields[1]), fields[19], fields[0])
            if marker in (p / 'environ').read_bytes().split(b'\0'):
                roots.add(int(p.name))
        except (OSError, IndexError):
            continue
    # Imported workers record their birth identity before setproctitle can
    # erase environment ownership or a crash can orphan them.
    for record in pathlib.Path(run_dir).glob('hook_install_*.json'):
        try:
            identity=json.loads(record.read_text())
            pid=int(identity['pid'])
            if pid in processes and processes[pid][1]==identity.get('starttime'):
                roots.add(pid)
        except (OSError,ValueError,KeyError):
            continue
    # setproctitle can overwrite /proc/environ in worker children. Prove their
    # ownership from the parent tree while the tagged launcher still exists.
    while True:
        children = {pid for pid, (parent, _, _) in processes.items() if parent in roots}
        expanded = roots | children
        if expanded == roots:
            break
        roots = expanded
    return [(pid, processes[pid][1]) for pid in sorted(roots)]


def terminate_owned(run_dir, grace_sec=3.0, proc_root='/proc', identities=None):
    identities = set(identities if identities is not None else owned_processes(run_dir, proc_root))
    def live():
        result = set()
        for pid, birth in identities:
            try:
                fields = (pathlib.Path(proc_root) / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
                if fields[0] != 'Z' and fields[19] == birth:
                    result.add((pid, birth))
            except (OSError, IndexError):
                pass
        return result
    for pid, birth in identities:
        if (pid, birth) in live():
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_sec
    while live() and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid, birth in live():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    reap_zombie_children(identities,proc_root)
    return len(identities)
