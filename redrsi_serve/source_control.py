"""Self-contained source snapshots for long-running experiment lineages."""
import subprocess


def clone_independent(source, destination, *, no_checkout=False):
    # --shared chains eventually hit Git's alternate-object nesting limit and
    # depend on every ancestor's GC/lifetime. Pack transfer resolves the source
    # once and leaves the new run with its own complete object database.
    command=['git','clone','--no-local']
    if no_checkout:
        command.append('--no-checkout')
    command.extend([str(source),str(destination)])
    result=subprocess.run(command,capture_output=True,text=True,timeout=180)
    if result.returncode:
        raise RuntimeError(f'Independent source clone failed: {result.stderr[-2400:]}')
