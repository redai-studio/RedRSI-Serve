"""Crash recovery for the scheduler's single in-flight Git publication."""

import base64
import dataclasses
import json
import os
import re
import secrets
import subprocess

from redrsi_serve.governance.contracts import Candidate


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def restore_files(root, parent, req_id, originals, commit, *, reset_index=False):
    """Restore only the owned paths, conditionally moving HEAD if we committed."""
    if commit:
        ref = "refs/orsi/rejected/" + re.sub(r"[^A-Za-z0-9_-]", "_", req_id)
        _git(root, "update-ref", ref, commit)
        _git(root, "update-ref", "HEAD", parent, commit)
    if commit or reset_index:
        paths = [str(path.relative_to(root)) for path in originals]
        _git(root, "--literal-pathspecs", "reset", "HEAD", "--", *paths)
    for path, raw in originals.items():
        if raw is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(raw)


class Publication:
    """An intent precedes staging. Only a durable ACK authorizes a hot win."""

    def __init__(self, board, data):
        self.path = board.run_dir / "pending_publication.json"
        self.root = board.run_dir / "engine"
        self.data = data

    @classmethod
    def begin(cls, board, engine, tx, result, needs_ack):
        root = engine.engine_dir.resolve()
        parent = _git(root, "rev-parse", "HEAD")
        if (root != (board.run_dir / "engine").resolve() or not tx.saved.head or not board.current_commit
                or not parent.startswith(tx.saved.head) or not parent.startswith(board.current_commit)):
            raise RuntimeError("Publication HEAD differs from the accepted parent")
        request = tx.update.request
        files = {str(path.resolve().relative_to(root)): base64.b64encode(raw).decode() if raw is not None else None
                 for path, raw in {**tx.saved.files, **tx.saved.metadata}.items()}
        pending = cls(board, {
            "parent": parent, "marker": "RedRSI-Publication: " + secrets.token_hex(16),
            "request": dataclasses.asdict(request), "fingerprint": board.execution_key(request),
            "files": files, "needs_ack": needs_ack, "result": result,
        })
        if pending.path.exists():
            raise RuntimeError("An earlier publication requires recovery")
        pending._save()
        return pending

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)

    def inspect_head(self):
        """A child of the right parent alone is insufficient evidence of ownership."""
        head, short, parents, message = _git(self.root, "log", "-1", "--format=%H%x00%h%x00%P%x00%B").split("\0", 3)
        parent = self.data["parent"]
        if head != parent and (parents != parent or message.splitlines()[-1:] != [self.data["marker"]]):
            raise RuntimeError("Unrecognized publication HEAD, leaving Git and Board untouched")
        if self.data.get("confirmed_head", head) != head:
            raise RuntimeError("Publication HEAD differs from the acknowledged commit")
        self.head = head
        return short

    def confirm(self, board):
        self.data["confirmed_head"] = self.head
        del self.data["files"]
        self._save()
        board._publication = self

    def matches(self, rec):
        return (rec.accepted and rec.req_id == self.data["request"]["req_id"]
                and rec.git_commit == self.data["result"]["git_commit"]
                and rec.fingerprint == self.data["fingerprint"])


def recover_publication(board, incomplete=b""):
    """Run under the Board lock before the engine can start from the worktree."""
    path = board.run_dir / "pending_publication.json"
    if not path.is_file():
        if incomplete:
            raise ValueError("Incomplete attempt journal without a recoverable receipt")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    pending = Publication(board, data)
    short = pending.inspect_head()
    parent = data["parent"]
    moved = pending.head != parent
    if not board.current_commit or not any(sha.startswith(board.current_commit) for sha in (parent, pending.head)):
        raise RuntimeError("Publication parent and HEAD disagree with Board")
    if not data.get("confirmed_head") and (data["needs_ack"] or not moved):
        if incomplete:
            raise ValueError("Incomplete journal without confirmed publication")
        if not parent.startswith(board.current_commit):
            raise RuntimeError("Unconfirmed publication HEAD already recorded by Board")
        originals = {}
        for name, raw in data["files"].items():
            target = (pending.root / name).resolve()
            rel = target.relative_to(pending.root.resolve())
            if not rel.parts or rel.parts[0] == ".git":
                raise RuntimeError("Invalid publication path")
            originals[target] = base64.b64decode(raw, validate=True) if raw is not None else None
        restore_files(pending.root.resolve(), parent, data["request"]["req_id"], originals,
                      pending.head if moved else None, reset_index=True)
        path.unlink()
        return

    result = data["result"]
    result.setdefault("git_commit", short)
    if not pending.head.startswith(result["git_commit"]):
        raise RuntimeError("Publication receipt and HEAD disagree")
    board._publication = pending
    board.best_probe_ms = result.pop("probe_ms")
    if board.accepted_ledger and pending.matches(board.accepted_ledger[-1]):
        if incomplete:
            raise ValueError("Incomplete journal after an already recorded publication")
        board.current_launch = dict(result["updated_launch"])
        return
    if not parent.startswith(board.current_commit):
        raise RuntimeError("Publication receipt has no matching Board parent")
    if incomplete:
        # Only replace an unterminated append belonging to this exact pending receipt.
        fields = {"seq_id": board._seq + 1, "req_id": data["request"]["req_id"]}
        prefix = json.dumps({"attempt": fields}, ensure_ascii=False)[:-2].encode()
        if not (incomplete.startswith(prefix) or prefix.startswith(incomplete)):
            raise ValueError("Unrelated incomplete attempt journal")
        with (board.run_dir / "attempts.jsonl").open("r+b") as journal:
            journal.seek(-len(incomplete), os.SEEK_END)
            journal.truncate()
    board.record_attempt(Candidate(data["request"]).to_request(), _fingerprint=data["fingerprint"], **result)
