"""Single-writer, interruption-safe storage for expensive per-input measurements."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def checksum(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".pending-", delete=False) as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


@contextmanager
def locked(directory, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A benchmark is already writing these checkpoints") from exc
        manifest = directory / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != metadata:
                raise ValueError("Run settings, code or data changed. Preserve this directory and investigate.")
        elif any(directory.glob("*.json")):
            raise ValueError("Checkpoints found without run metadata")
        else:
            atomic_json(manifest, metadata)
        yield checksum(metadata)


def save(path, run_id, key, data):
    payload = dict(run_id=run_id, key=key, data=data)
    atomic_json(path, dict(payload=payload, checksum=checksum(payload)))


def read(path, run_id, key):
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
        payload = record["payload"]
        if record["checksum"] != checksum(payload):
            raise ValueError("Checksum mismatch")
        if payload["run_id"] != run_id or payload["key"] != key:
            raise ValueError("Wrong checkpoint identity")
        return payload["data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Damaged or incompatible checkpoint {path}") from exc
