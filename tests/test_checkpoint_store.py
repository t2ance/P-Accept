"""Resuming and concurrently updating a JSONL checkpoint must preserve record integrity."""

import errno
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from p_accept.evaluators import base
from p_accept.evaluators.base import CheckpointStore


@pytest.mark.parametrize(
    "tail, valid",
    [
        (b'{"cache_key":"last"}\n', True),
        (b'{"cache_key":"last"}', True),
        (b'{"cache_key":"last"', False),
        (b'{"cache_key":"last","text":"\xe4', False),
    ],
)
def test_resume_checkpoint_preserves_complete_records(tmp_path, tail, valid):
    path = tmp_path / "cache.jsonl"
    original = b'{"cache_key":"first"}\n' + tail
    path.write_bytes(original)

    store = CheckpointStore(path)
    assert path.read_bytes() == original
    store.put("next", {"text": "评审"})

    reopened = CheckpointStore(path)
    assert reopened.get("first") == {"cache_key": "first"}
    assert reopened.get("last") == ({"cache_key": "last"} if valid else None)
    assert reopened.get("next")["text"] == "评审"
    data = path.read_bytes()
    assert data.startswith(original)
    assert len(data.splitlines()) == 3


def test_failed_append_does_not_replace_a_cached_result(tmp_path, monkeypatch):
    path = tmp_path / "cache.jsonl"
    store = CheckpointStore(path)
    store.put("paper", {"score": 1})

    def fail_open(*args, **kwargs):
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(type(path), "open", fail_open)
        with pytest.raises(OSError, match="write failed"):
            store.put("paper", {"score": 2})

    assert store.get("paper") == CheckpointStore(path).get("paper")


def test_checkpoint_store_uses_shared_and_exclusive_file_locks(tmp_path, monkeypatch):
    if base.fcntl is None:
        pytest.skip("fcntl is unavailable on this platform")

    path = tmp_path / "cache.jsonl"
    ops: list[int] = []
    real_flock = base.fcntl.flock

    def recording_flock(fd: int, operation: int) -> None:
        ops.append(operation)
        real_flock(fd, operation)

    monkeypatch.setattr(base.fcntl, "flock", recording_flock)

    store = CheckpointStore(path)
    store.put("k1", {"score": 1})
    assert ops == [base.fcntl.LOCK_EX, base.fcntl.LOCK_UN]

    ops.clear()
    reopened = CheckpointStore(path)
    assert reopened.get("k1")["score"] == 1
    assert ops == [base.fcntl.LOCK_SH, base.fcntl.LOCK_UN]


def test_checkpoint_store_handles_missing_or_unsupported_fcntl(tmp_path, monkeypatch):
    path = tmp_path / "cache.jsonl"

    # Non-POSIX fallback when fcntl is unavailable.
    with monkeypatch.context() as patch:
        patch.setattr(base, "fcntl", None)
        store = CheckpointStore(path)
        store.put("win_key", {"ok": True})
        assert CheckpointStore(path).get("win_key")["ok"] is True

    # Filesystem returning EOPNOTSUPP degrades gracefully; unexpected OSError propagates.
    def eopnotsupp_flock(fd: int, operation: int) -> None:
        raise OSError(errno.EOPNOTSUPP, "locking not supported")

    fake_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_SH=1, LOCK_UN=8, flock=eopnotsupp_flock)
    with monkeypatch.context() as patch:
        patch.setattr(base, "fcntl", fake_fcntl)
        store = CheckpointStore(path)
        store.put("nfs_key", {"ok": True})
        assert CheckpointStore(path).get("nfs_key")["ok"] is True

    def eio_flock(fd: int, operation: int) -> None:
        raise OSError(errno.EIO, "disk failure")

    failing_fcntl = SimpleNamespace(LOCK_EX=2, LOCK_SH=1, LOCK_UN=8, flock=eio_flock)
    with monkeypatch.context() as patch:
        patch.setattr(base, "fcntl", failing_fcntl)
        store = CheckpointStore(tmp_path / "other.jsonl")
        with pytest.raises(OSError, match="disk failure"):
            store.put("bad_key", {"ok": False})


def test_concurrent_separate_instances_preserve_large_records(tmp_path):
    if base.fcntl is None:
        pytest.skip("cross-instance flock requires POSIX fcntl")

    path = tmp_path / "shared_threads.jsonl"
    n_threads = 4
    n_records = 20
    errors: list[BaseException] = []
    barrier = threading.Barrier(n_threads)

    def worker(worker_id: int) -> None:
        try:
            store = CheckpointStore(path)
            barrier.wait()
            for idx in range(n_records):
                payload = f"w{worker_id}-{idx}-评审-" + ("x" * 16384)
                store.put(f"t{worker_id}_{idx}", {"worker": worker_id, "idx": idx, "blob": payload})
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()

    assert errors == []
    raw_lines = path.read_bytes().splitlines()
    assert len(raw_lines) == n_threads * n_records
    for raw in raw_lines:
        parsed = json.loads(raw.decode("utf-8"))
        assert isinstance(parsed, dict)

    reopened = CheckpointStore(path)
    assert len(reopened) == n_threads * n_records
    for w in range(n_threads):
        for idx in range(n_records):
            rec = reopened.get(f"t{w}_{idx}")
            assert rec is not None
            assert rec["blob"] == f"w{w}-{idx}-评审-" + ("x" * 16384)


def test_concurrent_multiprocess_large_appends_preserve_all_records(tmp_path):
    if base.fcntl is None:
        pytest.skip("cross-process flock requires POSIX fcntl")

    path = tmp_path / "shared_procs.jsonl"
    # Start with an unterminated line to also exercise concurrent newline repair.
    path.write_bytes(b'{"cache_key":"seed","v":0}')
    start_flag = tmp_path / "go.flag"

    n_procs = 4
    n_records = 25
    worker_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from p_accept.evaluators.base import CheckpointStore\n"
        "path = Path(sys.argv[1])\n"
        "flag = Path(sys.argv[2])\n"
        "ready = Path(sys.argv[3])\n"
        "wid = int(sys.argv[4])\n"
        "n = int(sys.argv[5])\n"
        "store = CheckpointStore(path)\n"
        "ready.write_text('ready', encoding='utf-8')\n"
        "while not flag.exists():\n"
        "    time.sleep(0.005)\n"
        "for i in range(n):\n"
        "    blob = f'p{wid}-{i}-\\u8bc4\\u5ba1-' + ('z' * 24576)\n"
        "    store.put(f'p{wid}_{i}', {'wid': wid, 'idx': i, 'blob': blob})\n"
    )

    ready_files = [tmp_path / f"ready_{wid}.flag" for wid in range(n_procs)]
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker_code,
                str(path),
                str(start_flag),
                str(ready_files[wid]),
                str(wid),
                str(n_records),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for wid in range(n_procs)
    ]

    try:
        # Wait until all workers have imported and initialized before releasing the barrier.
        deadline = time.monotonic() + 15.0
        while not all(rf.exists() for rf in ready_files):
            assert time.monotonic() < deadline, "timed out waiting for worker processes to initialize"
            assert all(p.poll() is None for p in procs), "a worker exited prematurely before barrier"
            time.sleep(0.01)
        start_flag.write_text("go", encoding="utf-8")

        for proc in procs:
            stdout, stderr = proc.communicate(timeout=30)
            assert proc.returncode == 0, f"worker failed (rc={proc.returncode}): {stdout}\n{stderr}"
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()

    raw_lines = path.read_bytes().splitlines()
    expected_total = 1 + n_procs * n_records
    assert len(raw_lines) == expected_total
    for raw in raw_lines:
        parsed = json.loads(raw.decode("utf-8"))
        assert isinstance(parsed, dict)

    reopened = CheckpointStore(path)
    assert len(reopened) == expected_total
    assert reopened.get("seed") == {"cache_key": "seed", "v": 0}
    for wid in range(n_procs):
        for idx in range(n_records):
            rec = reopened.get(f"p{wid}_{idx}")
            assert rec is not None
            assert rec["blob"] == f"p{wid}-{idx}-评审-" + ("z" * 24576)
