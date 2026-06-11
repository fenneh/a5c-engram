"""Concurrent writes must not crash or drop memories.

SqliteStorage runs WAL + synchronous=NORMAL with one connection per
thread (threading.local) and busy_timeout=5000 so writers queue instead
of failing with SQLITE_BUSY. These tests are the contract: N threads
(or processes) each call remember() repeatedly, and the final memory
count matches the number of distinct contents written.
"""

from __future__ import annotations

import multiprocessing
import threading

from a5c_engram.embed.base import FakeEmbedder
from a5c_engram.llm.fake import FakeLLM
from a5c_engram.profile import Profile
from a5c_engram.schema import MemoryType
from a5c_engram.storage.sqlite import SqliteStorage


def test_concurrent_remember_no_lost_writes(profile):
    threads = 8
    per_thread = 25
    barrier = threading.Barrier(threads)

    def worker(tid: int):
        barrier.wait()
        for i in range(per_thread):
            profile.remember(
                f"thread {tid} content number {i}",
                type=MemoryType.EVENT,
            )

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    rows = profile.list(limit=10_000)
    assert len(rows) == threads * per_thread


def test_concurrent_remember_same_content_collapses(profile):
    """Many threads writing identical content end up with one row, not N
    rows. Deterministic id + INSERT OR REPLACE is the contract.
    """
    threads = 6
    barrier = threading.Barrier(threads)

    def worker():
        barrier.wait()
        for _ in range(10):
            profile.remember("the one true memory", type=MemoryType.FACT)

    ts = [threading.Thread(target=worker) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    rows = profile.list(limit=100)
    assert len(rows) == 1
    assert rows[0].content == "the one true memory"


def _mp_worker(db_path: str, pid: int, per_proc: int) -> None:
    storage = SqliteStorage(path=db_path)
    storage.init()
    p = Profile("test", storage=storage, embedder=FakeEmbedder(), llm=FakeLLM())
    for i in range(per_proc):
        p.remember(f"process {pid} content number {i}", type=MemoryType.EVENT)


def test_multiprocess_remember_no_lost_writes(tmp_path):
    """Separate OS processes writing to the same db file. WAL +
    busy_timeout is the mechanism; no lost writes is the contract."""
    procs = 4
    per_proc = 15
    db_path = str(tmp_path / "engram.db")

    ctx = multiprocessing.get_context("spawn")
    ps = [ctx.Process(target=_mp_worker, args=(db_path, n, per_proc)) for n in range(procs)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=60)
        assert p.exitcode == 0

    storage = SqliteStorage(path=db_path)
    storage.init()
    rows = storage.list_memories("test", limit=10_000)
    assert len(rows) == procs * per_proc


def test_concurrent_supersede_keeps_chain_linear(profile):
    """Threads superseding the same fact_key must not fork the chain.
    Exactly one row stays unsuperseded and versions are distinct."""
    threads = 6
    barrier = threading.Barrier(threads)

    def worker(tid: int):
        barrier.wait()
        for i in range(5):
            profile.remember(
                f"value from thread {tid} write {i}",
                type=MemoryType.FACT,
                topic="contested_key",
            )

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    rows = profile.list(topic="contested_key", limit=1000)
    heads = [m for m in rows if m.superseded_by is None]
    assert len(heads) == 1
    versions = [m.version for m in rows]
    assert len(versions) == len(set(versions))
    latest = profile.storage.latest_for_factkey("test", "contested_key")
    assert latest is not None and latest.id == heads[0].id
