from __future__ import annotations

import json
import re
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any

from a5c_engram.schema import Memory, MemoryType, Message

try:
    import sqlite_vec
except ImportError:  # pragma: no cover
    sqlite_vec = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    profile TEXT NOT NULL,
    type TEXT NOT NULL,
    content TEXT NOT NULL,
    search_keywords TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    fact_key TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    superseded_by TEXT,
    source_session_id TEXT,
    source_message_id TEXT,
    expires_at REAL,
    extra TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_memories_profile ON memories(profile);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(profile, type);
CREATE INDEX IF NOT EXISTS idx_memories_factkey ON memories(profile, fact_key, version DESC);
CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(profile, source_session_id);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(profile, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    search_keywords,
    content='memories',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, search_keywords)
    VALUES (new.rowid, new.content, new.search_keywords);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, search_keywords)
    VALUES('delete', old.rowid, old.content, old.search_keywords);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, search_keywords)
    VALUES('delete', old.rowid, old.content, old.search_keywords);
    INSERT INTO memories_fts(rowid, content, search_keywords)
    VALUES (new.rowid, new.content, new.search_keywords);
END;

CREATE TABLE IF NOT EXISTS messages (
    content_id TEXT PRIMARY KEY,
    profile TEXT NOT NULL,
    session_id TEXT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_profile_session
    ON messages(profile, session_id, ts);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content='messages',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
END;
"""


def _f32_blob(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


class SqliteStorage:
    """Single-file SQLite store. FTS5 for keyword + raw search. sqlite-vec for
    embeddings. Supersession chains modelled with fact_key + version +
    superseded_by columns."""

    def __init__(self, path: str | Path = "a5c_engram.db", *, dim: int = 384):
        self.path = Path(path)
        self.dim = dim
        # Per-thread connection storage. SQLite handles aren't thread-safe
        # for shared use (commit state interleaves between threads on the
        # same handle); WAL mode supports many writers as long as each
        # has its own connection. _vec_available is set on first open and
        # then read-only, so it's safe across threads.
        self._tls = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._vec_available = False
        self._vec_check_done = False
        self._init_lock = threading.Lock()

    def close(self) -> None:
        """Close all SQLite connections opened by this storage instance."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        self._tls = threading.local()

    def __enter__(self) -> SqliteStorage:
        self.init()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---- lifecycle -------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        # 5-second busy timeout so concurrent writers under WAL queue
        # briefly rather than failing with SQLITE_BUSY.
        conn.execute("PRAGMA busy_timeout=5000")
        # INSERT OR REPLACE only fires delete triggers when recursive
        # triggers are on. Without this, replacing a memory row leaves the
        # old FTS entry behind — the index drifts from the content table
        # and stale tokens can later attach to a reused rowid.
        conn.execute("PRAGMA recursive_triggers=ON")
        if sqlite_vec is not None:
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                # _vec_available is computed per-connection but the answer
                # is the same across all of them, so cache the result on
                # the storage so init() and downstream guards have a
                # consistent view.
                if not self._vec_check_done:
                    with self._init_lock:
                        if not self._vec_check_done:
                            self._vec_available = True
                            self._vec_check_done = True
            except Exception:
                pass
        self._tls.conn = conn
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def init(self) -> None:
        conn = self._connect()
        conn.executescript(SCHEMA)
        if self._vec_available:
            stored_dim = self._stored_vec_dim(conn)
            if stored_dim is not None and stored_dim != self.dim:
                raise ValueError(
                    f"embedding dimension mismatch: {self.path} stores "
                    f"{stored_dim}-dim vectors but this storage was opened "
                    f"with dim={self.dim}. You probably switched embedding "
                    "models. Either reopen with the original embedder, or "
                    "migrate to a fresh db with the new one: "
                    f"python -m a5c_engram.migrate {self.path} <new.db>"
                )
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0("
                f"  memory_id TEXT PRIMARY KEY,"
                f"  embedding float[{self.dim}]"
                f")"
            )
        conn.commit()

    @staticmethod
    def _stored_vec_dim(conn: sqlite3.Connection) -> int | None:
        row = conn.execute("SELECT sql FROM sqlite_master WHERE name='memories_vec'").fetchone()
        if row is None:
            return None
        m = re.search(r"float\[(\d+)\]", row["sql"])
        return int(m.group(1)) if m else None

    # ---- profiles --------------------------------------------------
    def list_profiles(self) -> list[dict]:
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT profile,
                   type,
                   COUNT(*) AS cnt,
                   MAX(created_at) AS last_at
            FROM memories
            GROUP BY profile, type
            """
        ).fetchall()
        out: dict[str, dict] = {}
        for r in rows:
            p = out.setdefault(
                r["profile"],
                {
                    "name": r["profile"],
                    "counts": {t.value: 0 for t in MemoryType},
                    "last_ingested_at": 0.0,
                    "total": 0,
                },
            )
            p["counts"][r["type"]] = r["cnt"]
            p["total"] += r["cnt"]
            p["last_ingested_at"] = max(p["last_ingested_at"], r["last_at"] or 0.0)
        return sorted(out.values(), key=lambda x: x["last_ingested_at"], reverse=True)

    # ---- messages --------------------------------------------------
    def add_message(self, profile: str, msg: Message) -> str:
        conn = self._connect()
        cid = msg.content_id(profile)
        conn.execute(
            "INSERT OR IGNORE INTO messages(content_id, profile, session_id, role, content, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cid, profile, msg.session_id, msg.role, msg.content, msg.ts),
        )
        conn.commit()
        return cid

    # ---- memories --------------------------------------------------
    def add_memory(self, mem: Memory) -> None:
        conn = self._connect()
        self._insert_memory(conn, mem)
        conn.commit()

    @staticmethod
    def _insert_memory(conn: sqlite3.Connection, mem: Memory) -> None:
        """Insert without committing — callers own the transaction."""
        conn.execute(
            """
            INSERT OR REPLACE INTO memories
            (id, profile, type, content, search_keywords, created_at, fact_key,
             version, superseded_by, source_session_id, source_message_id,
             expires_at, extra)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mem.id,
                mem.profile,
                mem.type.value,
                mem.content,
                mem.search_keywords,
                mem.created_at,
                mem.fact_key,
                mem.version,
                mem.superseded_by,
                mem.source_session_id,
                mem.source_message_id,
                mem.expires_at,
                json.dumps(mem.extra),
            ),
        )

    def get_memory(self, mem_id: str) -> Memory | None:
        conn = self._connect()
        row = conn.execute("SELECT * FROM memories WHERE id=?", (mem_id,)).fetchone()
        return _row_to_memory(row) if row else None

    def list_memories(
        self,
        profile: str,
        *,
        type: MemoryType | None = None,
        topic: str | None = None,
        extra_filter: dict[str, Any] | None = None,
        include_expired: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """List memories, newest first.

        `extra_filter` matches keys in the extra JSON column by equality,
        e.g. {"source": "import"} → json_extract(extra, '$.source') = 'import'.
        It scans rows within the profile index, so it's fine for filtering,
        not for primary lookup at large scale.
        """
        conn = self._connect()
        q = "SELECT * FROM memories WHERE profile=?"
        args: list[Any] = [profile]
        if type is not None:
            q += " AND type=?"
            args.append(type.value)
        if topic is not None:
            q += " AND fact_key=?"
            args.append(topic)
        if extra_filter:
            for key, val in extra_filter.items():
                escaped = key.replace('"', '""')
                q += " AND json_extract(extra, ?) = ?"
                args += [f'$."{escaped}"', val]
        if not include_expired:
            q += " AND (expires_at IS NULL OR expires_at > ?)"
            args.append(time.time())
        q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        rows = conn.execute(q, args).fetchall()
        return [_row_to_memory(r) for r in rows]

    def forget(self, mem_id: str) -> bool:
        conn = self._connect()
        cur = conn.execute("DELETE FROM memories WHERE id=?", (mem_id,))
        if self._vec_available:
            conn.execute("DELETE FROM memories_vec WHERE memory_id=?", (mem_id,))
        conn.commit()
        return cur.rowcount > 0

    def prune_expired(self, profile: str, *, now: float | None = None) -> int:
        """Delete memories whose expires_at has passed. Returns the count.
        FTS rows go via the delete trigger; vector rows are removed here."""
        now = now if now is not None else time.time()
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM memories "
                    "WHERE profile=? AND expires_at IS NOT NULL AND expires_at <= ?",
                    (profile, now),
                ).fetchall()
            ]
            for mid in ids:
                conn.execute("DELETE FROM memories WHERE id=?", (mid,))
                if self._vec_available:
                    conn.execute("DELETE FROM memories_vec WHERE memory_id=?", (mid,))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return len(ids)

    # ---- supersession ---------------------------------------------
    def latest_for_factkey(self, profile: str, fact_key: str) -> Memory | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM memories "
            "WHERE profile=? AND fact_key=? AND superseded_by IS NULL "
            "AND (expires_at IS NULL OR expires_at > ?) "
            "ORDER BY version DESC LIMIT 1",
            (profile, fact_key, time.time()),
        ).fetchone()
        return _row_to_memory(row) if row else None

    def supersede(self, profile: str, fact_key: str, new_mem: Memory) -> None:
        # Read-then-write must be one transaction. BEGIN IMMEDIATE takes the
        # write lock up front so two concurrent supersedes serialise instead
        # of both reading the same prior and forking the chain into two
        # heads at the same version.
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            prior = conn.execute(
                "SELECT id, version FROM memories "
                "WHERE profile=? AND fact_key=? AND superseded_by IS NULL "
                "ORDER BY version DESC LIMIT 1",
                (profile, fact_key),
            ).fetchone()
            if prior is not None and prior["id"] == new_mem.id:
                # Same deterministic id (identical content) — re-inserting
                # and marking it superseded would make the row supersede
                # itself. No-op instead.
                conn.commit()
                return
            if prior is not None:
                new_mem.version = prior["version"] + 1
                self._insert_memory(conn, new_mem)
                conn.execute(
                    "UPDATE memories SET superseded_by=? WHERE id=?",
                    (new_mem.id, prior["id"]),
                )
            else:
                new_mem.version = 1
                self._insert_memory(conn, new_mem)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def supersession_chain(self, mem_id: str) -> list[Memory]:
        conn = self._connect()
        target = self.get_memory(mem_id)
        if target is None or target.fact_key is None:
            return [target] if target else []
        rows = conn.execute(
            "SELECT * FROM memories WHERE profile=? AND fact_key=? ORDER BY version ASC",
            (target.profile, target.fact_key),
        ).fetchall()
        return [_row_to_memory(r) for r in rows]

    # ---- retrieval channels ---------------------------------------
    def search_fts(self, profile: str, query: str, k: int = 10) -> list[Memory]:
        conn = self._connect()
        q = _fts_sanitize(query)
        if not q:
            return []
        rows = conn.execute(
            """
            SELECT m.* FROM memories_fts f
            JOIN memories m ON m.rowid = f.rowid
            WHERE memories_fts MATCH ? AND m.profile = ? AND m.superseded_by IS NULL
              AND (m.expires_at IS NULL OR m.expires_at > ?)
            ORDER BY bm25(memories_fts)
            LIMIT ?
            """,
            (q, profile, time.time(), k),
        ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def search_raw(self, profile: str, query: str, k: int = 10) -> list[Memory]:
        conn = self._connect()
        q = _fts_sanitize(query)
        if not q:
            return []
        rows = conn.execute(
            """
            SELECT msg.role, msg.content, msg.ts, msg.session_id, msg.content_id
            FROM messages_fts f
            JOIN messages msg ON msg.rowid = f.rowid
            WHERE messages_fts MATCH ? AND msg.profile = ?
            ORDER BY bm25(messages_fts)
            LIMIT ?
            """,
            (q, profile, k),
        ).fetchall()
        out: list[Memory] = []
        for r in rows:
            out.append(
                Memory(
                    id=f"raw:{r['content_id']}",
                    profile=profile,
                    type=MemoryType.EVENT,
                    content=f"[{r['role']}] {r['content']}",
                    created_at=r["ts"],
                    source_session_id=r["session_id"],
                    source_message_id=r["content_id"],
                    extra={"raw": True},
                )
            )
        return out

    def search_factkey(self, profile: str, topic: str) -> Memory | None:
        return self.latest_for_factkey(profile, topic)

    def search_vector(self, profile: str, embedding: list[float], k: int = 10) -> list[Memory]:
        if not self._vec_available or k <= 0:
            return []
        conn = self._connect()
        total = conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
        if total == 0:
            return []
        blob = _f32_blob(embedding)
        now = time.time()
        # sqlite-vec applies `k = ?` globally across memories_vec before the
        # JOIN filters by profile, superseded_by, and expires_at. Over-fetch
        # and widen if filtered rows leave us short of k.
        vec_k = min(total, max(k * 4, 64))
        while True:
            rows = conn.execute(
                """
                SELECT m.* FROM memories_vec v
                JOIN memories m ON m.id = v.memory_id
                WHERE v.embedding MATCH ? AND k = ? AND m.profile = ?
                  AND m.superseded_by IS NULL
                  AND (m.expires_at IS NULL OR m.expires_at > ?)
                ORDER BY v.distance
                LIMIT ?
                """,
                (blob, vec_k, profile, now, k),
            ).fetchall()
            if len(rows) >= k or vec_k >= total:
                return [_row_to_memory(r) for r in rows]
            vec_k = min(total, vec_k * 4)

    def search_temporal(
        self, profile: str, start_ts: float, end_ts: float, k: int = 50
    ) -> list[Memory]:
        conn = self._connect()
        rows = conn.execute(
            """
            SELECT * FROM memories
            WHERE profile = ?
              AND created_at >= ? AND created_at < ?
              AND superseded_by IS NULL
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (profile, start_ts, end_ts, time.time(), k),
        ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def upsert_embedding(self, mem_id: str, embedding: list[float]) -> None:
        if not self._vec_available:
            return
        conn = self._connect()
        # sqlite-vec's vec0 virtual table does NOT support INSERT OR
        # REPLACE — it'd raise UNIQUE constraint on re-insert of the
        # same memory_id. So delete-then-insert is the only path, and
        # we wrap both in a transaction so the gap can't surface as
        # "memory exists but no embedding" or fail mid-way under
        # concurrent writers.
        with conn:
            conn.execute("DELETE FROM memories_vec WHERE memory_id=?", (mem_id,))
            conn.execute(
                "INSERT INTO memories_vec(memory_id, embedding) VALUES (?, ?)",
                (mem_id, _f32_blob(embedding)),
            )

    # ---- ingest log -----------------------------------------------
    def list_sessions(self, profile: str) -> list[dict]:
        conn = self._connect()
        # Single query — one memory-count subquery joined on session_id
        # instead of a COUNT(*) per session. NULL session_ids don't join,
        # so they get memory_count 0, same as the old per-row lookup.
        rows = conn.execute(
            """
            SELECT s.session_id,
                   s.message_count,
                   s.first_ts,
                   s.last_ts,
                   COALESCE(mc.memory_count, 0) AS memory_count
            FROM (
                SELECT session_id,
                       COUNT(*) AS message_count,
                       MIN(ts) AS first_ts,
                       MAX(ts) AS last_ts
                FROM messages
                WHERE profile = ?
                GROUP BY session_id
            ) s
            LEFT JOIN (
                SELECT source_session_id, COUNT(*) AS memory_count
                FROM memories
                WHERE profile = ?
                GROUP BY source_session_id
            ) mc ON mc.source_session_id = s.session_id
            ORDER BY s.last_ts DESC
            """,
            (profile, profile),
        ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "message_count": r["message_count"],
                "first_ts": r["first_ts"],
                "last_ts": r["last_ts"],
                "memory_count": r["memory_count"],
            }
            for r in rows
        ]

    def memories_for_session(self, profile: str, session_id: str) -> list[Memory]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM memories WHERE profile=? AND source_session_id=? "
            "ORDER BY created_at ASC",
            (profile, session_id),
        ).fetchall()
        return [_row_to_memory(r) for r in rows]


def _row_to_memory(row: sqlite3.Row | None) -> Memory:
    assert row is not None
    keys = row.keys()
    return Memory(
        id=row["id"],
        profile=row["profile"],
        type=MemoryType(row["type"]),
        content=row["content"],
        search_keywords=row["search_keywords"] if "search_keywords" in keys else "",
        created_at=row["created_at"],
        fact_key=row["fact_key"],
        version=row["version"],
        superseded_by=row["superseded_by"],
        source_session_id=row["source_session_id"],
        source_message_id=row["source_message_id"],
        expires_at=row["expires_at"],
        extra=json.loads(row["extra"]) if row["extra"] else {},
    )


_FTS_RESERVED = {"AND", "OR", "NOT", "NEAR"}


def _fts_sanitize(q: str) -> str:
    """Strip FTS5 operators from user input — we want plain bag-of-words match,
    not query DSL. We keep only [A-Za-z0-9_] within tokens and quote each
    token as a literal phrase to neutralise any remaining FTS metacharacters
    or reserved words."""
    out: list[str] = []
    cur: list[str] = []
    for ch in q:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    # Drop FTS5 reserved words even though the quoting below would handle
    # them — keeps the query smaller and avoids hitting bm25 with noise.
    toks = [t for t in out if t.upper() not in _FTS_RESERVED]
    if not toks:
        return ""
    return " OR ".join(f'"{t}"' for t in toks)
