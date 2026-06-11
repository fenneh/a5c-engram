"""Re-embed an existing db with a different embedding model.

Switching embedders changes the vector dimension, and stored vectors from
the old model aren't comparable to the new one anyway. reembed() copies
every profile, message and memory verbatim into a fresh db and recomputes
all embeddings with the new embedder. It never touches the source file.

CLI:
    python -m a5c_engram.migrate src.db dst.db [--embedder fastembed] [--batch-size 64]
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from a5c_engram.embed import default_embedder
from a5c_engram.embed.base import EmbedAdapter
from a5c_engram.schema import MemoryType
from a5c_engram.storage.sqlite import SqliteStorage

_MEMORY_COLS = (
    "id, profile, type, content, search_keywords, created_at, fact_key, "
    "version, superseded_by, source_session_id, source_message_id, "
    "expires_at, extra"
)
_MESSAGE_COLS = "content_id, profile, session_id, role, content, ts"


def reembed(
    src_db: str | Path,
    dst_db: str | Path,
    embedder: EmbedAdapter,
    *,
    batch_size: int = 64,
) -> dict[str, int]:
    """Copy all messages and memories from src_db into a fresh dst_db and
    recompute embeddings with `embedder`. Returns counts:
    {"messages": n, "memories": n, "embedded": n}.

    Refuses to run in place: dst_db must not exist yet."""
    src = Path(src_db)
    dst = Path(dst_db)
    if not src.exists():
        raise FileNotFoundError(f"source db not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("dst_db must be a different file — reembed never migrates in place")
    if dst.exists():
        raise FileExistsError(f"destination db already exists: {dst}")

    src_conn = sqlite3.connect(src)
    src_conn.row_factory = sqlite3.Row
    try:
        storage = SqliteStorage(path=dst, dim=embedder.dim)
        storage.init()

        dst_conn = sqlite3.connect(dst)
        try:
            messages = src_conn.execute(f"SELECT {_MESSAGE_COLS} FROM messages").fetchall()
            dst_conn.executemany(
                f"INSERT OR IGNORE INTO messages({_MESSAGE_COLS}) VALUES (?, ?, ?, ?, ?, ?)",
                messages,
            )
            memories = src_conn.execute(f"SELECT {_MEMORY_COLS} FROM memories").fetchall()
            dst_conn.executemany(
                f"INSERT INTO memories({_MEMORY_COLS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                memories,
            )
            dst_conn.commit()
        finally:
            dst_conn.close()

        # Tasks are excluded from the vector index (same as ingest).
        to_embed = [r for r in memories if r["type"] != MemoryType.TASK.value]
        embedded = 0
        for i in range(0, len(to_embed), batch_size):
            batch = to_embed[i : i + batch_size]
            texts = [
                f"{r['content']} {r['search_keywords']}" if r["search_keywords"] else r["content"]
                for r in batch
            ]
            vecs = embedder.embed_batch(texts)
            for row, vec in zip(batch, vecs, strict=True):
                storage.upsert_embedding(row["id"], vec)
            embedded += len(batch)

        return {"messages": len(messages), "memories": len(memories), "embedded": embedded}
    finally:
        src_conn.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Re-embed a db with a new embedding model.")
    ap.add_argument("src_db", help="existing db (read-only)")
    ap.add_argument("dst_db", help="fresh db to create")
    ap.add_argument(
        "--embedder",
        default=None,
        help="embedder kind (fastembed, openai, voyage, bge, fake); "
        "defaults to A5C_ENGRAM_EMBEDDER or fastembed",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    embedder = default_embedder(args.embedder)
    stats = reembed(args.src_db, args.dst_db, embedder, batch_size=args.batch_size)
    print(
        f"copied {stats['memories']} memories and {stats['messages']} messages, "
        f"re-embedded {stats['embedded']} into {args.dst_db}"
    )


if __name__ == "__main__":
    main()
