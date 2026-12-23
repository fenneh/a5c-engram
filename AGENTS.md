# AGENTS.md

Guide for coding agents working in the `a5c-engram` repository.
For library usage and external API documentation, see `llms.txt`.

## Dev Commands

```bash
uv sync --extra dev
uv run pytest -q --tb=short
uv run ruff check .
uv run ruff format --check .
uv run python examples/quickstart.py
```

`tests/conftest.py` forces `A5C_ENGRAM_EMBEDDER=fake` via an autouse fixture so tests never download ONNX models or hit external APIs. CI (`.github/workflows/test.yml`) runs format check, lint, and pytest on Python 3.11, 3.12, and 3.13.

## Repository Layout

```text
src/a5c_engram/
  __init__.py          # Public exports + __version__
  schema.py            # Memory, MemoryType, Message, RecallWeights, RecallHit, RecallResult
  profile.py           # Profile orchestrating storage, embedder, LLM, ingest/remember/recall
  migrate.py           # reembed() + CLI (`python -m a5c_engram.migrate`)
  storage/
    base.py            # StorageAdapter protocol
    sqlite.py          # SqliteStorage (WAL, FTS5, sqlite-vec)
  retrieve/
    fuse.py            # rrf_fuse(), rescore_hits(), CHANNEL_WEIGHTS
  extract/
    deterministic.py   # Regex extractor + parse_temporal_range()
    llm.py             # Dual-pass chunk/window LLM extraction
    verify.py          # 8-check candidate verifier
  embed/
    base.py            # EmbedAdapter protocol + FakeEmbedder
    __init__.py        # default_embedder() factory
    fastembed.py       # Default local ONNX embedder
    openai.py          # OpenAIEmbedder ([paid])
    voyage.py          # VoyageEmbedder ([paid])
    bge.py             # BgeSmallEmbedder ([sentence-transformers])
  llm/
    base.py            # LLMAdapter protocol + ExtractionCandidate
    fake.py            # Deterministic FakeLLM stub
    anthropic.py       # AnthropicLLM ([anthropic])
  server/
    app.py             # FastAPI app + HTTP API + uvicorn entrypoint
    __main__.py        # `python -m a5c_engram.server`
  ui/
    routes.py          # mount_ui() Jinja/HTMX routes
    templates/         # Jinja templates
    static/            # CSS/assets
tests/                 # Pytest suite (no network, fake embedder/LLM)
examples/              # Runnable demo scripts
scripts/               # Screenshot capture & manual real-embedder verification
```

## Critical Invariants (Do Not Break)

1. **SQLite thread safety (`storage/sqlite.py`)**:
   - Connections MUST stay per-thread via `threading.local()` with `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`. Do not switch back to a shared connection with `check_same_thread=False`.
   - Every opened connection is tracked in `self._conns` (guarded by `self._conns_lock`) so `SqliteStorage.close()` cleans up handles.
2. **FTS5 trigger integrity (`storage/sqlite.py`)**:
   - `PRAGMA recursive_triggers=ON` is mandatory on every connection. Without it, `INSERT OR REPLACE` on `memories` skips the `AFTER DELETE` trigger and corrupts `memories_fts`.
3. **Atomic supersession (`storage/sqlite.py`)**:
   - `supersede()` MUST run its read-prior + insert + update inside a single `BEGIN IMMEDIATE` transaction so concurrent writers cannot fork a `fact_key` into two heads at the same version.
4. **`sqlite-vec` constraints (`storage/sqlite.py`)**:
   - `vec0` virtual tables do NOT support `INSERT OR REPLACE`; `upsert_embedding()` MUST keep `DELETE` + `INSERT` inside a single transaction (`with conn:`).
   - `v.embedding MATCH ? AND k = ?` applies `k` globally across `memories_vec` *before* the SQL `JOIN` filters by `profile`, `superseded_by IS NULL`, and `expires_at`. Keep the over-fetch/widen loop in `search_vector()` so multi-profile DBs never starve hits.
   - `MemoryType.TASK` rows are excluded from `memories_vec` and paraphrasing.
5. **Expiry & profile isolation**:
   - All retrieval channels (`search_fts`, `search_vector`, `search_temporal`, `latest_for_factkey`) and `list_memories(include_expired=False)` MUST exclude rows where `expires_at <= now`.
   - HTTP and UI single-memory endpoints (`/api/profiles/{name}/memories/{id}`, `/ui/p/{name}/m/{id}`) MUST verify `m.profile == name`.
6. **JSON path escaping**:
   - `extra_filter` in `list_memories()` quotes keys as `$."<escaped>"` so keys containing `-`, `.`, or spaces work safely in SQLite JSON1.
7. **Application-agnostic codebase**:
   - Keep code, tests, examples, and docs generic-do not hardcode downstream consumer names or domain-specific strings.

## Style & Conventions

- Python 3.11+, `from __future__ import annotations`, PEP 561 typed (`py.typed`).
- Ruff config in `pyproject.toml`: `line-length = 100`, rules `E, F, I, W, UP, B` (ignoring `E501`). Always run `ruff format` and `ruff check` on `src`, `tests`, `examples`, and `scripts`.
- Keep optional provider dependencies (`openai`, `voyageai`, `anthropic`, `sentence_transformers`) lazily imported inside adapter `__init__` with actionable `ImportError` install hints matching `pyproject.toml` extras.
- Releases: bump `version` in `pyproject.toml` and `__version__` in `src/a5c_engram/__init__.py` (plus FastAPI `version=` if changed), then push tag `v*` to trigger `.github/workflows/publish.yml`.
