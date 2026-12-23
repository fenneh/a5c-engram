# a5c-engram

Local-first memory for Python agents. Everything lives in a single SQLite file with FTS5 and `sqlite-vec`, using a small CPU-only ONNX embedder by default so you don't need any API keys to start.

```bash
uv add a5c-engram
```

```python
from a5c_engram import Profile

with Profile.open("my-agent") as p:
    p.ingest([
        {"role": "user", "content": "My name is Alice."},
        {"role": "user", "content": "We deploy every Thursday at 14:00 UTC."},
    ])

    # Facts sharing a topic supersede older versions instead of piling up duplicates.
    p.remember("the project uses GraphQL", type="fact", topic="api_style")
    p.remember("the project uses gRPC", type="fact", topic="api_style")

    result = p.recall("what api do we use?")
    print(result.hits[0].memory.content)
    # "the project uses gRPC"
```

## Try it in 30 seconds

The quickstart runs completely offline against the built-in stub embedder and LLM in a temp directory:

```bash
git clone https://github.com/fenneh/a5c-engram && cd a5c-engram
uv sync
uv run python examples/quickstart.py
```

The first time you use the real default embedder (`FastEmbedder`), it downloads `BAAI/bge-small-en-v1.5` (~120 MB) to `~/.cache/fastembed`. After that it runs locally on CPU.

## What it does

- **Extraction + verification:** `ingest()` runs a fast regex pass for obvious facts, dates, instructions, and tasks, then hands the rest to an LLM if configured. Candidates go through sanity checks (length, type, source overlap) before anything is stored.
- **Supersession chains:** Writing a new fact under an existing `topic` (`fact_key`) marks the old one superseded. Recall only returns current knowledge, while the version history stays intact if you want to inspect it.
- **Multi-channel recall:** `recall()` queries FTS, exact `fact_key`, raw ingested messages, vector similarity, natural-language time windows ("yesterday", "last 24 hours"), and HyDE, then merges results with Reciprocal Rank Fusion. Pass `RecallWeights` if you also want to factor in importance or recency decay.
- **TTL & metadata filters:** Memories can take an `expires_at` timestamp (hidden immediately on expiry, cleaned up with `prune()`) and arbitrary `extra` metadata filterable in SQL via `list(extra_filter=...)`.
- **Pluggable models:** Swap in OpenAI or Voyage embeddings (`uv add 'a5c-engram[paid]'`), `sentence-transformers` (`[sentence-transformers]`), or Anthropic for LLM extraction (`[anthropic]`). Switching embedding dimensions? Run `python -m a5c_engram.migrate old.db new.db` to re-embed into a fresh DB safely.

## Inspection UI

Start the built-in FastAPI server to browse profiles, inspect supersession chains, and debug recall queries channel by channel:

```bash
uv run a5c-engram
# UI:  http://127.0.0.1:8000/ui
# API: http://127.0.0.1:8000/api/
```

![Recall playground](docs/screenshots/recall.png)

![Memory detail](docs/screenshots/memory_detail.png)

More screenshots live in [`docs/screenshots/`](docs/screenshots/), and runnable demos are in [`examples/`](examples/).

## Docs & references

- [`llms.txt`](llms.txt) — full Python API, HTTP endpoints, env vars, and integration reference (handy for agents or quick lookup).
- [`AGENTS.md`](AGENTS.md) — repo layout, invariants, and dev commands for contributors and coding agents.
- Sibling package: [a5c-murmur](https://github.com/fenneh/a5c-murmur) (agent bus + structured debate).
