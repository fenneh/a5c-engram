# a5c-engram

Self-hosted memory for Python agents. It all sits in one SQLite file with FTS5 and `sqlite-vec`, using a small local ONNX embedder by default so you don't need API keys just to get going.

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

    p.remember("the project uses GraphQL", type="fact", topic="api_style")
    p.remember("the project uses gRPC", type="fact", topic="api_style")

    print(p.recall("what api do we use?").hits[0].memory.content)
    # "the project uses gRPC"
```

## Quick play

The quickstart runs offline with fake adapters in a temp db, so it won't even download a model:

```bash
git clone https://github.com/fenneh/a5c-engram && cd a5c-engram
uv sync
uv run python examples/quickstart.py
```

The first time you run with the real default embedder (`FastEmbedder`), it grabs `BAAI/bge-small-en-v1.5` (~120MB) into `~/.cache/fastembed`. After that it's all local on CPU.

## How it works

Memories live inside named profiles and come in four types: `fact`, `event`, `instruction`, or `task`.

When you call `ingest()`, a regex pass catches the cheap stuff (dates, names, "always do X", numeric assignments) without calling an LLM. If you wire up a real LLM like Anthropic (`uv add 'a5c-engram[anthropic]'`), it deals with the rest and adds a few short paraphrases so things are easier to find later. Candidates go through a sanity check before hitting SQLite so junk gets binned.

Facts and instructions can take a `topic`. Write a new fact under the same topic and the older one gets marked superseded. It stops turning up in recall straight away, while the chain stays in the db if you ever want to see what changed.

Recall runs across six channels (FTS, exact topic lookup, raw messages, vectors, basic time phrases like "yesterday" or "last 24 hours", and HyDE) and merges them with Reciprocal Rank Fusion. By default ranking is just similarity, or you can pass `RecallWeights` to factor in importance and recency decay.

You can set an `expires_at` timestamp if you want memories to disappear after a while (call `prune()` whenever you want to clear out the dead rows), and stick arbitrary metadata in `extra` to filter on with `list(extra_filter=...)`.

If you'd rather use OpenAI or Voyage embeddings, install `a5c-engram[paid]`, or `a5c-engram[sentence-transformers]` for sentence-transformers. Switching models changes vector dimensions, so `python -m a5c_engram.migrate old.db new.db` copies everything into a fresh file and re-embeds it without touching your original db.

## Web UI

There's a small FastAPI server and UI included so you can poke around what your agent has remembered instead of guessing:

```bash
uv run a5c-engram
# UI:  http://127.0.0.1:8000/ui
# API: http://127.0.0.1:8000/api/
```

![Recall playground](docs/screenshots/recall.png)

![Memory detail](docs/screenshots/memory_detail.png)

Forget buttons are off in the UI by default. Set `A5C_ENGRAM_UI_WRITES=1` if you want them on.

## Docs & links

More runnable scripts are in [`examples/`](examples/) and extra screenshots live in [`docs/screenshots/`](docs/screenshots/).

- [`llms.txt`](llms.txt) - full Python API, HTTP endpoints, and env vars (built for agents integrating this, or if you just want the dry reference)
- [`AGENTS.md`](AGENTS.md) - repo layout, gotchas, and dev commands for coding agents working in here

Pairs with [a5c-murmur](https://github.com/fenneh/a5c-murmur) if your agents also need a bus to talk to each other.
