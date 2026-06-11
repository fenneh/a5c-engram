"""60-second tour. No config, no network, no model download.

Uses the hash-based FakeEmbedder and stub FakeLLM so it runs anywhere.
Swap them for the real ones (or just call Profile.open("name") with no
arguments) when you want actual semantics.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from a5c_engram import Profile
from a5c_engram.embed.base import FakeEmbedder
from a5c_engram.llm.fake import FakeLLM


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Profile.open(
            "quickstart",
            db_path=str(Path(tmp) / "engram.db"),
            embedder=FakeEmbedder(),
            llm=FakeLLM(),
        )

        # Write some facts directly.
        p.remember("the staging cluster lives in eu-west-1", type="fact")
        p.remember("secrets are stored in vault under kv/apps", type="fact")
        p.remember("deploys happen from the main branch only", type="instruction")

        # Facts with a topic supersede each other. Write twice, keep the latest.
        p.remember("the api gateway is nginx", type="fact", topic="gateway")
        p.remember("the api gateway is caddy", type="fact", topic="gateway")

        result = p.recall("what do we use as the api gateway?")
        print("query:", result.query)
        for hit in result.hits[:3]:
            print(f"  [{hit.rank}] {hit.memory.content}")

        chain = p.storage.supersession_chain(result.hits[0].memory.id)
        print("supersession chain for the top hit:")
        for mem in chain:
            flag = "superseded" if mem.superseded_by else "current"
            print(f"  v{mem.version} ({flag}): {mem.content}")


if __name__ == "__main__":
    main()
