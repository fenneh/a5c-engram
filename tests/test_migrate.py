"""reembed(): copy a db verbatim and recompute vectors with a new embedder."""

from __future__ import annotations

import pytest

from a5c_engram.embed.base import FakeEmbedder
from a5c_engram.llm.fake import FakeLLM
from a5c_engram.migrate import main, reembed
from a5c_engram.profile import Profile
from a5c_engram.storage.sqlite import SqliteStorage


def _make_src(tmp_path, dim=8):
    src = tmp_path / "src.db"
    storage = SqliteStorage(path=src, dim=dim)
    storage.init()
    p = Profile("mig", storage=storage, embedder=FakeEmbedder(dim=dim), llm=FakeLLM())
    p.ingest(
        [{"role": "user", "content": "the ci pipeline runs on every merge"}],
        session_id="s1",
        use_llm=False,
    )
    p.remember("the cache layer is redis", topic="cache_layer")
    p.remember("the cache layer is memcached", topic="cache_layer")
    p.remember("renew the certificates", type="task")
    return src, p


def test_reembed_copies_everything_and_recomputes_vectors(tmp_path):
    src, src_profile = _make_src(tmp_path, dim=8)
    dst = tmp_path / "dst.db"

    new_embedder = FakeEmbedder(dim=16)
    stats = reembed(src, dst, new_embedder)

    src_mems = src_profile.storage.list_memories("mig", include_expired=True, limit=1000)
    assert stats["memories"] == len(
        src_profile.storage._connect().execute("SELECT id FROM memories").fetchall()
    )
    assert stats["messages"] == 1
    # Tasks stay out of the vector index.
    assert stats["embedded"] == stats["memories"] - 1

    dst_storage = SqliteStorage(path=dst, dim=16)
    dst_storage.init()  # no dim-mismatch on the fresh db
    dst_mems = dst_storage.list_memories("mig", include_expired=True, limit=1000)
    assert {m.id for m in dst_mems} == {m.id for m in src_mems}
    by_id = {m.id: m for m in dst_mems}
    for m in src_mems:
        copied = by_id[m.id]
        assert copied.content == m.content
        assert copied.version == m.version
        assert copied.superseded_by == m.superseded_by
        assert copied.extra == m.extra

    # Supersession chain survives.
    latest = dst_storage.latest_for_factkey("mig", "cache_layer")
    assert latest is not None and latest.content == "the cache layer is memcached"
    assert len(dst_storage.supersession_chain(latest.id)) == 2

    # Vector search works at the new dimension.
    p = Profile("mig", storage=dst_storage, embedder=new_embedder, llm=FakeLLM())
    hits = dst_storage.search_vector("mig", new_embedder.embed("cache layer"), k=5)
    assert hits
    assert p.recall("what is the cache layer?").hits


def test_dim_mismatch_error_points_at_migrate(tmp_path):
    src, _ = _make_src(tmp_path, dim=8)
    with pytest.raises(ValueError, match="a5c_engram.migrate"):
        SqliteStorage(path=src, dim=16).init()


def test_reembed_refuses_existing_destination(tmp_path):
    src, _ = _make_src(tmp_path)
    dst = tmp_path / "dst.db"
    dst.write_bytes(b"")
    with pytest.raises(FileExistsError):
        reembed(src, dst, FakeEmbedder(dim=16))


def test_reembed_refuses_in_place(tmp_path):
    src, _ = _make_src(tmp_path)
    with pytest.raises(ValueError, match="in place"):
        reembed(src, src, FakeEmbedder(dim=16))


def test_reembed_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        reembed(tmp_path / "nope.db", tmp_path / "dst.db", FakeEmbedder())


def test_cli_main(tmp_path, capsys):
    src, _ = _make_src(tmp_path, dim=384)  # fake embedder default dim
    dst = tmp_path / "dst.db"
    main([str(src), str(dst), "--embedder", "fake"])
    out = capsys.readouterr().out
    assert "re-embedded" in out
    assert dst.exists()
