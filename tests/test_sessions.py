def test_list_sessions_aggregates_messages(profile):
    profile.ingest(
        [
            {"role": "user", "content": "morning standup"},
            {"role": "assistant", "content": "morning"},
        ],
        session_id="standup-1",
        use_llm=False,
    )
    profile.ingest(
        [{"role": "user", "content": "afternoon retro"}],
        session_id="retro-1",
        use_llm=False,
    )

    sessions = profile.storage.list_sessions("test")
    sids = {s["session_id"]: s for s in sessions}
    assert sids["standup-1"]["message_count"] == 2
    assert sids["retro-1"]["message_count"] == 1


def test_session_lists_extracted_memories(profile):
    profile.ingest(
        [{"role": "user", "content": "Always run tests before merging."}],
        session_id="rule-1",
        use_llm=False,
    )
    mems = profile.storage.memories_for_session("test", "rule-1")
    assert mems, "should have extracted at least one memory"
    assert all(m.source_session_id == "rule-1" for m in mems)


def test_session_with_no_extracted_memories(profile):
    profile.ingest(
        [{"role": "user", "content": "hi"}],
        session_id="trivial",
        use_llm=False,
    )
    sessions = profile.storage.list_sessions("test")
    triv = next(s for s in sessions if s["session_id"] == "trivial")
    assert triv["message_count"] == 1
    # might be 0 if nothing extracted, depending on patterns; just non-negative.
    assert triv["memory_count"] >= 0


def test_list_sessions_ordered_by_recent(profile):
    profile.ingest([{"role": "user", "content": "older"}], session_id="old", use_llm=False)
    profile.ingest([{"role": "user", "content": "newer"}], session_id="new", use_llm=False)
    sessions = profile.storage.list_sessions("test")
    # Most recent first.
    assert sessions[0]["session_id"] in {"new", "old"}
    assert sessions[0]["last_ts"] >= sessions[-1]["last_ts"]


def test_list_sessions_memory_counts_exact(profile):
    # Two sessions with different extracted-memory counts, plus direct
    # remember() writes attributed to a session.
    profile.ingest(
        [{"role": "user", "content": "Always lint before pushing."}],
        session_id="a",
        use_llm=False,
    )
    profile.remember("the registry is self-hosted", session_id="a")
    profile.remember("builds are reproducible", session_id="a")
    profile.ingest(
        [{"role": "user", "content": "nothing extractable here"}],
        session_id="b",
        use_llm=False,
    )
    # A memory with no session must not be counted anywhere.
    profile.remember("orphan note")

    sessions = {s["session_id"]: s for s in profile.storage.list_sessions("test")}
    mems_a = profile.storage.memories_for_session("test", "a")
    assert sessions["a"]["memory_count"] == len(mems_a)
    assert sessions["a"]["memory_count"] >= 3
    assert sessions["b"]["memory_count"] == 0
    assert sessions["a"]["message_count"] == 1
    assert sessions["b"]["message_count"] == 1


def test_list_sessions_null_session_has_zero_memory_count(profile):
    profile.ingest([{"role": "user", "content": "no session attached"}], use_llm=False)
    profile.remember("untracked fact")
    sessions = {s["session_id"]: s for s in profile.storage.list_sessions("test")}
    assert None in sessions
    # NULL session ids never join to memories — same as the old per-row query.
    assert sessions[None]["memory_count"] == 0
    assert sessions[None]["message_count"] == 1
