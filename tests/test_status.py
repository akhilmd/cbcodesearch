"""What `status` and `cbcodesearch status` report (spec §7.1, step 7.0).

What matters here is not the formatting but the *distinctions*, since each one is a
wrong answer an agent would act on:

- loaded but not yet searchable is a real state, not a failure (P-INV-3 builds the vector
  indexes after the load); reporting it as "ready" sends an agent to search a collection
  that cannot serve;
- a run in flight elsewhere in the cluster must be visible here, or three editor windows
  each report "idle" while one of them works;
- a background index that *failed* must not read as one still working;
- a root nobody has indexed must be named, or an agent concludes the code is missing.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from cbcodesearch.status import CodebaseStatus, render_all
from cbcodesearch.store.indexes import BuildProgress
from cbcodesearch.store.schema import Lease, SyncState


def ago(seconds: float) -> str:
    return (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")


def status(**overrides) -> CodebaseStatus:
    base = {
        "codebase_path": "/repo",
        "collection": "code_abc",
        "chunks": 4201,
        "files": 216,
        "states": {"ix_primary": "online", "ix_dense": "online", "ix_sparse": "online"},
    }
    return CodebaseStatus(**{**base, **overrides})


# -- searchable is not the same as loaded --------------------------------------------------


def test_both_arms_online_is_searchable():
    assert status().searchable and not status().building


def test_a_loaded_collection_with_no_indexes_is_not_searchable():
    """The window P-INV-3 creates: documents are all there and nothing can query them."""
    loaded = status(states={})
    assert not loaded.searchable
    assert "not searchable" in loaded.one_line()


def test_one_arm_online_is_still_not_searchable():
    """The fused query needs both legs; half an index is not a usable index."""
    half = status(states={"ix_primary": "online", "ix_dense": "online",
                          "ix_sparse": "building"})
    assert not half.searchable and half.building


# -- the build percentage ------------------------------------------------------------------


def test_a_building_index_reports_the_percentage_not_just_the_state():
    """`system:indexes` only ever says online or not, and a BHIVE build over a real
    corpus spends minutes looking identical from there."""
    mid = status(states={"ix_primary": "online", "ix_dense": "building",
                         "ix_sparse": "building"},
                 progress={"ix_dense": BuildProgress("ix_dense", "Building", 42),
                           "ix_sparse": BuildProgress("ix_sparse", "Building", 17)})
    line = mid.index_line()
    assert "ix_dense: building 42%" in line
    assert "ix_sparse: building 17%" in line
    assert "ix_primary: online" in line


def test_the_percentage_is_optional_and_its_absence_is_not_an_error():
    """The index service is a nicety: unreachable, status still prints."""
    mid = status(states={"ix_dense": "building"}, progress={})
    assert "ix_dense: building" in mid.index_line()


def test_an_absent_index_says_absent_rather_than_pretending():
    assert "ix_sparse: absent" in status(states={"ix_dense": "online"}).index_line()


def test_a_ready_index_reads_as_online_whatever_the_percentage_says():
    assert BuildProgress("ix_dense", "Ready", 100).describe() == "online"


def test_the_percentage_is_computed_from_documents_not_from_the_step_function():
    """Measured against a 4,201-chunk rebuild: `initial_build_progress` reports 0 for the
    whole build and 100 at the end, while documents indexed climb smoothly. A number that
    only ever reads 0 or 100 looks stuck, which is worse than no number."""
    mid = BuildProgress("ix_dense", "Building", percent=0, docs_indexed=2456)
    assert mid.describe(total=4420) == "building 56% (2456/4420 docs)"


def test_a_fully_loaded_index_that_is_still_building_shows_no_percentage():
    """Measured: every document is in while the graph pass still runs. A percentage
    there would be invented (100% reads as done, 99% contradicts the counts), so the
    phase and the counts are the honest answer."""
    graph = BuildProgress("ix_sparse", "Graph Building", docs_indexed=4420)
    described = graph.describe(total=4420)
    assert described == "graph building (4420/4420 docs)"
    assert "%" not in described


def test_the_document_ratio_never_reports_over_a_hundred():
    """The indexes count manifests and system documents too, so the ratio can overshoot
    an estimate; reporting 111% would undo the point of reporting."""
    over = BuildProgress("ix_dense", "Building", docs_indexed=4420)
    assert "%" not in over.describe(total=4000)


def test_the_graph_pass_is_named_because_it_is_where_the_time_goes():
    """`Graph Building` is the Vamana pass and is distinct from `Building`; collapsing
    them would hide the phase a large vector build actually spends its minutes in."""
    graph = BuildProgress("ix_sparse", "Graph Building", docs_indexed=100)
    assert graph.describe(total=4420).startswith("graph building")


# -- a run in flight, anywhere in the cluster ----------------------------------------------


def test_a_run_in_flight_is_reported_with_its_chunk_progress():
    """Chunks before files: on a large file, files-done sits still for minutes while
    chunks climb, and a report that only counts files looks wedged."""
    busy = status(lease=Lease(holder="other", host="laptop", pid=99, stage="indexing",
                              files_done=3, files_total=200,
                              chunks_seen=900, embedded=615))
    line = busy.one_line()
    assert "615/900 chunks embedded" in line
    assert "3/200 files" in line
    assert "laptop" in line and "99" in line


def test_a_lease_with_nothing_published_yet_still_says_something():
    busy = status(lease=Lease(holder="me"))
    assert "starting" in busy.one_line()


def test_a_fresh_heartbeat_reads_as_working_not_stale():
    fresh = status(lease=Lease(holder="me", heartbeat_at=ago(5)))
    assert "STALE" not in fresh.one_line()


def test_a_lease_whose_holder_died_reads_as_stale_not_as_progress():
    """Found live: a background index survived its client but not the server process that
    hosted it, and the lease it never released kept reporting the same frozen numbers for
    the rest of its ten-minute TTL. A number that never moves and never says so is worse
    than an honest 'this is probably dead'."""
    orphaned = status(lease=Lease(holder="66916@host", heartbeat_at=ago(240),
                                  stage="indexing", chunks_seen=1326, embedded=1280))
    line = orphaned.one_line()
    assert "STALE" in line and "1280/1326" in line, "still show what it got to"


def test_staleness_is_judged_by_the_heartbeat_not_the_start_time():
    """A long index is not stale just because it started a while ago; only a heartbeat that
    has gone quiet says the holder is no longer there."""
    long_running = status(lease=Lease(holder="me", started_at=ago(500),
                                      heartbeat_at=ago(5)))
    assert "STALE" not in long_running.one_line()


# -- failures and warnings -----------------------------------------------------------------


def test_a_failed_background_index_does_not_read_as_one_still_working():
    failed = status(states={}, error="ollama is down")
    assert "FAILED" in failed.one_line() and "ollama is down" in failed.one_line()


def test_a_pending_codebook_rebuild_is_surfaced():
    """The collection is unsearchable until the next sync repairs it; silence here costs
    someone an afternoon wondering why search is broken."""
    pending = status(sync=SyncState(rebuild_pending=True))
    assert "rebuild failed" in pending.describe()


def test_the_build_time_is_shown_when_it_is_known():
    described = status(sync=SyncState(indexes_built_at="2026-09-01T10:00:00Z")).describe()
    assert "2026-09-01T10:00:00Z" in described


# -- the listing ---------------------------------------------------------------------------


def test_the_listing_names_roots_that_are_not_indexed():
    """The difference between an agent that knows what to do next and one that concludes
    the code does not exist."""
    text = render_all([status()], roots=("/repo", "/other"))
    assert "/other" in text
    assert "index" in text
    assert text.count("/repo") == 1, "an indexed root must not be listed as missing"


def test_an_empty_bucket_says_so_rather_than_printing_nothing():
    text = render_all([], roots=())
    assert "Nothing is indexed" in text


def test_the_listing_carries_the_counts_that_decide_whether_to_search():
    line = render_all([status()], roots=())
    assert "4201 chunks" in line and "216 files" in line and "searchable" in line


def test_the_header_counts_by_state_not_by_registration():
    """"6 codebase(s) indexed" over entries reading "0 chunks, indexing" misled the first
    real run (findings 2026-09-02): the header must answer "can I search yet?"."""
    building = status(codebase_path="/other", collection="code_x", states={})
    text = render_all([status(), building], roots=())
    assert text.splitlines()[0].endswith(": 1 searchable, 1 not yet:")
    assert "indexed on this machine" not in text


def test_the_header_when_everything_is_ready_says_all_searchable():
    text = render_all([status(), status(codebase_path="/other", collection="code_x")],
                      roots=())
    assert "2 codebase(s) on this machine, all searchable:" in text


def test_the_header_when_nothing_is_ready_says_none_searchable():
    text = render_all([status(states={})], roots=())
    assert "none searchable yet" in text.splitlines()[0]


# -- what a report has to say about a run in flight ----------------------------------------


def test_a_stage_that_stopped_counting_chunks_does_not_report_a_zero_denominator():
    """Seen live: "2910/0 chunks embedded". The count is real and the total is not, and a
    fraction over zero reads as a broken report rather than as progress."""
    line = status(states={}, lease=Lease(holder="h", host="mac", pid=9,
                                         stage="building indexes",
                                         embedded=2910, chunks_seen=0)).one_line()

    assert "2910 chunks embedded" in line
    assert "/0" not in line


def test_a_run_in_flight_says_how_long_is_left():
    """Six identical "indexing" lines with no ETA is what made the first real build
    unwatchable: the only honest question, how long, had no answer anywhere."""
    line = status(states={}, lease=Lease(holder="h", host="mac", pid=9, stage="indexing",
                                         started_at=ago(60), heartbeat_at=ago(1),
                                         files_done=20, files_total=200)).one_line()

    assert "left" in line  # 20 files in 60s, 180 to go: minutes, not seconds
    assert "~9m left" in line


def test_no_eta_before_the_average_means_anything():
    """Four files in is not a rate, and a wrong ETA is worse than none."""
    line = status(states={}, lease=Lease(holder="h", host="mac", pid=9, stage="indexing",
                                         started_at=ago(60), files_done=3,
                                         files_total=200)).one_line()

    assert "left" not in line


def test_this_server_is_named_as_this_server():
    """Work migrates between the servers of several open windows, and a bare pid made a
    hand-off look like a restart: an agent concluded the process had died and re-issued
    the whole index."""
    import os

    mine = status(states={}, lease=Lease(holder="h", host="mac", pid=os.getpid(),
                                         stage="indexing")).one_line()
    theirs = status(states={}, lease=Lease(holder="h", host="mac", pid=os.getpid() + 1,
                                           stage="indexing")).one_line()

    assert "in this server" in mine
    assert "pid" not in mine
    assert f"on mac (pid {os.getpid() + 1})" in theirs


# -- a run that stopped halfway is a job, not a property of the codebase --------------------


def test_a_codebase_left_without_indexes_is_told_how_to_finish():
    """The live case: documents all loaded, the run killed before BUILD INDEX, no lease.
    Reported as "not searchable (ix_dense: absent)", which reads as a fact about the
    codebase rather than as a job that stops being unfinished the moment someone asks."""
    line = status(states={}, chunks=3012, files=219).one_line()

    assert "interrupted before its indexes were built" in line
    assert "index /repo" in line
    assert "resumes" in line


def test_a_codebase_someone_is_working_on_is_not_called_unfinished():
    """A lease means a run is happening; "interrupted" would be a lie and would send an
    agent to start a second one."""
    line = status(states={}, chunks=3012, files=219,
                  lease=Lease(holder="h", host="mac", pid=9, stage="indexing")).one_line()

    assert "interrupted" not in line


def test_an_empty_collection_is_not_unfinished():
    """Nothing loaded is a codebase whose index has not started, not one that stopped."""
    assert not status(states={}, chunks=0, files=0).unfinished


# -- the queue is process-local, so the listing has to be told about it ---------------------


def test_the_listing_names_what_is_indexing_now_and_what_waits():
    """A queued codebase has written nothing: no collection, no lease, nothing the cluster
    could report. Without the coordinator's own view, six queued roots look exactly like
    six roots nobody asked for."""
    text = render_all([], roots=("/a", "/b", "/c"), queued=("/b", "/c"), indexing_now="/a")

    assert "/a - indexing now" in text
    assert "/b - queued, 1 ahead of it" in text
    assert "/c - queued, 2 ahead of it" in text
    assert "one at a time" in text


def test_an_unqueued_root_still_gets_the_call_to_action():
    """Nothing in flight: the old wording, which is the right one."""
    text = render_all([], roots=("/a",))

    assert "call index" in text
    assert "queued" not in text
