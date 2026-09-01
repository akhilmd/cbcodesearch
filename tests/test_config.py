"""Settings resolution (spec §7.3) and the comparability fingerprint (P4)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cbcodesearch import config as cfg
from cbcodesearch.config import Settings, describe_mismatch, diff_payloads, fingerprint_of

ENV_PREFIXES = ("COUCHBASE_", "OLLAMA_", "CBCODESEARCH_")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No inherited configuration, and never the developer's real ~/.cbcodesearch/.env."""
    import os

    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name, raising=False)


def settings(**kw: Any) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


# -- resolution order ------------------------------------------------------------------


def test_defaults_need_no_environment():
    """`cbcodesearch --version` and `doctor` must work on an unconfigured machine."""
    s = settings()
    assert s.connection_string == "couchbase://localhost"
    assert s.bucket == "cbcodesearch"
    assert s.scope == "_default"
    assert s.ollama_model == "embeddinggemma"
    assert (s.chunk_size, s.chunk_overlap, s.chunk_header) == (1200, 0, "path")
    assert (s.embed_concurrency, s.embed_batch) == (2, 64)  # P-INV-29/30 measured optima
    assert s.fusion == "server"  # P8 final
    assert s.username == "" and s.password == ""  # unset, not invalid


def test_process_env_beats_dotenv_beats_default(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("COUCHBASE_BUCKET=from-dotenv\nCBCODESEARCH_CHUNK_SIZE=1111\n")

    only_defaults = settings()
    assert only_defaults.bucket == "cbcodesearch"

    from_file = Settings(_env_file=env_file)
    assert from_file.bucket == "from-dotenv"
    assert from_file.chunk_size == 1111

    monkeypatch.setenv("COUCHBASE_BUCKET", "from-process-env")
    both = Settings(_env_file=env_file)
    assert both.bucket == "from-process-env"  # process env wins
    assert both.chunk_size == 1111  # dotenv still fills what env does not


def test_every_field_is_reachable_by_its_documented_env_var(monkeypatch):
    """Spec §7.3 is the product surface; a field with a typo'd alias is invisible."""
    probes = {
        "COUCHBASE_CONNECTION_STRING": ("couchbases://c.example", "connection_string"),
        "COUCHBASE_USERNAME": ("u", "username"),
        "COUCHBASE_PASSWORD": ("p", "password"),
        "COUCHBASE_BUCKET": ("b", "bucket"),
        "COUCHBASE_SCOPE": ("s", "scope"),
        "COUCHBASE_MANAGEMENT_URL": ("http://m:9000", "management_url"),
        "OLLAMA_HOST": ("http://o:1", "ollama_host"),
        "OLLAMA_MODEL": ("nomic", "ollama_model"),
        "CBCODESEARCH_SYNC_INTERVAL_SECONDS": ("60", "sync_interval_seconds"),
        "CBCODESEARCH_SYNC_JITTER": ("0.5", "sync_jitter"),
        "CBCODESEARCH_FULL_HASH_EVERY_N_SYNCS": ("7", "full_hash_every_n_syncs"),
        "CBCODESEARCH_CHUNK_SIZE": ("900", "chunk_size"),
        "CBCODESEARCH_CHUNK_OVERLAP": ("11", "chunk_overlap"),
        "CBCODESEARCH_CHUNK_HEADER": ("off", "chunk_header"),
        "CBCODESEARCH_MAX_FILE_BYTES": ("123", "max_file_bytes"),
        "CBCODESEARCH_EMBED_CONCURRENCY": ("3", "embed_concurrency"),
        "CBCODESEARCH_EMBED_BATCH": ("32", "embed_batch"),
        "CBCODESEARCH_FUSION": ("client", "fusion"),
        "CBCODESEARCH_FUSION_WEIGHT_DENSE": ("2.5", "fusion_weight_dense"),
        "CBCODESEARCH_FUSION_WEIGHT_SPARSE": ("0.5", "fusion_weight_sparse"),
        "CBCODESEARCH_ARM_LIMIT": ("4", "arm_limit"),
        "CBCODESEARCH_LOG_LEVEL": ("debug", "log_level"),
    }
    for var, (raw, field) in probes.items():
        monkeypatch.setenv(var, raw)
    s = settings()
    for var, (raw, field) in probes.items():
        got = getattr(s, field)
        assert str(got) == raw or got == type(got)(raw), f"{var} did not reach {field}"

    # the two list-shaped ones, which need NoDecode to survive env parsing
    monkeypatch.setenv("CBCODESEARCH_ROOTS", "/tmp:/var")
    monkeypatch.setenv("CBCODESEARCH_CUSTOM_IGNORE_PATTERNS", "*.pb.go, vendor/**")
    s = settings()
    assert s.roots == (Path("/tmp").resolve(), Path("/var").resolve())
    assert s.custom_ignore_patterns == ("*.pb.go", "vendor/**")


def test_roots_expand_and_drop_empties(monkeypatch):
    monkeypatch.setenv("CBCODESEARCH_ROOTS", "~::/tmp:  ")
    s = settings()
    assert s.roots == (Path.home().resolve(), Path("/tmp").resolve())


def test_normalisation():
    s = settings(log_level="INFO", chunk_header="PATH", fusion="Server",
                 ollama_host="http://127.0.0.1:11434/")
    assert (s.log_level, s.chunk_header, s.fusion) == ("info", "path", "server")
    assert s.ollama_host == "http://127.0.0.1:11434"


# -- coherence -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {"chunk_overlap": 1200, "chunk_size": 1200},  # overlap must be smaller
        {"chunk_overlap": 3000},
        {"embed_batch": cfg.OLLAMA_MAX_BATCH + 1},  # P-INV-29 hard limit
        {"embed_batch": 0},
        {"sync_jitter": 1.5},
        {"sync_interval_seconds": -1},
        {"full_hash_every_n_syncs": 0},
        {"fusion": "magic"},
        {"log_level": "chatty"},
        {"arm_limit": 0},
    ],
)
def test_incoherent_configuration_is_rejected_at_construction(kw):
    with pytest.raises(ValidationError):
        settings(**kw)


def test_batch_limit_message_is_findable():
    with pytest.raises(ValidationError) as e:
        settings(embed_batch=200)
    assert "embed_batch" in str(e.value)


def test_arm_k_multiplies_then_caps():
    s = settings(arm_limit=10)
    assert s.arm_k(10) == 100
    assert s.arm_k(1) == 10
    assert s.arm_k(1000) == cfg.ARM_LIMIT_CAP
    assert s.arm_k(0) == 10  # a degenerate limit still yields a usable arm


# -- P4: the fingerprint ---------------------------------------------------------------


def test_fingerprint_is_stable_and_shaped():
    a, b = settings(), settings()
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint().startswith("cfg:")
    assert len(a.fingerprint()) == len("cfg:") + 16


IRRELEVANT = [
    {"connection_string": "couchbases://elsewhere"},
    {"username": "someone", "password": "secret"},
    {"bucket": "other", "scope": "other"},
    {"management_url": "http://localhost:9000"},
    {"ollama_host": "http://gpu-box:11434"},
    {"roots_raw": "/a:/b"},
    {"sync_interval_seconds": 0, "sync_jitter": 0.9, "full_hash_every_n_syncs": 3},
    {"max_file_bytes": 42},
    {"custom_ignore_patterns_raw": "vendor/**"},
    {"embed_concurrency": 4, "embed_batch": 16},
    {"fusion": "client"},
    {"fusion_weight_dense": 3.0, "fusion_weight_sparse": 0.1},
    {"arm_limit": 20},
    {"log_level": "debug"},
]


@pytest.mark.parametrize("kw", IRRELEVANT, ids=lambda kw: ",".join(kw))
def test_fingerprint_ignores_settings_that_do_not_change_a_vector(kw):
    """Where vectors live, how fast they are written, and how results are ranked must
    all stay freely changeable against an existing collection."""
    assert settings(**kw).fingerprint() == settings().fingerprint()


COMPARABILITY = [
    {"ollama_model": "nomic-embed-text"},
    {"chunk_size": 1800},
    {"chunk_overlap": 300},   # non-default: overlap defaults to 0 (step 4.6)
    {"chunk_header": "off"},
]


@pytest.mark.parametrize("kw", COMPARABILITY, ids=lambda kw: ",".join(kw))
def test_fingerprint_changes_with_anything_that_changes_a_vector(kw):
    assert settings(**kw).fingerprint() != settings().fingerprint()


def test_probed_dimension_is_part_of_comparability():
    base = settings()
    assert base.fingerprint(768) != base.fingerprint(1024)
    assert base.fingerprint(768) != base.fingerprint(None)


def _leaves(payload: dict[str, Any], prefix: str = "") -> list[str]:
    out = []
    for k, v in payload.items():
        out.extend(_leaves(v, f"{prefix}{k}.") if isinstance(v, dict) else [f"{prefix}{k}"])
    return out


def _mutate(payload: dict[str, Any], dotted: str) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    node = out
    *parents, leaf = dotted.split(".")
    for p in parents:
        node = node[p]
    v = node[leaf]
    node[leaf] = (v + 1) if isinstance(v, (int, float)) and not isinstance(v, bool) else "changed"
    return out


def test_every_leaf_of_the_payload_is_load_bearing():
    """Covers the versioned constants (splitter, encoder, tokenizer, k1/b/avgdl,
    hash space, prefix version) without reaching into module state: if a leaf can be
    changed without moving the hash, it is decoration, not comparability."""
    payload = settings().meta_payload(768)
    base = fingerprint_of(payload)
    leaves = _leaves(payload)
    assert len(leaves) == 14, leaves  # a new leaf must be a deliberate decision
    for dotted in leaves:
        assert fingerprint_of(_mutate(payload, dotted)) != base, f"{dotted} does not matter"


def test_payload_key_order_does_not_matter():
    p = settings().meta_payload(768)
    shuffled = {k: (dict(reversed(list(v.items()))) if isinstance(v, dict) else v)
                for k, v in reversed(list(p.items()))}
    assert fingerprint_of(shuffled) == fingerprint_of(p)


# -- P4: the mismatch message ----------------------------------------------------------


def test_diff_names_the_field_and_both_values():
    mine = settings(chunk_size=1000).meta_payload(768)
    recorded = settings().meta_payload(768)
    assert diff_payloads(mine, recorded) == [("chunking.chunkSize", 1000, 1200)]


def test_mismatch_message_is_actionable():
    mine = settings(chunk_size=1000, ollama_model="nomic").meta_payload(768)
    recorded = settings().meta_payload(1024)
    msg = describe_mismatch(mine, recorded)
    assert "chunking.chunkSize" in msg and "1000" in msg and "1200" in msg
    assert "embedding.model" in msg and "embedding.dimension" in msg
    assert "force=true" in msg  # both remedies named (P4)
    assert "recorded configuration" in msg

    assert describe_mismatch(recorded, recorded) == "configuration matches the collection"
