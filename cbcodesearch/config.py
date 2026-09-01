"""env -> Settings (pydantic-settings) and the config fingerprint. [spec §7.3, P4]

Resolution order is process env -> an **explicitly named** env file -> defaults, which
pydantic-settings does natively (init args > env > dotenv > defaults).

There is deliberately **no implicit config file path**. An earlier design read
`~/.cbcodesearch/.env` if it existed, which puts cluster credentials in a dotfile nobody asked
for and nothing points at, silently changing what every command does. The file must be
named (`--env-file PATH` or `CBCODESEARCH_ENV_FILE`), so where credentials live is always the
user's decision and always visible in the command that used them.

**Nothing here is required.** `Settings()` must succeed with an empty environment so that
`cbcodesearch --version` and `cbcodesearch doctor` work on an unconfigured machine; "is this usable"
is `doctor`'s job (§7.2), not the constructor's. What *is* validated is coherence (an
overlap larger than its chunk, a batch size past Ollama's hard limit), because those
fail obscurely and late.

P4: one fingerprint governs comparability. `meta_payload()` builds the nested document
that becomes `__meta__` (§4.4), and `fingerprint()` hashes exactly that. One function,
two uses, so the hash can never drift from what was recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# --------------------------------------------------------------------------------------
# Versioned constants: not environment surface, but they change what a vector *means*,
# so every one feeds the fingerprint. Bump the version tag whenever the behaviour changes.
# --------------------------------------------------------------------------------------

SCHEMA_VERSION = 1

EMBEDDING_PROVIDER = "Ollama"

#: Per-model document/query prefixes, `embed.ollama.PREFIXES`. Resolved in step 4.1 and
#: pinned here, checked against the configured model by a live probe rather than
#: rediscovered per run. Bump this tag whenever an entry in that table changes: the prefix
#: is part of what a vector means, so a changed one makes stored vectors incomparable even
#: under the same model name.
EMBED_PREFIX_VERSION = "v1"

SPLITTER_VERSION = "ast/v1"

SPARSE_ENCODER_VERSION = "bm25/v1"
SPARSE_TOKENIZER_VERSION = "code/v1"
SPARSE_HASH_SPACE = 65536
SPARSE_K1 = 1.2
SPARSE_B = 0.75
#: Fixed, never a live corpus average (P5): that is what makes a chunk's sparse vector a
#: pure function of its text. Re-measurable per schema version.
SPARSE_AVGDL = 250

#: Ollama drops the connection past this batch size, with an obscure error (P-INV-29).
OLLAMA_MAX_BATCH = 170

#: arm_k = min(arm_limit * limit, ARM_LIMIT_CAP). The cap is a placeholder guard against
#: limit=1000; the latency/recall curve that should set it properly is measured in step 5.x.
ARM_LIMIT_CAP = 200

#: Names an env file for the MCP server, which gets no command line of its own beyond
#: what the registration line carries.
ENV_FILE_VAR = "CBCODESEARCH_ENV_FILE"


class Settings(BaseSettings):
    """Every `COUCHBASE_*` / `OLLAMA_*` / `CBCODESEARCH_*` variable of spec §7.3."""

    model_config = SettingsConfigDict(
        env_file=None,  # never implicit; see `resolve_env_file`
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # so callers and tests can construct with field names, not env aliases
        populate_by_name=True,
    )

    # -- Couchbase ---------------------------------------------------------------------
    connection_string: str = Field("couchbase://localhost", alias="COUCHBASE_CONNECTION_STRING")
    username: str = Field("", alias="COUCHBASE_USERNAME")
    password: str = Field("", alias="COUCHBASE_PASSWORD")
    bucket: str = Field("cbcodesearch", alias="COUCHBASE_BUCKET")
    scope: str = Field("_default", alias="COUCHBASE_SCOPE")
    #: Optional override. The management endpoint is normally **derived** from the
    #: cluster (`system:nodes` reports every node's ports); this is only for setups where
    #: the advertised address is not the one we can reach.
    management_url: str = Field("", alias="COUCHBASE_MANAGEMENT_URL")

    # -- Ollama ------------------------------------------------------------------------
    ollama_host: str = Field("http://127.0.0.1:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field("embeddinggemma", alias="OLLAMA_MODEL")

    # -- Scheduling --------------------------------------------------------------------
    #: Colon-separated. Fallback only: the MCP client's workspace roots win (P15).
    #: `NoDecode` stops pydantic-settings from trying to JSON-parse the value.
    roots_raw: Annotated[str, NoDecode] = Field("", alias="CBCODESEARCH_ROOTS")
    sync_interval_seconds: int = Field(300, ge=0, alias="CBCODESEARCH_SYNC_INTERVAL_SECONDS")
    sync_jitter: float = Field(0.2, ge=0.0, le=1.0, alias="CBCODESEARCH_SYNC_JITTER")
    full_hash_every_n_syncs: int = Field(20, ge=1, alias="CBCODESEARCH_FULL_HASH_EVERY_N_SYNCS")

    # -- Chunking (comparability-affecting) --------------------------------------------
    #: Measured in step 4.6. 2500 was our own earlier default, set before any of this was
    #: measured, and at 2500 dense retrieval is the worst point on both corpora. 1200 is a
    #: compromise: the benchmark favours ever-smaller chunks by construction, so its
    #: optimum is not trusted.
    chunk_size: int = Field(1200, ge=1, alias="CBCODESEARCH_CHUNK_SIZE")
    #: Off. Overlap cost up to 0.101 dense MRR in every configuration measured, and
    #: separately revectors 2-4% of a file's chunks per single-line edit (P12).
    chunk_overlap: int = Field(0, ge=0, alias="CBCODESEARCH_CHUNK_OVERLAP")
    chunk_header: Literal["path", "off"] = Field("path", alias="CBCODESEARCH_CHUNK_HEADER")

    # -- Corpus selection (NOT comparability-affecting; see fingerprint()) --------------
    max_file_bytes: int = Field(1048576, ge=1, alias="CBCODESEARCH_MAX_FILE_BYTES")
    custom_ignore_patterns_raw: Annotated[str, NoDecode] = Field(
        "", alias="CBCODESEARCH_CUSTOM_IGNORE_PATTERNS"
    )

    # -- Embedding transport (not comparability-affecting: same text, same vector) ------
    embed_concurrency: int = Field(2, ge=1, alias="CBCODESEARCH_EMBED_CONCURRENCY")
    embed_batch: int = Field(64, ge=1, le=OLLAMA_MAX_BATCH, alias="CBCODESEARCH_EMBED_BATCH")

    # -- Search ------------------------------------------------------------------------
    fusion: Literal["server", "client"] = Field("server", alias="CBCODESEARCH_FUSION")
    fusion_weight_dense: float = Field(1.0, ge=0.0, alias="CBCODESEARCH_FUSION_WEIGHT_DENSE")
    fusion_weight_sparse: float = Field(1.0, ge=0.0, alias="CBCODESEARCH_FUSION_WEIGHT_SPARSE")
    #: Multiplier on the caller's `limit`, capped at ARM_LIMIT_CAP. Each arm also passes
    #: `topNScan >= arm_k` or the scan silently truncates (P-INV-23).
    arm_limit: int = Field(10, ge=1, alias="CBCODESEARCH_ARM_LIMIT")

    # -- Diagnostics -------------------------------------------------------------------
    log_level: Literal["debug", "info", "warning", "error", "critical"] = Field(
        "info", alias="CBCODESEARCH_LOG_LEVEL"
    )

    # -- Normalisation -----------------------------------------------------------------

    @field_validator("log_level", "chunk_header", "fusion", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("connection_string", "management_url", "ollama_host", mode="before")
    @classmethod
    def _strip_trailing_slash(cls, v: Any) -> Any:
        return v.strip().rstrip("/") if isinstance(v, str) else v

    @model_validator(mode="after")
    def _coherent(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CBCODESEARCH_CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"CBCODESEARCH_CHUNK_SIZE ({self.chunk_size})"
            )
        return self

    # -- Derived views over the raw string fields --------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def roots(self) -> tuple[Path, ...]:
        """Colon-separated `CBCODESEARCH_ROOTS`, expanded and resolved, empties dropped."""
        return tuple(
            Path(part.strip()).expanduser().resolve()
            for part in self.roots_raw.split(":")
            if part.strip()
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def custom_ignore_patterns(self) -> tuple[str, ...]:
        return tuple(p.strip() for p in self.custom_ignore_patterns_raw.split(",") if p.strip())

    def arm_k(self, limit: int) -> int:
        """Per-arm LIMIT (and topNScan) for a caller-requested result count."""
        return min(self.arm_limit * max(1, limit), ARM_LIMIT_CAP)

    # -- P4: comparability -------------------------------------------------------------

    def meta_payload(self, dimension: int | None = None) -> dict[str, Any]:
        """The comparability-affecting configuration, in `__meta__`'s shape (§4.4).

        Everything that changes what a vector *means* is here, and nothing else. Deliberate
        exclusions:

        - connection/credentials/bucket/scope/hosts: *where* vectors live, not what they
          mean.
        - `max_file_bytes`, ignore patterns: which files are in the corpus. Changing them
          adds or removes documents, which the reconcile handles as ordinary add/remove;
          surviving vectors stay comparable.
        - `embed_batch`, `embed_concurrency`: transport shape. Same text, same vector.
        - fusion mode, weights, `arm_limit`, nprobes: query time. They reorder results
          without touching a stored vector, so they stay freely tunable against an
          existing index.
        - `sync_*`, `log_level`: operational.

        `dimension` is probed from the model at connect, not configured; pass it once known
        so the recorded meta and the fingerprint agree.
        """
        return {
            "embedding": {
                "provider": EMBEDDING_PROVIDER,
                "model": self.ollama_model,
                "dimension": dimension,
                "prefixVersion": EMBED_PREFIX_VERSION,
            },
            "chunking": {
                "splitter": SPLITTER_VERSION,
                "chunkSize": self.chunk_size,
                "overlap": self.chunk_overlap,
                "header": self.chunk_header,
            },
            "sparse": {
                "encoder": SPARSE_ENCODER_VERSION,
                "tokenizer": SPARSE_TOKENIZER_VERSION,
                "hashSpace": SPARSE_HASH_SPACE,
                "k1": SPARSE_K1,
                "b": SPARSE_B,
                "avgdl": SPARSE_AVGDL,
            },
        }

    def fingerprint(self, dimension: int | None = None) -> str:
        """`cfg:<16 hex>` over the canonical form of `meta_payload()`."""
        return fingerprint_of(self.meta_payload(dimension))


def fingerprint_of(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "cfg:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def diff_payloads(
    mine: dict[str, Any], recorded: dict[str, Any], _prefix: str = ""
) -> list[tuple[str, Any, Any]]:
    """Every differing leaf as `(dotted.path, mine, recorded)`.

    P4 requires the mismatch error to *name the field*: the difference between
    "fingerprint mismatch, re-index" and a user who knows they set CBCODESEARCH_CHUNK_SIZE.
    """
    out: list[tuple[str, Any, Any]] = []
    for key in sorted(set(mine) | set(recorded)):
        path = f"{_prefix}{key}"
        a, b = mine.get(key), recorded.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out.extend(diff_payloads(a, b, f"{path}."))
        elif a != b:
            out.append((path, a, b))
    return out


def describe_mismatch(mine: dict[str, Any], recorded: dict[str, Any]) -> str:
    """The refuse-to-write / refuse-to-search message (P4, §5.6)."""
    diffs = diff_payloads(mine, recorded)
    if not diffs:
        return "configuration matches the collection"
    fields = "; ".join(f"{path}: this server has {a!r}, the collection was built with {b!r}"
                       for path, a, b in diffs)
    return (
        f"configuration does not match this collection ({fields}). "
        "Either point this server at the recorded configuration, or re-index with "
        "force=true to rebuild the collection under the new one."
    )


#: Re-exported so callers can catch a bad configuration without importing pydantic.
ValidationError_ = ValidationError


def resolve_env_file(explicit: str | Path | None = None) -> Path | None:
    """Which env file to read, if any: `--env-file` > `CBCODESEARCH_ENV_FILE` > none."""
    named = explicit if explicit is not None else os.environ.get(ENV_FILE_VAR)
    return Path(named).expanduser() if named else None


def load_settings(env_file: str | Path | None = None, **overrides: Any) -> Settings:
    """Build Settings. Overrides are for tests and the CLI, and win over everything.

    Raises FileNotFoundError when a file was explicitly named and is not there: silently
    falling back to defaults would run against the wrong cluster while looking fine.
    """
    path = resolve_env_file(env_file)
    if path is not None and not path.is_file():
        raise FileNotFoundError(path)
    return Settings(_env_file=path, **overrides)
