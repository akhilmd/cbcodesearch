"""Ollama `/api/embed`: probe, task prefixes, batching, bounded concurrency.

[spec §5.1 stage 4, §8.2, P-INV-13, P-INV-18, P-INV-29, P-INV-30]

Four measured facts shape this module, and each was a surprise:

**Input past the served context is discarded silently** (findings 0.7). Ollama's default
is `truncate: true`: an oversized input comes back as a healthy-looking vector with the
tail of the text missing (a marker appended past the boundary leaves the vector
bit-identical), and nothing in the response says so. Every request here sends
`truncate: false`, which turns that into an honest `400 the input length exceeds the
context length`. Only the server's tokenizer knows the real token count, and asking it
costs nothing.

**Batches are capped at 170 items and 171 fails as a transport error** (P-INV-29):
`400 Post ".../tokenize": connection reset by peer`, from the tokenizer subprocess rather
than from validation. That reads like a network problem, so batches are capped at 64:
under the cliff, and also the measured throughput plateau.

**Ollama does not serialise embed requests** (P-INV-30). Concurrency 2 beats 1 by 10-30%
across three rounds; 4 never beats 2. Hence a small semaphore, neither none nor a large
pool.

**Task prefixes are not garnish** (P-INV-13). The same text embedded document-side and
query-side gives cos 0.9412, meaningfully different vectors. A wrong prefix is invisible:
search still works, just worse.

The consequences of an embedding failure are asymmetric, so the two cases are separated:

- Anything that means "this stack is not working" (Ollama down, model missing, a
  malformed response) raises `EmbeddingError` and **halts the pass** (P-INV-18). A
  partial index is worse than no index, because nothing afterwards knows it is partial.
- One text the model cannot hold is a property of that text, not of the stack. Its slot
  in the result comes back `None` and the caller skips that chunk, as it skips an
  unreadable file (§5.4). Our 2,500-char budget measures ~626 tokens against a 2,048-token
  context, so this needs pathological content (dense CJK, base64, a minified blob that
  slipped the scanner's guards), and killing a two-hour index run over one would be absurd.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import httpx

from ..config import OLLAMA_MAX_BATCH, Settings

log = logging.getLogger(__name__)

#: Never truncate. See the module docstring: the default silently eats the tail.
TRUNCATE = False

#: Generous read, short connect. A first request pays for the model load (measured
#: ~1-2 s for embeddinggemma, but a large model on a cold page cache is far worse), while
#: a wrong `OLLAMA_HOST` should fail like a typo, not like a hang.
CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 120.0

#: Embedding is pure, so a retry is always safe. Bounded and jittered: enough to ride out
#: a dropped connection or a restarting server, few enough that a genuinely dead Ollama
#: still fails inside a few seconds instead of stretching the failure across a long run.
ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.25
BACKOFF_CAP_SECONDS = 4.0

#: Text used for the dimension probe. Content is irrelevant; it must merely be non-empty.
PROBE_TEXT = "cbcodesearch dimension probe"

#: Rough chars-per-token, used **only** to reject a model whose context cannot hold our
#: chunks at all. Real code runs ~4 chars/token (a 2,500-char chunk measured 626), so this
#: catches a configuration that is wrong by a lot and stays quiet about one that is close.
#: The precise answer is the server's, and `truncate: false` gets it per request.
CHARS_PER_TOKEN = 4

#: Allowance for what the chunk budget does not cover: the path header prepended to the
#: embedded text (P-INV-14) and the task prefix.
BUDGET_OVERHEAD_CHARS = 200

#: Separates the parts of a content hash. NUL occurs in none of them, so no text can be
#: crafted to collide with a different (model, prefix, text) split. Same reasoning as
#: `store.keys`.
_SEPARATOR = b"\x00"


@dataclass(frozen=True)
class Prefixes:
    """The task prefixes for one model: document side at index time, query side at search
    time. Both are part of what a vector *means*, which is why the model name and
    `EMBED_PREFIX_VERSION` both feed the config fingerprint (P4)."""

    document: str
    query: str


NO_PREFIX = Prefixes("", "")

#: Per-model task prefixes (P-INV-13). Keyed by bare model name: `ollama pull x` stores
#: `x:latest`, and a pulled-from-a-user model carries a `namespace/` too.
#:
#: `embeddinggemma`'s pair is pinned by `EMBED_PREFIX_VERSION` (step 4.1) and checked
#: against the live model by a probe, since a changed prefix quietly changes every vector
#: it ever produced. The others come from their model cards, which is weaker evidence, but
#: omitting a prefix a model was trained with degrades retrieval as silently as using the
#: wrong one, and these three are the models most likely to be set in place of the default,
#: so they are the plausible alternatives.
PREFIXES: dict[str, Prefixes] = {
    "embeddinggemma": Prefixes("title: none | text: ", "task: search result | query: "),
    "nomic-embed-text": Prefixes("search_document: ", "search_query: "),
    "jina-embeddings-v2-base-code": NO_PREFIX,
    "qwen3-embedding": Prefixes(
        "", "Instruct: Given a code search query, retrieve relevant code\nQuery: "),
}


def prefixes_for(model: str) -> Prefixes:
    """The prefix pair for a model, or none at all for one we have no entry for.

    An unknown model gets empty prefixes rather than an error. Erroring would make trying
    a new embedding model a config puzzle and break a setup that would otherwise work,
    while a missing prefix is a quality loss, not a broken index. The caller logs the
    choice once so it is visible.
    """
    bare = model.split(":", 1)[0].rsplit("/", 1)[-1].lower()
    return PREFIXES.get(bare, NO_PREFIX)


@dataclass(frozen=True)
class ModelInfo:
    """What the probe learned. `dimension` is measured, never assumed to be 768."""

    model: str
    dimension: int
    context_tokens: int | None
    prefixes: Prefixes


class EmbeddingError(Exception):
    """The embedding stack is not working. Halts the pass (P-INV-18)."""


class ModelUnavailable(EmbeddingError):
    """The model is not pulled. Actionable, and `doctor` says the same thing."""


class InputTooLong(EmbeddingError):
    """One text exceeds the model's context.

    A subclass of `EmbeddingError` because on the query side it really is fatal: there is
    no sensible way to answer a query the model cannot read. On the document side
    `embed_documents` catches it and returns `None` for that slot instead.
    """


def _backoff(attempt: int) -> float:
    """Full jitter, the same shape the store's CAS and scan retries use."""
    return random.uniform(0, min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * 2 ** attempt))


def _error_detail(response: httpx.Response) -> str:
    """Ollama reports errors as `{"error": "..."}`; fall back to the raw body."""
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:200]
    if isinstance(body, dict) and isinstance(body.get("error"), str):
        return body["error"]
    return response.text.strip()[:200]


def _is_too_long(detail: str) -> bool:
    return "context length" in detail.lower()


def _is_missing_model(detail: str) -> bool:
    return "not found" in detail.lower()


class OllamaEmbedder:
    """One embedder per (host, model). Probe with `open()`, then embed.

    Concurrency is bounded per instance. §8.2's real worry is N servers thrashing one
    Ollama, which no in-process semaphore can bound; that needs the shared advisory lease
    per Ollama host, arriving with the scheduler in Phase 6. Until then one embedder shared
    across the collections of a single process is enough, and is what the probe results
    make natural anyway.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._host = settings.ollama_host
        self._model = settings.ollama_model
        self._batch = min(settings.embed_batch, OLLAMA_MAX_BATCH)
        self._budget_chars = settings.chunk_size + BUDGET_OVERHEAD_CHARS
        self._semaphore = asyncio.Semaphore(settings.embed_concurrency)
        self._client = client
        self._own_client = client is None
        self._info: ModelInfo | None = None

    # -- lifecycle ---------------------------------------------------------------------

    async def open(self) -> ModelInfo:
        """Probe the model: dimension, served context, prefixes. Idempotent."""
        if self._info is not None:
            return self._info
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(READ_TIMEOUT, connect=CONNECT_TIMEOUT))

        declared_dimension, context = await self._describe()
        dimension = len((await self._post([PROBE_TEXT]))[0])
        if declared_dimension and declared_dimension != dimension:
            # Not fatal: the probe is the authority, since it is the shape we will store.
            # But a disagreement means one of the two is lying about the model, and the
            # collection is about to be built on the answer.
            log.warning("%s: /api/show declares %d dimensions but embedding returned %d; "
                        "using %d", self._model, declared_dimension, dimension, dimension)
        self._check_budget(context)

        prefixes = prefixes_for(self._model)
        if prefixes is NO_PREFIX:
            log.info("%s: no task prefixes known for this model, embedding text as-is "
                     "(a model trained with prefixes will retrieve worse without them)",
                     self._model)
        self._info = ModelInfo(self._model, dimension, context, prefixes)
        log.info("embedding via %s: %s, %d dimensions, %s token context",
                 self._host, self._model, dimension, context if context else "unknown")
        return self._info

    async def close(self) -> None:
        if self._client is not None and self._own_client:
            await self._client.aclose()
        self._client = None
        self._info = None

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    @property
    def info(self) -> ModelInfo:
        if self._info is None:
            raise EmbeddingError("embedder used before open(): the model has not been probed")
        return self._info

    # -- embedding ---------------------------------------------------------------------

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float] | None]:
        """Document-side vectors, in the order given.

        A `None` means the model could not hold that text; skip the chunk and count it.
        Anything else wrong raises `EmbeddingError` and the pass stops.
        """
        prefix = self.info.prefixes.document
        return await self._embed_all([prefix + text for text in texts])

    async def embed_query(self, text: str) -> list[float]:
        """Query-side vector. Raises rather than returning `None`: an unanswerable query
        is a result the caller has to show the user, not one to quietly drop."""
        vectors = await self._post([self.info.prefixes.query + text])
        return vectors[0]

    def content_hash(self, text: str) -> str:
        """`sha256(model | document prefix | embedded text)` (§5.1 stage 4).

        The model and the prefix are in the hash because a vector is only reusable under
        the configuration that produced it. Without them a model swap would silently serve
        stale vectors from the cache, the exact failure P4 exists to prevent.
        """
        hasher = hashlib.sha256()
        for part in (self._model, self.info.prefixes.document, text):
            hasher.update(part.encode("utf-8"))
            hasher.update(_SEPARATOR)
        return hasher.hexdigest()

    # -- internals ---------------------------------------------------------------------

    async def _embed_all(self, prefixed: list[str]) -> list[list[float] | None]:
        if not prefixed:
            return []
        batches = [prefixed[at:at + self._batch] for at in range(0, len(prefixed), self._batch)]
        results = await asyncio.gather(*(self._batch_or_isolate(b) for b in batches))
        return [vector for result in results for vector in result]

    async def _batch_or_isolate(self, batch: list[str]) -> list[list[float] | None]:
        async with self._semaphore:
            try:
                return list(await self._post(batch))
            except InputTooLong:
                pass  # released before recursing, or concurrency 1 would deadlock
        return await self._isolate(batch)

    async def _isolate(self, batch: list[str]) -> list[list[float] | None]:
        """At least one text in this batch is too long, and the server does not say which.

        Halving finds every culprit in ~2 log n requests instead of n. That matters only
        because the alternative, dropping the whole batch, would silently lose up to 63
        good chunks alongside the one bad one.
        """
        if len(batch) == 1:
            log.warning("skipping one chunk: %d chars exceeds %s's %s-token context",
                        len(batch[0]), self._model, self.info.context_tokens or "served")
            return [None]
        middle = len(batch) // 2
        halves = await asyncio.gather(self._batch_or_isolate(batch[:middle]),
                                      self._batch_or_isolate(batch[middle:]))
        return halves[0] + halves[1]

    async def _post(self, texts: list[str]) -> list[list[float]]:
        """One `/api/embed` call, retried on anything transient."""
        if len(texts) > OLLAMA_MAX_BATCH:
            # Unreachable through the public API; a guard against a future caller reaching
            # past the batching, because the server's answer is a transport error that
            # reads like a network fault (P-INV-29).
            raise EmbeddingError(
                f"batch of {len(texts)} exceeds Ollama's hard limit of {OLLAMA_MAX_BATCH}")

        payload = {"model": self._model, "input": texts, "truncate": TRUNCATE}
        last = ""
        for attempt in range(ATTEMPTS):
            try:
                response = await self._request("/api/embed", payload)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    return self._vectors(response, len(texts))
                detail = _error_detail(response)
                if response.status_code == 404 and _is_missing_model(detail):
                    raise ModelUnavailable(
                        f"Ollama has no model {self._model!r}: run "
                        f"`ollama pull {self._model}`, or set OLLAMA_MODEL to one you have")
                if _is_too_long(detail):
                    raise InputTooLong(
                        f"input exceeds {self._model}'s context: {detail}")
                if response.status_code < 500 and response.status_code != 429:
                    # Our request is wrong. Retrying sends the same wrong request.
                    raise EmbeddingError(
                        f"Ollama rejected the request (HTTP {response.status_code}): {detail}")
                last = f"HTTP {response.status_code}: {detail}"
            if attempt + 1 < ATTEMPTS:
                await asyncio.sleep(_backoff(attempt))

        raise EmbeddingError(
            f"embedding failed after {ATTEMPTS} attempts against {self._host} ({last}). "
            "Indexing stops here rather than storing a partial index")

    def _vectors(self, response: httpx.Response, expected: int) -> list[list[float]]:
        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingError(f"{self._host} did not return JSON: {exc}") from exc
        vectors = body.get("embeddings") if isinstance(body, dict) else None
        if not isinstance(vectors, list) or len(vectors) != expected:
            raise EmbeddingError(
                f"asked {self._host} for {expected} embeddings and got "
                f"{len(vectors) if isinstance(vectors, list) else type(vectors).__name__}")
        return vectors

    async def _describe(self) -> tuple[int | None, int | None]:
        """`(embedding_length, context_length)` from `/api/show`, either possibly unknown.

        The keys are architecture-prefixed (`gemma3.context_length`), so they are found by
        suffix rather than by name; a hardcoded key would break on the next model.
        """
        try:
            response = await self._request("/api/show", {"model": self._model})
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"cannot reach Ollama at {self._host} ({type(exc).__name__}). "
                "Start it with `ollama serve`, or set OLLAMA_HOST") from exc

        if response.status_code == 404:
            raise ModelUnavailable(
                f"Ollama has no model {self._model!r}: run `ollama pull {self._model}`, "
                "or set OLLAMA_MODEL to one you have")
        if response.status_code != 200:
            raise EmbeddingError(
                f"{self._host} rejected /api/show (HTTP {response.status_code}): "
                f"{_error_detail(response)}")

        body: Any = response.json()
        capabilities = body.get("capabilities") or []
        if capabilities and "embedding" not in capabilities:
            raise EmbeddingError(
                f"{self._model} does not advertise the embedding capability "
                f"(it advertises {', '.join(capabilities)}); set OLLAMA_MODEL to an "
                "embedding model such as embeddinggemma")

        model_info = body.get("model_info") or {}
        return (_suffixed(model_info, "embedding_length"),
                _suffixed(model_info, "context_length"))

    def _check_budget(self, context: int | None) -> None:
        """Refuse a model whose context cannot hold our chunks.

        Only the unambiguous case is fatal. Past the window the server would refuse every
        oversized chunk, so instead of one clear error at startup the user would get an
        index quietly missing its largest and most useful chunks. `doctor` warns about the
        near-miss with the same estimate; this catches the model that cannot work at all.
        """
        if not context:
            return
        estimated = self._budget_chars // CHARS_PER_TOKEN
        if estimated > context:
            raise EmbeddingError(
                f"{self._model} serves a {context}-token context, but a chunk of "
                f"{self._budget_chars} chars is roughly {estimated} tokens. Lower "
                "CBCODESEARCH_CHUNK_SIZE or choose a model with a longer context")
        if estimated > context * 0.8:
            log.warning("%s's %d-token context leaves little room for a %d-char chunk "
                        "(~%d tokens): oversized chunks will be skipped",
                        self._model, context, self._budget_chars, estimated)

    async def _request(self, path: str, payload: dict[str, Any]) -> httpx.Response:
        if self._client is None:
            raise EmbeddingError("embedder used after close()")
        return await self._client.post(f"{self._host}{path}", json=payload)


def _suffixed(model_info: dict[str, Any], suffix: str) -> int | None:
    for key, value in model_info.items():
        if key.endswith(suffix) and isinstance(value, int):
            return value
    return None
