"""The Ollama embedding client (spec §5.1 stage 4, P-INV-13/18/29/30).

Ollama is faked with `httpx.MockTransport`, which is the client's entire surface. The
fake is deliberately strict about the two things the real server is silent about, batch
size and input length, because both failures are invisible in production and the client
exists mostly to make them visible.

The live tests at the bottom need a real Ollama and skip without one. They check what no
fake can: that the two task prefixes really do produce different vectors, and that an
oversized input comes back refused rather than quietly truncated.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math

import httpx
import pytest

from cbcodesearch.config import OLLAMA_MAX_BATCH, Settings
from cbcodesearch.embed.ollama import (
    PREFIXES,
    EmbeddingError,
    InputTooLong,
    ModelUnavailable,
    OllamaEmbedder,
    prefixes_for,
)


def settings(**kw) -> Settings:
    kw.setdefault("_env_file", None)
    return Settings(**kw)


class FakeOllama:
    """A scriptable Ollama. Records every request; enforces the real server's two limits.

    `queued` holds responses (or exceptions) served before normal behaviour resumes,
    which is how the retry paths are exercised.
    """

    def __init__(self, *, dimension=768, context=2048, capabilities=("embedding",),
                 show_status=200, max_chars=8000, delay=0.0):
        self.dimension = dimension
        self.context = context
        self.capabilities = list(capabilities)
        self.show_status = show_status
        self.max_chars = max_chars
        self.delay = delay
        self.embeds: list[list[str]] = []
        self.payloads: list[dict] = []
        self.shows = 0
        self.inflight = 0
        self.peak = 0
        self.queued: list = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            self.shows += 1
            if self.show_status != 200:
                return httpx.Response(self.show_status,
                                      json={"error": f"model '{self.model_name(request)}' not found"})
            architecture = "gemma3"
            return httpx.Response(200, json={
                "capabilities": self.capabilities,
                "model_info": {
                    f"{architecture}.context_length": self.context,
                    f"{architecture}.embedding_length": self.dimension,
                    "general.parameter_count": 307581696,
                },
            })

        payload = json.loads(request.content)
        self.payloads.append(payload)
        texts = payload["input"]
        self.embeds.append(texts)

        if self.queued:
            nxt = self.queued.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if len(texts) > OLLAMA_MAX_BATCH:
                # what the real server does at 171 (P-INV-29): a transport error, in a 400
                return httpx.Response(400, json={
                    "error": 'Post "http://127.0.0.1:0/tokenize": connection reset by peer'})
            if payload.get("truncate") is False:
                too_long = [t for t in texts if len(t) > self.max_chars]
                if too_long:
                    return httpx.Response(
                        400, json={"error": "the input length exceeds the context length"})
            return httpx.Response(200, json={
                "model": payload["model"],
                "embeddings": [self._vector(t) for t in texts],
                "prompt_eval_count": sum(len(t) for t in texts) // 4,
            })
        finally:
            self.inflight -= 1

    def _vector(self, text: str) -> list[float]:
        return [float(len(text))] + [0.0] * (self.dimension - 1)

    @staticmethod
    def model_name(request: httpx.Request) -> str:
        return json.loads(request.content).get("model", "?")


async def embedder(fake: FakeOllama | None = None, **overrides) -> tuple[OllamaEmbedder, FakeOllama]:
    fake = fake or FakeOllama()
    client = httpx.AsyncClient(transport=fake.transport())
    made = OllamaEmbedder(settings(**overrides), client=client)
    await made.open()
    return made, fake


# -- the prefix table --------------------------------------------------------------------


def test_embeddinggemma_prefixes_are_pinned_exactly():
    """Pinned, not chosen: `EMBED_PREFIX_VERSION` names this exact pair. A stray space
    here would silently change every vector we ever store and every hash that keys one."""
    assert PREFIXES["embeddinggemma"].document == "title: none | text: "
    assert PREFIXES["embeddinggemma"].query == "task: search result | query: "


def test_prefixes_survive_a_tag_and_a_namespace():
    """`ollama pull x` stores `x:latest`, and a community model carries a namespace."""
    assert prefixes_for("embeddinggemma:latest") == PREFIXES["embeddinggemma"]
    assert prefixes_for("EmbeddingGemma") == PREFIXES["embeddinggemma"]
    assert prefixes_for("ordis/nomic-embed-text:v1.5") == PREFIXES["nomic-embed-text"]


def test_an_unknown_model_gets_no_prefix_rather_than_an_error():
    unknown = prefixes_for("some-new-model")
    assert (unknown.document, unknown.query) == ("", "")


# -- the probe ---------------------------------------------------------------------------


async def test_dimension_comes_from_an_actual_embedding_not_from_the_metadata():
    """P-INV: never hardcode 768, and never trust `/api/show` over the wire shape; the
    vector we are about to store is the only authority on its own width. Measured live:
    qwen3-embedding is 1024."""
    fake = FakeOllama(dimension=1024)
    made, _ = await embedder(fake)
    assert made.info.dimension == 1024
    assert made.info.context_tokens == 2048


async def test_context_is_found_under_its_architecture_prefixed_key():
    """The key is `gemma3.context_length`, not `context_length`; a hardcoded lookup would
    break on the next model and silently disable the budget check."""
    made, _ = await embedder(FakeOllama(context=8192, dimension=768))
    assert made.info.context_tokens == 8192


async def test_open_is_idempotent():
    made, fake = await embedder()
    await made.open()
    assert fake.shows == 1


async def test_a_missing_model_names_the_pull_command():
    fake = FakeOllama(show_status=404)
    made = OllamaEmbedder(settings(ollama_model="nope"),
                          client=httpx.AsyncClient(transport=fake.transport()))
    with pytest.raises(ModelUnavailable, match="ollama pull nope"):
        await made.open()


async def test_an_unreachable_ollama_says_how_to_start_it():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    made = OllamaEmbedder(settings(),
                          client=httpx.AsyncClient(transport=httpx.MockTransport(refuse)))
    with pytest.raises(EmbeddingError, match="ollama serve"):
        await made.open()


async def test_a_generation_model_is_refused_before_anything_is_indexed():
    fake = FakeOllama(capabilities=("completion", "tools"))
    made = OllamaEmbedder(settings(), client=httpx.AsyncClient(transport=fake.transport()))
    with pytest.raises(EmbeddingError, match="embedding capability"):
        await made.open()


async def test_a_context_too_small_for_our_chunks_refuses_to_start():
    """Past the window every large chunk would be skipped, so the index would quietly
    lose its most useful content. One error at startup beats that."""
    fake = FakeOllama(context=256)
    made = OllamaEmbedder(settings(chunk_size=2500),
                          client=httpx.AsyncClient(transport=fake.transport()))
    with pytest.raises(EmbeddingError, match="CBCODESEARCH_CHUNK_SIZE"):
        await made.open()


async def test_a_near_miss_warns_but_still_runs(caplog):
    made, _ = await embedder(FakeOllama(context=700), chunk_size=2500)
    assert made.info.context_tokens == 700
    assert "little room" in caplog.text


async def test_an_unknown_context_is_not_treated_as_zero():
    """A model that reports no context length must not be rejected by a budget check
    comparing against nothing."""
    fake = FakeOllama()
    fake.context = None  # type: ignore[assignment]

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["embedding"], "model_info": {}})
        return await fake._handle(request)

    made = OllamaEmbedder(settings(),
                          client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    info = await made.open()
    assert info.context_tokens is None


# -- embedding ---------------------------------------------------------------------------


async def test_documents_carry_the_document_prefix_and_keep_their_order():
    made, fake = await embedder()
    texts = ["alpha", "bb", "c" * 30]
    vectors = await made.embed_documents(texts)
    sent = fake.embeds[-1]
    assert sent == ["title: none | text: " + t for t in texts]
    # the fake encodes length in element 0, so order is checkable
    assert [v[0] for v in vectors] == [float(len(t)) for t in sent]


async def test_a_query_carries_the_query_prefix():
    made, fake = await embedder()
    await made.embed_query("how are tombstones purged")
    assert fake.embeds[-1] == ["task: search result | query: how are tombstones purged"]


async def test_batches_are_capped_and_reassembled_in_order():
    made, fake = await embedder(embed_batch=8)
    texts = [f"{i:04d}" + "x" * i for i in range(20)]
    vectors = await made.embed_documents(texts)
    assert [len(b) for b in fake.embeds[1:]] == [8, 8, 4]  # [0] is the probe
    assert [v[0] for v in vectors] == [float(len("title: none | text: ") + 4 + i)
                                       for i in range(20)]


async def test_every_request_disables_truncation():
    """The default would silently drop the tail of an oversized chunk and return a
    healthy-looking vector (findings 0.7). Every request, including the probe."""
    made, fake = await embedder()
    await made.embed_documents(["a"])
    await made.embed_query("b")
    assert [p["truncate"] for p in fake.payloads] == [False, False, False]


async def test_empty_input_makes_no_request():
    made, fake = await embedder()
    before = len(fake.embeds)
    assert await made.embed_documents([]) == []
    assert len(fake.embeds) == before


async def test_concurrency_is_bounded_by_the_setting():
    """P-INV-30: 2 is the measured optimum, and more is actively worse, so the bound has
    to be real, not aspirational."""
    fake = FakeOllama(delay=0.01)
    made, _ = await embedder(fake, embed_batch=1, embed_concurrency=2)
    await made.embed_documents([f"t{i}" for i in range(12)])
    assert fake.peak == 2


async def test_a_short_response_is_an_error_not_a_misaligned_result():
    """Vectors are matched to chunks by position. A response one element short would
    silently attach every vector to the wrong chunk from that point on."""
    made, fake = await embedder()
    fake.queued = [httpx.Response(200, json={"embeddings": [[0.0] * 768]})]
    with pytest.raises(EmbeddingError, match="asked .* for 3 embeddings and got 1"):
        await made.embed_documents(["a", "b", "c"])


async def test_a_batch_past_the_hard_limit_is_refused_before_it_is_sent():
    made, fake = await embedder()
    sent = len(fake.embeds)
    with pytest.raises(EmbeddingError, match=f"hard limit of {OLLAMA_MAX_BATCH}"):
        await made._post(["x"] * (OLLAMA_MAX_BATCH + 1))
    assert len(fake.embeds) == sent


# -- oversized input ---------------------------------------------------------------------


async def test_one_oversized_text_is_isolated_and_the_batch_survives():
    """The server refuses the whole batch without saying which text is at fault. Dropping
    the batch would lose up to 63 good chunks with the one bad one."""
    made, _ = await embedder(FakeOllama(max_chars=200), embed_batch=16)
    texts = ["fine"] * 8 + ["x" * 500] + ["fine"] * 7
    vectors = await made.embed_documents(texts)
    assert [i for i, v in enumerate(vectors) if v is None] == [8]
    assert all(v is not None for i, v in enumerate(vectors) if i != 8)


async def test_several_oversized_texts_are_all_found():
    made, _ = await embedder(FakeOllama(max_chars=200), embed_batch=16)
    texts = ["x" * 500 if i in (0, 7, 15) else "fine" for i in range(16)]
    vectors = await made.embed_documents(texts)
    assert [i for i, v in enumerate(vectors) if v is None] == [0, 7, 15]


async def test_isolation_halves_rather_than_retrying_one_at_a_time():
    """16 singles would cost 16 round trips; halving costs a handful."""
    fake = FakeOllama(max_chars=200)
    made, _ = await embedder(fake, embed_batch=16)
    fake.embeds.clear()
    await made.embed_documents(["x" * 500] + ["fine"] * 15)
    assert len(fake.embeds) < 12


async def test_an_oversized_query_raises_rather_than_returning_nothing():
    """There is no sensible way to answer a query the model cannot read, and a caller
    that got `None` would have to invent a message for it."""
    made, _ = await embedder(FakeOllama(max_chars=100))
    with pytest.raises(InputTooLong):
        await made.embed_query("q" * 500)


# -- retry and failure -------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr("cbcodesearch.embed.ollama._backoff", lambda attempt: 0.0)


async def test_a_dropped_connection_is_retried():
    """Embedding is pure, so a retry is always safe, and a two-hour index run must not
    die on one blip."""
    made, fake = await embedder()
    fake.queued = [httpx.ReadError("connection reset")]
    vectors = await made.embed_documents(["a"])
    assert vectors[0] is not None


async def test_a_server_error_is_retried():
    made, fake = await embedder()
    fake.queued = [httpx.Response(500, json={"error": "internal"})]
    assert (await made.embed_documents(["a"]))[0] is not None


async def test_a_rejected_request_is_not_retried():
    """A 400 means our request is wrong; sending it again sends the same wrong request.
    This is also the shape of the 171-item batch failure (P-INV-29), whose message reads
    like a network fault and would otherwise be retried three times."""
    made, fake = await embedder()
    fake.queued = [httpx.Response(400, json={"error": 'Post ".../tokenize": '
                                                      "connection reset by peer"})]
    before = len(fake.embeds)
    with pytest.raises(EmbeddingError, match="rejected the request"):
        await made.embed_documents(["a"])
    assert len(fake.embeds) == before + 1


async def test_exhausted_retries_say_the_index_stopped_rather_than_continuing():
    """P-INV-18: a partial index is worse than none, because nothing afterwards knows."""
    made, fake = await embedder()
    fake.queued = [httpx.ReadError("x")] * 3
    with pytest.raises(EmbeddingError, match="partial index"):
        await made.embed_documents(["a"])


# -- content hash ------------------------------------------------------------------------


async def test_content_hash_covers_the_model_itself():
    """§5.1 stage 4. Without the model in the hash, swapping models would serve stale
    vectors out of the cache under a key that looks correct.

    The two models here deliberately share a prefix (neither is in the table, so both get
    none). Comparing embeddinggemma against nomic would prove nothing about the model
    component, because their *prefixes* differ too: the hash would still change with the
    model dropped from it.
    """
    one, _ = await embedder(ollama_model="unknown-model-a")
    two, _ = await embedder(ollama_model="unknown-model-b")
    assert one.info.prefixes == two.info.prefixes
    assert one.content_hash("x") != two.content_hash("x")


async def test_content_hash_is_exactly_the_documented_formula():
    """Spelled out against an independent oracle rather than compared against itself.

    A behavioural test can only say "these two differ", which stays true if a component
    is dropped as long as something else differed too (the trap that made the previous
    version of the model test vacuous). This pins the formula, so dropping the prefix,
    reordering the parts or losing the separator all fail.
    """
    made, _ = await embedder()
    expected = hashlib.sha256(
        b"embeddinggemma\x00title: none | text: \x00func f()\x00"
    ).hexdigest()
    assert made.content_hash("func f()") == expected
    assert len(expected) == 64


async def test_content_hash_cannot_be_confused_by_a_shifted_split():
    """The NUL separator: no text can be crafted so that (model, prefix, text) reassembles
    into a different valid triple."""
    made, _ = await embedder()
    assert made.content_hash("a\x00b") != made.content_hash("a") + "b"


# -- lifecycle ---------------------------------------------------------------------------


async def test_using_the_embedder_before_open_is_an_error_not_a_silent_default():
    made = OllamaEmbedder(settings())
    with pytest.raises(EmbeddingError, match="before open"):
        _ = made.info


async def test_close_leaves_an_injected_client_alone():
    """doctor and the tests share one client; closing it out from under them would break
    every later check."""
    fake = FakeOllama()
    client = httpx.AsyncClient(transport=fake.transport())
    made = OllamaEmbedder(settings(), client=client)
    await made.open()
    await made.close()
    assert not client.is_closed
    await client.aclose()


async def test_use_after_close_is_an_error():
    made, _ = await embedder()
    await made.close()
    with pytest.raises(EmbeddingError):
        await made.embed_query("x")


# -- live: needs a real Ollama ------------------------------------------------------------


def _live() -> Settings | None:
    return settings()


def cosine(a, b) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (norm or 1)


async def _live_embedder() -> OllamaEmbedder:
    made = OllamaEmbedder(_live())
    try:
        await made.open()
    except Exception as exc:  # noqa: BLE001
        await made.close()
        pytest.skip(f"Ollama not usable: {type(exc).__name__}: {exc}")
    return made


async def test_live_the_two_prefixes_produce_different_vectors():
    """P-INV-13. Measured at 0.9412 in findings 0.7; the band is wide because the point is
    that they differ at all, not the exact figure."""
    made = await _live_embedder()
    try:
        text = "func (s *Store) Compact() error { return s.lss.Trim() }"
        document = (await made.embed_documents([text]))[0]
        query = await made.embed_query(text)
    finally:
        await made.close()
    assert 0.85 < cosine(document, query) < 0.99


async def test_live_an_oversized_chunk_is_skipped_rather_than_silently_truncated():
    """The whole reason `truncate: false` is on every request."""
    made = await _live_embedder()
    try:
        oversized = ("package storage\nfunc Reclaim() error { return nil }\n" * 400)[:20000]
        vectors = await made.embed_documents(["func ok() {}", oversized, "func fine() {}"])
    finally:
        await made.close()
    assert [v is None for v in vectors] == [False, True, False]
