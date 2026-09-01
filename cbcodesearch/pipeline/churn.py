"""When the vector codebook has drifted far enough to be worth retraining. [P14, §4.6]

BHIVE's dense index is IVF: `BUILD INDEX` learns centroids from the vectors that exist
then (which is why P-INV-3 builds *after* the load; an empty collection has nothing to
train on), and the codebook is frozen from that moment. Every later mutation is *assigned*
to an existing cell; none moves a centroid. The partition is a snapshot of one
distribution, and the corpus keeps moving underneath it.

The failure is silent. As the real distribution drifts from the trained one, cells go
lopsided and a search probing `nprobes` cells can miss true neighbours in a cell the
query's centroid ordering ranks low. Nothing errors; recall quietly gets worse.

**The gate is deliberately lax, because drift is gradual.** An IVF partition degrades
smoothly as assignments pile up off centre; there is no cliff to stay ahead of, and
retraining early buys nothing a later retrain would not. So this is a backstop for
"something has gone unexpectedly wrong", not a maintenance routine, and the threshold
sits well past anything ordinary editing reaches.

Two properties make automatic triggering safe:

**A rebuild re-embeds nothing.** Documents and vectors survive untouched; only the index
structure is retrained (measured in spike s65). The cost is a collection scan and a window
where the collection is not servable: expensive in seconds, free in GPU. A rebuild that
also re-embedded could not responsibly be automatic.

**Churn is the right unit, and it is relative.** Drift is caused by the corpus moving, not
by time passing or by corpus size. Inserts, deletes and revectors are exactly the
mutations that shift the distribution without retraining; revectors included, because a
P12 replace moves a point in the space while leaving the document count unchanged, so a
count-based metric would miss it. Measuring against the *current* corpus size makes the
gate size-independent: a 200-chunk repo and a 25k-chunk monorepo trigger after the same
proportional change.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

#: Total mutations, as a multiple of the current corpus size, before the codebook is
#: retrained. Lenient on purpose (P14): five times the whole corpus is far more churn than
#: editing produces, so an ordinary sync never reaches the gate (spike s65).
REBUILD_FACTOR = 5.0


@dataclass(frozen=True, slots=True)
class Churn:
    """Mutations since the codebook was last trained (`__sync__.churnSinceBuild`)."""

    inserts: int = 0
    deletes: int = 0
    revectors: int = 0

    @property
    def total(self) -> int:
        return self.inserts + self.deletes + self.revectors

    def plus(self, *, inserted: int = 0, deleted: int = 0, revectored: int = 0) -> Churn:
        return Churn(self.inserts + inserted, self.deletes + deleted,
                     self.revectors + revectored)

    def to_document(self) -> dict[str, int]:
        return {"inserts": self.inserts, "deletes": self.deletes,
                "revectors": self.revectors}

    @classmethod
    def from_document(cls, document: Mapping[str, int] | None) -> Churn:
        document = document or {}
        return cls(inserts=int(document.get("inserts", 0)),
                   deletes=int(document.get("deletes", 0)),
                   revectors=int(document.get("revectors", 0)))


ZERO = Churn()


def due_for_rebuild(churn: Churn, corpus_size: int, *,
                    factor: float = REBUILD_FACTOR) -> bool:
    """Has the corpus churned `factor` times its own size since the last build?

    An empty corpus is never due, and that is a correctness guard: `BUILD INDEX` on a
    collection with no vectors has nothing to train on and is refused (P-INV-3), so a
    corpus that has just been emptied would otherwise drop its indexes and fail to rebuild
    them.

    A first index is not due either, and needs no special case: it inserts exactly one
    corpus, and one is not more than five.
    """
    if corpus_size <= 0 or factor <= 0:
        return False
    return churn.total > corpus_size * factor


def describe(churn: Churn, corpus_size: int, *, factor: float = REBUILD_FACTOR) -> str:
    """The gate's state, for status output: a number a user can act on rather than a
    boolean they have to trust."""
    if corpus_size <= 0:
        return f"{churn.total} mutations since the last build"
    return (f"{churn.total} mutations since the last build, "
            f"{churn.total / corpus_size:.1f}× the corpus (rebuild at {factor:.0f}×)")
