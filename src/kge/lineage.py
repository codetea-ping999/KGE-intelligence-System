"""Origin class of committed knowledge: where it ultimately comes from.

LLM output is only ever committed after a human approves it, but an inference built on such
a fact used to look like any other inference. The origin class makes that visible in every
output. It is computed on demand from ``extracted_by`` and the justification graph, so the
data model does not change.

====================  =====================================================  ========
class                 when                                                   mark
====================  =====================================================  ========
``source``            extracted from a source by a rule or curated dataset   (none)
``human``             entered directly by a person (``human:...``)           ``✎``
``llm_approved``      extracted by an LLM and approved by a person           ``⚑LLM``
``llm_lineage``       an inference with an ``llm_approved`` premise,         ``⚑LLM*``
                      followed transitively
====================  =====================================================  ========

An inference inherits the weakest class among its premises (``source`` < ``human`` <
``llm_approved``); an inherited ``llm_approved`` becomes ``llm_lineage``. Set
``KGE_ASCII=1`` for ``[H]`` / ``[LLM]`` / ``[LLM*]`` instead of the symbols.
"""

from __future__ import annotations

import os
from enum import StrEnum

from kge.models import Assertion, is_human_actor, is_llm_actor
from kge.store import Store


class Origin(StrEnum):
    SOURCE = "source"
    HUMAN = "human"
    LLM_APPROVED = "llm_approved"
    LLM_LINEAGE = "llm_lineage"


_RANK = {Origin.SOURCE: 0, Origin.HUMAN: 1, Origin.LLM_APPROVED: 2, Origin.LLM_LINEAGE: 2}

LABEL = {
    Origin.SOURCE: "出典から抽出",
    Origin.HUMAN: "人手入力",
    Origin.LLM_APPROVED: "LLM抽出・人手承認",
    Origin.LLM_LINEAGE: "LLM由来を含む推論",
}

_MARK = {
    Origin.SOURCE: "",
    Origin.HUMAN: "✎",
    Origin.LLM_APPROVED: "⚑LLM",
    Origin.LLM_LINEAGE: "⚑LLM*",
}
_MARK_ASCII = {
    Origin.SOURCE: "",
    Origin.HUMAN: "[H]",
    Origin.LLM_APPROVED: "[LLM]",
    Origin.LLM_LINEAGE: "[LLM*]",
}


def mark(origin: Origin) -> str:
    """Short mark for text output ('' for ``source``)."""
    return (_MARK_ASCII if os.environ.get("KGE_ASCII") == "1" else _MARK)[origin]


def is_llm_derived(origin: Origin) -> bool:
    return origin in (Origin.LLM_APPROVED, Origin.LLM_LINEAGE)


class OriginResolver:
    """Computes origin classes for one store, caching what it has seen.

    Premises are looked up as they are now; a retracted premise still counts, since an
    inference that depended on it carries its history."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._cache: dict[str, Origin] = {}

    def of(self, a: Assertion) -> Origin:
        if a.id in self._cache:
            return self._cache[a.id]
        result = self._compute(a, set())
        self._cache[a.id] = result
        return result

    def of_id(self, aid: str) -> Origin | None:
        a = self.store.get_assertion(aid)
        return None if a is None else self.of(a)

    def _compute(self, a: Assertion, seen: set[str]) -> Origin:
        if a.id in self._cache:
            return self._cache[a.id]
        if a.justification is None:
            if is_llm_actor(a.extracted_by):
                return Origin.LLM_APPROVED
            if is_human_actor(a.extracted_by):
                return Origin.HUMAN
            return Origin.SOURCE
        seen = seen | {a.id}
        weakest = Origin.SOURCE
        for pid in a.justification.premise_ids:
            if pid in seen:  # defensive: the reasoner never builds cycles
                continue
            p = self.store.get_assertion(pid)
            if p is None:
                continue
            o = self._compute(p, seen)
            self._cache[pid] = o
            if _RANK[o] > _RANK[weakest]:
                weakest = o
        return Origin.LLM_LINEAGE if is_llm_derived(weakest) else weakest
