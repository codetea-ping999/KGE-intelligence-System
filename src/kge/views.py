"""Terminal views for people: knowledge tables, candidate cards, impact trees and the
one-at-a-time review session behind ``kge review``.

Everything here only reads the store or goes through :class:`kge.pipeline.Engine`, so the
rules of the review gate (human reviewer, reason, re-validation, LLM isolation) are the
same as for ``kge accept`` / ``kge reject``.
"""

from __future__ import annotations

import datetime as dt
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TextIO

from kge.lineage import LABEL as ORIGIN_LABEL
from kge.lineage import Origin, OriginResolver, mark
from kge.models import (
    Assertion,
    CandidateState,
    EpistemicType,
    Severity,
    StagedCandidate,
    is_human_actor,
    is_llm_actor,
)
from kge.pipeline import Engine, ReviewError
from kge.qa import show_term
from kge.store import Store
from kge.versioning import ImpactReport

TYPE_LABEL = {
    EpistemicType.FACT: "事実",
    EpistemicType.INFERENCE: "推論",
    EpistemicType.HYPOTHESIS: "仮説",
}
TYPE_ORDER = [EpistemicType.FACT, EpistemicType.INFERENCE, EpistemicType.HYPOTHESIS]


# ---------------------------------------------------------------- text helpers


def width(s: str) -> int:
    """Columns ``s`` takes in a terminal (CJK characters are two columns wide)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _pad(s: str, w: int) -> str:
    return s + " " * (w - width(s))


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [width(h) for h in headers]
    for r in rows:
        widths = [max(w, width(c)) for w, c in zip(widths, r, strict=True)]
    line = "  ".join("-" * w for w in widths)
    out = ["  ".join(_pad(h, w) for h, w in zip(headers, widths, strict=True)).rstrip(), line]
    out += ["  ".join(_pad(c, w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    return "\n".join(out)


def period(f: dt.date | None, t: dt.date | None) -> str:
    if f is None and t is None:
        return "—"
    return f"{f or ''}〜{t or ''}"


def statement(store: Store, a: Assertion) -> str:
    return f"{store.label(a.subject)} --{a.predicate}--> {show_term(store, a)}"


def source_of(store: Store, a: Assertion) -> str:
    """Where an assertion comes from: its documents, or the rule and premises."""
    if a.justification is not None:
        j = a.justification
        return f"rule {j.rule_id} ← {', '.join(j.premise_ids)}"
    seen: list[str] = []
    for ev in a.evidence:
        src = store.get_source(ev.source_id, ev.source_version)
        name = f"{ev.source_id} v{ev.source_version}" + (f" {src.uri}" if src else "")
        if name not in seen:
            seen.append(name)
    return "; ".join(seen) or "—"


def recorded(a: Assertion) -> str:
    return a.recorded_at.isoformat(timespec="seconds")


def _origin_text(o: Origin) -> str:
    m = mark(o)
    return f"{m} {ORIGIN_LABEL[o]}" if m else ORIGIN_LABEL[o]


# ---------------------------------------------------------------- kge show (list)


def knowledge_table(store: Store, rows: Sequence[Assertion], with_status: bool = False) -> str:
    """Knowledge grouped by epistemic type, each row with source, recorded time, validity
    period and confidence."""
    if not rows:
        return "(該当する知識はありません)"
    origins = OriginResolver(store)
    headers = [
        "ID",
        "主語",
        "述語",
        "目的語",
        "信頼度",
        "有効期間",
        "記録時刻",
        "出典",
        "承認",
        "由来",
    ]
    if with_status:
        headers.append("状態")
    parts: list[str] = []
    for et in TYPE_ORDER:
        group = [a for a in rows if a.epistemic_type is et]
        if not group:
            continue
        body = []
        for a in group:
            r = [
                a.id,
                store.label(a.subject),
                a.predicate,
                show_term(store, a),
                f"{a.confidence:.4g}",
                period(a.valid_from, a.valid_to),
                recorded(a),
                source_of(store, a),
                a.approved_by,
                mark(origins.of(a)),
            ]
            if with_status:
                r.append(a.status.value)
            body.append(r)
        parts.append(f"## {TYPE_LABEL[et]} ({et.value}) {len(group)} 件\n" + table(headers, body))
    counts = " / ".join(
        f"{TYPE_LABEL[et]} {sum(a.epistemic_type is et for a in rows)}" for et in TYPE_ORDER
    )
    used = [o for o in Origin if o is not Origin.SOURCE and any(origins.of(a) is o for a in rows)]
    legend = "".join(f"\n{mark(o)} = {ORIGIN_LABEL[o]}" for o in used)
    return "\n\n".join(parts) + f"\n\n計 {len(rows)} 件（{counts}）" + legend


def assertion_card(store: Store, history: Sequence[Assertion]) -> str:
    """Every version of one assertion, newest last."""
    cur = history[-1]
    lines = [
        f"{cur.id}  {statement(store, cur)}",
        f"  種別:     {TYPE_LABEL[cur.epistemic_type]} ({cur.epistemic_type.value})",
        f"  状態:     {cur.status.value}",
        f"  信頼度:   {cur.confidence} ({cur.confidence_method})",
        f"  有効期間: {period(cur.valid_from, cur.valid_to)}",
        f"  記録時刻: {recorded(cur)}"
        + (f"  置換時刻: {cur.superseded_at.isoformat()}" if cur.superseded_at else ""),
        f"  抽出:     {cur.extracted_by}   承認: {cur.approved_by}",
        f"  由来:     {_origin_text(OriginResolver(store).of(cur))}",
        f"  出典:     {source_of(store, cur)}",
    ]
    for ev in cur.evidence:
        lines.append(f"            「{ev.quote}」" + (f" ({ev.locator})" if ev.locator else ""))
    if len(history) > 1:
        lines.append("  版の履歴:")
        for v in history:
            lines.append(
                f"    changeset {v.changeset}  {v.status.value}  {recorded(v)}"
                f"  conf={v.confidence}  evidence={len(v.evidence)}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------- candidate card


def _candidate_term(sc: StagedCandidate) -> str:
    o = sc.candidate.object
    return o.label if o.kind == "entity" else f'"{o.value}"'


def candidate_card(store: Store, sc: StagedCandidate) -> str:
    """Everything a reviewer needs to decide on one candidate."""
    c, rep = sc.candidate, sc.report
    origin = "LLM 抽出" if is_llm_actor(c.extracted_by) else "抽出"
    lines = [
        f"{sc.id} [{sc.state.value}]  {origin}: {c.extracted_by}",
        f"  主張:     {c.subject.label} --{c.predicate}--> {_candidate_term(sc)}",
    ]
    stated = f"{TYPE_LABEL[c.epistemic_type]} ({c.epistemic_type.value})"
    if rep and rep.effective_type is not c.epistemic_type:
        eff = rep.effective_type
        stated += f" → 確定時は {TYPE_LABEL[eff]} ({eff.value})"
    lines.append(f"  種別:     {stated}")
    conf = f"{c.confidence} ({c.confidence_method})"
    if rep and rep.effective_confidence != c.confidence:
        conf += f" → {rep.effective_confidence}"
    lines.append(f"  信頼度:   {conf}")
    lines.append(f"  有効期間: {period(c.valid_from, c.valid_to)}")
    src = store.get_source(sc.source_id, sc.source_version or 0) if sc.source_id else None
    where = f"{sc.source_id} v{sc.source_version} {src.uri}" if src else (sc.source_id or "—")
    lines.append(f"  出典:     {where}")
    lines.append(f"  記録時刻: {sc.created_at.isoformat(timespec='seconds')}")
    if c.evidence:
        for ev in c.evidence:
            lines.append(f"  引用:     「{ev.quote}」" + (f" ({ev.locator})" if ev.locator else ""))
    else:
        lines.append("  引用:     なし")
    if rep is None:
        lines.append("  検証:     未検証")
    elif not rep.issues:
        lines.append("  検証:     指摘なし")
    else:
        lines.append("  検証:")
        for i in rep.issues:
            lines.append(f"    {Severity(i.severity).name:<8} {i.code}: {i.message}")
    if rep and rep.duplicate_of:
        lines.append(f"  重複:     {rep.duplicate_of}（承認すると根拠として追加されます）")
    if rep:
        for aid in rep.conflicts_with:
            a = store.get_assertion(aid)
            shown = aid
            if a is not None:
                shown += f" {statement(store, a)}"
                if a.valid_from or a.valid_to:
                    shown += f" [{period(a.valid_from, a.valid_to)}]"
            lines.append(f"  矛盾:     {shown}")
        for aid in rep.supersedes:
            lines.append(f"  置換予定: {aid}（仮説を検証済みの事実で置き換えます）")
    if sc.decided_by:
        lines.append(f"  判断:     {sc.decided_by} — {sc.reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------- impact tree


@dataclass
class ImpactNode:
    assertion_id: str
    statement: str
    epistemic_type: str
    status: str
    confidence: float
    valid_from: dt.date | None
    valid_to: dt.date | None
    rule_id: str | None = None
    origin: str = Origin.SOURCE.value
    #: other affected premises this inference also depends on (it is shown only once)
    also_via: list[str] = field(default_factory=list)
    children: list[ImpactNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assertion_id": self.assertion_id,
            "statement": self.statement,
            "epistemic_type": self.epistemic_type,
            "status": self.status,
            "confidence": self.confidence,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "valid_to": self.valid_to.isoformat() if self.valid_to else None,
            "rule_id": self.rule_id,
            "origin": self.origin,
            "also_via": self.also_via,
            "children": [c.to_dict() for c in self.children],
        }


def impact_tree(store: Store, rep: ImpactReport) -> ImpactNode:
    """Arrange an impact report as a tree: each dependent hangs under the premise through
    which it was first reached; other affected premises are listed in ``also_via``."""
    origins = OriginResolver(store)

    def node(aid: str) -> ImpactNode:
        a = store.get_assertion(aid)
        assert a is not None
        return ImpactNode(
            assertion_id=aid,
            statement=statement(store, a),
            epistemic_type=a.epistemic_type.value,
            status=a.status.value,
            confidence=a.confidence,
            valid_from=a.valid_from,
            valid_to=a.valid_to,
            rule_id=a.justification.rule_id if a.justification else None,
            origin=origins.of(a).value,
        )

    root = node(rep.root)
    nodes = {rep.root: root}
    affected = {rep.root} | {i.assertion_id for i in rep.dependents}
    for item in rep.dependents:  # breadth first, so parents come before children
        n = node(item.assertion_id)
        a = store.get_assertion(item.assertion_id)
        premises = a.justification.premise_ids if a and a.justification else []
        n.also_via = [p for p in premises if p in affected and p != item.via]
        nodes[item.via].children.append(n)
        nodes[item.assertion_id] = n
    return root


def render_tree(root: ImpactNode, entities: Sequence[str] = ()) -> str:
    def label(n: ImpactNode) -> str:
        how = f", {n.rule_id}" if n.rule_id else ""
        extra = f"  (ほかの前提: {', '.join(n.also_via)})" if n.also_via else ""
        when = f" [{period(n.valid_from, n.valid_to)}]" if n.valid_from or n.valid_to else ""
        m = mark(Origin(n.origin))
        return (
            f"{n.assertion_id}{' ' + m if m else ''} {n.statement}{when}"
            f" ({n.epistemic_type}, conf={n.confidence}{how}){extra}"
        )

    lines = [label(root) + ("" if root.status == "accepted" else f" [{root.status}]")]

    def walk(n: ImpactNode, prefix: str) -> None:
        for i, child in enumerate(n.children):
            last = i == len(n.children) - 1
            lines.append(prefix + ("└── " if last else "├── ") + label(child))
            walk(child, prefix + ("    " if last else "│   "))

    walk(root, "")
    total = _count(root) - 1
    lines.append("")
    lines.append(
        f"影響: 依存する推論 {total} 件"
        + ("（取り消すと同じチェンジセットで連鎖して取り消されます）" if total else "")
    )
    if entities:
        lines.append("関係する実体: " + ", ".join(entities))
    return "\n".join(lines)


def _count(n: ImpactNode) -> int:
    return 1 + sum(_count(c) for c in n.children)


# ---------------------------------------------------------------- kge review


@dataclass
class ReviewOutcome:
    candidate_id: str
    decision: str  # accepted / rejected / skipped
    reason: str | None = None
    superseded: list[str] = field(default_factory=list)
    changesets: list[int] = field(default_factory=list)
    assertion_id: str | None = None


@dataclass
class ReviewSummary:
    reviewer: str
    outcomes: list[ReviewOutcome] = field(default_factory=list)
    remaining: int = 0
    stopped: bool = False

    def count(self, decision: str) -> int:
        return sum(o.decision == decision for o in self.outcomes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "review",
            "reviewer": self.reviewer,
            "accepted": self.count("accepted"),
            "rejected": self.count("rejected"),
            "skipped": self.count("skipped"),
            "remaining": self.remaining,
            "stopped": self.stopped,
            "decisions": [vars(o) for o in self.outcomes],
        }


def review_queue(
    store: Store, ids: Sequence[str] = (), llm_only: bool = False
) -> list[StagedCandidate]:
    if ids:
        queue = []
        for cid in ids:
            sc = store.get_candidate(cid)
            if sc is None:
                raise ReviewError(f"unknown candidate {cid}")
            if sc.state is not CandidateState.PENDING:
                raise ReviewError(f"candidate {cid} is {sc.state.value}")
            queue.append(sc)
    else:
        queue = store.candidates(state=CandidateState.PENDING)
    if llm_only:
        queue = [sc for sc in queue if is_llm_actor(sc.candidate.extracted_by)]
    return queue


class ReviewSession:
    """Walks pending candidates one at a time and asks a human to decide.

    Accepting goes through :meth:`Engine.accept` (re-validation, conflict rules, human-only
    commits), rejecting through :meth:`Engine.reject`; both are audited by the store. The
    session itself is audited too (``review_session``), including skipped candidates."""

    def __init__(
        self,
        engine: Engine,
        reviewer: str,
        read: Callable[[], str | None],
        out: TextIO,
    ) -> None:
        if not is_human_actor(reviewer):
            raise ReviewError("manual review must be done by a human: use 'human:<name>'")
        self.e = engine
        self.reviewer = reviewer
        self._read = read
        self.out = out

    def _say(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def _ask(self, prompt: str) -> str | None:
        print(prompt, end="", file=self.out, flush=True)
        line = self._read()
        if line is None:  # end of input: stop, decide nothing more
            self._say()
            return None
        return line.strip()

    def _reason(self) -> str | None:
        """A non-empty reason, or None if the reviewer gives up (empty line twice / EOF)."""
        for _ in range(2):
            r = self._ask("  理由 > ")
            if r is None:
                return None
            if r:
                return r
            self._say("  理由は必須です（空のまま Enter でこの操作を取りやめます）")
        return ""

    def run(self, queue: Sequence[StagedCandidate]) -> ReviewSummary:
        summary = ReviewSummary(self.reviewer)
        if not queue:
            self._say("レビュー待ちの候補はありません")
            return summary
        self._say(f"レビュー待ち {len(queue)} 件（レビュアー: {self.reviewer}）")
        for n, staged in enumerate(queue, start=1):
            sc = self.e.store.get_candidate(staged.id)
            if sc is None or sc.state is not CandidateState.PENDING:
                continue  # decided elsewhere (e.g. by an earlier acceptance) meanwhile
            outcome = self._one(sc, n, len(queue))
            if outcome is None:
                summary.stopped = True
                break
            summary.outcomes.append(outcome)
        done = {o.candidate_id for o in summary.outcomes if o.decision != "skipped"}
        summary.remaining = len(self.e.store.candidates(state=CandidateState.PENDING))
        self.e.store.audit(
            self.reviewer,
            "review_session",
            {
                "reviewed": sorted(done),
                "skipped": [o.candidate_id for o in summary.outcomes if o.decision == "skipped"],
                "stopped": summary.stopped,
            },
        )
        self._say(
            f"\n承認 {summary.count('accepted')} / 却下 {summary.count('rejected')}"
            f" / 保留 {summary.count('skipped')}、残り {summary.remaining} 件"
        )
        return summary

    def _one(self, sc: StagedCandidate, n: int, total: int) -> ReviewOutcome | None:
        self._say(f"\n[{n}/{total}] " + candidate_card(self.e.store, sc))
        conflicts = sc.report.conflicts_with if sc.report else []
        menu = "[a]承認 " + ("[x]矛盾する知識を置き換えて承認 " if conflicts else "")
        menu += "[r]却下 [s]保留 [q]終了"
        while True:
            choice = self._ask(f"  {menu} > ")
            if choice is None or choice.lower() in ("q", "quit"):
                return None
            choice = choice.lower()
            if choice in ("s", "skip", ""):
                return ReviewOutcome(sc.id, "skipped")
            if choice in ("r", "reject"):
                reason = self._reason()
                if reason is None:
                    return None
                if not reason:
                    continue
                self.e.reject(sc.id, self.reviewer, reason)
                self._say(f"  → {sc.id} を却下しました")
                return ReviewOutcome(sc.id, "rejected", reason)
            if choice in ("a", "accept") or (choice == "x" and conflicts):
                supersede = conflicts if choice == "x" else []
                reason = self._reason()
                if reason is None:
                    return None
                if not reason:
                    continue
                try:
                    results = self.e.accept(sc.id, self.reviewer, reason, supersede)
                except ReviewError as exc:
                    self._say(f"  承認できません: {exc}")
                    continue
                after = self.e.store.get_candidate(sc.id)
                aid = after.assertion_id if after else None
                self._say(
                    f"  → {sc.id} を承認しました: {aid}"
                    + (f"（{', '.join(supersede)} を置換）" if supersede else "")
                    + f"、チェンジセット {[r.changeset for r in results]}"
                )
                return ReviewOutcome(
                    sc.id, "accepted", reason, list(supersede), [r.changeset for r in results], aid
                )
            self._say("  a / r / s / q のいずれかを入力してください")
