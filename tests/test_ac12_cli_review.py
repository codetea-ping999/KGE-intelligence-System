"""AC12: people review and inspect knowledge from the CLI.

`kge review` decides candidates one at a time and only through the same gate as
`kge accept` / `kge reject` (human reviewer, reason, re-validation), with every decision
audited; `kge show` lists knowledge with its source, recorded time, validity period and
confidence, separated into fact / inference / hypothesis; `kge impact` shows the effect of
a change as a tree. Every view has a table (text) form and a JSON form."""

import io
import json
from pathlib import Path

import pytest

from conftest import DOCS, bootstrap, doc, llm
from kge import audit
from kge.cli import main
from kge.models import CandidateState, EpistemicType, Status
from kge.pipeline import Engine, ReviewError
from kge.views import ReviewSession, impact_tree, review_queue, table, width


def _session(engine: Engine, answers: list[str], reviewer: str = "human:alice"):  # type: ignore[no-untyped-def]
    it = iter(answers)
    out = io.StringIO()
    return ReviewSession(engine, reviewer, lambda: next(it, None), out), out


def _news(engine: Engine) -> list[str]:
    bootstrap(engine)
    return engine.ingest("news", doc("news_2026.txt"), llm(engine)).pending


# ------------------------------------------------------------------ review


def test_review_decides_one_candidate_at_a_time_and_audits_each(engine) -> None:  # type: ignore[no-untyped-def]
    c1, c2, c3 = _news(engine)
    session, out = _session(engine, ["a", "本文で確認", "r", "根拠なし", "s"])
    summary = session.run(review_queue(engine.store))
    assert [(o.candidate_id, o.decision) for o in summary.outcomes] == [
        (c1, "accepted"),
        (c2, "rejected"),
        (c3, "skipped"),
    ]
    assert summary.remaining == 1 and not summary.stopped
    s = engine.store
    accepted = s.get_candidate(c1)
    assert accepted.state is CandidateState.ACCEPTED and accepted.decided_by == "human:alice"
    a = s.get_assertion(accepted.assertion_id)
    assert a.approved_by == "human:alice" and a.extracted_by.startswith("llm:")
    assert s.get_candidate(c2).state is CandidateState.REJECTED
    assert s.get_candidate(c3).state is CandidateState.PENDING  # skipping decides nothing

    log = audit.entries(s.conn)
    decided = {
        e["payload"]["candidate_id"]: e
        for e in log
        if e["action"] == "candidate_decided" and e["actor"] == "human:alice"
    }
    assert set(decided) == {c1, c2}
    assert decided[c2]["payload"]["reason"] == "根拠なし"
    commit = next(
        e for e in log if e["action"] == "changeset_committed" and e["actor"] == "human:alice"
    )
    assert commit["payload"]["message"] == f"review accept {c1}: 本文で確認"
    [sess] = [e for e in log if e["action"] == "review_session"]
    assert sess["actor"] == "human:alice"
    assert sess["payload"] == {"reviewed": sorted([c1, c2]), "skipped": [c3], "stopped": False}
    assert audit.verify(s.conn).ok
    text = out.getvalue()
    assert "[1/3]" in text and "LLM 抽出" in text and "引用:" in text


def test_review_requires_a_human_and_a_reason(engine) -> None:  # type: ignore[no-untyped-def]
    c1, *_ = _news(engine)
    with pytest.raises(ReviewError):
        _session(engine, [], reviewer="policy:auto")
    with pytest.raises(ReviewError):
        _session(engine, [], reviewer="llm:claude")
    # an empty reason twice cancels the action; end of input stops the session
    session, out = _session(engine, ["a", "", ""])
    summary = session.run(review_queue(engine.store))
    assert summary.stopped and summary.outcomes == []
    assert engine.store.get_candidate(c1).state is CandidateState.PENDING
    assert "理由は必須です" in out.getvalue()
    assert not any(
        a.extracted_by.startswith("llm:") for a in engine.store.snapshot(include_hypotheses=True)
    )


def test_review_keeps_the_conflict_rule_and_can_supersede(engine) -> None:  # type: ignore[no-untyped-def]
    pending = _news(engine)
    sc = next(
        engine.store.get_candidate(c)
        for c in pending
        if engine.store.get_candidate(c).candidate.predicate == "founded_in"
    )
    [old] = sc.report.conflicts_with
    # plain accept is refused (conflict), the reviewer is asked again and supersedes
    session, out = _session(engine, ["a", "確認済み", "x", "2006年が正しい"])
    summary = session.run(review_queue(engine.store, [sc.id]))
    assert "承認できません" in out.getvalue()
    [o] = summary.outcomes
    assert o.decision == "accepted" and o.superseded == [old]
    assert engine.store.get_assertion(old).status is Status.SUPERSEDED
    new = engine.store.get_assertion(o.assertion_id)
    # the unverifiable LLM "fact" was downgraded and stays a hypothesis after approval
    assert new.epistemic_type is EpistemicType.HYPOTHESIS and new.confidence <= 0.7


def test_review_queue_selection(engine) -> None:  # type: ignore[no-untyped-def]
    pending = _news(engine)
    assert [sc.id for sc in review_queue(engine.store, llm_only=True)] == pending
    assert [sc.id for sc in review_queue(engine.store, [pending[1]])] == [pending[1]]
    engine.reject(pending[1], "human:alice", "no")
    with pytest.raises(ReviewError):
        review_queue(engine.store, [pending[1]])  # already decided
    with pytest.raises(ReviewError):
        review_queue(engine.store, ["C9999"])


# ------------------------------------------------------------------ impact tree


def test_impact_tree_follows_justifications(engine) -> None:  # type: ignore[no-untyped-def]
    bootstrap(engine)
    root = next(
        a
        for a in engine.store.active(predicate="works_for")
        if engine.store.label(a.subject) == "田中アリス"
    )
    tree = impact_tree(engine.store, engine.impact(root.id))
    assert tree.assertion_id == root.id
    preds = {c.statement.split("--")[1]: c for c in tree.children}
    assert set(preds) == {"works_in_country", "employs"}
    [region] = preds["works_in_country"].children
    assert "works_in_region" in region.statement and region.rule_id == "R2_work_region"
    # every dependent appears exactly once
    ids: list[str] = []

    def walk(n) -> None:  # type: ignore[no-untyped-def]
        ids.append(n.assertion_id)
        for c in n.children:
            walk(c)

    walk(tree)
    assert sorted(ids[1:]) == sorted(i.assertion_id for i in engine.impact(root.id).dependents)


def test_table_aligns_full_width_text() -> None:
    text = table(["ID", "主語", "述語"], [["A1", "田中アリス", "works_for"], ["A2", "Bob", "x"]])
    rows = text.splitlines()
    third = ["述語", "---------", "works", "x"]
    starts = {width(r[: r.rindex(w)]) for r, w in zip(rows, third, strict=True)}
    assert len(starts) == 1  # the third column starts at the same screen column on every row


# ------------------------------------------------------------------ CLI (table and JSON)


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("KGE_CLOCK", "fixed")
    base = ["--db", str(tmp_path / "kge.db")]
    assert main([*base, "ingest", str(DOCS / "registry_v1.txt"), "--uri", "registry"]) == 0
    assert main([*base, "ingest", str(DOCS / "news_2026.txt"), "--extractor", "llm"]) == 0
    return base


def test_cli_show_lists_knowledge_by_type(db, capsys) -> None:  # type: ignore[no-untyped-def]
    capsys.readouterr()
    code, out, _ = _run(capsys, *db, "show")
    assert code == 0
    for header in ("## 事実 (fact)", "## 推論 (inference)", "出典", "記録時刻", "有効期間"):
        assert header in out
    assert "2019-04-01〜" in out and "rule R1_work_country ←" in out
    assert "計 13 件（事実 7 / 推論 6 / 仮説 0）" in out

    code, out, _ = _run(capsys, *db, "--json", "show", "--type", "inference")
    doc_ = json.loads(out)
    assert doc_["kind"] == "knowledge" and doc_["assertions"]
    for a in doc_["assertions"]:
        assert a["epistemic_type"] == "inference" and a["justification"]["premise_ids"]
        assert a["recorded_at"] and "confidence" in a and "valid_from" in a
    code, out, _ = _run(capsys, *db, "show", "--type", "hypothesis")
    assert code == 0 and "該当する知識はありません" in out


def test_cli_show_one_item_as_card_or_json(db, capsys) -> None:  # type: ignore[no-untyped-def]
    capsys.readouterr()
    code, out, _ = _run(capsys, *db, "show", "A00001")
    assert code == 0 and "種別:     事実 (fact)" in out and "出典:" in out and "「" in out
    code, out, _ = _run(capsys, *db, "--json", "show", "A00001")
    assert json.loads(out)[0]["id"] == "A00001"
    code, out, _ = _run(capsys, *db, "show", "C0009")
    assert "確定時は 仮説 (hypothesis)" in out and "矛盾:" in out
    code, out, _ = _run(capsys, *db, "--json", "show", "C0009")
    assert json.loads(out)["id"] == "C0009"
    code, _, err = _run(capsys, *db, "show", "A99999")
    assert code == 1 and "unknown assertion" in err


def test_cli_review_json_and_audit(db, capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    capsys.readouterr()
    monkeypatch.setattr("sys.stdin", io.StringIO("a\n本文で確認\nr\n根拠なし\nq\n"))
    code, out, err = _run(capsys, *db, "--json", "review", "--reviewer", "human:sato")
    assert code == 0
    result = json.loads(out)  # prompts go to stderr, stdout is one JSON document
    assert result["kind"] == "review" and result["stopped"] is True
    assert (result["accepted"], result["rejected"], result["remaining"]) == (1, 1, 1)
    assert "[1/3]" in err
    code, out, _ = _run(capsys, *db, "--json", "audit", "log")
    entries = json.loads(out)["entries"]
    mine = [e["action"] for e in entries if e["actor"] == "human:sato"]
    assert mine.count("candidate_decided") == 2 and "review_session" in mine
    code, out, _ = _run(capsys, *db, "--json", "audit", "verify")
    assert json.loads(out)["ok"] is True

    code, _, err = _run(capsys, *db, "review", "--reviewer", "policy:auto")
    assert code == 2 and "human" in err


def test_cli_impact_tree_and_json(db, capsys) -> None:  # type: ignore[no-untyped-def]
    capsys.readouterr()
    code, out, _ = _run(capsys, *db, "impact", "A00001")
    assert code == 0
    assert out.splitlines()[0].startswith("A00001 田中アリス --works_for--> Acme社")
    assert "├── " in out and "└── " in out and "依存する推論 3 件" in out
    code, out, _ = _run(capsys, *db, "--json", "impact", "A00001")
    data = json.loads(out)
    assert data["root"] == "A00001" and len(data["dependents"]) == 3
    assert data["tree"]["assertion_id"] == "A00001" and len(data["tree"]["children"]) == 2
    code, out, _ = _run(capsys, *db, "impact", "A00001", "--flat")
    assert out.startswith("depth 1 via A00001")
    code, _, err = _run(capsys, *db, "--json", "impact", "A99999")
    assert code == 1 and json.loads(err)["error"]["type"] == "NotFound"
