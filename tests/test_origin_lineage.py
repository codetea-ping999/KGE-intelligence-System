"""Origin class (DESIGN AC14): every output tells LLM-derived knowledge apart, including
inferences that rest on approved LLM output, and an accepted candidate keeps the
reviewer's own reason."""

import json

import pytest

from conftest import ROOT, bootstrap, doc, llm
from kge import audit, interchange, views
from kge.cli import main
from kge.export import to_turtle
from kge.lineage import Origin, OriginResolver, mark
from kge.pipeline import Engine
from kge.qa import metrics
from kge.report import render

REASON = "記事本文の記述と一致することを確認"


def _approved_llm_fact(engine: Engine) -> str:
    """Accept the LLM candidate 'Bob works_for Acme'; returns its assertion id."""
    bootstrap(engine)
    pending = engine.ingest("news", doc("news_2026.txt"), llm(engine)).pending
    cid = next(
        c
        for c in pending
        if engine.store.get_candidate(c).candidate.predicate == "works_for"
        and engine.store.get_candidate(c).report.effective_type.value == "fact"
    )
    engine.accept(cid, "human:alice", REASON)
    aid = engine.store.get_candidate(cid).assertion_id
    assert aid is not None
    return aid


def _lineage(engine: Engine, root: str) -> list[str]:
    return [d.assertion_id for d in engine.impact(root).dependents]


def test_inferences_on_approved_llm_output_carry_llm_lineage(engine) -> None:  # type: ignore[no-untyped-def]
    aid = _approved_llm_fact(engine)
    origins = OriginResolver(engine.store)
    assert origins.of_id(aid) is Origin.LLM_APPROVED
    deps = _lineage(engine, aid)
    assert deps, "the approved LLM fact should support at least one inference"
    assert all(origins.of_id(d) is Origin.LLM_LINEAGE for d in deps)
    # knowledge from the registry and the inferences built only on it stay 'source'
    others = [a for a in engine.store.active() if a.id != aid and a.id not in deps]
    assert others and all(origins.of(a) is Origin.SOURCE for a in others)


def test_every_output_marks_llm_lineage(engine) -> None:  # type: ignore[no-untyped-def]
    aid = _approved_llm_fact(engine)
    dep = _lineage(engine, aid)[0]
    s = engine.store

    table = views.knowledge_table(s, s.active())
    row = next(line for line in table.splitlines() if line.startswith(dep))
    assert row.rstrip().endswith("⚑LLM*") and "⚑LLM* = LLM由来を含む推論" in table

    card = views.assertion_card(s, s.history(dep))
    assert "由来:     ⚑LLM* LLM由来を含む推論" in card

    tree = views.impact_tree(s, engine.impact(aid))
    assert tree.origin == "llm_approved"
    assert {c.origin for c in tree.children} == {"llm_lineage"}
    assert f"{dep} ⚑LLM*" in views.render_tree(tree)

    doc_ = interchange.knowledge(s)
    by_id = {a.id: a.origin for a in doc_.assertions}
    assert by_id[aid] == "llm_approved" and by_id[dep] == "llm_lineage"

    ttl = to_turtle(s)
    block = ttl.split(f"kge:{dep}\n", 1)[1].split("\n\n", 1)[0]
    assert 'kgs:origin "llm_lineage"' in block

    page = render(s)
    html_row = page.split(f'<tr id="{dep}"', 1)[1].split("</tr>", 1)[0]
    assert "LLM由来を含む推論" in html_row

    m = metrics(s, engine.store.clock.now())
    assert m["llm_lineage_ratio"] > m["llm_derived_ratio"] > 0


def test_ascii_marks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGE_ASCII", "1")
    assert [mark(o) for o in Origin] == ["", "[H]", "[LLM]", "[LLM*]"]


def test_accepting_keeps_the_reviewers_reason(engine) -> None:  # type: ignore[no-untyped-def]
    aid = _approved_llm_fact(engine)
    s = engine.store
    cid = s.get_assertion(aid).candidate_id
    sc = s.get_candidate(cid)
    assert sc.reason == REASON
    assert views.candidate_card(s, sc).endswith(f"判断:     human:alice — {REASON}")
    decided = [
        e
        for e in audit.entries(s.conn)
        if e["action"] == "candidate_decided" and e["payload"]["candidate_id"] == cid
    ]
    assert decided[-1]["payload"]["reason"] == REASON
    assert audit.verify(s.conn).ok


def test_policy_acceptance_still_says_accepted(engine) -> None:  # type: ignore[no-untyped-def]
    bootstrap(engine)
    accepted = [c for c in engine.store.candidates() if c.state.value == "accepted"]
    assert accepted and all(c.reason == "accepted" for c in accepted)


def test_cli_json_show_has_origin(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    db = tmp_path / "k.db"
    onto = str(ROOT / "ontology/base.yaml")
    e = Engine.open(str(db), onto)
    aid = _approved_llm_fact(e)
    e.store.close()
    assert main(["--db", str(db), "--ontology", onto, "--json", "show"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {a["id"]: a["origin"] for a in out["assertions"]}[aid] == "llm_approved"
    assert main(["--db", str(db), "--ontology", onto, "--json", "show", aid]) == 0
    versions = json.loads(capsys.readouterr().out)
    assert versions and all(v["origin"] == "llm_approved" for v in versions)
