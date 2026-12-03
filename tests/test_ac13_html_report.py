"""AC13: a static, read-only HTML report (`kge report`).

The report keeps facts, inferences and hypotheses in separate sections; shows source,
recorded time, validity period and confidence for every item; surfaces schema issues,
duplicates and conflicts; shows LLM output that is not human-approved only in a separate,
clearly unconfirmed staging section; is one self-contained file that needs no network; and
is byte-identical for the same store state."""

import os
import re
import stat
from html.parser import HTMLParser
from pathlib import Path

import pytest

from conftest import ROOT, bootstrap, cand, doc, ingest_specs, llm, rule
from kge import report
from kge.cli import main
from kge.models import EpistemicType
from kge.pipeline import Engine

#: symlinks, hard links, file modes and dir_fd are POSIX; on Windows kge report falls back to
#: path-based checks only (see README), and these tests do not apply
posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX-only behaviour")


def _sections(page: str) -> dict[str, str]:
    """Text of each <section id=...> up to the next one (nested sections are cut off)."""
    parts = page.split('<section id="')[1:]
    return {p.split('"', 1)[0]: p for p in parts}


def _rich(engine: Engine) -> dict[str, list[str]]:
    """Facts, inferences, a hypothesis, pending LLM candidates and a pending conflict."""
    bootstrap(engine)
    engine.reasoner.run()
    ingest_specs(
        engine,
        "memo",
        "メモ: 田中アリスはいずれ転職するかもしれない。",
        lambda s: [
            cand(
                s,
                "田中アリス",
                "works_in_region",
                "ヨーロッパ",
                etype=EpistemicType.HYPOTHESIS,
                valid_from="2030-01-01",
            )
        ],
    )
    news = engine.ingest("news", doc("news_2026.txt"), llm(engine)).pending
    conflict = ingest_specs(
        engine,
        "x",
        "台帳",
        lambda s: [cand(s, "Acme社", "founded_in", "2006", datatype="xsd:gYear")],
    ).pending
    return {"news": news, "conflict": conflict}


def test_three_epistemic_types_are_separate_sections_with_provenance(engine) -> None:  # type: ignore[no-untyped-def]
    _rich(engine)
    page = report.render(engine.store)
    sec = _sections(page)
    active = engine.store.active(include_hypotheses=True)
    assert {a.epistemic_type for a in active} == set(EpistemicType)
    for a in active:
        here = sec[a.epistemic_type.value]
        assert f'<tr id="{a.id}" class="{a.epistemic_type.value}">' in here
        others = [sec[t.value] for t in EpistemicType if t is not a.epistemic_type]
        assert all(f'<tr id="{a.id}"' not in o for o in others)
        row = here.split(f'<tr id="{a.id}"', 1)[1].split("</tr>", 1)[0]
        assert a.recorded_at.isoformat(timespec="seconds") in row
        assert f"{a.confidence:.4g}" in row
        if a.valid_from:
            assert a.valid_from.isoformat() in row
        if a.justification:  # inference: rule and premises, linked
            assert a.justification.rule_id in row
            assert all(f'href="#{p}"' in row for p in a.justification.premise_ids)
        else:  # fact / hypothesis: document, version and quote
            ev = a.evidence[0]
            assert f"{ev.source_id} v{ev.source_version}" in row


def test_unconfirmed_llm_output_only_in_staging(engine) -> None:  # type: ignore[no-untyped-def]
    ids = _rich(engine)
    sec = _sections(report.render(engine.store))
    confirmed = "".join(sec[t.value] for t in EpistemicType)
    for cid in ids["news"]:
        assert f'<tr id="{cid}" class="pending">' in sec["staging"]
        assert cid not in confirmed
    assert "LLM抽出" in sec["staging"] and "未確定の候補" in sec["staging"]
    # LLM-extracted knowledge in the confirmed sections shows its human approver
    engine.accept(ids["news"][0], "human:alice", "本文で確認")
    sec = _sections(report.render(engine.store))
    aid = engine.store.get_candidate(ids["news"][0]).assertion_id
    a = engine.store.get_assertion(aid)
    row = sec[a.epistemic_type.value].split(f'<tr id="{aid}"', 1)[1].split("</tr>", 1)[0]
    assert "LLM抽出" in row and "human:alice" in row


def test_duplicates_conflicts_and_failed_checks_are_surfaced(engine) -> None:  # type: ignore[no-untyped-def]
    ids = _rich(engine)
    dup = ingest_specs(
        engine,
        "news-copy",
        doc("news_2026.txt"),
        lambda s: [
            cand(
                s,
                "田中アリス",
                "works_for",
                "Acme社",
                by="llm:test",
                confidence=0.5,
                valid_from="2019-04-01",
            )
        ],
        ident="llm:test",
    ).pending
    quality = _sections(report.render(engine.store))["quality"]
    [cid] = ids["conflict"]
    old = engine.store.get_candidate(cid).report.conflicts_with[0]
    assert re.search(rf'href="#{cid}".*?矛盾.*?CONFLICT_FUNCTIONAL.*?href="#{old}"', quality)
    dup_of = engine.store.get_candidate(dup[0]).report.duplicate_of
    assert re.search(rf'href="#{dup[0]}".*?重複.*?DUPLICATE_EXACT.*?href="#{dup_of}"', quality)
    for name in ("audit_chain_intact", "schema_conformance", "no_active_conflicts"):
        assert name in quality
    # a failing quality check is shown as NG and counted in the summary
    engine.store.conn.execute("DROP TRIGGER audit_no_update")  # tamper, as in AC9
    engine.store.conn.execute("UPDATE audit_log SET payload = '{}' WHERE seq = 1")
    page = report.render(engine.store)
    assert re.search(r"NG</span></td><td><code>audit_chain_intact", page)
    assert re.search(r'class="tile ng".*?<b>1</b>', page)


def test_report_is_self_contained_and_escapes_content(engine) -> None:  # type: ignore[no-untyped-def]
    ingest_specs(
        engine,
        'evil"<x>',
        "<script>alert(1)</script>は<img src=x onerror=alert(2)>に勤務している。",
        lambda s: [cand(s, "<script>alert(1)</script>", "works_for", "<img src=x onerror=1>")],
    )
    page = report.render(engine.store)
    assert "<script" not in page.lower()
    assert "<img" not in page.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    # nothing is loaded from elsewhere: no scripts, stylesheets, images, fonts or frames
    for pattern in (r"<link", r"<[^>]*\ssrc=", r"url\(", r"@import", r'href="(?!#)'):
        assert not re.search(pattern, page), pattern

    class Check(HTMLParser):
        ids: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            self.ids += [v for k, v in attrs if k == "id" and v]

    p = Check()
    p.feed(page)
    assert len(p.ids) == len(set(p.ids))  # anchors are unique


def test_same_state_gives_identical_bytes_and_as_of(engine) -> None:  # type: ignore[no-untyped-def]
    def rows(page: str) -> set[str]:
        sec = _sections(page)
        return {m for t in EpistemicType for m in re.findall(r'<tr id="(A\d+)"', sec[t.value])}

    bootstrap(engine)
    first = report.render(engine.store)
    assert report.render(engine.store) == first
    head = engine.store.head()
    engine.ingest("registry", doc("registry_v2.txt"), rule(engine))
    later = report.render(engine.store)
    assert later != first and rows(later) != rows(first)
    past = report.render(engine.store, as_of_changeset=head)
    assert rows(past) == rows(first)
    assert f"チェンジセット #{head} 時点の知識です" in past


def test_cli_writes_reproducible_report(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    pages = []
    for run in ("a", "b"):
        db = tmp_path / f"{run}.db"
        assert main(["demo", "--db", str(db)]) == 0
        out = tmp_path / run / "report.html"
        args = ["--db", str(db), "--ontology", str(ROOT / "fixtures/ontology/base_v2.yaml")]
        assert main([*args, "report", "--out", str(out)]) == 0
        pages.append(out.read_bytes())
    assert pages[0] == pages[1]
    assert pages[0].startswith(b"<!doctype html>")
    capsys.readouterr()
    assert main([*args, "--json", "report", "--out", str(tmp_path / "j.html")]) == 0
    assert '"wrote"' in capsys.readouterr().out


def test_python_api_gives_the_same_report(engine) -> None:  # type: ignore[no-untyped-def]
    from kge.api import KnowledgeGraph

    _rich(engine)
    assert KnowledgeGraph(engine).report_html() == report.render(engine.store)


def _demo_db(tmp_path: Path) -> tuple[Path, list[str]]:
    db = tmp_path / "kge.db"
    assert main(["demo", "--db", str(db)]) == 0
    return db, ["--db", str(db), "--ontology", str(ROOT / "fixtures/ontology/base_v2.yaml")]


def test_report_never_overwrites_the_knowledge_store(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Every OS: the store and its side files, by absolute and relative path."""
    db, args = _demo_db(tmp_path)
    before = db.read_bytes()
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    outs = [str(db), os.path.join("..", "kge.db")]
    outs += [str(db) + suffix for suffix in ("-wal", "-shm", "-journal")]
    outs += [os.path.join("..", "kge.db") + suffix for suffix in ("-wal", "-shm", "-journal")]
    for out in outs:
        for force in ([], ["--force"]):
            assert main([*args, "report", "--out", out, *force]) == 2, (out, force)
            assert db.read_bytes() == before, out
    rel = ["--db", os.path.join("..", "kge.db")]  # the store itself given relatively
    assert main([*rel, "report", "--out", str(db), "--force"]) == 2
    assert db.read_bytes() == before
    assert not list(tmp_path.glob("**/.kge-report-*"))  # no temporary files left behind
    assert main([*args, "audit", "verify"]) == 0  # the store still opens and is intact


@posix_only
def test_report_never_overwrites_the_knowledge_store_through_links(tmp_path: Path) -> None:
    """POSIX: the store reached through a symlink or a hard link."""
    db, args = _demo_db(tmp_path)
    before = db.read_bytes()
    (tmp_path / "link").symlink_to(db)
    (tmp_path / "hard").hardlink_to(db)
    for out in (tmp_path / "link", tmp_path / "hard"):
        for force in ([], ["--force"]):
            assert main([*args, "report", "--out", str(out), *force]) == 2, (out, force)
            assert db.read_bytes() == before, out
    assert main([*args, "audit", "verify"]) == 0


def test_report_overwrites_only_earlier_reports(tmp_path: Path) -> None:
    _, args = _demo_db(tmp_path)
    out = tmp_path / "out" / "report.html"
    assert main([*args, "report", "--out", str(out)]) == 0
    first = out.read_bytes()
    assert main([*args, "report", "--out", str(out)]) == 0  # an earlier report: replaced
    assert out.read_bytes() == first
    notes = tmp_path / "notes.html"
    notes.write_text("<p>my notes</p>", encoding="utf-8")
    assert main([*args, "report", "--out", str(notes)]) == 2
    assert notes.read_text(encoding="utf-8") == "<p>my notes</p>"
    assert main([*args, "report", "--out", str(notes), "--force"]) == 0
    assert notes.read_bytes() == first
    assert main([*args, "report", "--out", str(tmp_path / "out")]) == 2  # a directory


@posix_only
def test_report_protects_side_files_of_a_symlinked_database(tmp_path: Path) -> None:
    """--db is a symlink: SQLite keeps -wal/-shm/-journal next to the real file."""
    import sqlite3

    real = tmp_path / "real" / "kge.db"
    real.parent.mkdir()
    assert main(["demo", "--db", str(real)]) == 0
    alias = tmp_path / "alias.db"
    alias.symlink_to(real)
    con = sqlite3.connect(alias)  # how SQLite really names the side files for an alias
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS t(x)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    assert Path(str(real) + "-wal").exists() and not Path(str(alias) + "-wal").exists()
    for suffix in ("-wal", "-shm"):
        side = Path(str(real) + suffix)
        side_bytes = side.read_bytes()
        args = ["--db", str(alias), "--ontology", str(ROOT / "fixtures/ontology/base_v2.yaml")]
        for force in ([], ["--force"]):
            assert main([*args, "report", "--out", str(side), *force]) == 2, (suffix, force)
            assert side.read_bytes() == side_bytes
    con.close()
    journal = Path(str(real) + "-journal")  # not present, but never a valid target
    args = ["--db", str(alias), "--ontology", str(ROOT / "fixtures/ontology/base_v2.yaml")]
    assert main([*args, "report", "--out", str(journal), "--force"]) == 2
    assert not journal.exists()


def _race_setup(tmp_path: Path) -> tuple[Path, Path, list[str], bytes]:
    """A store in db/, and an output directory out/ that an attacker can swap for a
    symlink to db/. The report is asked for out/kge.db: harmless until the swap."""
    db = tmp_path / "db" / "kge.db"
    db.parent.mkdir()
    assert main(["demo", "--db", str(db)]) == 0
    outdir = tmp_path / "out"
    outdir.mkdir()
    args = ["--db", str(db), "--ontology", str(ROOT / "fixtures/ontology/base_v2.yaml")]
    return db, outdir, args, db.read_bytes()


def _swap(outdir: Path, db: Path) -> None:
    outdir.rename(outdir.with_name("out-old"))
    outdir.symlink_to(db.parent, target_is_directory=True)


@posix_only
def test_swapping_the_output_directory_after_the_checks_cannot_hit_the_store(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    """The race reported in review: the path is checked, then a directory on it becomes
    a symlink to the database's directory before the file is written."""
    assert report._DIR_FD  # the directory-pinned write path is in use on this platform
    db, outdir, args, before = _race_setup(tmp_path)
    real_check = report.check_output
    calls = []

    def check_then_swap(out, db_, force=False):  # type: ignore[no-untyped-def]
        real_check(out, db_, force)
        calls.append(out)
        if len(calls) == 2:  # the check inside write(), right before writing
            _swap(outdir, db)

    monkeypatch.setattr(report, "check_output", check_then_swap)
    for force in ([], ["--force"]):
        assert main([*args, "report", "--out", str(outdir / "kge.db"), *force]) == 2
        assert db.read_bytes() == before
        assert len(calls) == 2
        outdir.unlink()
        outdir.with_name("out-old").rename(outdir)
        calls.clear()
    assert not list(db.parent.glob(".kge-report-*"))


@posix_only
def test_swapping_the_output_directory_after_it_is_opened_changes_nothing(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    db, outdir, args, before = _race_setup(tmp_path)
    monkeypatch.setattr(report, "_after_pin", lambda _fd: _swap(outdir, db))
    assert main([*args, "report", "--out", str(outdir / "kge.db"), "--force"]) == 0
    assert db.read_bytes() == before
    # the report went to the directory that was opened, now renamed out-old/
    written = (tmp_path / "out-old" / "kge.db").read_bytes()
    assert written.startswith(b"<!doctype html>")


@posix_only
def test_report_is_readable_only_by_its_owner(tmp_path: Path) -> None:
    """New reports and replaced ones are 0600 even under a permissive umask."""
    assert report._DIR_FD
    _, args = _demo_db(tmp_path)
    out = tmp_path / "out" / "report.html"
    old = os.umask(0o022)
    try:
        assert main([*args, "report", "--out", str(out)]) == 0
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
        out.chmod(0o644)  # an earlier report someone made readable
        assert main([*args, "report", "--out", str(out)]) == 0
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
        other = tmp_path / "other.html"
        other.write_text("x", encoding="utf-8")
        other.chmod(0o644)
        assert main([*args, "report", "--out", str(other), "--force"]) == 0
        assert stat.S_IMODE(other.stat().st_mode) == 0o600
    finally:
        os.umask(old)
