"""Command line interface: `kge <command>`. Run `kge -h` for the list of commands.

``kge --json <command>`` prints one JSON document on stdout instead of text, for use from
other programs. Exit codes: 0 success; 1 a check failed or the item was not found (qa,
audit verify, show, impact); 2 the request was refused or invalid (review rules, ontology mismatch,
bad input files, usage errors). Errors go to stderr, as ``{"error": {...}}`` with --json.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel

from kge import audit, demo, interchange, ontology_change, qa
from kge.clock import clock_from_env
from kge.export import DEFAULT_BASE, to_turtle
from kge.extract import (
    ExtractionFailed,
    Extractor,
    LLMClient,
    LLMExtractor,
    LLMReplayMissing,
    ReplayLLMClient,
    RuleExtractor,
)
from kge.lineage import OriginResolver
from kge.llm_claude import LLMError
from kge.models import Assertion, CandidateState, EpistemicType, SourceKind
from kge.ontology import Ontology
from kge.pipeline import Engine, ReviewError
from kge.report import OutputRefused
from kge.store import OntologyMismatch, UnauthorizedCommit
from kge.versioning import diff


def _engine(args: argparse.Namespace, allow_ontology_change: bool = False) -> Engine:
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    return Engine.open(args.db, args.ontology, clock_from_env(), allow_ontology_change)


def _fmt(e: Engine, a: Assertion) -> str:
    return demo._fmt(e, a) + f" [{a.status.value}]"


def _jsonable(obj: object) -> object:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, dt.date | dt.datetime):
        return obj.isoformat()
    return str(obj)


def _print_json(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=_jsonable))


def _emit(args: argparse.Namespace, data: object, text: str | None = None) -> None:
    """Print ``data`` as JSON with --json, otherwise ``text`` (if any)."""
    if args.json:
        _print_json(data)
    elif text is not None:
        print(text)


def cmd_ingest(args: argparse.Namespace) -> int:
    e = _engine(args)
    extractor: Extractor
    if args.extractor == "rule":
        extractor = RuleExtractor(e.ontology)
    else:
        client: LLMClient
        if args.llm == "claude":
            from kge.llm_claude import ClaudeLLMClient, RecordingLLMClient  # needs extra

            client = ClaudeLLMClient(model=args.model, effort=args.effort)
            if args.record:
                client = RecordingLLMClient(client, args.llm_fixtures)
        else:
            client = ReplayLLMClient(args.llm_fixtures)
        extractor = LLMExtractor(client, e.ontology)
    path = Path(args.path)
    r = e.ingest(args.uri or path.as_posix(), path.read_text(encoding="utf-8"), extractor)
    _emit(args, r, demo._summary(r))
    return 0


IMPORTERS = {
    # name: (extractor id, source prior, title)
    "wikidata": ("import:wikidata", 0.9, "Wikidata (CC0)"),
    "houjin": ("import:houjin-bangou", 0.98, "国税庁法人番号公表サイト"),
}


def cmd_import(args: argparse.Namespace) -> int:
    """Convert a dataset file to the canonical form and ingest it like any other source."""
    from kge.datasets import DatasetExtractor
    from kge.sources import houjin, wikidata

    e = _engine(args)
    path = Path(args.path)
    raw = path.read_text(encoding="utf-8-sig")
    try:
        content = wikidata.convert(raw) if args.dataset == "wikidata" else houjin.convert(raw)
    except houjin.MalformedCSV as exc:
        raise InputError(f"nothing imported, {path} has unreadable rows: {exc}") from exc
    ident, prior, title = IMPORTERS[args.dataset]
    if args.canonical_out:
        Path(args.canonical_out).write_text(content, encoding="utf-8")
    extractor = DatasetExtractor(e.ontology, e.store, ident, prior)
    uri = args.uri or f"{args.dataset}:{path.name}"
    r = e.ingest(uri, content, extractor, title=title, kind=SourceKind.DATASET)
    _emit(args, r, demo._summary(r))
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    """Stage statements from another system (interchange 'submission' JSON)."""
    from kge.api import KnowledgeGraph

    raw = sys.stdin.read() if args.path == "-" else Path(args.path).read_bytes()
    submission = interchange.parse_submission(raw)
    kg = KnowledgeGraph(_engine(args))
    r = kg.submit(submission, system=args.system, origin=args.origin)
    _emit(args, r, demo._summary(r))
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    print(json.dumps(interchange.json_schema(), ensure_ascii=False, indent=2))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    """Download Wikidata statements for companies given by corporate number."""
    from kge.sources import wikidata

    numbers = list(args.corporate_number)
    if args.from_db:
        e = _engine(args)
        numbers += [a.object_value for a in e.store.active(predicate="corporate_number")]
    Path(args.out).write_text(wikidata.fetch(numbers), encoding="utf-8")
    _emit(args, {"wrote": args.out}, f"wrote {args.out}")
    return 0


def cmd_candidates(args: argparse.Namespace) -> int:
    e = _engine(args)
    state = CandidateState(args.state) if args.state != "all" else None
    if args.json:
        _print_json(interchange.candidates(e.store, state.value if state else None))
        return 0
    for sc in e.store.candidates(state=state):
        rep = sc.report
        codes = ", ".join(rep.codes()) if rep else "unvalidated"
        eff = rep.effective_type.value if rep else "?"
        print(f"{sc.id} [{sc.state.value}] {' / '.join(sc.candidate.key()[:3])} ({eff}) {codes}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """No id: list knowledge by epistemic type. C...: a candidate. A...: an assertion."""
    from kge import views

    e = _engine(args)
    if args.id is None:
        return _show_knowledge(args, e)
    if args.id.startswith("C"):
        sc = e.store.get_candidate(args.id)
        if sc is None:
            return _not_found(args, f"unknown candidate {args.id}")
        if args.json:
            _print_json(sc.model_dump(mode="json"))
        else:
            print(views.candidate_card(e.store, sc))
    else:
        hist = e.store.history(args.id)
        if not hist:
            return _not_found(args, f"unknown assertion {args.id}")
        if args.json:
            origin = OriginResolver(e.store).of(hist[-1]).value
            _print_json([{**h.model_dump(mode="json"), "origin": origin} for h in hist])
        else:
            print(views.assertion_card(e.store, hist))
    return 0


def _show_knowledge(args: argparse.Namespace, e: Engine) -> int:
    from kge import views

    at = dt.datetime.fromisoformat(args.as_of) if args.as_of else None
    if args.all:
        if args.as_of_changeset is not None or at is not None:
            raise InputError("--all lists every version; it cannot be combined with --as-of*")
        rows = [h[-1] for h in map(e.store.history, e.store.assertion_ids()) if h]
    else:
        rows = e.store.snapshot(args.as_of_changeset, at, include_hypotheses=True)
    types = set(args.type or [])
    rows = [
        a
        for a in rows
        if (not types or a.epistemic_type.value in types)
        and (not args.subject or e.store.label(a.subject) == args.subject)
        and (not args.predicate or a.predicate == args.predicate)
    ]
    if args.json:
        doc = interchange.knowledge(e.store, args.as_of_changeset, at, include_hypotheses=True)
        if args.all:
            origins = OriginResolver(e.store)
            doc.assertions = [interchange._record(e.store, a, origins) for a in rows]
        else:
            keep = {a.id for a in rows}
            doc.assertions = [a for a in doc.assertions if a.id in keep]
        _print_json(doc)
        return 0
    print(views.knowledge_table(e.store, rows, with_status=args.all))
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """Decide pending candidates one at a time (human review)."""
    from kge import views

    e = _engine(args)
    session = views.ReviewSession(
        e,
        args.reviewer,
        read=lambda: sys.stdin.readline() or None,
        out=sys.stderr if args.json else sys.stdout,  # stdout carries only the JSON result
    )
    queue = views.review_queue(e.store, args.ids, args.llm_only)
    summary = session.run(queue)
    if args.json:
        _print_json(summary.to_dict())
    return 0


def cmd_accept(args: argparse.Namespace) -> int:
    e = _engine(args)
    results = e.accept(args.id, args.reviewer, args.reason, args.supersede or [])
    text = f"accepted {args.id}: changesets {[r.changeset for r in results]}"
    _emit(args, {"accepted": args.id, "commits": results}, text)
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    _engine(args).reject(args.id, args.reviewer, args.reason)
    _emit(args, {"rejected": args.id}, f"rejected {args.id}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    e = _engine(args)
    at = dt.datetime.fromisoformat(args.as_of) if args.as_of else None
    rows = [
        a
        for a in e.store.snapshot(args.as_of_changeset, at, include_hypotheses=args.hypotheses)
        if (not args.subject or e.store.label(a.subject) == args.subject)
        and (not args.predicate or a.predicate == args.predicate)
    ]
    if args.json:
        doc = interchange.knowledge(e.store, args.as_of_changeset, at, args.hypotheses)
        keep = {a.id for a in rows}
        doc.assertions = [a for a in doc.assertions if a.id in keep]
        _print_json(doc)
        return 0
    for a in rows:
        print(_fmt(e, a))
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    changesets = _engine(args).store.changesets()
    if args.json:
        _print_json(changesets)
        return 0
    for cs in changesets:
        ops = ", ".join(f"{o['op']}:{o['target']}" for o in cs.ops)
        print(f"#{cs.id} {cs.created_at.isoformat()} {cs.author}: {cs.message}\n    {ops}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    e = _engine(args)
    if args.json:
        _print_json(interchange.changes(e.store, args.base, args.target))
        return 0
    d = diff(e.store, args.base, args.target)
    for a in d.removed:
        print("- " + _fmt(e, a))
    for a in d.added:
        print("+ " + _fmt(e, a))
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    from kge import views

    e = _engine(args)
    if e.store.get_assertion(args.id) is None:
        return _not_found(args, f"unknown assertion {args.id}")
    rep = e.impact(args.id)
    tree = views.impact_tree(e.store, rep)
    if args.json:
        _print_json({**dataclasses.asdict(rep), "tree": tree.to_dict()})
        return 0
    if args.flat:
        for item in rep.dependents:
            a = e.store.get_assertion(item.assertion_id)
            assert a is not None
            print(f"depth {item.depth} via {item.via}: {_fmt(e, a)}")
        print("entities: " + ", ".join(f"{x}:{e.store.label(x)}" for x in rep.entities))
        return 0
    entities = [f"{x}:{e.store.label(x)}" for x in rep.entities]
    print(views.render_tree(tree, entities))
    return 0


def cmd_retract(args: argparse.Namespace) -> int:
    results = _engine(args).retract(args.id, args.reason, args.actor)
    text = f"retracted {results[0].retracted} in changeset {results[0].changeset}"
    _emit(args, {"commits": results}, text)
    return 0


def cmd_alias(args: argparse.Namespace) -> int:
    _engine(args).merge_alias(args.entity, args.alias, args.reviewer)
    data = {"entity": args.entity, "alias": args.alias}
    _emit(args, data, f"added alias {args.alias!r} to {args.entity}")
    return 0


def cmd_reason(args: argparse.Namespace) -> int:
    results = _engine(args).reasoner.run()
    text = f"{sum(len(r.created) for r in results)} inferences in {len(results)} changesets"
    _emit(args, {"commits": results}, text)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    e = _engine(args)
    if args.action == "verify":
        v = audit.verify(e.store.conn)
        _emit(args, v, f"{'OK' if v.ok else 'TAMPERED'}: {v.entries} entries, {v.message}")
        return 0 if v.ok else 1
    if args.json:
        _print_json(interchange.audit_log(e.store))
        return 0
    for entry in audit.entries(e.store.conn):
        print(json.dumps(entry, ensure_ascii=False))
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    reports = []
    if Path(args.db).exists():
        e = _engine(args, allow_ontology_change=True)  # a mismatch is reported, not fatal
        reports.append(("database " + args.db, qa.run(e.store, e.store.clock.now())))
    # Golden regression: rerun the reference scenario from scratch and compare.
    with tempfile.TemporaryDirectory() as tmp:
        ref = demo.run(str(Path(tmp) / "ref.db"), emit=lambda _: None)
        snap = qa.export_snapshot(ref.store)
        golden = Path(args.golden)
        if args.update_golden:
            golden.parent.mkdir(parents=True, exist_ok=True)
            golden.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", "utf-8")
            print(f"golden updated: {golden}")
        ref_report = qa.run(ref.store, ref.store.clock.now())
        ref_report.checks.append(qa.golden_check(snap, golden))
        reports.append(("reference scenario", ref_report))
        ref.store.close()
    ok = all(rep.ok for _, rep in reports)
    if args.json:
        _print_json({"ok": ok, "reports": [{"name": n, **vars(r)} for n, r in reports]})
        return 0 if ok else 1
    for name, rep in reports:
        print(f"## {name}")
        for c in rep.checks:
            print(f"  [{'OK' if c.ok else 'NG'}] {c.name} {c.detail}".rstrip())
        print("  metrics: " + json.dumps(rep.metrics, ensure_ascii=False))
    return 0 if ok else 1


def cmd_demo(args: argparse.Namespace) -> int:
    if args.db != ":memory:":
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        if Path(args.db).exists():
            Path(args.db).unlink()
    demo.run(args.db)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store = _engine(args).store
    if args.format == "json":
        text = interchange.knowledge(store, include_hypotheses=True).to_json()
    elif args.format == "snapshot":
        text = json.dumps(qa.export_snapshot(store), ensure_ascii=False, indent=2, default=str)
        text += "\n"
    else:
        text = to_turtle(store, base=args.base, include_history=not args.active_only)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        if not args.json:
            print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Write the static, read-only HTML report (no network, no scripts)."""
    from kge import report

    out = Path(args.out)
    report.check_output(out, args.db, args.force)  # before the database is even opened
    store = _engine(args).store
    at = dt.datetime.fromisoformat(args.as_of) if args.as_of else None
    page = report.render(store, args.as_of_changeset, at, title=args.title)
    report.write(page, out, args.db, args.force)
    _emit(args, {"wrote": str(out), "bytes": len(page.encode())}, f"wrote {out}")
    return 0


def cmd_ontology(args: argparse.Namespace) -> int:
    if args.action == "show":
        onto = Ontology.load(args.ontology)
        if args.json:
            _print_json({"ontology": onto, "rules": onto.all_rules()})
            return 0
        return _show_ontology(onto)
    e = _engine(args, allow_ontology_change=True)
    if args.action == "log":
        if args.json:
            pending = e.store.pending_ontology is not None
            _print_json({"versions": e.store.ontology_versions(), "pending_change": pending})
            return 0
        for v in e.store.ontology_versions():
            print(
                f"v{v.version}  after changeset {v.after_changeset}  {v.recorded_at.isoformat()}"
                f"  {v.actor}  {v.content_hash[:12]}  {v.reason}"
            )
        if e.store.pending_ontology is not None:
            print(f"pending: {args.ontology} differs from the ontology in effect")
        return 0
    if args.action == "diff":
        if len(args.versions) != 2:
            raise InputError("ontology diff needs two versions, e.g. 'kge ontology diff 1 2'")
        a, b = (e.store.ontology_version(v) for v in args.versions)
        changes = ontology_change.diff_ontologies(a, b)
        _emit(args, changes, "\n".join(str(c) for c in changes) if changes else None)
        return 0
    new = Ontology.load(args.ontology)
    if args.action == "plan":
        p = ontology_change.plan(e, new)
        if args.json:
            _print_json({"plan": p, "blocking": p.blocking(retract_invalid=False)})
            return 0
        _print_plan(e, p)
        return 0
    if not args.actor or not args.reason:
        raise InputError("ontology apply needs --actor and --reason")
    r = ontology_change.apply(e, new, args.actor, args.reason, args.retract_invalid)
    if args.json:
        _print_json(r)
        return 0
    _print_plan(e, r.plan)
    print(
        f"applied ontology v{r.version}: retracted {len(r.retracted)}, derived {len(r.derived)},"
        f" changesets {r.changesets}"
    )
    return 0


def _print_plan(e: Engine, p: ontology_change.OntologyPlan) -> None:
    if p.empty:
        print(f"no changes: v{e.store.ontology_versions()[-1].version} is up to date")
        return
    print(f"changes against v{p.from_version}:")
    for c in p.changes:
        print(f"  {c}")
    sections = [
        ("stated knowledge that no longer conforms", p.invalid),
        ("inferences to withdraw", p.stale_inferences),
        ("pending candidates whose validation changes", p.candidates),
    ]
    for title, findings in sections:
        if findings:
            print(f"{title}:")
            for f in findings:
                shown = f.assertion_id
                a = e.store.get_assertion(f.assertion_id)
                if a is not None:
                    shown = _fmt(e, a)
                print(f"  {shown} — {f.reason}")
    if p.retractions:
        print(f"retractions incl. cascade: {', '.join(r.assertion_id for r in p.retractions)}")
    if p.conflicts:
        print(f"cardinality conflicts to resolve by review: {', '.join(p.conflicts)}")
    if p.entity_conflicts:
        print(f"entities with disjoint types: {', '.join(p.entity_conflicts)}")
    for b in p.blocking(retract_invalid=False):
        print(f"note: {b}")


def _show_ontology(onto: Ontology) -> int:
    """Print the class hierarchy, predicates with their characteristics, and all rules."""

    def tree(parent: str | None, depth: int) -> None:
        for name, t in sorted(onto.entity_types.items()):
            if t.subclass_of == parent:
                extra = f"  ⊥ {', '.join(t.disjoint_with)}" if t.disjoint_with else ""
                print(f"  {'  ' * depth}{name}{extra}")
                tree(name, depth + 1)

    print("classes:")
    tree(None, 0)
    print("predicates:")
    for name, pd in sorted(onto.predicates.items()):
        traits = [
            label
            for label, on in [
                ("functional", pd.functional),
                (f"max {pd.max_cardinality}", pd.max_cardinality and not pd.functional),
                ("temporal", pd.temporal),
                ("symmetric", pd.symmetric),
                ("transitive", pd.transitive),
                (f"inverse of {pd.inverse_of}", pd.inverse_of),
                (f"sub-property of {pd.subproperty_of}", pd.subproperty_of),
            ]
            if on
        ]
        print(
            f"  {name}: {pd.domain} → {pd.range}" + (f"  [{', '.join(traits)}]" if traits else "")
        )
    print("rules:")
    for r in onto.all_rules():
        origin = f"axiom:{r.axiom}" if r.axiom else "hand-written"
        print(f"  {r.id} ({origin}): {' , '.join(r.if_)} ⇒ {r.then}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kge", description="Knowledge Graph Engineering PoC")
    p.add_argument("--db", default=os.environ.get("KGE_DB", "build/kge.db"))
    p.add_argument("--ontology", default=os.environ.get("KGE_ONTOLOGY", "ontology/base.yaml"))
    p.add_argument(
        "--json", action="store_true", help="print machine-readable JSON instead of text"
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("import", help="ingest a structured dataset (Wikidata JSON, 法人番号 CSV)")
    s.add_argument("dataset", choices=sorted(IMPORTERS))
    s.add_argument("path")
    s.add_argument("--uri", help="source identity for incremental re-imports")
    s.add_argument("--canonical-out", help="also write the canonical statements to this file")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser(
        "submit",
        help="stage statements from another system (interchange JSON; '-' reads stdin)",
    )
    s.add_argument("path")
    s.add_argument("--system", required=True, help="name of the submitting system")
    s.add_argument(
        "--origin",
        choices=["llm", "deterministic"],
        default="llm",
        help="llm (default): always needs human review; deterministic: rule/curated source",
    )
    s.set_defaults(func=cmd_submit)

    sub.add_parser("schema", help="print the JSON Schema of the interchange format").set_defaults(
        func=cmd_schema
    )

    s = sub.add_parser("fetch", help="download Wikidata statements (needs network access)")
    s.add_argument("dataset", choices=["wikidata"])
    s.add_argument("--corporate-number", action="append", default=[])
    s.add_argument("--from-db", action="store_true", help="every corporate number in the db")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_fetch)

    s = sub.add_parser("ingest", help="extract candidates from a document and validate them")
    s.add_argument("path")
    s.add_argument("--extractor", choices=["rule", "llm"], default="rule")
    s.add_argument(
        "--llm",
        choices=["replay", "claude"],
        default="replay",
        help="replay recorded responses (default) or call the Claude API",
    )
    s.add_argument("--model", default="claude-opus-5-5")
    s.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    s.add_argument(
        "--record",
        action="store_true",
        help="with --llm claude: save responses to --llm-fixtures for replay",
    )
    s.add_argument("--llm-fixtures", default="fixtures/llm")
    s.add_argument("--uri")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("candidates", help="list staged candidates")
    s.add_argument("--state", default="pending", choices=[*CandidateState, "all"])
    s.set_defaults(func=cmd_candidates)

    s = sub.add_parser(
        "show",
        help="list knowledge as fact / inference / hypothesis, or show one candidate (C...)"
        " or assertion (A...)",
    )
    s.add_argument("id", nargs="?", help="a candidate or assertion id; omit to list knowledge")
    s.add_argument(
        "--type",
        action="append",
        choices=[t.value for t in EpistemicType],
        help="only this epistemic type (repeatable)",
    )
    s.add_argument("--subject")
    s.add_argument("--predicate")
    s.add_argument("--as-of-changeset", type=int)
    s.add_argument("--as-of", help="ISO 8601 transaction time")
    s.add_argument(
        "--all", action="store_true", help="also retracted / superseded (latest version of each)"
    )
    s.set_defaults(func=cmd_show)

    s = sub.add_parser(
        "review",
        help="review pending candidates one at a time: accept, reject or skip (human only)",
    )
    s.add_argument("ids", nargs="*", help="candidates to review (default: every pending one)")
    s.add_argument("--reviewer", required=True, help="human:<name>")
    s.add_argument("--llm-only", action="store_true", help="only candidates extracted by an LLM")
    s.set_defaults(func=cmd_review)

    for name, func in (("accept", cmd_accept), ("reject", cmd_reject)):
        s = sub.add_parser(name, help=f"{name} a pending candidate (human review)")
        s.add_argument("id")
        s.add_argument("--reviewer", required=True, help="human:<name>")
        s.add_argument("--reason", required=True)
        if name == "accept":
            s.add_argument("--supersede", nargs="*", help="assertion ids this candidate replaces")
        s.set_defaults(func=func)

    s = sub.add_parser("query", help="list accepted knowledge")
    s.add_argument("--subject")
    s.add_argument("--predicate")
    s.add_argument("--hypotheses", action="store_true", help="include hypotheses")
    s.add_argument("--as-of-changeset", type=int)
    s.add_argument("--as-of", help="ISO 8601 transaction time")
    s.set_defaults(func=cmd_query)

    sub.add_parser("log", help="list changesets").set_defaults(func=cmd_log)

    s = sub.add_parser("diff", help="difference between two changesets")
    s.add_argument("base", type=int)
    s.add_argument("target", type=int)
    s.set_defaults(func=cmd_diff)

    s = sub.add_parser("impact", help="what depends on an assertion, as a tree")
    s.add_argument("id")
    s.add_argument("--flat", action="store_true", help="one line per dependent (old format)")
    s.set_defaults(func=cmd_impact)

    s = sub.add_parser("retract", help="retract an assertion and its dependent inferences")
    s.add_argument("id")
    s.add_argument("--actor", required=True)
    s.add_argument("--reason", required=True)
    s.set_defaults(func=cmd_retract)

    s = sub.add_parser("alias", help="record that a label is an alias of an entity")
    s.add_argument("entity")
    s.add_argument("alias")
    s.add_argument("--reviewer", required=True)
    s.set_defaults(func=cmd_alias)

    s = sub.add_parser(
        "ontology",
        help="show the ontology, or plan / apply / list / diff its versions",
        description="show: hierarchy, predicates and compiled rules of the ontology file."
        " plan: what applying the file would change. apply: make it the ontology in effect."
        " log: list versions. diff A B: compare two recorded versions.",
    )
    s.add_argument(
        "action", nargs="?", default="show", choices=["show", "plan", "apply", "log", "diff"]
    )
    s.add_argument("versions", nargs="*", type=int, help="diff: two version numbers")
    s.add_argument("--actor", help="apply: the human approving the change (human:<name>)")
    s.add_argument("--reason", help="apply: why the ontology changes")
    s.add_argument(
        "--retract-invalid",
        action="store_true",
        help="apply: retract stated knowledge that no longer conforms",
    )
    s.set_defaults(func=cmd_ontology)

    sub.add_parser("reason", help="run the reasoner to fixpoint").set_defaults(func=cmd_reason)

    s = sub.add_parser("audit", help="verify or print the audit log")
    s.add_argument("action", choices=["verify", "log"])
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("qa", help="quality checks, metrics and golden regression")
    s.add_argument("--golden", default="fixtures/golden/demo_snapshot.json")
    s.add_argument("--update-golden", action="store_true")
    s.set_defaults(func=cmd_qa)

    s = sub.add_parser("demo", help="run the reference scenario")
    s.add_argument("--db", default="build/demo.db")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("export", help="export knowledge as JSON or RDF Turtle (PROV-O)")
    s.add_argument(
        "--format",
        choices=["json", "turtle", "snapshot"],
        default="json",
        help="json: versioned interchange document (default); snapshot: id-free golden view",
    )
    s.add_argument("--base", default=DEFAULT_BASE, help="base IRI for turtle output")
    s.add_argument(
        "--active-only", action="store_true", help="turtle: omit retracted/superseded assertions"
    )
    s.add_argument("--out", help="write to a file instead of stdout")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser(
        "report",
        help="write a static, read-only HTML report (one self-contained file, works offline)",
    )
    s.add_argument("--out", default="build/report.html")
    s.add_argument("--title", default="KGE 知識レポート")
    s.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing file that is not an earlier report (never the database)",
    )
    s.add_argument("--as-of-changeset", type=int, help="show knowledge as of this changeset")
    s.add_argument("--as-of", help="show knowledge as of this ISO 8601 transaction time")
    s.set_defaults(func=cmd_report)
    for command in sub.choices.values():  # `kge query --json` works as well as `kge --json query`
        command.add_argument(
            "--json", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )
    return p


class InputError(Exception):
    """An input file could not be used; nothing was changed."""


def _not_found(args: argparse.Namespace, message: str) -> int:
    _error(args, "NotFound", message)
    return 1


def _error(args: argparse.Namespace, kind: str, message: str) -> None:
    if getattr(args, "json", False):
        err = {"error": {"type": kind, "message": message}}
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
    else:
        print(f"error: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (
        InputError,
        OutputRefused,
        interchange.InterchangeError,
        ReviewError,
        UnauthorizedCommit,
        OntologyMismatch,
        KeyError,
        ExtractionFailed,
        LLMReplayMissing,
        LLMError,
        OSError,  # unreadable files, unreachable endpoints
    ) as exc:
        _error(args, type(exc).__name__, str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
