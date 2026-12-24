"""Export the knowledge store as RDF (Turtle) using PROV-O for provenance.

Each assertion is reified as an ``rdf:Statement`` that is also a ``prov:Entity``, so its
type (fact / inference / hypothesis), confidence, validity period, sources, premises and
approval stay attached to it. Accepted facts and inferences are additionally asserted as
plain triples, so ordinary SPARQL over the graph sees only confirmed knowledge.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

from kge.lineage import OriginResolver
from kge.models import Assertion, EpistemicType, Status
from kge.store import Store

DEFAULT_BASE = "https://example.org/kge/"

_PREFIXES = """\
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""

_SAFE_LOCAL = re.compile(r"[^A-Za-z0-9_-]")


def _lit(value: str, lang: str | None = None) -> str:
    esc = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{esc}"@{lang}' if lang else f'"{esc}"'


def _typed(value: str, datatype: str) -> str:
    return f"{_lit(value)}^^{datatype}"


def _dt(value: dt.datetime) -> str:
    return _typed(value.isoformat(), "xsd:dateTime")


def _local(name: str) -> str:
    """Percent-encode everything outside [A-Za-z0-9_-] (Turtle allows %XX in local names), so
    distinct identifiers never collapse onto one IRI."""
    return _SAFE_LOCAL.sub(lambda m: "".join(f"%{b:02X}" for b in m[0].encode()), name)


def _decimal(value: float) -> str:
    """xsd:decimal has no exponent form, so 1e-07 must be written 0.0000001."""
    return f"{Decimal(repr(value)):f}"


class _Writer:
    def __init__(self) -> None:
        self.blocks: list[str] = []

    def node(self, subject: str, pairs: list[tuple[str, str]]) -> None:
        body = " ;\n    ".join(f"{p} {o}" for p, o in pairs)
        self.blocks.append(f"{subject}\n    {body} .")


def to_turtle(store: Store, base: str = DEFAULT_BASE, include_history: bool = True) -> str:
    """Serialize entities, sources, changesets and assertions as Turtle.

    With ``include_history`` the current version of every assertion is exported, including
    retracted and superseded ones (with ``prov:invalidatedAtTime``); otherwise only accepted
    knowledge is.
    """
    w = _Writer()
    header = (
        _PREFIXES
        + f"@prefix kge: <{base}> .\n"
        + f"@prefix kgo: <{base}ontology/> .\n"
        + f"@prefix kgs: <{base}schema#> .\n"
    )

    # schema: the ontology as OWL 2 (classes, hierarchy, property characteristics)
    onto = store.ontology
    versions = store.ontology_versions()
    current = versions[-1]
    ont_pairs = [
        ("a", "owl:Ontology"),
        ("rdfs:label", _lit("KGE ontology")),
        ("owl:versionInfo", _lit(f"v{current.version}")),
        ("owl:versionIRI", f"<{base}ontology/v{current.version}>"),
    ]
    if current.version > 1:
        ont_pairs.append(("owl:priorVersion", f"<{base}ontology/v{current.version - 1}>"))
    w.node(f"<{base}ontology>", ont_pairs)
    for v in versions:  # each version is itself a provenance entity
        pairs = [
            ("a", "prov:Entity"),
            ("kgs:contentHash", _lit(v.content_hash)),
            ("prov:generatedAtTime", _dt(v.recorded_at)),
            ("prov:wasAttributedTo", f"kge:agent_{_local(v.actor)}"),
            ("rdfs:comment", _lit(v.reason)),
        ]
        if v.version > 1:
            pairs.append(("prov:wasRevisionOf", f"<{base}ontology/v{v.version - 1}>"))
        w.node(f"<{base}ontology/v{v.version}>", pairs)
    for name, t in sorted(onto.entity_types.items()):
        pairs = [("a", "owl:Class"), ("rdfs:label", _lit(name))]
        if t.subclass_of:
            pairs.append(("rdfs:subClassOf", f"kgo:{t.subclass_of}"))
        pairs += [("owl:disjointWith", f"kgo:{other}") for other in t.disjoint_with]
        if t.description:
            pairs.append(("rdfs:comment", _lit(t.description, "ja")))
        w.node(f"kgo:{name}", pairs)
    for name, p in sorted(onto.predicates.items()):
        kinds = ["owl:DatatypeProperty" if p.literal_range else "owl:ObjectProperty"]
        # the plain triples of a temporal predicate flatten time away, so OWL characteristics
        # that combine triples (one value only, chaining) would hold across periods; they are
        # stated per point in time with kgs: terms instead
        timeless: list[tuple[str, str]] = []
        if p.functional:
            if p.temporal:
                timeless.append(("kgs:functionalAtEachTime", _typed("true", "xsd:boolean")))
            else:
                kinds.append("owl:FunctionalProperty")
        if p.symmetric:
            kinds.append("owl:SymmetricProperty")
        if p.transitive:
            if p.temporal:
                timeless.append(("kgs:transitiveAtEachTime", _typed("true", "xsd:boolean")))
            else:
                kinds.append("owl:TransitiveProperty")
        rng = p.range if p.literal_range else f"kgo:{p.range}"
        pairs = [
            ("a", ", ".join(kinds)),
            ("rdfs:label", _lit(name)),
            ("rdfs:domain", f"kgo:{p.domain}"),
            ("rdfs:range", rng),
        ]
        if p.subproperty_of:
            pairs.append(("rdfs:subPropertyOf", f"kgo:{p.subproperty_of}"))
        if p.inverse_of:
            pairs.append(("owl:inverseOf", f"kgo:{p.inverse_of}"))
        if p.max_cardinality is not None and not p.functional:
            pairs.append(
                ("kgs:maxCardinality", _typed(str(p.max_cardinality), "xsd:nonNegativeInteger"))
            )
        pairs.append(("kgs:temporal", _typed(str(p.temporal).lower(), "xsd:boolean")))
        pairs += timeless
        if p.description:
            pairs.append(("rdfs:comment", _lit(p.description, "ja")))
        w.node(f"kgo:{name}", pairs)
    for rule in onto.all_rules():
        w.node(
            f"kge:rule_{_local(rule.id)}",
            [
                ("a", "prov:Plan"),
                ("rdfs:label", _lit(rule.id)),
                ("kgs:if", _lit(" . ".join(rule.if_))),
                ("kgs:then", _lit(rule.then)),
                *([("kgs:axiom", _lit(rule.axiom))] if rule.axiom else []),
            ],
        )

    for e in store.entities():
        pairs = [("a", ", ".join(f"kgo:{t}" for t in e.types)), ("rdfs:label", _lit(e.label))]
        pairs += [("skos:altLabel", _lit(a)) for a in e.aliases]
        w.node(f"kge:{e.id}", pairs)

    for sid, version in store.conn.execute(
        "SELECT id, version FROM sources ORDER BY id, version"
    ).fetchall():
        src = store.get_source(sid, version)
        assert src is not None
        pairs = [
            ("a", "prov:Entity"),
            ("dcterms:title", _lit(src.title)),
            ("prov:atLocation", _lit(src.uri)),
            ("kgs:sourceKind", _lit(src.kind.value)),
            ("kgs:contentHash", _lit(src.content_hash)),
            ("prov:generatedAtTime", _dt(src.retrieved_at)),
        ]
        if version > 1:
            pairs.append(("prov:wasRevisionOf", f"kge:{sid}_v{version - 1}"))
        w.node(f"kge:{sid}_v{version}", pairs)

    agents: set[str] = {v.actor for v in versions}
    for cs in store.changesets():
        agents.add(cs.author)
        pairs = [
            ("a", "prov:Activity"),
            ("rdfs:label", _lit(cs.message)),
            ("prov:startedAtTime", _dt(cs.created_at)),
            ("prov:wasAssociatedWith", f"kge:agent_{_local(cs.author)}"),
        ]
        if cs.parent_id:
            pairs.append(("prov:wasInformedBy", f"kge:changeset_{cs.parent_id}"))
        w.node(f"kge:changeset_{cs.id}", pairs)

    if include_history:
        rows = store.conn.execute(
            "SELECT id FROM assertion_versions WHERE cs_to IS NULL ORDER BY id"
        ).fetchall()
        assertions = [a for (aid,) in rows if (a := store.get_assertion(aid)) is not None]
    else:
        assertions = store.active(include_hypotheses=True)

    origins = OriginResolver(store)
    for a in assertions:
        agents.update({a.extracted_by, a.approved_by})
        pairs = _assertion_pairs(a, store.history(a.id))
        # LLM-derived knowledge stays recognisable even to readers of the RDF alone
        pairs.append(("kgs:origin", _lit(origins.of(a).value)))
        w.node(f"kge:{a.id}", pairs)
        for i, ev in enumerate(a.evidence, start=1):
            # one node per evidence record keeps each quote with the source it came from
            ev_pairs = [
                ("a", "kgs:Evidence"),
                ("prov:wasDerivedFrom", f"kge:{ev.source_id}_v{ev.source_version}"),
                ("kgs:quote", _lit(ev.quote)),
            ]
            if ev.locator:
                ev_pairs.append(("kgs:locator", _lit(ev.locator)))
            w.node(f"kge:{a.id}_ev{i}", ev_pairs)
        if a.status is Status.ACCEPTED and a.epistemic_type is not EpistemicType.HYPOTHESIS:
            w.blocks.append(f"kge:{a.subject} kgo:{a.predicate} {_object(a)} .")

    for agent in sorted(agents):
        kind = "prov:Person" if agent.startswith("human:") else "prov:SoftwareAgent"
        w.node(f"kge:agent_{_local(agent)}", [("a", kind), ("rdfs:label", _lit(agent))])

    return header + "\n" + "\n\n".join(w.blocks) + "\n"


def _object(a: Assertion) -> str:
    if a.object_kind == "entity":
        return f"kge:{a.object_value}"
    return _typed(a.object_value, a.object_datatype or "xsd:string")


def _assertion_pairs(a: Assertion, history: list[Assertion]) -> list[tuple[str, str]]:
    """`a` is the current version; `history` all versions, oldest first."""
    first = history[0]
    kind = {
        EpistemicType.FACT: "kgs:Fact",
        EpistemicType.INFERENCE: "kgs:Inference",
        EpistemicType.HYPOTHESIS: "kgs:Hypothesis",
    }[a.epistemic_type]
    pairs = [
        ("a", f"rdf:Statement, prov:Entity, {kind}"),
        ("rdf:subject", f"kge:{a.subject}"),
        ("rdf:predicate", f"kgo:{a.predicate}"),
        ("rdf:object", _object(a)),
        ("kgs:status", _lit(a.status.value)),
        ("kgs:confidence", _typed(_decimal(a.confidence), "xsd:decimal")),
        ("kgs:confidenceMethod", _lit(a.confidence_method)),
        ("prov:generatedAtTime", _dt(a.recorded_at)),
        ("prov:wasGeneratedBy", f"kge:changeset_{first.changeset}"),
        ("prov:wasAttributedTo", f"kge:agent_{_local(a.extracted_by)}"),
        ("kgs:approvedBy", f"kge:agent_{_local(a.approved_by)}"),
    ]
    if a.valid_from:
        pairs.append(("kgs:validFrom", _typed(a.valid_from.isoformat(), "xsd:date")))
    if a.valid_to:
        pairs.append(("kgs:validTo", _typed(a.valid_to.isoformat(), "xsd:date")))
    if a.status is not Status.ACCEPTED and len(history) > 1:
        closed = history[-2].superseded_at
        assert closed is not None
        pairs.append(("prov:invalidatedAtTime", _dt(closed)))
        pairs.append(("prov:wasInvalidatedBy", f"kge:changeset_{a.changeset}"))
    for i, ev in enumerate(a.evidence, start=1):
        pairs.append(("prov:wasDerivedFrom", f"kge:{ev.source_id}_v{ev.source_version}"))
        pairs.append(("kgs:evidence", f"kge:{a.id}_ev{i}"))
    if a.justification:
        pairs.append(("kgs:rule", f"kge:rule_{_local(a.justification.rule_id)}"))
        for pid in a.justification.premise_ids:
            pairs.append(("prov:wasDerivedFrom", f"kge:{pid}"))
    return pairs
