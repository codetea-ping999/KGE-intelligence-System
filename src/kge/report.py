"""Static, read-only HTML report of a knowledge store (``kge report``).

One self-contained file: inline CSS, no scripts, no external resources, so it opens from
disk without network access. The same store state always gives the same bytes (no wall
clock time is written; the report is dated by the changeset it shows).

Layout, top to bottom:

1. summary: counts per epistemic type, pending review, quality checks;
2. quality: QA checks, schema issues, active conflicts, and the duplicates, conflicts and
   validation issues found on pending candidates;
3. confirmed knowledge, one section per epistemic type (fact / inference / hypothesis),
   each item with source, recorded time, validity period, confidence and approver;
4. staging: pending candidates, shown apart from confirmed knowledge and marked as not
   confirmed (LLM output stays here until a human accepts it);
5. change history (changesets).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import secrets
import stat
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from kge.lineage import LABEL as ORIGIN_LABEL
from kge.lineage import Origin, OriginResolver
from kge.models import (
    Assertion,
    CandidateState,
    EpistemicType,
    Severity,
    StagedCandidate,
    is_llm_actor,
)
from kge.qa import Check, cardinality_violations, checks, schema_problem, show_term
from kge.store import Store
from kge.views import TYPE_LABEL, TYPE_ORDER, period

TYPE_NOTE = {
    EpistemicType.FACT: "出典の記述で裏づけられた知識",
    EpistemicType.INFERENCE: (
        "推論ルールが確定知識から導いた知識。前提が取り消されると連鎖して取り消されます"
    ),
    EpistemicType.HYPOTHESIS: "検証されていない仮説。事実としては扱いません",
}
SEVERITY_LABEL = {
    Severity.INFO: "情報",
    Severity.WARNING: "警告",
    Severity.CONFLICT: "矛盾",
    Severity.ERROR: "エラー",
}


GENERATOR = '<meta name="generator" content="kge report">'
#: files SQLite keeps next to a database; none of them may be written over
DB_SIDE_FILES = ("", "-wal", "-shm", "-journal")


class OutputRefused(Exception):
    """The report was not written because that would overwrite something it must not."""


def _same(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def check_output(out: Path, db: str | None, force: bool = False) -> None:
    """Refuse an output path that is the knowledge store (or one of SQLite's side files)
    under any name -- relative path, symlink or hard link -- and refuse to overwrite an
    existing file that is not an earlier report unless ``force`` is given. The database
    is never overwritten, even with ``force``."""
    if db and db != ":memory:":
        target = out.resolve()
        # SQLite names its side files after the path it opened, but through a symlinked
        # database they land next to the real file: protect both spellings.
        bases = {db, str(Path(db).resolve())}
        for side in sorted({Path(b + suffix) for b in bases for suffix in DB_SIDE_FILES}):
            if target == side.resolve() or _same(out, side):
                raise OutputRefused(
                    f"refusing to write the report to {out}: it is the knowledge store"
                    f" {side} (choose another --out)"
                )
    if out.is_dir():
        raise OutputRefused(f"refusing to write the report to {out}: it is a directory")
    if out.exists() and not force:
        try:
            with out.open("rb") as f:
                earlier = GENERATOR.encode() in f.read(4096)
        except OSError:
            earlier = False
        if not earlier:
            raise OutputRefused(
                f"refusing to overwrite {out}: it is not an earlier kge report"
                " (use --force to overwrite it)"
            )


#: whether the platform can work relative to an open directory (POSIX); see write()
# (os.replace takes the same dir_fd arguments as os.rename but is not listed itself)
_DIR_FD = {os.open, os.stat, os.rename, os.unlink} <= os.supports_dir_fd


def _after_pin(dirfd: int) -> None:
    """Test seam: called right after the output directory is pinned."""


def _protected(db: str | None) -> tuple[set[tuple[int, int, str]], set[tuple[int, int]]]:
    """The knowledge store's files as (directory device, directory inode, name), which
    covers files that do not exist yet, and as (device, inode) of those that exist."""
    names: set[tuple[int, int, str]] = set()
    inodes: set[tuple[int, int]] = set()
    if not db or db == ":memory:":
        return names, inodes
    for base in {db, str(Path(db).resolve())}:
        for suffix in DB_SIDE_FILES:
            side = Path(base + suffix)
            try:
                d = os.stat(side.parent)
                names.add((d.st_dev, d.st_ino, side.name))
                st = os.stat(side)
                inodes.add((st.st_dev, st.st_ino))
            except OSError:
                pass
    return names, inodes


def _check_pinned(dirfd: int, name: str, out: Path, db: str | None, force: bool) -> None:
    """The checks of :func:`check_output`, made against the directory that is actually
    open, so swapping a directory on the path for a symlink afterwards changes nothing."""
    names, inodes = _protected(db)
    d = os.fstat(dirfd)
    if (d.st_dev, d.st_ino, name) in names:
        raise OutputRefused(f"refusing to write the report to {out}: it is the knowledge store")
    try:
        st = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (st.st_dev, st.st_ino) in inodes:
        raise OutputRefused(f"refusing to write the report to {out}: it is the knowledge store")
    if stat.S_ISDIR(st.st_mode):
        raise OutputRefused(f"refusing to write the report to {out}: it is a directory")
    if force:
        return  # only the directory entry is replaced; no existing file is written into
    earlier = False
    if stat.S_ISREG(st.st_mode):
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dirfd)
            with os.fdopen(fd, "rb") as f:
                earlier = GENERATOR.encode() in f.read(4096)
        except OSError:
            earlier = False
    if not earlier:
        raise OutputRefused(
            f"refusing to overwrite {out}: it is not an earlier kge report"
            " (use --force to overwrite it)"
        )


def write(page: str, out: Path, db: str | None, force: bool = False) -> None:
    """Write ``page`` to ``out`` without ever writing over the knowledge store.

    The output directory is opened once and everything after that -- the checks, creating
    the temporary file and renaming it over the target -- is done relative to that open
    directory, so replacing a directory on the path (e.g. with a symlink to the database's
    directory) between the checks and the write cannot redirect it. The rename only
    replaces a directory entry; it never writes into an existing file, so a hard link to
    the database elsewhere cannot be damaged either. A failure leaves no partial file."""
    check_output(out, db, force)  # path-based, for clear messages before any work
    if out.name in ("", ".", ".."):
        raise OutputRefused(f"refusing to write the report to {out}: not a file name")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not _DIR_FD:  # pragma: no cover - non-POSIX: path-based checks only
        _write_by_path(page, out)
        return
    dirfd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _after_pin(dirfd)
        _check_pinned(dirfd, out.name, out, db, force)
        tmp = f".kge-report-{secrets.token_hex(8)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        # owner-only, like tempfile.mkstemp: the report holds source quotes, unapproved
        # candidates and reviewer names, so it is not readable by others whatever the umask
        fd = os.open(tmp, flags, 0o600, dir_fd=dirfd)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(page)
            os.replace(tmp, out.name, src_dir_fd=dirfd, dst_dir_fd=dirfd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp, dir_fd=dirfd)
            raise
    finally:
        os.close(dirfd)


def _write_by_path(page: str, out: Path) -> None:  # pragma: no cover - non-POSIX
    fd, tmp = tempfile.mkstemp(prefix=".kge-report-", suffix=".tmp", dir=out.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(page)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _e(s: object) -> str:
    return escape(str(s), quote=True)


def _t(d: dt.datetime) -> str:
    return d.isoformat(timespec="seconds")


@dataclass
class ReportData:
    """Everything the report shows, gathered from the store in one place."""

    store: Store
    knowledge: list[Assertion]
    as_of_changeset: int | None
    as_of: dt.datetime | None
    pending: list[StagedCandidate]
    candidate_counts: dict[str, int]
    qa_checks: list[Check]
    schema_issues: list[tuple[Assertion, str]]
    conflicts: list[Assertion]

    @classmethod
    def collect(
        cls, store: Store, as_of_changeset: int | None = None, as_of: dt.datetime | None = None
    ) -> ReportData:
        active = store.active(include_hypotheses=True)
        schema = [(a, p) for a in active if (p := schema_problem(store, store.ontology, a))]
        conflict_ids = set(cardinality_violations(store.ontology, active))
        return cls(
            store=store,
            knowledge=store.snapshot(as_of_changeset, as_of, include_hypotheses=True),
            as_of_changeset=as_of_changeset,
            as_of=as_of,
            pending=store.candidates(state=CandidateState.PENDING),
            candidate_counts={s.value: len(store.candidates(state=s)) for s in CandidateState},
            qa_checks=checks(store),
            schema_issues=schema,
            conflicts=[a for a in active if a.id in conflict_ids],
        )


# ---------------------------------------------------------------- pieces


def _statement(store: Store, a: Assertion) -> str:
    return (
        f'<span class="s">{_e(store.label(a.subject))}</span>'
        f' <span class="p">{_e(a.predicate)}</span>'
        f' <span class="o">{_e(show_term(store, a))}</span>'
    )


def _ref(aid: str) -> str:
    return f'<a href="#{_e(aid)}"><code>{_e(aid)}</code></a>'


def _badge(text: str, kind: str) -> str:
    return f'<span class="badge {kind}">{_e(text)}</span>'


def _approval(a: Assertion, origin: Origin) -> str:
    if origin is Origin.LLM_APPROVED:
        return (
            _badge(ORIGIN_LABEL[origin], "llm")
            + f" <code>{_e(a.extracted_by)}</code><br>人手承認: <code>{_e(a.approved_by)}</code>"
        )
    lineage = ""
    if origin is Origin.LLM_LINEAGE:
        lineage = _badge(ORIGIN_LABEL[origin], "llm-lineage") + "<br>"
    elif origin is Origin.HUMAN:
        lineage = _badge(ORIGIN_LABEL[origin], "human") + "<br>"
    return (
        f"{lineage}抽出: <code>{_e(a.extracted_by)}</code><br>"
        f"承認: <code>{_e(a.approved_by)}</code>"
    )


def _source(store: Store, a: Assertion) -> str:
    if a.justification is not None:
        j = a.justification
        premises = ", ".join(_ref(p) for p in j.premise_ids)
        return f"ルール <code>{_e(j.rule_id)}</code><br>前提: {premises}"
    items = []
    for ev in a.evidence:
        src = store.get_source(ev.source_id, ev.source_version)
        name = f"{ev.source_id} v{ev.source_version}"
        where = f' <span class="muted">{_e(src.title)} ({_e(src.uri)})</span>' if src else ""
        loc = f' <span class="muted">{_e(ev.locator)}</span>' if ev.locator else ""
        items.append(
            f"<li><code>{_e(name)}</code>{where}<blockquote>{_e(ev.quote)}</blockquote>{loc}</li>"
        )
    return f'<ul class="ev">{"".join(items)}</ul>' if items else "—"


def _confidence(value: float, method: str | None = None) -> str:
    pct = max(0.0, min(1.0, value)) * 100
    title = f' title="{_e(method)}"' if method else ""
    return (
        f'<span class="conf"{title}>{value:.4g}'
        f'<span class="bar"><span style="width:{pct:.0f}%"></span></span></span>'
    )


def _table(headers: Sequence[str], rows: Iterable[str]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join(rows)
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


# ---------------------------------------------------------------- sections


def _summary(d: ReportData) -> str:
    by_type = {et: sum(a.epistemic_type is et for a in d.knowledge) for et in TYPE_ORDER}
    failed = [c for c in d.qa_checks if not c.ok]
    tiles = [
        f'<a class="tile {et.value}" href="#{et.value}"><b>{by_type[et]}</b>'
        f"{_e(TYPE_LABEL[et])} <small>{et.value}</small></a>"
        for et in TYPE_ORDER
    ]
    tiles.append(
        f'<a class="tile pending" href="#staging"><b>{len(d.pending)}</b>'
        "レビュー待ち <small>未確定</small></a>"
    )
    qa_kind = "ng" if failed else "ok"
    tiles.append(
        f'<a class="tile {qa_kind}" href="#quality"><b>{len(failed)}</b>'
        f"品質チェック NG <small>{len(d.qa_checks)} 項目中</small></a>"
    )
    return f'<section class="tiles">{"".join(tiles)}</section>'


def _quality(d: ReportData) -> str:
    store = d.store
    rows = [
        f"<tr><td>{_badge('OK', 'ok') if c.ok else _badge('NG', 'ng')}</td>"
        f"<td><code>{_e(c.name)}</code></td><td>{_e(c.detail) or '—'}</td></tr>"
        for c in d.qa_checks
    ]
    parts = ["<h3>品質チェック</h3>", _table(["結果", "チェック", "詳細"], rows)]

    parts.append("<h3>スキーマ違反（確定知識）</h3>")
    if d.schema_issues:
        parts.append(
            _table(
                ["ID", "知識", "問題"],
                (
                    f"<tr><td>{_ref(a.id)}</td><td>{_statement(store, a)}</td>"
                    f"<td>{_e(problem)}</td></tr>"
                    for a, problem in d.schema_issues
                ),
            )
        )
    else:
        parts.append('<p class="none">なし</p>')

    parts.append("<h3>矛盾（確定知識どうし、同時期に許される値の数を超えるもの）</h3>")
    if d.conflicts:
        parts.append(
            _table(
                ["ID", "知識", "有効期間"],
                (
                    f"<tr><td>{_ref(a.id)}</td><td>{_statement(store, a)}</td>"
                    f"<td>{_e(period(a.valid_from, a.valid_to))}</td></tr>"
                    for a in d.conflicts
                ),
            )
        )
    else:
        parts.append('<p class="none">なし</p>')

    rows = []
    for sc in d.pending:
        cid = f'<a href="#{_e(sc.id)}"><code>{_e(sc.id)}</code></a>'
        if sc.report is None:
            rows.append(
                f"<tr><td>{cid}</td><td>{_badge('未検証', 'warn')}</td><td>—</td><td>—</td></tr>"
            )
            continue
        for i in sc.report.issues:
            rows.append(
                f"<tr><td>{cid}</td><td>{_issue_kind(i.code, Severity(i.severity))}"
                f" <code>{_e(i.code)}</code></td><td>{_e(i.message)}</td>"
                f"<td>{', '.join(_ref(r) for r in i.related) or '—'}</td></tr>"
            )
    parts.append("<h3>レビュー待ち候補の検証結果（重複・矛盾・その他）</h3>")
    parts.append(
        _table(["候補", "種類", "内容", "関連"], rows) if rows else '<p class="none">なし</p>'
    )
    return _section("quality", "品質と検証", "".join(parts))


def _issue_kind(code: str, sev: Severity) -> str:
    if code.startswith("DUPLICATE"):
        return _badge("重複", "dup")
    if code.startswith("CONFLICT"):
        return _badge("矛盾", "ng")
    if code.startswith("SCHEMA") or code.startswith("TYPE_"):
        return _badge("スキーマ", "ng" if sev >= Severity.CONFLICT else "warn")
    kind = {Severity.INFO: "info", Severity.WARNING: "warn"}.get(sev, "ng")
    return _badge(SEVERITY_LABEL[sev], kind)


def _knowledge(d: ReportData) -> str:
    store = d.store
    origins = OriginResolver(store)
    out = []
    if d.as_of_changeset is not None:
        out.append(f'<p class="note">チェンジセット #{d.as_of_changeset} 時点の知識です。</p>')
    elif d.as_of is not None:
        out.append(f'<p class="note">{_e(_t(d.as_of))} 時点の知識です。</p>')
    for et in TYPE_ORDER:
        group = [a for a in d.knowledge if a.epistemic_type is et]
        rows = []
        for a in group:
            deps = store.dependents(a.id)
            dep = (
                f'<br><span class="muted">依存する推論: {", ".join(_ref(x) for x in deps)}</span>'
                if deps
                else ""
            )
            rows.append(
                f'<tr id="{_e(a.id)}" class="{et.value}">'
                f"<td><code>{_e(a.id)}</code><br>{_badge(TYPE_LABEL[et], et.value)}</td>"
                f"<td>{_statement(store, a)}{dep}</td>"
                f"<td>{_confidence(a.confidence, a.confidence_method)}</td>"
                f"<td>{_e(period(a.valid_from, a.valid_to))}</td>"
                f"<td>{_e(_t(a.recorded_at))}<br>"
                f'<span class="muted">チェンジセット #{a.changeset}</span></td>'
                f"<td>{_source(store, a)}</td>"
                f"<td>{_approval(a, origins.of(a))}</td></tr>"
            )
        body = (
            _table(["ID", "知識", "信頼度", "有効期間", "記録時刻", "出典", "抽出・承認"], rows)
            if rows
            else '<p class="none">なし</p>'
        )
        out.append(
            f'<section id="{et.value}" class="kind {et.value}">'
            f"<h3>{_badge(TYPE_LABEL[et], et.value)} {_e(TYPE_LABEL[et])}（{et.value}）"
            f' {len(group)} 件</h3><p class="muted">{_e(TYPE_NOTE[et])}</p>{body}</section>'
        )
    return _section("knowledge", "確定知識", "".join(out))


def _staging(d: ReportData) -> str:
    store = d.store
    counts = "、".join(f"{_e(k)} {v}" for k, v in d.candidate_counts.items())
    intro = (
        '<p class="warnbox">ここにあるのは<strong>未確定の候補</strong>です。'
        "確定知識には含まれません。LLM が抽出した候補は、人（<code>human:</code>）が"
        "<code>kge review</code> / <code>kge accept</code> で承認するまで確定しません。</p>"
        f'<p class="muted">候補の状態: {counts}</p>'
    )
    rows = []
    for sc in d.pending:
        c, rep = sc.candidate, sc.report
        obj = c.object.label if c.object.kind == "entity" else c.object.value
        stated = _badge(TYPE_LABEL[c.epistemic_type], c.epistemic_type.value)
        if rep and rep.effective_type is not c.epistemic_type:
            stated += (
                f" → 確定時は {_badge(TYPE_LABEL[rep.effective_type], rep.effective_type.value)}"
            )
        conf = _confidence(c.confidence, c.confidence_method)
        if rep and rep.effective_confidence != c.confidence:
            conf += f" → {rep.effective_confidence:.4g}"
        src = store.get_source(sc.source_id, sc.source_version or 0) if sc.source_id else None
        where = f"<code>{_e(sc.source_id)} v{sc.source_version}</code>" if sc.source_id else "—"
        if src:
            where += f' <span class="muted">{_e(src.title)} ({_e(src.uri)})</span>'
        quotes = "".join(f"<blockquote>{_e(ev.quote)}</blockquote>" for ev in c.evidence)
        origin = _badge("LLM抽出", "llm") if is_llm_actor(c.extracted_by) else ""
        codes = ", ".join(rep.codes()) if rep else "未検証"
        rows.append(
            f'<tr id="{_e(sc.id)}" class="pending">'
            f"<td><code>{_e(sc.id)}</code><br>{_badge('未確定', 'pending')}</td>"
            f'<td><span class="s">{_e(c.subject.label)}</span> <span class="p">{_e(c.predicate)}'
            f'</span> <span class="o">{_e(obj)}</span></td>'
            f"<td>{stated}</td><td>{conf}</td>"
            f"<td>{_e(period(c.valid_from, c.valid_to))}</td>"
            f"<td>{_e(_t(sc.created_at))}</td>"
            f"<td>{where}{quotes or '<br>引用なし'}</td>"
            f"<td>{origin} <code>{_e(c.extracted_by)}</code></td>"
            f"<td>{_e(codes) or '指摘なし'}</td></tr>"
        )
    body = (
        _table(
            ["候補", "主張", "種別", "信頼度", "有効期間", "記録時刻", "出典", "抽出", "検証"],
            rows,
        )
        if rows
        else '<p class="none">レビュー待ちの候補はありません</p>'
    )
    return _section("staging", "レビュー待ち（未確定）", intro + body)


def _history(d: ReportData) -> str:
    rows = []
    for cs in reversed(d.store.changesets()):
        ops: dict[str, int] = {}
        for o in cs.ops:
            ops[o["op"]] = ops.get(o["op"], 0) + 1
        summary = ", ".join(f"{k} {v}" for k, v in ops.items())
        rows.append(
            f"<tr><td>#{cs.id}</td><td>{_e(_t(cs.created_at))}</td>"
            f"<td><code>{_e(cs.author)}</code></td><td>{_e(cs.message)}</td>"
            f"<td>{_e(summary)}</td></tr>"
        )
    body = (
        _table(["#", "時刻", "作成者", "内容", "操作"], rows)
        if rows
        else '<p class="none">チェンジセットはありません</p>'
    )
    return _section("history", "変更履歴", body)


def _section(ident: str, title: str, body: str) -> str:
    return f'<section id="{ident}"><h2>{_e(title)}</h2>{body}</section>'


# ---------------------------------------------------------------- page


def render(
    store: Store,
    as_of_changeset: int | None = None,
    as_of: dt.datetime | None = None,
    title: str = "KGE 知識レポート",
) -> str:
    """The whole report as one HTML document."""
    d = ReportData.collect(store, as_of_changeset, as_of)
    head = store.head()
    cs = store.changesets()
    when = _t(cs[-1].created_at) if cs else "—"
    versions = store.ontology_versions()
    onto = f"v{versions[-1].version}" if versions else "未記録"
    meta = (
        f"チェンジセット #{head}（{_e(when)}）時点 ・ オントロジー {_e(onto)}"
        f" ・ 確定知識 {len(d.knowledge)} 件 ・ 候補 {sum(d.candidate_counts.values())} 件"
    )
    nav = "".join(
        f'<a href="#{i}">{_e(t)}</a>'
        for i, t in [
            ("quality", "品質と検証"),
            ("fact", "事実"),
            ("inference", "推論"),
            ("hypothesis", "仮説"),
            ("staging", "レビュー待ち"),
            ("history", "変更履歴"),
        ]
    )
    body = "".join(
        [
            f'<header><h1>{_e(title)}</h1><p class="muted">{meta}</p><nav>{nav}</nav></header>',
            "<main>",
            _summary(d),
            _quality(d),
            _knowledge(d),
            _staging(d),
            _history(d),
            "</main>",
            '<footer class="muted">kge report が生成した読み取り専用の静的レポートです。'
            "変更は CLI（<code>kge review</code> など）で行います。</footer>",
        ]
    )
    return (
        "<!doctype html>\n"
        f'<html lang="ja"><head><meta charset="utf-8">{GENERATOR}'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(title)}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>\n"
    )


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6b66;--line:#e2e1dc;--card:#fff;
--fact:#1f6f4a;--fact-bg:#e6f3ec;--inference:#2a5ea8;--inference-bg:#e7eef9;
--hypothesis:#8a5a00;--hypothesis-bg:#fbf1dc;--pending:#6b4fa0;--pending-bg:#efeaf8;
--ng:#b3261e;--ng-bg:#fbe9e7;--ok:#1f6f4a;--ok-bg:#e6f3ec;--warn:#8a5a00;--warn-bg:#fbf1dc;
--llm:#7a3e9d;--llm-bg:#f3e8fa}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--muted:#a3a29b;
--line:#33332f;--card:#1e1e1c;--fact:#7fd1a6;--fact-bg:#1c3328;--inference:#8db6f0;
--inference-bg:#1c2a40;--hypothesis:#f0c26a;--hypothesis-bg:#3a2e14;--pending:#bda6ea;
--pending-bg:#2c2540;--ng:#f2a49c;--ng-bg:#3d1f1c;--ok:#7fd1a6;--ok-bg:#1c3328;
--warn:#f0c26a;--warn-bg:#3a2e14;--llm:#d3a6ef;--llm-bg:#33213f}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 system-ui,-apple-system,
"Hiragino Sans","Noto Sans JP",sans-serif}
header,main,footer{max-width:1200px;margin:0 auto;padding:16px}
h1{margin:8px 0 4px;font-size:22px}h2{margin:32px 0 8px;font-size:18px;
border-bottom:1px solid var(--line);padding-bottom:4px}h3{margin:20px 0 6px;font-size:15px}
nav{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px}nav a,a{color:inherit}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
.muted{color:var(--muted)}.none{color:var(--muted);font-style:italic}
.note,.warnbox{padding:8px 12px;border-radius:6px;background:var(--card);
border:1px solid var(--line)}.warnbox{border-left:4px solid var(--pending)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile{display:block;padding:10px 12px;border-radius:8px;text-decoration:none;
border:1px solid var(--line);border-left-width:5px;background:var(--card)}
.tile b{display:block;font-size:24px}.tile small{color:var(--muted)}
.tile.fact{border-left-color:var(--fact)}.tile.inference{border-left-color:var(--inference)}
.tile.hypothesis{border-left-color:var(--hypothesis)}.tile.pending{border-left-color:var(--pending)}
.tile.ok{border-left-color:var(--ok)}.tile.ng{border-left-color:var(--ng)}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--card)}
table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;text-align:left;
vertical-align:top;border-bottom:1px solid var(--line)}th{font-weight:600;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}tr:target{outline:2px solid var(--inference)}
section.kind{border-left:5px solid var(--line);padding-left:12px;margin-top:16px}
section.kind.fact{border-color:var(--fact)}section.kind.inference{border-color:var(--inference)}
section.kind.hypothesis{border-color:var(--hypothesis)}
section.kind.hypothesis tbody{font-style:italic}
tr.pending td:first-child{border-left:3px dashed var(--pending)}
.badge{display:inline-block;padding:0 6px;border-radius:4px;font-size:12px;font-weight:600;
white-space:nowrap}
.badge.fact{color:var(--fact);background:var(--fact-bg)}
.badge.inference{color:var(--inference);background:var(--inference-bg)}
.badge.hypothesis{color:var(--hypothesis);background:var(--hypothesis-bg)}
.badge.pending{color:var(--pending);background:var(--pending-bg)}
.badge.ok{color:var(--ok);background:var(--ok-bg)}
.badge.ng,.badge.dup{color:var(--ng);background:var(--ng-bg)}
.badge.warn,.badge.info{color:var(--warn);background:var(--warn-bg)}
.badge.llm{color:var(--llm);background:var(--llm-bg)}
.badge.llm-lineage{color:var(--llm);border:1px dashed var(--llm)}
.badge.human{color:var(--muted);border:1px solid var(--line)}
.p{color:var(--muted)}.p::before{content:"—"}.p::after{content:"→"}
.conf{white-space:nowrap}.bar{display:inline-block;width:48px;height:6px;margin-left:6px;
border-radius:3px;background:var(--line);vertical-align:middle}
.bar span{display:block;height:100%;border-radius:3px;background:var(--muted)}
ul.ev{margin:0;padding-left:16px}blockquote{margin:2px 0;padding-left:8px;
border-left:2px solid var(--line);color:var(--muted)}
footer{margin-top:24px;border-top:1px solid var(--line)}
""".replace("\n", "")
