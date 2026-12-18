"""Folio-style presentation helpers: manuscript sheet (HTML), citation styles, BibTeX and LaTeX export.

Pure functions (no Streamlit), so they are easy to test.
"""
import html
import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import markdown

STYLES = ["APA 7th", "IEEE", "Chicago"]
BST = {"APA 7th": "apalike", "IEEE": "IEEEtran", "Chicago": "chicago"}
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
NO_ABSTRACT = "(no abstract in the record)"
Section = Tuple[str, str]  # (title, markdown)


def esc(s) -> str:
    return html.escape(str(s or ""), quote=True)


def nums_in(text: str) -> List[int]:
    return [int(n) for g in CITE_RE.findall(text) for n in re.split(r"\s*,\s*", g)]


def domain(url: str) -> str:
    return urlparse(url).netloc.replace("www.", "") or "source"


# ---------- parsing the draft ----------
def _fix_blocks(md: str) -> str:
    """Python-Markdown needs a blank line before lists and tables; LLM output often skips it."""
    out, prev_list, prev_row = [], False, False
    for line in md.split("\n"):
        item = bool(re.match(r"\s*(?:[-*+]|\d+\.)\s+", line))
        row = line.lstrip().startswith("|")
        if out and out[-1].strip() and ((item and not prev_list) or (row and not prev_row)):
            out.append("")
        out.append(line)
        prev_list = item or (prev_list and bool(line.strip()) and line.startswith(" "))
        prev_row = row
    return "\n".join(out)


def prepare(body_md: str) -> Tuple[str, List[Section]]:
    """Report body -> (title, [(section title, section markdown)])."""
    lines = body_md.strip().split("\n")
    title = lines.pop(0)[2:].strip() if lines and lines[0].startswith("# ") else ""
    md = re.sub(r"(?m)^\*\*(.{2,80}?)\*\*\s*$", r"## \1", "\n".join(lines))  # a bold-only line is a heading
    secs, cur_t, cur = [], "", []
    for line in md.split("\n"):
        m = re.match(r"^#{2,3}\s+(.*)", line)
        if m:
            if cur_t or "".join(cur).strip():
                secs.append((cur_t, "\n".join(cur).strip()))
            cur_t, cur = m.group(1).strip().strip("*").strip(), []
        else:
            cur.append(line)
    if cur_t or "".join(cur).strip():
        secs.append((cur_t, "\n".join(cur).strip()))
    return title, secs


def notes_of(draft: str) -> Tuple[List[str], List[str]]:
    """Claim-check flags and verification warnings that the graph appended after the Sources list."""
    tail = draft.split("\n## Sources", 1)[1] if "\n## Sources" in draft else ""
    flags = [ln[4:].strip() for ln in tail.splitlines() if ln.startswith("> - ")]
    warns = [ln[2:].replace("**", "").strip() for ln in tail.splitlines() if ln.startswith("> **Verification")]
    return flags, warns


def word_count(secs: List[Section]) -> int:
    return sum(len(re.findall(r"\S+", CITE_RE.sub("", md))) for _, md in secs)


def order_of(secs: List[Section], results: List[dict], allowed) -> List[int]:
    """Source numbers in order of first appearance in the report."""
    seen = []
    for _, md in secs:
        for n in nums_in(md):
            if n in allowed and 1 <= n <= len(results) and n not in seen:
                seen.append(n)
    return seen


def outline(secs: List[Section], results: List[dict], allowed) -> List[dict]:
    return [{"title": t or "Preamble", "words": len(re.findall(r"\S+", CITE_RE.sub("", md))),
             "cites": len({n for n in nums_in(md) if n in allowed and 1 <= n <= len(results)})}
            for t, md in secs]


# ---------- names and references ----------
def _split(a: str) -> Tuple[str, str]:
    fam, _, giv = a.partition(", ")
    return fam.strip(), giv.strip()


def authors_of(r: dict) -> List[Tuple[str, str]]:
    return [_split(a) for a in r.get("authors") or []]


def short_author(r: dict) -> str:
    au = authors_of(r)
    if not au:
        return domain(r["url"])
    if len(au) == 1:
        return au[0][0]
    return f"{au[0][0]} & {au[1][0]}" if len(au) == 2 else f"{au[0][0]} et al."


def _initials(given: str) -> str:
    return " ".join(p[0] + "." for p in given.replace("-", " ").split() if p)


def chip_label(r: dict, disp: int, style: str) -> str:
    if style == "APA 7th":
        return f"({short_author(r)}, {r.get('year') or 'n.d.'})"
    return f"[{disp}]" if style == "IEEE" else str(disp)


def ref_text(r: dict, style: str) -> str:
    au, title, venue = authors_of(r), r["title"], r.get("venue") or ""
    year, url = (r.get("year") or "n.d.").rstrip("."), r["url"]
    many = len(au) > 3
    if style == "IEEE":
        who = f"{_initials(au[0][1])} {au[0][0]}, et al.".strip() if many else \
            ", ".join(f"{_initials(g)} {f}".strip() for f, g in au)
        return f"{who or domain(url)}, “{title},” " + (f"{venue}, " if venue else "") + f"{year}. {url}"
    if style == "Chicago":
        if many:
            who = f"{au[0][0]}, {au[0][1]}, et al".strip(", ")
        elif au:
            who = f"{au[0][0]}, {au[0][1]}".strip(", ")
            rest = [f"{g} {f}".strip() for f, g in au[1:]]
            who += (", and " + rest[0]) if len(rest) == 1 else (", " + ", ".join(rest[:-1]) + ", and " + rest[-1]) if rest else ""
        else:
            who = domain(url)
        return f"{who}. {year}. “{title}.” " + (f"{venue}. " if venue else "") + url
    if many:
        who = f"{au[0][0]}, {_initials(au[0][1])}, et al".strip(", ")
    else:
        parts = [f"{f}, {_initials(g)}".strip(", ") for f, g in au]
        who = (", ".join(parts[:-1]) + ", & " + parts[-1]) if len(parts) > 1 else (parts[0] if parts else domain(url))
    return f"{who}. ({year + '.' if year == 'n.d' else year}). {title}. " + (f"{venue}. " if venue else "") + url


# ---------- manuscript sheet ----------
def _md_html(md: str) -> str:
    """Markdown -> HTML. Raw HTML in the text is escaped; links and images from the model are dropped."""
    h = markdown.markdown(html.escape(_fix_blocks(md), quote=False), extensions=["tables"])
    h = re.sub(r"<a\s[^>]*>(.*?)</a>", r"\1", h, flags=re.S)
    return re.sub(r"<img\b[^>]*>", "", h)


def safe_url(url: str) -> str:
    return url if re.match(r"https?://", url or "", re.I) else "#"


def _popover(r: dict) -> str:
    meta = " · ".join(x for x in (short_author(r), str(r.get("year") or ""), r.get("kind") or "web page") if x)
    snip = "" if r["snippet"] == NO_ABSTRACT else esc(r["snippet"][:280]) + ("…" if len(r["snippet"]) > 280 else "")
    note = snip or "<i>Title-only record: no abstract was available.</i>"
    venue = f"<div class='pv'>{esc(r['venue'])}</div>" if r.get("venue") else ""
    return (f"<span class='pop'><b>{esc(r['title'])}</b><span class='pm'>{esc(meta)}</span>{venue}"
            f"<span class='pq'>{note}</span><a href='{esc(safe_url(r['url']))}' target='_blank' rel='noopener noreferrer'>Open source ↗</a></span>")


def _chipify(htm: str, results, allowed, disp, style) -> str:
    def sub(m):
        out = []
        for n in nums_in(m.group(0)):
            if n in allowed and 1 <= n <= len(results):
                r = results[n - 1]
                cls = "chip" + ("" if style == "APA 7th" else " sup")
                out.append(f"<span class='cw'><button type='button' class='{cls}' onclick='tg(this)'>"
                           f"{esc(chip_label(r, disp.get(n, n), style))}</button>{_popover(r)}</span>")
            else:
                out.append(f"<span class='bad' title='Not an available source'>[{n}]</span>")
        return "".join(out)
    return "".join(p if p.startswith("<") else CITE_RE.sub(sub, p) for p in re.split(r"(<[^>]+>)", htm))


SHEET_CSS = """
body{margin:0;background:#FAF8F5;font-family:'Plus Jakarta Sans',system-ui,sans-serif;color:#18181B}
.sheet{background:#fff;border:1px solid #E4E0D8;max-width:44rem;margin:12px auto;padding:44px 52px;font-family:Newsreader,Georgia,serif;font-size:17.5px;line-height:1.75}
h1{font-size:30px;line-height:1.2;font-weight:500;margin:0 0 6px}h2{font-size:22px;font-weight:500;margin:26px 0 8px}
.meta{font:11px 'JetBrains Mono',monospace;color:#52525B;margin-bottom:22px}p{margin:0 0 12px}li{margin-bottom:4px}
table{border-collapse:collapse;font:13px 'Plus Jakarta Sans',sans-serif;margin:10px 0;width:100%}td,th{border:1px solid #E4E0D8;padding:6px 8px;text-align:left;vertical-align:top}th{background:#F2EFE9}
.cw{position:relative;display:inline-block}.chip{border:0;background:#F6E7D8;color:#9A3412;border-radius:3px;padding:0 4px;cursor:pointer;font:500 .72em 'JetBrains Mono',monospace}
.chip.sup{vertical-align:super;font-size:.66em}.chip:hover{background:#9A3412;color:#fff}.bad{color:#b91c1c;font:.7em 'JetBrains Mono',monospace}
.pop{display:none;position:absolute;z-index:20;top:1.7em;left:0;width:18rem;max-width:78vw;background:#fff;border:1px solid #E4E0D8;border-radius:4px;padding:11px;
 font:12px/1.5 'Plus Jakarta Sans',sans-serif;color:#18181B;text-align:left;box-shadow:0 6px 18px rgba(0,0,0,.08)}.pop.on{display:block}
.pop b{display:block;font:500 14px/1.35 Newsreader,Georgia,serif;margin-bottom:3px}.pm,.pv{display:block;color:#52525B}.pq{display:block;margin:7px 0;font:italic 13px/1.5 Newsreader,Georgia,serif}.pop a{color:#9A3412}
.refs{border-top:1px solid #E4E0D8;margin-top:28px;padding-top:12px}.refs h2{font-size:19px;margin-top:0}.refs p{font:11.5px/1.6 'JetBrains Mono',monospace;color:#52525B;margin:0 0 7px;word-break:break-word}
@media(max-width:600px){.sheet{padding:24px 20px}}
"""
SHEET_JS = """function tg(b){var p=b.nextElementSibling,o=p.classList.contains('on');
document.querySelectorAll('.pop.on').forEach(function(x){x.classList.remove('on')});
if(!o){p.classList.add('on');p.style.left='0';p.style.right='auto';var r=p.getBoundingClientRect();if(r.right>innerWidth-8){p.style.left='auto';p.style.right='0'}}}
document.addEventListener('click',function(e){if(!e.target.closest('.cw'))document.querySelectorAll('.pop.on').forEach(function(x){x.classList.remove('on')})});"""
FONTS = ("https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400"
         "&family=Plus+Jakarta+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap")


def sheet_html(title: str, secs: List[Section], results: List[dict], allowed, style: str,
               only: Optional[int] = None) -> str:
    order = order_of(secs, results, allowed)
    disp = {n: i + 1 for i, n in enumerate(order)}
    body = []
    for i, (t, md) in enumerate(secs):
        if only is not None and i != only:
            continue
        h = _chipify(_md_html(md), results, allowed, disp, style)
        body.append(f"<section>{'<h2>' + esc(t) + '</h2>' if t else ''}{h}</section>")
    refs = ""
    if order:
        shown = sorted(order, key=lambda n: short_author(results[n - 1]).lower()) if style == "APA 7th" else order

        def pre(n):
            return {"IEEE": f"[{disp[n]}] ", "Chicago": f"{disp[n]}. "}.get(style, "")
        refs = ("<div class='refs'><h2>References</h2>"
                + "".join(f"<p>{esc(pre(n) + ref_text(results[n - 1], style))}</p>" for n in shown) + "</div>")
    return (f"<!doctype html><html><head><meta charset='utf-8'><link href='{FONTS}' rel='stylesheet'>"
            f"<style>{SHEET_CSS}</style></head><body><div class='sheet'><h1>{esc(title)}</h1>"
            f"<div class='meta'>Working draft · {esc(style)}</div>{''.join(body)}{refs}</div><script>{SHEET_JS}</script></body></html>")


# ---------- BibTeX ----------
def _bib_esc(s: str) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", s)


def bib_keys(results: List[dict], nums: List[int]) -> Dict[int, str]:
    keys, used = {}, set()
    for n in nums:
        r = results[n - 1]
        fam = re.sub(r"\W", "", short_author(r).split()[0]) or "src"
        word = re.sub(r"\W", "", (re.findall(r"[A-Za-z]{4,}", r["title"]) or ["x"])[0]).lower()
        base = f"{fam}{r.get('year') or ''}{word}"
        k, i = base, 0
        while k in used:
            i += 1
            k = base + "abcdefghij"[min(i, 9)]
        used.add(k)
        keys[n] = k
    return keys


def bibtex(results: List[dict], nums: List[int], keys: Dict[int, str]) -> str:
    out = []
    for n in nums:
        r = results[n - 1]
        kind = r.get("kind") or ""
        typ, vf = ("inproceedings", "booktitle") if kind == "Conference paper" else \
                  ("article", "journal") if kind == "Journal article" else \
                  ("incollection", "booktitle") if kind == "Book chapter" else ("misc", "howpublished")
        f = [("author", " and ".join(a for a in (r.get("authors") or []))), ("title", "{" + r["title"] + "}"),
             (vf, r.get("venue") or ("arXiv preprint" if "arXiv" in kind else "")), ("year", str(r.get("year") or ""))]
        doi = re.search(r"doi\.org/(.+)$", r["url"])
        f.append(("doi", doi.group(1)) if doi else ("url", r["url"]))
        lines = [f"  {k:<12}= {{{_bib_esc(v) if k not in ('doi', 'url') else v}}}" for k, v in f if v]
        out.append("@" + typ + "{" + keys[n] + ",\n" + ",\n".join(lines) + "\n}")
    return "\n\n".join(out) + ("\n" if out else "")


# ---------- LaTeX ----------
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def _tex_text(s: str) -> str:
    s = _EMOJI.sub("", s).replace("\u2011", "-").replace("…", r"\dots{}")
    s = "".join(_TEX.get(c, c) for c in s)
    for a, b in (("“", "``"), ("”", "''"), ("‘", "`"), ("’", "'"), ("—", "---"), ("–", "--")):
        s = s.replace(a, b)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    return re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*", r"\\emph{\1}", s)


def _tex_inline(s: str, keys: Dict[int, str]) -> str:
    out = []
    for tok in re.split(r"(\[\d+(?:\s*,\s*\d+)*\])", s):
        if CITE_RE.fullmatch(tok):
            ks = [keys[n] for n in nums_in(tok) if n in keys]
            if out:
                out[-1] = out[-1].rstrip()  # no space before the tie
            out.append("~\\cite{" + ",".join(ks) + "}" if ks else "")
        else:
            out.append(_tex_text(tok))
    return "".join(out).strip()


def _tex_block(md: str, keys: Dict[int, str]) -> List[str]:
    out, items, table = [], [], []

    def flush():
        nonlocal items, table
        if items:
            out.extend(["\\begin{itemize}"] + [f"  \\item {_tex_inline(i, keys)}" for i in items] + ["\\end{itemize}", ""])
        if table:
            out.extend(["% Table kept as plain text; convert to tabular if needed", "\\begin{verbatim}", *table, "\\end{verbatim}", ""])
        items, table = [], []

    for line in md.split("\n"):
        s = line.strip()
        m = re.match(r"(?:[-*+]|\d+\.)\s+(.*)", s)
        if s.startswith("|"):
            if items:
                flush()
            table.append(s)
        elif m:
            if table:
                flush()
            items.append(m.group(1))
        elif not s or s == "---":
            flush()
            out.append("")
        else:
            flush()
            out.append(_tex_inline(s, keys))
    flush()
    return out


def latex(title: str, secs: List[Section], results: List[dict], allowed, style: str) -> str:
    order = order_of(secs, results, allowed)
    keys = bib_keys(results, order)
    out = ["\\documentclass[11pt]{article}", "\\usepackage[T1]{fontenc}", "\\usepackage[utf8]{inputenc}",
           "\\usepackage{lmodern}", "\\usepackage{url}", "", f"\\title{{{_tex_text(title)}}}", "\\date{}",
           "\\begin{document}", "\\maketitle", ""]
    for t, md in secs:
        if t:
            out.append(f"\\section{{{_tex_text(t)}}}")
        out += _tex_block(md, keys)
    out += [f"% Style: {style}. Save the BibTeX export as references.bib next to this file.",
            f"\\bibliographystyle{{{BST[style]}}}", "\\bibliography{references}", "\\end{document}", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))
