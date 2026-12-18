r"""The website's checks, over build/site/ as site/build.py writes it, in Python's standard library.

    python -X utf8 site/check.py [--site DIR] [--ref REF] [--date YYYY-MM-DD] [--deposited PDF]
        check the site in DIR (build/site/): REF is the commit its links out name (the release tag without it),
        --date the paper record's publication date the site was built with, absent while the record is unpublished,
        and --deposited the deposited paper as make paper builds it, against which the dated site's copy is checked

Each finding is printed, and the check fails on any:
- **links:** every link and source inside the site, and every link to the site's own address, names a file the site
  holds and, with a fragment, an element of that page with that id;
- **links out:** every link to the repository names REF, a path this tree holds and, with a line, a line that holds
  what the link claims: the Lean declaration it names, a declaration where it names none (the badge "Lean"), and a
  working's check where it names the working; and a fragment of the README is one of its headings;
- **heads:** every page has the site's language, a title, a description and a canonical address, each its own, the
  canonical its address, the author with their ORCID, the licence, the keywords, Open Graph's tags and Twitter's;
- **structured data:** every JSON-LD block parses, and the front page's names the three works, their titles,
  authors, licence and DOIs as site/records.json gives them, each with its address, each article with its headline,
  each author a Person with their ORCID as identifier, and the paper dated by the record's date once it has one;
- **citation tags:** the paper's page, once dated, carries Highwire's citation tags in Scholar's forms and Dublin
  Core's, each as site/records.json gives it, the PDF they name held by the site, and no paper page before then;
- **the sitemap:** every page in it, nothing in it the site does not hold, robots.txt naming it, and no page asking
  not to be indexed;
- **dates:** no day anywhere in the site's pages and files but the record's publication date;
- **width:** every page loads the rules that keep it from scrolling sideways, after its other stylesheets, and no
  stylesheet sets a width wider than the narrowest screen, 375 pixels, but under a media query for a wider one;
- **the copy,** with --deposited, by poppler's tools: under 5 MB, no Type 3 font, its title the first page's largest
  text at no less than COPY_RATIO times the body's height with the author line below it, its reference list opening
  with its heading, its information dictionary the deposited paper's, and its words, in the order TeX writes them,
  the deposited paper's but for the date line and that heading, a block of words that moved whole with a float left
  out.
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import html
import html.parser
import json
import pathlib
import re
import statistics
import subprocess
import sys
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RECORDS = HERE / "records.json"
SITE = ROOT / "build" / "site"
NARROWEST = 375                                  # pixels: the narrowest screen a page must fit
UNITS = {"px": 1.0, "rem": 16.0, "em": 16.0, "ch": 8.0, "pt": 4 / 3}
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
# A day as the pages could carry one: a year, a month and a day of the month, with dashes or slashes, standing apart
# from a longer run of digits and slashes, a DOI's or an address's; or a day written out, either way round.
YMD = r"(?:19|20|21)\d\dSEP(?:0[1-9]|1[0-2])SEP(?:0[1-9]|[12]\d|3[01])"
DAYS = (re.compile(r"(?<![\w./-])" + YMD.replace("SEP", "-") + r"(?![\w/-])"),
        re.compile(r"(?<![\w./-])" + YMD.replace("SEP", "/") + r"(?![\w/-])"),
        re.compile(rf"\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b"), re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}, \d{{4}}\b"))
LEAN_DECLARATION = re.compile(r"\b(?:theorem|lemma|def|abbrev|instance|structure|class|inductive|axiom|opaque)\b")
WORKING_CHECK = re.compile(r"\.check\(")
LEAN_NAME = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)+")
HEAD_TAGS = (("meta", "name", "description"), ("link", "rel", "canonical"), ("meta", "name", "author"),
             ("link", "rel", "author"), ("link", "rel", "license"), ("meta", "name", "keywords"),
             ("meta", "name", "viewport"), ("meta", "property", "og:type"), ("meta", "property", "og:title"),
             ("meta", "property", "og:description"), ("meta", "property", "og:url"),
             ("meta", "property", "og:site_name"), ("meta", "property", "og:locale"),
             ("meta", "name", "twitter:card"), ("meta", "name", "twitter:title"),
             ("meta", "name", "twitter:description"))
CITATION = ("citation_title", "citation_author", "citation_publication_date", "citation_pdf_url")
# The copy's checks, with poppler's pdftotext, pdffonts and pdfinfo: the limits Scholar's inclusion guidelines give
# and the title's height the indexed examples share (twice the body's, about).
COPY_RATIO = 1.8                                 # the copy's title, at least this many times the body's height
COPY_LIMIT = 5 * 1024 * 1024                     # bytes: Scholar's limit on a PDF
WORD = re.compile(r'<word xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">(.*?)</word>')
PAGE_NUMBER = re.compile(r"^\d+$")
INFO_KEYS = ("Title", "Subject", "Keywords", "Author", "Creator", "Producer", "CreationDate", "ModDate")


# --- a page, parsed ---

class Page(html.parser.HTMLParser):
    """One page as the checks take it: its tags with their attributes, its ids, its title, its JSON-LD blocks and its
    text."""

    def __init__(self, text: str):
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.ids: set[str] = set()
        self.titles: list[str] = []
        self.blocks: list[str] = []
        self.words: list[str] = []
        self.anchors: list[tuple[str, str]] = []     # (href, the link's text)
        self._in: list[str] = []
        self._link: list[str] | None = None
        self._href = ""
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        self.tags.append((tag, a))
        for key in ("id", "name"):
            if a.get(key) and (key == "id" or tag == "a"):
                self.ids.add(a[key])
        if tag == "a" and "href" in a:
            self._link, self._href = [], a["href"]
        self._in.append(tag if not (tag == "script" and a.get("type") == "application/ld+json") else "ld")

    def handle_endtag(self, tag):
        if tag == "a" and self._link is not None:
            self.anchors.append((self._href, "".join(self._link).strip()))
            self._link = None
        if self._in:
            self._in.pop()

    def handle_data(self, data):
        where = self._in[-1] if self._in else ""
        if where == "title":
            self.titles.append(data.strip())
        elif where == "ld":
            self.blocks.append(data)
        elif where not in ("script", "style"):
            self.words.append(data)
            if self._link is not None:
                self._link.append(data)

    def first(self, tag: str, key: str, value: str) -> dict[str, str] | None:
        return next((a for t, a in self.tags if t == tag and a.get(key) == value), None)

    def all(self, tag: str, key: str, value: str) -> list[dict[str, str]]:
        return [a for t, a in self.tags if t == tag and a.get(key) == value]

    def content(self, key: str, value: str) -> str | None:
        found = self.first("meta", key, value)
        return found.get("content") if found else None


def records(path: pathlib.Path = RECORDS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pages(site: pathlib.Path) -> dict[str, Page]:
    """Every HTML page of the site by its path under the site, a folder's index as the folder."""
    out = {}
    for path in sorted(site.rglob("*.html")):
        rel = path.relative_to(site).as_posix()
        out[rel] = Page(path.read_text(encoding="utf-8"))
    return out


def address(site_records: dict, rel: str) -> str:
    """A page's address: the site's, then its path, an index named by its folder."""
    path = rel[: -len("index.html")] if rel == "index.html" or rel.endswith("/index.html") else rel
    return site_records["website"].rstrip("/") + "/" + path


# --- the checks ---

def link_problems(site: pathlib.Path, found: dict[str, Page], website: str) -> list[str]:
    """Every link and source inside the site, and every link to its own address, names a file it holds and, with a
    fragment, an element of that page with that id."""
    out = []
    base = website.rstrip("/") + "/"
    for rel, page in found.items():
        here = (site / rel).parent
        for tag, a in page.tags:
            for key in ("href", "src"):
                target = a.get(key)
                if not target or (tag == "link" and a.get("rel") == "canonical"):
                    continue
                if target.startswith(base):
                    resolved, fragment = site / urllib.parse.urldefrag(target[len(base):])[0], \
                        urllib.parse.urldefrag(target)[1]
                elif re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("//"):
                    continue
                else:
                    path, fragment = urllib.parse.urldefrag(target)
                    resolved = (here / urllib.parse.unquote(path)) if path else site / rel
                if resolved.is_dir():
                    resolved = resolved / "index.html"
                if not resolved.is_file():
                    out.append(f"{rel}: {key}={target!r} names nothing the site holds")
                    continue
                if fragment and resolved.suffix == ".html":
                    target_rel = resolved.relative_to(site).as_posix()
                    if fragment not in found[target_rel].ids:
                        out.append(f"{rel}: {key}={target!r} names no element of {target_rel}")
    return out


def slug(heading: str) -> str:
    """A Markdown heading's anchor as GitHub makes it: lower case, punctuation dropped, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def out_problems(found: dict[str, Page], site_records: dict, ref: str, root: pathlib.Path = ROOT) -> list[str]:
    """Every link to the repository names REF, a path this tree holds and, with a line, a line that holds what the link
    claims: a link named by a Lean declaration, its declaration; a link named by its file, a working, one of its
    checks, or a Lean file, a declaration; any other, the badge "Lean", a declaration. A fragment of the repository's
    own page is one of the README's headings."""
    out = []
    repo = site_records["repository"].rstrip("/")
    blob = re.compile(re.escape(repo) + r"/(?:blob|tree)/([^/]+)/([^#?]+)(?:#L(\d+))?$")
    readme = root / "README.md"
    headings = {slug(m.group(1)) for m in re.finditer(r"^#{1,6} (.+)$", readme.read_text(encoding="utf-8"), re.M)} \
        if readme.is_file() else set()
    for rel, page in found.items():
        for href, text in page.anchors:
            href = html.unescape(href)
            if not href.startswith(repo):
                continue
            rest = href[len(repo):]
            if rest in ("", "/"):
                continue
            if rest.startswith("#"):
                if rest[1:] not in headings:
                    out.append(f"{rel}: {href} names no heading of the README")
                continue
            m = blob.match(href)
            if not m:
                out.append(f"{rel}: {href} names no file of the repository at a commit")
                continue
            at, path, line = m.group(1), urllib.parse.unquote(m.group(2)), m.group(3)
            if at != ref:
                out.append(f"{rel}: {href} names {at}, not {ref}")
            target = root / path
            if not target.is_file():
                out.append(f"{rel}: {href} names {path}, which this tree does not hold")
                continue
            if line:
                lines = target.read_text(encoding="utf-8").splitlines()
                n = int(line)
                held = lines[n - 1] if 0 < n <= len(lines) else ""
                if text == path and path.endswith(".py"):
                    claim, holds = "a check of the working", bool(WORKING_CHECK.search(held))
                elif LEAN_NAME.fullmatch(text) and path.endswith(".lean"):
                    short = text.rsplit(".", 1)[-1]
                    claim = f"the declaration {text}"
                    holds = bool(LEAN_DECLARATION.search(held)
                                 and re.search(rf"(?<![\w.']){re.escape(short)}(?![\w'])", held))
                elif path.endswith(".lean"):
                    claim, holds = "a declaration", bool(LEAN_DECLARATION.search(held))
                else:
                    claim, holds = f"what {text!r} names", False
                if not holds:
                    out.append(f"{rel}: {href} names line {n} of {path}, which does not hold {claim}: {held.strip()!r}")
    return out


def head_problems(found: dict[str, Page], site_records: dict) -> list[str]:
    """Every page's head: the site's language, one title, a description and a canonical address, each its own, the
    canonical its address and Open Graph's address the same, and the author, licence, keywords, Open Graph's tags and
    Twitter's."""
    out = []
    seen: dict[str, dict[str, str]] = {"title": {}, "description": {}, "canonical": {}}
    for rel, page in found.items():
        html_tag = next((a for t, a in page.tags if t == "html"), {})
        if html_tag.get("lang") != site_records["language"]:
            out.append(f"{rel}: its language is {html_tag.get('lang')!r}, not {site_records['language']!r}")
        if len(page.titles) != 1 or not page.titles[0]:
            out.append(f"{rel}: {len(page.titles)} titles, not one")
        for tag, key, value in HEAD_TAGS:
            if not page.first(tag, key, value):
                out.append(f"{rel}: no {tag} {key}={value!r}")
        canonical = (page.first("link", "rel", "canonical") or {}).get("href")
        if canonical and canonical != address(site_records, rel):
            out.append(f"{rel}: its canonical address is {canonical}, not {address(site_records, rel)}")
        if canonical and page.content("property", "og:url") != canonical:
            out.append(f"{rel}: og:url is not its canonical address")
        author = (page.first("link", "rel", "author") or {}).get("href")
        if author and author not in [a["orcid"] for a in site_records["authors"]]:
            out.append(f"{rel}: its author link {author} is no author's ORCID")
        licence = (page.first("link", "rel", "license") or {}).get("href")
        if licence and licence != site_records["license"]["url"]:
            out.append(f"{rel}: its licence is {licence}, not {site_records['license']['url']}")
        keywords = page.content("name", "keywords")
        if keywords is not None and keywords != ", ".join(site_records["keywords"]):
            out.append(f"{rel}: its keywords are not site/records.json's")
        values = {"title": page.titles[0] if page.titles else None, "description": page.content("name", "description"),
                  "canonical": canonical}
        for field, value in values.items():
            if value is None:
                continue
            if value in seen[field]:
                out.append(f"{rel}: its {field} is {seen[field][value]}'s too: {value[:60]}")
            seen[field][value] = rel
        for key in ("og:title", "twitter:title"):
            if page.titles and page.content("property" if key.startswith("og") else "name", key) != page.titles[0]:
                out.append(f"{rel}: {key} is not its title")
        for key in ("og:description", "twitter:description"):
            if page.content("property" if key.startswith("og") else "name", key) != values["description"]:
                out.append(f"{rel}: {key} is not its description")
    return out


def json_ld_problems(found: dict[str, Page], site_records: dict, date: str | None = None) -> list[str]:
    """Every JSON-LD block parses, and the front page's names the three works as site/records.json gives them: for
    each, its name, address, authors (each a Person, their ORCID the identifier), licence and DOI; for each article,
    schema.org's ScholarlyArticle and TechArticle, the headline Google's article documentation asks for, the name; and
    for the paper, its abstract, keywords and, once the record is published, its date."""
    out = []
    graphs: dict[str, list[dict]] = {}
    for rel, page in found.items():
        for block in page.blocks:
            try:
                data = json.loads(block)
            except json.JSONDecodeError as error:
                out.append(f"{rel}: a JSON-LD block does not parse: {error}")
                continue
            if data.get("@context") != "https://schema.org":
                out.append(f"{rel}: a JSON-LD block's context is not schema.org's")
            graphs.setdefault(rel, []).extend(data.get("@graph") or [data])
    front = {node.get("@type"): node for node in graphs.get("index.html", [])}
    want = {"ScholarlyArticle": site_records["title"], "SoftwareSourceCode": site_records["repository_title"],
            "TechArticle": site_records["pages"]["blueprint"]["title"]}
    dois = {"ScholarlyArticle": "paper", "SoftwareSourceCode": "repository", "TechArticle": "blueprint"}
    for kind, title in want.items():
        node = front.get(kind)
        if node is None:
            out.append(f"index.html: its JSON-LD names no {kind}")
            continue
        if node.get("name") != title:
            out.append(f"index.html: the {kind}'s name is not site/records.json's")
        people = node.get("author") or []
        if [(p.get("@type"), p.get("name"), p.get("identifier")) for p in people] != [
                ("Person", a["name"], a["orcid"]) for a in site_records["authors"]]:
            out.append(f"index.html: the {kind}'s authors are not site/records.json's, each a Person with their ORCID")
        if not node.get("url"):
            out.append(f"index.html: the {kind} has no address")
        if kind != "SoftwareSourceCode" and node.get("headline") != title:
            out.append(f"index.html: the {kind}'s headline is not its name")
        if node.get("license") != site_records["license"]["url"]:
            out.append(f"index.html: the {kind}'s licence is not site/records.json's")
        doi = site_records["dois"].get(dois[kind])
        if (node.get("identifier") or "") != (f"https://doi.org/{doi}" if doi else ""):
            out.append(f"index.html: the {kind}'s DOI is not site/records.json's")
    paper = front.get("ScholarlyArticle") or {}
    if paper and paper.get("abstract") != site_records["abstract"]["text"]:
        out.append("index.html: the ScholarlyArticle's abstract is not site/records.json's")
    if paper and paper.get("keywords") != site_records["keywords"]:
        out.append("index.html: the ScholarlyArticle's keywords are not site/records.json's")
    if paper and paper.get("datePublished") != date:
        out.append(f"index.html: the ScholarlyArticle's date is {paper.get('datePublished')}, not the record's, {date}")
    return out


def citation_problems(site: pathlib.Path, found: dict[str, Page], site_records: dict, date: str | None) -> list[str]:
    """The paper's page, once dated, carries Highwire's tags in Scholar's forms and Dublin Core's, as site/records.json
    gives them, and names a PDF the site holds; before then there is no paper page."""
    rel = "paper/index.html"
    if not date:
        return [f"{rel}: a paper page, before the paper's record is published"] if rel in found else []
    page = found.get(rel)
    if page is None:
        return [f"{rel}: no paper page, though the paper's record is published"]
    out = [f"{rel}: no {name}" for name in CITATION if not page.first("meta", "name", name)]
    if page.content("name", "citation_title") != site_records["title"]:
        out.append(f"{rel}: citation_title is not site/records.json's title")
    authors = [a.get("content") for a in page.all("meta", "name", "citation_author")]
    if authors != [f"{a['family']}, {a['given']}" for a in site_records["authors"]]:
        out.append(f"{rel}: citation_author is not each author as family, given")
    if page.content("name", "citation_publication_date") != date.replace("-", "/"):
        out.append(f"{rel}: citation_publication_date is not {date.replace('-', '/')}")
    pdf = page.content("name", "citation_pdf_url") or ""
    if pdf != address(site_records, f"paper/{site_records['pdf']}") or not (site / "paper" / site_records["pdf"]).is_file():
        out.append(f"{rel}: citation_pdf_url {pdf!r} is not the copy the site holds")
    doi = site_records["dois"].get("paper")
    if (page.content("name", "citation_doi") or "") != (doi or ""):
        out.append(f"{rel}: citation_doi is not site/records.json's")
    if page.content("name", "DC.title") != site_records["title"] or page.content("name", "DC.date") != date:
        out.append(f"{rel}: Dublin Core's title or date is not the record's")
    if not page.first("link", "rel", "schema.DC"):
        out.append(f"{rel}: no schema.DC link")
    return out


def sitemap_problems(site: pathlib.Path, found: dict[str, Page], site_records: dict) -> list[str]:
    """Every page in the sitemap, each entry a file the site holds, robots.txt naming it, and no page asking not to be
    indexed."""
    out = []
    path = site / "sitemap.xml"
    if not path.is_file():
        return ["sitemap.xml: missing"]
    listed = re.findall(r"<loc>([^<]*)</loc>", path.read_text(encoding="utf-8"))
    listed = [html.unescape(x) for x in listed]
    base = site_records["website"].rstrip("/") + "/"
    for rel in found:
        if address(site_records, rel) not in listed:
            out.append(f"sitemap.xml: {rel} is not in it")
    for loc in listed:
        rest = loc[len(base):] if loc.startswith(base) else None
        target = None if rest is None else site / rest
        if target is not None and target.is_dir():
            target = target / "index.html"
        if target is None or not target.is_file():
            out.append(f"sitemap.xml: {loc} is nothing the site holds")
    robots = site / "robots.txt"
    if not robots.is_file() or f"Sitemap: {base}sitemap.xml" not in robots.read_text(encoding="utf-8"):
        out.append("robots.txt: missing, or it does not name the sitemap")
    elif re.search(r"^Disallow:\s*/\s*$", robots.read_text(encoding="utf-8"), re.M):
        out.append("robots.txt: disallows the whole site")
    for rel, page in found.items():
        for _, a in page.tags:
            if "noindex" in (a.get("content") or "").lower() and a.get("name", "").lower() in ("robots", "googlebot"):
                out.append(f"{rel}: asks not to be indexed")
    return out


def date_problems(site: pathlib.Path, date: str | None) -> list[str]:
    """No day in the site's pages and text files but the record's publication date, in its three forms."""
    allowed = set()
    if date:
        import datetime
        d = datetime.date.fromisoformat(date)
        allowed = {date, date.replace("-", "/"), f"{d.day} {d.strftime('%B')} {d.year}"}
    out = []
    for path in sorted(site.rglob("*")):
        if path.suffix not in (".html", ".xml", ".txt", ".css", ".json", ".svg"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in DAYS:
            out += [f"{path.relative_to(site).as_posix()}: a day, {m.group(0)!r}, that is not the record's"
                    for m in pattern.finditer(text) if m.group(0) not in allowed]
    return out


def css_rules(text: str) -> list[tuple[str, str, str]]:
    """A stylesheet's rules as (the innermost at-rule around it, its selector, its declarations), comments and
    statements such as @charset dropped."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    out, stack, start = [], [], 0
    for m in re.finditer(r"[{}]", text):
        if m.group(0) == "{":
            head = text[start:m.start()].split(";")[-1].strip()
            stack.append(("at", head, 0) if head.startswith("@") else ("rule", head, m.end()))
        elif stack:
            kind, head, body = stack.pop()
            if kind == "rule":
                around = next((h for k, h, _ in reversed(stack) if k == "at"), "")
                out.append((around, head, text[body:m.start()]))
        start = m.end()
    return out


def wide(value: str) -> float | None:
    """A length's pixels, where it is one in an absolute or font unit; None for a percentage, auto or a viewport
    unit's share."""
    m = re.fullmatch(r"\s*(-?[\d.]+)(px|rem|em|ch|pt)\s*(?:!important)?\s*", value)
    return float(m.group(1)) * UNITS[m.group(2)] if m else None


def css_problems(site: pathlib.Path, found: dict[str, Page]) -> list[str]:
    """Every page loads the rules that keep it from scrolling sideways after its other stylesheets, and no stylesheet
    sets a width, or a least width, wider than the narrowest screen but under a media query for a wider one."""
    out = []
    for rel, page in found.items():
        sheets = [a.get("href", "") for t, a in page.tags if t == "link" and a.get("rel") == "stylesheet"]
        if not sheets or pathlib.PurePosixPath(sheets[-1]).name not in ("fit.css", "style.css"):
            out.append(f"{rel}: its last stylesheet is not the site's fit.css or style.css")
        if not page.first("meta", "name", "viewport"):
            out.append(f"{rel}: no viewport")
    fit = site / "fit.css"
    rules = css_rules(fit.read_text(encoding="utf-8")) if fit.is_file() else []
    boxed = {s.strip() for _, selector, body in rules if "overflow-x: auto" in body for s in selector.split(",")}
    for needed in ("pre", "table", ".displaymath", 'mjx-container[display="true"]'):
        if needed not in boxed:
            out.append(f"fit.css: {needed} does not scroll inside its own box")
    wrapped = {s.strip() for _, selector, body in rules if "overflow-wrap: anywhere" in body
               for s in selector.split(",")}
    for needed in ("code", ".ttfamily", "a.lean_decl"):
        if needed not in wrapped:
            out.append(f"fit.css: {needed}, a long name, does not wrap")
    for path in sorted(site.rglob("*.css")):
        for media, selector, body in css_rules(path.read_text(encoding="utf-8", errors="replace")):
            floor = re.search(r"min-width:\s*([\d.]+)(px|rem|em)", media)
            if floor and float(floor.group(1)) * UNITS[floor.group(2)] > NARROWEST:
                continue
            for name, value in re.findall(r"(?:^|;)\s*((?:min-)?width)\s*:\s*([^;]+)", body):
                px = wide(value)
                if px is not None and px > NARROWEST:
                    out.append(f"{path.relative_to(site).as_posix()}: {selector[:50]} sets {name}: {value.strip()}, "
                               f"wider than {NARROWEST} pixels")
                if "100vw" in value:
                    out.append(f"{path.relative_to(site).as_posix()}: {selector[:50]} sets {name} to the viewport's "
                               "width, which a scroll bar overflows")
    return out


def spoken(day: str) -> str:
    """A day as the copy prints it, as site/build.py writes it: 15 January 2027."""
    d = datetime.date.fromisoformat(day)
    return f"{d.day} {d.strftime('%B')} {d.year}"


def poppler(*command: str) -> str:
    """What one of poppler's tools prints."""
    return subprocess.run(list(command), capture_output=True, text=True, encoding="utf-8", errors="replace",
                          check=True).stdout


def words(pdf: pathlib.Path) -> list[str]:
    """A PDF's words in the order its content streams give them (`pdftotext -raw`, the order TeX writes them), each
    line that is only a page's number dropped. pdftotext's default order follows the page's layout, so a formula's
    superscripts and a float set beside a heading come out in another order wherever the two builds lay a page out
    differently; the order TeX writes keeps a formula's characters together."""
    text = poppler("pdftotext", "-raw", "-enc", "UTF-8", str(pdf), "-")
    return [w for line in text.splitlines() if not PAGE_NUMBER.match(line.strip()) for w in line.split()]


def word_differences(copy: list[str], deposited: list[str]) -> list[str]:
    """Where the copy's words are not the deposited paper's, each as `- removed` or `+ added`, a block that moved
    whole left out. A float lands on another page when the copy's taller title and date line move the text, and the
    words around it move with it: each removed block whose words are exactly an added block's words elsewhere is a
    move, the two paired one to one and dropped. Any word changed, added or dropped still shows, a moved block's too,
    since the moved block then matches no added block word for word."""
    blocks = []
    matcher = difflib.SequenceMatcher(None, deposited, copy, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            blocks.append(("-", deposited[i1:i2]))
        if j2 > j1:
            blocks.append(("+", copy[j1:j2]))
    moved: set[int] = set()
    for at, (sign, block) in enumerate(blocks):
        if sign != "-":
            continue
        pair = next((other for other, (mark, again) in enumerate(blocks)
                     if mark == "+" and other not in moved and again == block), None)
        if pair is not None:
            moved.update((at, pair))
    return [f"{sign} {' '.join(block)}" for at, (sign, block) in enumerate(blocks) if at not in moved]


def allowed_differences(day: str) -> list[str]:
    """The only differences the copy may have: REVTeX's date line, then the reference list's heading."""
    return [f"+ (Dated: {spoken(day)})", "+ REFERENCES"]


def page_words(pdf: pathlib.Path, page: int) -> list[tuple[float, float, str]]:
    """A page's words with the top of each and its height, from pdftotext -bbox."""
    text = poppler("pdftotext", "-bbox", "-f", str(page), "-l", str(page), str(pdf), "-")
    return [(float(m.group(2)), float(m.group(4)) - float(m.group(2)), m.group(5)) for m in WORD.finditer(text)]


def title_ratio(pdf: pathlib.Path) -> float:
    """The title's height over the body's: the words of the first page's first line, the title's, over the median
    word of the second page, the body's type."""
    first, second = page_words(pdf, 1), page_words(pdf, 2)
    if not first or not second:
        return 0.0
    top = first[0][0]
    title = [h for y, h, _ in first if abs(y - top) < 1.0]
    return round(statistics.median(title) / statistics.median(h for _, h, _ in second), 2)


def title_placed(pdf: pathlib.Path, family: str) -> bool:
    """Whether the title is the largest text on the first page, with the author line below it: no word there taller
    than the first line's, and the first author's family name on a line below it."""
    first = page_words(pdf, 1)
    if not first:
        return False
    top = first[0][0]
    title = max(h for y, h, _ in first if abs(y - top) < 1.0)
    below = [y for y, _, word in first if word.startswith(family) and y > top + 1.0]
    return max(h for _, h, _ in first) <= title + 0.01 and bool(below)


def heading_first(pdf: pathlib.Path) -> bool:
    """Whether the reference list opens with its heading: a line REFERENCES before the line of entry [1]."""
    lines = poppler("pdftotext", "-enc", "UTF-8", str(pdf), "-").splitlines()
    heading = next((i for i, line in enumerate(lines) if line.strip() == "REFERENCES"), None)
    entry = next((i for i, line in enumerate(lines) if line.strip().startswith("[1]")), None)
    return heading is not None and entry is not None and heading < entry


def type3_fonts(pdf: pathlib.Path) -> list[str]:
    """The Type 3 fonts pdffonts lists, by name: bitmap glyphs, which Scholar asks a PDF to avoid."""
    return [line.split()[0] for line in poppler("pdffonts", str(pdf)).splitlines()[2:] if " Type 3 " in line]


def info(pdf: pathlib.Path) -> dict[str, str]:
    """A PDF's information dictionary, the fields pdfinfo prints for INFO_KEYS."""
    fields = {}
    for line in poppler("pdfinfo", "-enc", "UTF-8", str(pdf)).splitlines():
        key, sep, value = line.partition(":")
        if sep and key in INFO_KEYS:
            fields[key] = value.strip()
    return fields


def copy_problems(copy: pathlib.Path, deposited: pathlib.Path, day: str, family: str) -> list[str]:
    """The site's copy of the paper against the deposited paper built from the same tree by the same TeX: its size,
    its fonts, its title's height and place, the reference list's heading, its information dictionary, and its words,
    which are the deposited paper's but for the date line and that heading, a block moved whole left out."""
    if not copy.is_file():
        return [f"{copy.name}: the site holds no copy of the paper"]
    if not deposited.is_file():
        return [f"{deposited}: the deposited paper is not built; make paper builds it"]
    out = []
    if copy.stat().st_size >= COPY_LIMIT:
        out.append(f"the copy is {copy.stat().st_size / 1024 / 1024:.1f} MB, over 5 MB")
    fonts = type3_fonts(copy)
    if fonts:
        out.append(f"the copy has Type 3 fonts: {', '.join(fonts)}")
    ratio = title_ratio(copy)
    if ratio < COPY_RATIO:
        out.append(f"the copy's title is {ratio} times the body's height, under {COPY_RATIO}")
    if not title_placed(copy, family):
        out.append("the copy's title is not the largest text on its first page, with the author line below it")
    if not heading_first(copy):
        out.append("the copy's reference list does not open with its heading")
    if info(copy) != info(deposited):
        out.append("the copy's information dictionary is not the deposited paper's")
    differences = word_differences(words(copy), words(deposited))
    if differences != allowed_differences(day):
        out.append("the copy's words differ from the deposited paper's beyond the date line and the heading: "
                   + "; ".join(differences)[:400])
    return out


def problems(site: pathlib.Path = SITE, ref: str | None = None, date: str | None = None,
             site_records: dict | None = None, root: pathlib.Path = ROOT,
             deposited: pathlib.Path | None = None) -> list[str]:
    site_records = records() if site_records is None else site_records
    if not (site / "index.html").is_file():
        return [f"{site}: no site built there; make site builds it"]
    found = pages(site)
    return (link_problems(site, found, site_records["website"])
            + out_problems(found, site_records, ref or site_records["tag"], root)
            + head_problems(found, site_records)
            + json_ld_problems(found, site_records, date)
            + citation_problems(site, found, site_records, date)
            + sitemap_problems(site, found, site_records)
            + date_problems(site, date)
            + css_problems(site, found)
            + (copy_problems(site / "paper" / site_records["pdf"], deposited, date,
                             site_records["authors"][0]["family"]) if date and deposited else []))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Check the website site/build.py writes.")
    parser.add_argument("--site", default=str(SITE), help="the built site (build/site/)")
    parser.add_argument("--ref", help="the commit its links out name, for the release tag")
    parser.add_argument("--date", help="the paper record's publication date it was built with")
    parser.add_argument("--deposited", help="the deposited paper as make paper builds it (paper/build/main.pdf), "
                                            "against which a dated site's copy is checked")
    args = parser.parse_args(argv)
    if args.date and not args.deposited:
        print("the copy of the paper is not checked here: --deposited names the paper make paper builds")
    found = problems(pathlib.Path(args.site), args.ref, args.date or None,
                     deposited=pathlib.Path(args.deposited) if args.deposited else None)
    for line in found:
        print(line)
    count = len(pages(pathlib.Path(args.site))) if (pathlib.Path(args.site) / "index.html").is_file() else 0
    print(f"the site: {count} pages, {len(found)} findings" + (f", dated {args.date}" if args.date else ", undated"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
