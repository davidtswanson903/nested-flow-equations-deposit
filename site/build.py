r"""The deposit's website, built from the public tree alone, in Python's standard library: site/records.json, the
records' one source for the site, the blueprint's web version, BLUEPRINT.pdf and, once the paper's record is published,
the site's copy of the paper. It writes build/site/, the pages the Pages workflow deploys.

    python -X utf8 site/build.py [--ref REF] [--web-built] [--date YYYY-MM-DD]
        the site into build/site/: index.html; blueprint/, the web version built with every link out at REF (the
        release tag without it), each page's head made for the site; BLUEPRINT.pdf; and, with --date, the paper record's
        publication date, paper/index.html and the copy, build/copy/main.pdf, which `copy` builds. --web-built takes
        the web version already in build/blueprint/web/, built at REF, as the workflow's Windows job builds it
    python -X utf8 site/build.py copy YYYY-MM-DD
        the site's copy of the paper into build/copy/: the paper built with \nfdsitecopy, the record's date, so the
        title is about twice the body's height, the date stands under the author line and the reference list opens
        with its heading (LATEXFLAGS in the environment passes options to pdflatex)
    python -X utf8 site/build.py published
        the paper record's publication date, looked up in Zenodo's public records by its DOI with no token, printed as
        date=YYYY-MM-DD where the record is published, and nothing where it is not or no DOI is reserved: what the
        workflow runs, once, before it builds

Every page carries its own title, description and canonical address, its language, the author with their ORCID, the
licence, the keywords, Open Graph's and Twitter's tags; the landing page carries the three works as schema.org
JSON-LD, and the paper's page Highwire's citation tags and Dublin Core's. Nothing is dated but by the record's date.
Two builds of the same tree and the same date write the same bytes.
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RECORDS = HERE / "records.json"
SITE = ROOT / "build" / "site"
WEB = ROOT / "build" / "blueprint" / "web"
WEB_REF = ROOT / "build" / "blueprint" / "web.ref"
COPY = ROOT / "build" / "copy"
PAPER = ROOT / "paper"
ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
ZENODO_DOI = re.compile(r"10\.5281/zenodo\.(\d+)")
# The rules that keep a page from scrolling sideways: a wide formula, table or listing scrolls inside its own box, and a
# long name or address breaks where it must. The blueprint's pages take these alone, after plasTeX's theme; the site's
# own pages take them with the rest of STYLE.
FIT = """/* No page scrolls sideways: a wide formula, table or listing scrolls inside its own box, and a long name or
   address breaks where it must. */
html { -webkit-text-size-adjust: 100%; }
body { overflow-wrap: break-word; }
code, .ttfamily, a.lean_decl { overflow-wrap: anywhere; }
pre, table, .displaymath, mjx-container[display="true"] { display: block; max-width: 100%; overflow-x: auto; }
img, video { max-width: 100%; height: auto; }
"""
STYLE = FIT + """/* The site's own pages: one column. */
body { margin: 0 auto; max-width: 46rem; padding: 1.25rem; font: 1.0625rem/1.55 Georgia, "Times New Roman", serif;
       color: #1b1b1b; background: #fff; }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 0.5rem 0 0.75rem; }
h2 { font-size: 1.2rem; margin: 1.75rem 0 0.5rem; }
a { color: #1f4e8c; }
p, li { hyphens: auto; }
ul { padding-left: 1.25rem; }
.byline { margin: 0 0 1rem; }
.label { font-weight: bold; }
.links li { margin: 0.25rem 0; }
svg { max-width: 100%; height: auto; }
"""
FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#1f4e8c"/>\
<path d="M8 9h16L16 24z" fill="none" stroke="#fff" stroke-width="2.5" stroke-linejoin="round"/></svg>
"""


# --- the source ---

def records() -> dict:
    return json.loads(RECORDS.read_text(encoding="utf-8"))


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def spoken(day: str) -> str:
    """A day as the pages and the copy print it: 15 January 2027."""
    d = datetime.date.fromisoformat(day)
    return f"{d.day} {d.strftime('%B')} {d.year}"


def address(site: dict, path: str) -> str:
    """A page's canonical address: the site's, then its path."""
    return site["website"].rstrip("/") + "/" + path


# --- the head every page carries ---

def head(site: dict, page: dict, path: str, kind: str = "website", extra: list[str] | None = None,
         style: str = "style.css", icon: str = "favicon.svg") -> list[str]:
    """The tags a page's head carries, after its charset and viewport: its title, description and canonical address,
    the author, the licence, the keywords, the icon, the stylesheet, Open Graph's and Twitter's tags, and any extra."""
    url = address(site, path)
    author = site["authors"][0]
    out = [f"<title>{esc(page['title'])}</title>",
           f'<meta name="description" content="{esc(page["description"])}" />',
           f'<link rel="canonical" href="{esc(url)}" />',
           f'<meta name="author" content="{esc(author["name"])}" />',
           f'<link rel="author" href="{esc(author["orcid"])}" />',
           f'<link rel="license" href="{esc(site["license"]["url"])}" />',
           f'<meta name="keywords" content="{esc(", ".join(site["keywords"]))}" />',
           f'<link rel="icon" href="{esc(icon)}" type="image/svg+xml" />',
           f'<link rel="stylesheet" href="{esc(style)}" />',
           f'<meta property="og:type" content="{kind}" />',
           f'<meta property="og:title" content="{esc(page["title"])}" />',
           f'<meta property="og:description" content="{esc(page["description"])}" />',
           f'<meta property="og:url" content="{esc(url)}" />',
           f'<meta property="og:site_name" content="{esc(site["title"])}" />',
           f'<meta property="og:locale" content="{esc(site["locale"])}" />',
           '<meta name="twitter:card" content="summary" />',
           f'<meta name="twitter:title" content="{esc(page["title"])}" />',
           f'<meta name="twitter:description" content="{esc(page["description"])}" />']
    return out + (extra or [])


def document(site: dict, tags: list[str], body: list[str]) -> str:
    return ("<!DOCTYPE html>\n"
            f'<html lang="{esc(site["language"])}">\n<head>\n<meta charset="utf-8" />\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
            + "\n".join(tags) + "\n</head>\n<body>\n" + "\n".join(body) + "\n</body>\n</html>\n")


def json_ld(graph: list[dict]) -> str:
    data = {"@context": "https://schema.org", "@graph": graph}
    text = json.dumps(data, ensure_ascii=False, indent=1).replace("</", "<\\/")
    return f'<script type="application/ld+json">\n{text}\n</script>'


def person(site: dict) -> list[dict]:
    return [{"@type": "Person", "name": a["name"], "givenName": a["given"], "familyName": a["family"],
             "identifier": a["orcid"], "sameAs": a["orcid"]} for a in site["authors"]]


def works(site: dict, date: str | None) -> list[dict]:
    """The three works as schema.org gives them, joined: the paper a ScholarlyArticle, the repository a
    SoftwareSourceCode that supplements it, the blueprint a TechArticle based on both."""
    doi = site["dois"]
    paper_id, code_id, book_id = (address(site, p) for p in ("#paper", "#repository", "#blueprint"))
    paper = {"@type": "ScholarlyArticle", "@id": paper_id, "headline": site["title"], "name": site["title"],
             "author": person(site), "abstract": site["abstract"]["text"], "keywords": site["keywords"],
             "inLanguage": site["language"], "license": site["license"]["url"],
             "url": address(site, "paper/" if date else ""), "isBasedOn": {"@id": code_id}}
    if date:
        paper["datePublished"] = date
    code = {"@type": "SoftwareSourceCode", "@id": code_id, "name": site["repository_title"],
            "codeRepository": site["repository"], "programmingLanguage": ["Python", "Lean"],
            "author": person(site), "license": site["license"]["url"], "version": site["version"],
            "url": site["repository"], "isPartOf": {"@id": paper_id}}
    book = {"@type": "TechArticle", "@id": book_id, "headline": site["pages"]["blueprint"]["title"],
            "name": site["pages"]["blueprint"]["title"], "author": person(site), "inLanguage": site["language"],
            "license": site["license"]["url"], "url": address(site, "blueprint/"),
            "isBasedOn": [{"@id": paper_id}, {"@id": code_id}], "encoding": {
                "@type": "MediaObject", "contentUrl": address(site, "BLUEPRINT.pdf"), "encodingFormat":
                "application/pdf"}}
    for node, key in ((paper, "paper"), (code, "repository"), (book, "blueprint")):
        if doi.get(key):
            node["identifier"] = f"https://doi.org/{doi[key]}"
    return [paper, code, book]


# --- the pages ---

def byline(site: dict) -> str:
    return '<p class="byline">' + ", ".join(
        f'{esc(a["name"])} (<a href="{esc(a["orcid"])}">ORCID</a>)' for a in site["authors"]) + "</p>"


def landing(site: dict, date: str | None) -> str:
    page = site["pages"]["index"]
    doi = site["dois"]
    body = [f"<h1>{esc(site['title'])}</h1>", byline(site)]
    for block in site["entry"]:
        body.append(f'<p><span class="label">{esc(block["label"])}.</span> {block["html"]}</p>')
    body.append(f"<h2>{esc(site['words']['contents'])}</h2>")
    body.append("<ul>" + "".join(f"<li>{item}</li>" for item in site["contents"]) + "</ul>")
    body.append(f"<h2>{esc(site['words']['links'])}</h2>")
    links = []
    if date:
        links.append(f'<a href="paper/">{esc(site["words"]["paper_page"])}</a>')
    links += [f'<a href="blueprint/">{esc(site["words"]["blueprint_web"])}</a>',
              f'<a href="BLUEPRINT.pdf">{esc(site["words"]["blueprint_pdf"])}</a>',
              f'<a href="{esc(site["repository"])}">{esc(site["words"]["repository"])}</a>',
              f'<a href="{esc(site["repository"])}#{esc(site["words"]["check_anchor"])}">'
              f'{esc(site["words"]["check"])}</a>']
    body.append('<ul class="links">' + "".join(f"<li>{x}</li>" for x in links) + "</ul>")
    named = [(site["words"][f"doi_{k}"], doi[k]) for k in ("paper", "repository", "blueprint") if doi.get(k)]
    if named:
        body.append(f"<h2>{esc(site['words']['records'])}</h2>")
        body.append("<ul>" + "".join(f'<li>{esc(w)}: <a href="https://doi.org/{esc(d)}">https://doi.org/{esc(d)}</a>'
                                     f"</li>" for w, d in named) + "</ul>")
    before, _, after = site["words"]["license"].partition("{license}")
    body.append(f'<p>{esc(before)}<a href="{esc(site["license"]["url"])}">{esc(site["license"]["id"])}</a>'
                f"{esc(after)}</p>")
    return document(site, head(site, page, "", extra=[json_ld(works(site, date))]), body)


def citation_tags(site: dict, date: str) -> list[str]:
    """Highwire's tags in Scholar's forms, then Dublin Core's."""
    pdf = address(site, f"paper/{site['pdf']}")
    out = [f'<meta name="citation_title" content="{esc(site["title"])}" />']
    out += [f'<meta name="citation_author" content="{esc(a["family"])}, {esc(a["given"])}" />' for a in site["authors"]]
    out += [f'<meta name="citation_publication_date" content="{date.replace("-", "/")}" />',
            f'<meta name="citation_pdf_url" content="{esc(pdf)}" />',
            f'<meta name="citation_abstract" content="{esc(site["abstract"]["text"])}" />',
            f'<meta name="citation_keywords" content="{esc("; ".join(site["keywords"]))}" />',
            f'<meta name="citation_language" content="{esc(site["language"])}" />']
    if site["dois"].get("paper"):
        out.append(f'<meta name="citation_doi" content="{esc(site["dois"]["paper"])}" />')
    out += ['<link rel="schema.DC" href="http://purl.org/dc/elements/1.1/" />',
            f'<meta name="DC.title" content="{esc(site["title"])}" />']
    out += [f'<meta name="DC.creator" content="{esc(a["family"])}, {esc(a["given"])}" />' for a in site["authors"]]
    out += [f'<meta name="DC.date" content="{date}" />',
            f'<meta name="DC.language" content="{esc(site["language"])}" />',
            f'<meta name="DC.rights" content="{esc(site["license"]["url"])}" />',
            '<meta name="DC.type" content="Text" />']
    if site["dois"].get("paper"):
        out.append(f'<meta name="DC.identifier" content="https://doi.org/{esc(site["dois"]["paper"])}" />')
    return out


def paper_page(site: dict, date: str) -> str:
    page = site["pages"]["paper"]
    words = site["words"]
    body = [f"<h1>{esc(site['title'])}</h1>", byline(site),
            f"<p>{esc(words['published'])} {esc(spoken(date))}.</p>",
            f"<h2>{esc(words['abstract'])}</h2>", f"<p>{site['abstract']['html']}</p>",
            f'<p><span class="label">{esc(words["keywords"])}:</span> {esc("; ".join(site["keywords"]))}</p>',
            '<ul class="links">',
            f'<li><a href="{esc(site["pdf"])}">{esc(words["paper_pdf"])}</a></li>']
    if site["dois"].get("paper"):
        d = site["dois"]["paper"]
        body.append(f'<li>{esc(words["doi_paper"])}: <a href="https://doi.org/{esc(d)}">https://doi.org/{esc(d)}</a>'
                    "</li>")
    body += [f'<li><a href="../blueprint/">{esc(words["blueprint_web"])}</a></li>',
             f'<li><a href="{esc(site["repository"])}">{esc(words["repository"])}</a></li>',
             f'<li><a href="../">{esc(words["home"])}</a></li>', "</ul>"]
    extra = citation_tags(site, date) + [json_ld([works(site, date)[0]])]
    return document(site, head(site, page, "paper/", kind="article", extra=extra, style="../style.css",
                               icon="../favicon.svg"), body)


# --- the blueprint's pages ---

TITLE = re.compile(r"<title>(.*?)</title>", re.S)
HEAD_OPEN = re.compile(r"<head>\n?")
HTML_OPEN = re.compile(r"<html[^>]*>")


def blueprint_pages(site: dict, web: pathlib.Path, out: pathlib.Path) -> list[str]:
    """The web version copied whole, each page's head made for the site: its title, description, canonical address
    and the rest after plasTeX's own charset, viewport and theme, then the rules that keep a page from scrolling
    sideways (FIT). The front page is the blueprint's, the page titled as the introduction is its introduction's, the
    dependency graph's its own, and every other a chapter's, under the chapter's title as plasTeX gives it. Its pages'
    paths, for the sitemap."""
    shutil.copytree(web, out)
    pages = site["pages"]
    written = []
    for path in sorted(out.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        found = TITLE.search(text)
        own = " ".join(html.unescape(re.sub(r"<[^>]+>", "", found.group(1))).split()) if found else path.stem
        if path.name == "index.html":
            page = pages["blueprint"]
        elif path.name == "dep_graph_document.html":
            page = pages["graph"]
        elif own == pages["introduction"]["heading"]:
            page = pages["introduction"]
        else:
            page = {field: pages["chapter"][field].replace("{chapter}", own) for field in ("title", "description")}
        rel = "blueprint/" + ("" if path.name == "index.html" else path.name)
        extra = [json_ld([works(site, None)[2]])] if path.name == "index.html" else []
        tags = head(site, page, rel, kind="article", extra=extra, style="../fit.css", icon="../favicon.svg")
        text = TITLE.sub("", text, count=1)
        text = HTML_OPEN.sub(f'<html lang="{esc(site["language"])}">', text, count=1)
        text = text.replace("</head>", "\n".join(tags) + "\n</head>", 1)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(rel)
    return written


# --- the whole ---

def sitemap(site: dict, paths: list[str]) -> str:
    rows = "".join(f"  <url><loc>{esc(address(site, p))}</loc></url>\n" for p in paths)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + rows + "</urlset>\n")


def build_web(ref: str | None) -> None:
    command = [sys.executable, "-X", "utf8", str(ROOT / "blueprint" / "build.py"), "--web"]
    subprocess.run(command + (["--ref", ref] if ref else []), cwd=ROOT, check=True)


def build(ref: str | None, web_built: bool, date: str | None) -> int:
    site = records()
    if date and not ISO.fullmatch(date):
        print(f"--date {date}: not a day as YYYY-MM-DD")
        return 2
    if not web_built:
        build_web(ref)
    held = WEB_REF.read_text(encoding="utf-8").strip() if WEB_REF.is_file() else None
    if held != (ref or ""):
        print(f"build/blueprint/web/ was built at {held or site['tag'] if held is not None else 'no ref'}, not at "
              f"{ref or site['tag']}; build it again")
        return 1
    if date and not (COPY / "main.pdf").is_file():
        print(f"the dated site needs the copy, build/copy/main.pdf: python site/build.py copy {date}")
        return 1
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir(parents=True)
    (SITE / "style.css").write_text(STYLE, encoding="utf-8", newline="\n")
    (SITE / "fit.css").write_text(FIT, encoding="utf-8", newline="\n")
    (SITE / "favicon.svg").write_text(FAVICON, encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "BLUEPRINT.pdf", SITE / "BLUEPRINT.pdf")
    (SITE / "index.html").write_text(landing(site, date), encoding="utf-8", newline="\n")
    paths = [""]
    if date:
        (SITE / "paper").mkdir()
        (SITE / "paper" / "index.html").write_text(paper_page(site, date), encoding="utf-8", newline="\n")
        shutil.copyfile(COPY / "main.pdf", SITE / "paper" / site["pdf"])
        paths += ["paper/", f"paper/{site['pdf']}"]
    paths += blueprint_pages(site, WEB, SITE / "blueprint") + ["BLUEPRINT.pdf"]
    (SITE / "sitemap.xml").write_text(sitemap(site, paths), encoding="utf-8", newline="\n")
    (SITE / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {address(site, 'sitemap.xml')}\n",
                                     encoding="utf-8", newline="\n")
    print(f"wrote build/site/: {len(paths)} pages and files in the sitemap"
          + (f", dated {date}" if date else ", no paper page until the paper's record is published"))
    return 0


def build_copy(day: str) -> int:
    """The paper with \\nfdsitecopy, as the public Makefile's paper target builds it, into build/copy/."""
    if not ISO.fullmatch(day):
        print(f"{day}: not a day as YYYY-MM-DD")
        return 2
    shutil.rmtree(COPY, ignore_errors=True)
    COPY.mkdir(parents=True)
    flags = os.environ.get("LATEXFLAGS", "").split()
    tex = ["pdflatex", *flags, "-interaction=nonstopmode", "-halt-on-error", "-output-directory=../build/copy",
           "-jobname=main", f"\\def\\nfdsitecopy{{{spoken(day)}}}\\input{{main.tex}}"]
    steps = [(tex, PAPER), (["bibtex", "main"], COPY), (tex, PAPER), (tex, PAPER)]
    shutil.copyfile(PAPER / "references.bib", COPY / "references.bib")
    for command, where in steps:
        run = subprocess.run(command, cwd=where, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode != 0:
            print(f"{command[0]} failed on the copy:\n{run.stdout[-3000:]}")
            return 1
    print(f"wrote build/copy/main.pdf, the site's copy, dated {spoken(day)}")
    return 0


def published() -> int:
    """The paper record's publication date, from Zenodo's public records API with no token: printed as date=… where
    the record is published."""
    doi = records()["dois"].get("paper")
    found = ZENODO_DOI.fullmatch(doi or "")
    if not found:
        return 0
    try:
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{found.group(1)}", timeout=60) as answer:
            record = json.load(answer)
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            return 0  # reserved, not yet published: the site waits for it
        raise
    day = (record.get("metadata") or {}).get("publication_date")
    # published: InvenioRDM's status, or, in Zenodo's legacy form, submitted with no status given
    published_now = (record.get("status") == "published" or record.get("is_published") is True
                     or ("status" not in record and record.get("submitted") is True))
    if published_now and day and ISO.fullmatch(day):
        print(f"date={day}")
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["copy"] and len(argv) == 2:
        return build_copy(argv[1])
    if argv == ["published"]:
        return published()
    parser = argparse.ArgumentParser(description="Build the deposit's website into build/site/.")
    parser.add_argument("--ref", help="the commit the blueprint's links out name, for the release tag")
    parser.add_argument("--web-built", action="store_true", help="take the web version built at REF as it stands")
    parser.add_argument("--date", help="the paper record's publication date, YYYY-MM-DD, once it is published")
    args = parser.parse_args(argv)
    return build(args.ref, args.web_built, args.date)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
