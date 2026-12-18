r"""The blueprint's build, from this folder's source alone: the PDF by LuaLaTeX through latexmk and the web version by
plasTeX, as leanblueprint's two commands run them, into build/blueprint/ under the deposit's root.

    python -X utf8 blueprint/build.py               the PDF, copied to BLUEPRINT.pdf, then the web version
    python -X utf8 blueprint/build.py --ref REF     the same with every link out naming REF, a commit, where the source
                                                    names the release tag; BLUEPRINT.pdf is left as it is
    python -X utf8 blueprint/build.py --web         the web version alone (with --ref, as the site builds it)
    python -X utf8 blueprint/build.py --pdf         the PDF alone

The source here is generated with the release: content.tex holds every result with its whole proof, the wrappers
print.tex and web.tex, the macros, plasTeX's configuration, latexmk's, and lean-lines.json, each Lean declaration's
file and line. LATEXFLAGS in the environment passes options to lualatex. plasTeX's lookups of the source's own files are
answered from the source by a locator written into the build, so the web version runs no TeX tool. Each Lean badge
leanblueprint writes points at documentation nothing builds; here it is pointed at its declaration's line in lean/
instead. Python's standard library alone, beside the packages requirements-blueprint.txt pins.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build" / "blueprint"
SRC = BUILD / "src"
WEB = BUILD / "web"
WEB_REF = BUILD / "web.ref"
PRINT = BUILD / "print"
PDF = ROOT / "BLUEPRINT.pdf"
LINES = HERE / "lean-lines.json"
OWN = ("build.py", "lean-lines.json")   # this folder's files that are not the source
BADGE = re.compile(r'href="/find/#doc/([^"]+)"')
WINDOWS_LOCATOR = '@if exist "%~1" (echo %~f1) else if exist "%~1.tex" (echo %~f1.tex)\r\n'
POSIX_LOCATOR = """#!/bin/sh
for f in "$1" "$1.tex"; do
  if [ -f "$f" ]; then
    case "$f" in /*) echo "$f" ;; *) echo "$PWD/$f" ;; esac
    exit 0
  fi
done
"""


# plasTeX as its command runs it, with the dependency graph's nodes and edges, which plastexdepgraph gathers in sets of
# objects and so in no fixed order, handed to its dot writer sorted by their labels, so that two builds of one source
# write the same page; plastexdepgraph itself is left as installed
ORDERED_PLASTEX = """import sys
from plastexdepgraph.Packages import depgraph
from plasTeX.client import main
_to_dot = depgraph.DepGraph.to_dot
def to_dot(self, shapes):
    saved = self.nodes, self.edges, self.proof_edges
    self.nodes = dict.fromkeys(sorted(saved[0], key=lambda node: node.id))
    self.edges, self.proof_edges = (sorted(pairs, key=lambda pair: (pair[0].id, pair[1].id)) for pairs in saved[1:])
    try:
        return _to_dot(self, shapes)
    finally:
        self.nodes, self.edges, self.proof_edges = saved
depgraph.DepGraph.to_dot = to_dot
main(sys.argv[1:])
"""


def lines() -> dict:
    return json.loads(LINES.read_text(encoding="utf-8"))


def source(ref: str | None) -> dict[str, str]:
    """The source's files by their path in the folder, content.tex's links out naming REF for the release tag."""
    files = {p.relative_to(HERE).as_posix(): p.read_text(encoding="utf-8") for p in sorted(HERE.rglob("*"))
             if p.is_file() and p.name not in OWN and "__pycache__" not in p.parts}
    if ref:
        given = lines()
        tag = f"{given['repository']}/blob/{given['tag']}/"
        files["content.tex"] = files["content.tex"].replace(tag, f"{given['repository']}/blob/{ref}/")
    return files


def write_source(files: dict[str, str]) -> None:
    shutil.rmtree(SRC, ignore_errors=True)
    for name, text in files.items():
        path = SRC / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def build_pdf(ref: str | None) -> int:
    """latexmk in src/, into print/, as leanblueprint's pdf command runs it; the PDF copied to BLUEPRINT.pdf unless
    REF names a commit."""
    PRINT.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(["latexmk", "-output-directory=../print"], cwd=SRC, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    pdf, log = PRINT / "print.pdf", PRINT / "print.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else run.stdout
    if run.returncode != 0 or not pdf.is_file():
        print(f"latexmk failed on the blueprint:\n{text[-3000:]}")
        return 1
    missing = sorted(set(re.findall(r"Missing character: There is no (.+?) in font", text)))
    if missing:
        print("the blueprint's fonts lack: " + ", ".join(missing))
        return 1
    if ref:
        print(f"built build/blueprint/print/print.pdf, its links out at {ref}; BLUEPRINT.pdf names the tag")
    else:
        shutil.copyfile(pdf, PDF)
        print("wrote BLUEPRINT.pdf from blueprint/")
    return 0


def locator() -> list[str]:
    """plasTeX's option naming a locator that answers its lookups from src/ alone."""
    if os.name == "nt":
        path = BUILD / "locate.cmd"
        path.write_bytes(WINDOWS_LOCATOR.encode("ascii"))
    else:
        path = BUILD / "locate.sh"
        path.write_text(POSIX_LOCATOR, encoding="utf-8", newline="\n")
        path.chmod(0o755)
    return ["--kpsewhich", str(path)]


def point_badges(ref: str | None) -> None:
    """Each Lean badge pointed at its declaration's line in lean/, at the release tag or REF."""
    given = lines()
    at = ref or given["tag"]

    def url(name: str) -> str | None:
        found = given["declarations"].get(name)
        return f"{given['repository']}/blob/{at}/{found[0]}#L{found[1]}" if found else None

    for page in sorted(WEB.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        new = BADGE.sub(lambda m: f'href="{html.escape(url(html.unescape(m.group(1))) or m.group(0))}"', text)
        if new != text:
            page.write_text(new, encoding="utf-8", newline="\n")


def build_web(ref: str | None) -> int:
    """plasTeX with leanblueprint's configuration, in src/, into web/, as leanblueprint's web command runs it, with
    Python's hash seed fixed and the dependency graph handed to its writer in order (ORDERED_PLASTEX), so that two
    builds of one source write the same pages."""
    shutil.rmtree(WEB, ignore_errors=True)
    WEB_REF.unlink(missing_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    if not all(importlib.util.find_spec(name) for name in ("plasTeX", "plastexdepgraph")):
        print("plasTeX is not installed: see requirements-blueprint.txt")
        return 1
    run = subprocess.run([sys.executable, "-c", ORDERED_PLASTEX, "-c", "plastex.cfg", *locator(), "web.tex"], cwd=SRC,
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1", "PYTHONHASHSEED": "0"})
    if run.returncode != 0 or not (WEB / "index.html").is_file():
        print("the web version did not build:\n" + (run.stdout + run.stderr)[-3000:])
        return 1
    point_badges(ref)
    # The commit its links out name, empty for the release tag: what the site's build checks before it takes the pages.
    WEB_REF.write_text((ref or "") + "\n", encoding="utf-8", newline="\n")
    print("wrote build/blueprint/web/, the web version with its dependency graph"
          + (f", its links out at {ref}" if ref else ""))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build the blueprint from this folder's source.")
    parser.add_argument("--ref", help="the commit every link out names, for the release tag")
    parser.add_argument("--pdf", action="store_true", help="the PDF alone")
    parser.add_argument("--web", action="store_true", help="the web version alone")
    args = parser.parse_args(argv)
    write_source(source(args.ref))
    status = 0
    if not args.web:
        status = build_pdf(args.ref)
    if not args.pdf and status == 0:
        status = build_web(args.ref)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
