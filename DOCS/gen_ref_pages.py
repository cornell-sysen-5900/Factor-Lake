"""
Auto-generates MkDocs reference pages for every Python module in the codebase. It also copies the pages kept in
pipeline/ into the site (COPIED_PAGES) and keeps the old addresses of renamed pages working (REDIRECTS).

This script is executed automatically by the `mkdocs-gen-files` plugin at the
start of every `mkdocs build` and `mkdocs serve` run.  It walks the source
packages, creates one virtual Markdown page per module, and writes a
SUMMARY.md that `mkdocs-literate-nav` uses to build the navigation tree.

Effect on the live site:
  - Add a function / class  → appears in the docs on the next build / hot-reload.
  - Delete a function / class → disappears automatically.
  - Add a new .py file       → a new reference page is created automatically.
  - Delete a .py file        → its reference page disappears automatically.

No docstrings are required.  mkdocstrings renders signatures and type
annotations for every symbol regardless of whether a docstring exists.
"""

import posixpath
import re
from pathlib import Path

import mkdocs_gen_files

# Absolute path to the project root (one level above this DOCS/ directory).
ROOT = Path(__file__).resolve().parent.parent

# Source packages to document.  Each must have an __init__.py so Python
# can import their modules (required by mkdocstrings).
SOURCE_PACKAGES = ["src", "app", "Visualizations", "aws_lambda", "pipeline"]

nav = mkdocs_gen_files.Nav()

# Pages kept next to the code they describe (pipeline/), copied into the site at build time: {repo file: site page}.
# Their links to each other and to DOCS/ pages become links between site pages. Other repo files are linked on
# GitHub, because they are outside the docs folder. For a new pull list (PULLS_V3.md), change its entry here.
REPO_BLOB = "https://github.com/cornell-sysen-5900/Factor-Lake/blob/main"
COPIED_PAGES = {
    "pipeline/DATA_UPDATE_GUIDE.md": "DATA_UPDATE_GUIDE.md",
    "pipeline/DATA_DICTIONARY.md": "DATA_DICTIONARY.md",
    "pipeline/PULLS_V2.md": "WRDS_PULLS.md",
}


def _site_links(text: str, source: Path) -> str:
    """Relative Markdown links ([x](PLAN.md), [x](../README.md)), read from the source's folder -> the site page
    for a copied page or a DOCS/ page, a GitHub blob URL for any other repo file."""

    def fix(m):
        target = m.group(2)
        if re.match(r"[a-z]+:|#|/", target):
            return m.group(0)
        path, _, anchor = target.partition("#")
        full = posixpath.normpath(posixpath.join(source.parent.as_posix(), path))
        if full.startswith("DOCS/"):          # a page of this site
            url = full[len("DOCS/"):]
        else:
            url = COPIED_PAGES.get(full) or f"{REPO_BLOB}/{full}"
        return f"{m.group(1)}({url}{'#' + anchor if anchor else ''})"
    return re.sub(r"(\[[^\]]*\])\(([^)\s]+)\)", fix, text)


# Old page addresses that still work: each opens the page that replaced it. {old page: new page}
REDIRECTS = {
    "SUPABASE_SETUP": "SUPABASE_LEGACY",
    "SUPABASE_UPLOAD_TOOL": "SUPABASE_LEGACY",
    "SUPABASE_MAINTENANCE_GUIDE": "SUPABASE_LEGACY",
    "Bandit & Safety": "SECURITY_SCANNING",
    "WRDS_DATA_PREVIEW": "WRDS_DATA_PREVIEW_ADMIN",
}
REDIRECT_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>This page has moved</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{url}">
<script>location.replace("{url}" + location.hash)</script>
<meta http-equiv="refresh" content="0; url={url}">
</head>
<body>This page has moved to <a href="{url}">{url}</a>.</body>
</html>
"""

for old, new in REDIRECTS.items():
    with mkdocs_gen_files.open(f"{old}/index.html", "w") as fh:
        fh.write(REDIRECT_PAGE.format(url=f"../{new}/"))

for source, page in COPIED_PAGES.items():
    with mkdocs_gen_files.open(page, "w") as fh:
        fh.write(_site_links((ROOT / source).read_text(encoding="utf-8"), Path(source)))
    mkdocs_gen_files.set_edit_path(page, Path("..") / source)

for package in SOURCE_PACKAGES:
    package_dir = ROOT / package
    if not package_dir.exists():
        continue

    for path in sorted(package_dir.rglob("*.py")):
        # Skip __init__ modules and bytecode cache folders.
        if path.name == "__init__.py" or "__pycache__" in path.parts:
            continue

        # e.g.  src/backtest_engine.py  →  src/backtest_engine
        module_rel = path.relative_to(ROOT).with_suffix("")

        # Python import identifier, e.g. "src.backtest_engine"
        ident = ".".join(module_rel.parts)

        # Virtual output path inside the docs tree,
        # e.g. "reference/src/backtest_engine.md"
        doc_path = Path("reference") / module_rel.with_suffix(".md")

        # Register with literate-nav using the module path tuple as the key.
        # IMPORTANT: SUMMARY.md lives at reference/SUMMARY.md, so links inside
        # it must be relative to reference/ — i.e. just "src/backtest_engine.md",
        # NOT "reference/src/backtest_engine.md" (which would double the prefix).
        nav[module_rel.parts] = module_rel.with_suffix(".md").as_posix()

        # Write the virtual page — just a heading and the mkdocstrings directive.
        with mkdocs_gen_files.open(doc_path, "w") as fh:
            fh.write(f"# `{ident}`\n\n")
            fh.write(f"::: {ident}\n")

        # Wire the "edit this page" link back to the real source file (edit paths start at DOCS/).
        mkdocs_gen_files.set_edit_path(doc_path, Path("..") / path.relative_to(ROOT))

# Write the auto-generated navigation file consumed by mkdocs-literate-nav.
with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
