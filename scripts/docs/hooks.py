"""MkDocs hooks for the jepa-agent site.

Adds repository files outside docs/ as pages, rewrites relative links so each
one points at a site page or at the file on GitHub, and blocks crawlers while
the site is in staging mode.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from pathlib import Path

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parents[2]
IMAGE = re.compile(r"\.(png|jpe?g|gif|svg|webp)$", re.IGNORECASE)
GITHUB = "https://github.com/agentic-learning-ai-lab/jepa-agent"

# Repository file -> path on the site. Root files get flat page names;
# project write-ups and their images keep their repo paths so their relative
# links still hold.
EXTRA_PAGES = {
    "README.md": "overview.md",
    "CHANGELOG.md": "changelog.md",
    "CONTRIBUTING.md": "contributing.md",
    "SECURITY.md": "security.md",
}
EXTRA_PAGES.update(
    (str(p.relative_to(ROOT)), str(p.relative_to(ROOT)))
    for p in sorted((ROOT / "projects").rglob("*"))
    if p.suffix == ".md" or IMAGE.search(p.name)
)
REPO_OF_PAGE = {site: repo for repo, site in EXTRA_PAGES.items()}

MD_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
HTML_SRC = re.compile(r"""(\b(?:src|srcset|href)=")([^"]+)(")""")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
# Code is left alone: fenced blocks, then inline spans.
FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$", re.M | re.S)
INLINE_CODE = re.compile(r"(`+)[^`\n].*?\1")


def _outside_code(text: str, fn: Callable[[str], str]) -> str:
    """Apply ``fn`` to the parts of ``text`` that are not code."""

    def prose(part: str) -> str:
        out, last = [], 0
        for m in INLINE_CODE.finditer(part):
            out += [fn(part[last : m.start()]), m.group(0)]
            last = m.end()
        return "".join(out) + fn(part[last:])

    out, last = [], 0
    for m in FENCE.finditer(text):
        out += [prose(text[last : m.start()]), m.group(0)]
        last = m.end()
    return "".join(out) + prose(text[last:])


def on_config(config):
    staging = config.extra.get("staging", True)
    config.extra["staging"] = str(staging).strip().lower() not in ("0", "false", "no", "off", "")
    return config


def on_files(files, config):
    for repo_path, site_path in EXTRA_PAGES.items():
        content = (ROOT / repo_path).read_bytes()
        files.append(File.generated(config, site_path, content=content))
    if config.extra["staging"]:
        files.append(File.generated(config, "robots.txt", content="User-agent: *\nDisallow: /\n"))
    return files


def _site_path(repo_path: str, files) -> str | None:
    if repo_path in EXTRA_PAGES:
        return EXTRA_PAGES[repo_path]
    if repo_path.startswith("docs/") and files.get_file_from_path(repo_path[5:]):
        return repo_path[5:]
    return None


def on_page_markdown(markdown, page, config, files):
    page_site = page.file.src_uri
    page_repo = REPO_OF_PAGE.get(page_site, "docs/" + page_site)
    page_dir = posixpath.dirname(page_site)
    if page_site in REPO_OF_PAGE:
        # Generated pages edit their source file, not a docs/ copy.
        page.edit_url = f"{GITHUB}/edit/main/{page_repo}"

    def rewrite(match: re.Match, html: bool = False) -> str:
        target = match.group(2)
        if SCHEME.match(target) or target.startswith(("#", "/")):
            return match.group(0)
        path, sep, fragment = target.partition("#")
        repo_target = posixpath.normpath(posixpath.join(posixpath.dirname(page_repo), path))
        site_target = _site_path(repo_target, files)
        if site_target is not None and html:
            # Raw HTML is not resolved by MkDocs: link from the page's output URL.
            target_url = files.get_file_from_path(site_target).url
            new = posixpath.relpath(target_url, page.url or ".")
        elif site_target is not None:
            new = posixpath.relpath(site_target, page_dir or ".")
        elif (ROOT / repo_target).is_dir():
            new = f"{GITHUB}/tree/main/{repo_target}"
        else:
            new = f"{GITHUB}/blob/main/{repo_target}"
        return f"{match.group(1)}{new}{sep}{fragment}{match.group(3)}"

    def rewrite_links(text: str) -> str:
        text = MD_LINK.sub(rewrite, text)
        return HTML_SRC.sub(lambda match: rewrite(match, html=True), text)

    return _outside_code(markdown, rewrite_links)
