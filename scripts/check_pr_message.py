"""Check a pull request message against CONTRIBUTING.md, "The PR message".

    python scripts/check_pr_message.py --title "..." --body-file body.md
    python scripts/check_pr_message.py --pr 67

Checks the shape only: title length, the sections and their order, ticked
checklist boxes, leftover template comments, length. Exit 1 on any error;
warnings do not fail. It cannot judge the prose.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

REQUIRED = ["Summary", "Test plan", "Checklist"]
FORBIDDEN = re.compile(r"review history|history|changelog", re.I)
ISSUE_REF = re.compile(r"\b(Closes|Fixes|Resolves|Part of)\s+#\d+")
MAX_TITLE = 72
MAX_LINES = 60


def sections(lines: list[str]) -> list[tuple[int, str]]:
    heads = []
    for i, line in enumerate(lines):
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            heads.append((i, m.group(1)))
    return heads


def body_of(lines: list[str], heads: list[tuple[int, str]], name: str) -> list[str]:
    for k, (start, head) in enumerate(heads):
        if head == name:
            end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
            return [line for line in lines[start + 1 : end] if line.strip()]
    return []


def check(title: str, body: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if len(title) > MAX_TITLE:
        errors.append(f"title is {len(title)} characters, max {MAX_TITLE}")
    if title.rstrip().endswith("."):
        errors.append("title ends with a period")
    if re.search(r"#\d+", title):
        warnings.append("title carries an issue number; put it in the body")
    if re.match(r"(?i)(wip|draft)\b", title):
        errors.append("title starts with WIP or draft")

    lines = body.splitlines()
    nonblank = [line for line in lines if line.strip()]
    if len(nonblank) > MAX_LINES:
        errors.append(f"body has {len(nonblank)} non-blank lines, max {MAX_LINES}")
    if lines and lines[0].startswith("# "):
        errors.append("body starts with a top-level heading (the title repeated)")
    if "<!--" in body:
        errors.append("template comments left in the body")

    heads = sections(lines)
    names = [head for _, head in heads]
    for required in REQUIRED:
        if required not in names:
            errors.append(f"missing section '## {required}'")
    if all(required in names for required in REQUIRED):
        if names[0] != "Summary":
            errors.append("Summary must be the first section")
        if names[-1] != "Checklist":
            errors.append("Checklist must be the last section")
        if names.index("Checklist") != names.index("Test plan") + 1:
            errors.append("nothing goes between Test plan and Checklist")
    for head in names:
        if FORBIDDEN.search(head):
            errors.append(f"section '## {head}' does not belong in a PR message")
    if "Summary" in names and len(body_of(lines, heads, "Summary")) < 2:
        errors.append("Summary needs a paragraph and at least one bullet")
    if "Test plan" in names and not body_of(lines, heads, "Test plan"):
        errors.append("Test plan is empty")
    if "Checklist" in names:
        boxes = body_of(lines, heads, "Checklist")
        unticked = [box for box in boxes if box.lstrip().startswith("- [ ]")]
        if not boxes:
            errors.append("Checklist is empty")
        if unticked:
            errors.append(f"{len(unticked)} checklist box(es) unticked")
    if not ISSUE_REF.search(body):
        warnings.append("no issue reference (Closes #N or Part of #N)")
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pr", help="check an open pull request through gh")
    parser.add_argument("--title")
    parser.add_argument("--body-file")
    args = parser.parse_args()
    if args.pr:
        out = subprocess.check_output(["gh", "pr", "view", args.pr, "--json", "title,body"])
        data = json.loads(out)
        title, body = data["title"], data["body"]
    elif args.title is not None and args.body_file:
        with open(args.body_file, encoding="utf-8") as f:
            title, body = args.title, f.read()
    else:
        parser.error("give --pr N, or --title and --body-file")
    errors, warnings = check(title, body)
    for error in errors:
        print(f"error: {error}")
    for warning in warnings:
        print(f"warning: {warning}")
    verdict = "FAIL" if errors else "ok"
    print(f"PR message: {verdict} ({len(body.splitlines())} lines, title {len(title)} chars)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
