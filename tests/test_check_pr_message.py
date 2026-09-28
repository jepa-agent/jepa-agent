"""The PR message checker: shape rules from CONTRIBUTING.md, "The PR message"."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_pr_message", Path(__file__).resolve().parents[1] / "scripts" / "check_pr_message.py"
)
assert _spec is not None and _spec.loader is not None
check_pr_message = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_pr_message)
check = check_pr_message.check

GOOD = """## Summary

The problem and the outcome.

- `a.py`: does this now.

Part of #1.

## Test plan

- `uv run pytest` passes.

## Checklist

- [x] one
- [x] two
"""


def errors(title: str, body: str) -> list[str]:
    return check(title, body)[0]


def test_good_message_passes() -> None:
    assert check("Add a thing", GOOD) == ([], [])


def test_extra_section_between_summary_and_test_plan_passes() -> None:
    body = GOOD.replace("## Test plan", "## Results\n\n| a | b |\n\n## Test plan")
    assert errors("Add a thing", body) == []


def test_section_after_checklist_fails() -> None:
    assert "Checklist must be the last section" in errors("t", GOOD + "\n## Notes\n\nx\n")


def test_crlf_body_passes() -> None:
    assert errors("t", GOOD.replace("\n", "\r\n")) == []


def test_subheading_inside_summary_is_not_a_section() -> None:
    body = GOOD.replace("- `a.py`", "### Detail\n\n- `a.py`")
    assert errors("t", body) == []


def test_unticked_indented_box_fails() -> None:
    body = GOOD.replace("- [x] two", "- [x] two\n  - [ ] sub")
    assert "1 checklist box(es) unticked" in errors("t", body)


def test_empty_body_fails_without_crashing() -> None:
    assert "missing section '## Summary'" in errors("t", "")


def test_empty_optional_section_fails() -> None:
    body = GOOD.replace("## Test plan", "## Choices to check\n\n## Test plan")
    assert "section '## Choices to check' is empty; fill it or drop it" in errors("t", body)


def test_title_length_boundary() -> None:
    assert errors("x" * 72, GOOD) == []
    assert errors("x" * 73, GOOD) == ["title is 73 characters, max 72"]


def test_title_rules() -> None:
    assert "title ends with a period" in errors("Add a thing.", GOOD)
    assert "title carries an issue number; put it in the body" in errors("Fix #12", GOOD)
    assert "title starts with WIP or draft" in errors("WIP: thing", GOOD)


def test_history_section_and_template_comment_fail() -> None:
    body = GOOD.replace("## Test plan", "## Review history\n\nr1\n\n## Test plan")
    assert "section '## Review history' does not belong in a PR message" in errors("t", body)
    assert "template comments left in the body" in errors("t", GOOD + "<!-- x -->\n")


def test_missing_issue_reference_is_a_warning() -> None:
    assert check("t", GOOD.replace("Part of #1.", "Done."))[1] == [
        "no issue reference (Closes #N or Part of #N)"
    ]
