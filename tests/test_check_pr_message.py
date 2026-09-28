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

- [x] No secrets, credentials, or cluster-specific personal paths
- [x] No binaries or files >500 KB
- [x] `uv.lock` unchanged: no dependency change
- [x] CHANGELOG.md updated under [Unreleased]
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
    body = GOOD.replace("- [x] No binaries", "- [ ] extra\n- [x] No binaries")
    assert "1 checklist box(es) unticked" in errors("t", body)


def test_empty_body_fails_without_crashing() -> None:
    assert "missing section '## Summary'" in errors("t", "")


def test_empty_optional_section_fails() -> None:
    body = GOOD.replace("## Test plan", "## Decisions\n\n## Test plan")
    assert "section '## Decisions' is empty; fill it or drop it" in errors("t", body)


def test_title_length_boundary() -> None:
    assert errors("x" * 72, GOOD) == []
    assert errors("x" * 73, GOOD) == ["title is 73 characters, max 72"]


def test_title_rules() -> None:
    assert "title has a period" in errors("Add a thing.", GOOD)
    assert "title carries an issue number; put it in the body" in errors("Fix #12", GOOD)
    assert "title says WIP" in errors("Add a thing (wip)", GOOD)
    assert "title has a period" in errors("Fix config. Preserve defaults", GOOD)
    assert errors("Bump to v0.1 defaults", GOOD) == []
    assert "title is empty" in errors("  ", GOOD)
    assert "title must be one line" in errors("a\rb", GOOD)
    assert "title must be one line" in errors("\nAdd a thing", GOOD)


def test_duplicate_sections_fail_before_order_checks() -> None:
    body = GOOD + "\n## Checklist\n\n- [x] again\n"
    assert errors("t", body) == ["section '## Checklist' appears more than once"]


def test_checklist_topics_and_bullet_styles() -> None:
    assert "Checklist lacks a ticked box about uv.lock" in errors(
        "t", GOOD.replace("- [x] `uv.lock` unchanged: no dependency change\n", "")
    )
    assert errors("t", GOOD + "* [ ] extra\n") == ["1 checklist box(es) unticked"]
    assert errors("t", GOOD.replace("- [x] No binaries", "* [X] No binaries")) == []
    assert errors("t", GOOD.replace("- [x] No binaries", "+ [x] No binaries")) == []
    assert "1 checklist box(es) unticked" in errors("t", GOOD + "1. [ ] numbered\n")
    two_topics = "- [x] `uv.lock` unchanged and CHANGELOG.md updated\n"
    one_box = GOOD.replace("- [x] `uv.lock` unchanged: no dependency change\n", two_topics)
    one_box = one_box.replace("- [x] CHANGELOG.md updated under [Unreleased]\n", "")
    assert "Checklist needs a separate ticked box for each of the four topics" in errors(
        "t", one_box
    )


def test_checklist_notes_may_mention_other_topics() -> None:
    secrets = "- [x] No secrets, credentials, or cluster-specific personal paths"
    assert errors("t", GOOD.replace(secrets, secrets + " (also checked uv.lock)")) == []
    assert errors("t", GOOD.replace(">500 KB", ">500KB")) == []


def test_fenced_code_is_not_a_paragraph() -> None:
    body = GOOD.replace("The problem and the outcome.", "```python\nprint(42)\n```")
    body = body.replace("Part of #1.\n", "")
    assert "Summary needs a paragraph and at least one bullet" in errors("t", body)


def test_fence_closes_only_on_a_compatible_delimiter() -> None:
    nested = "````markdown\n```python\nprint(42)\n```\n````"
    body = GOOD.replace("The problem and the outcome.", nested).replace("Part of #1.\n", "")
    assert "Summary needs a paragraph and at least one bullet" in errors("t", body)
    example = "The problem and the outcome.\n\n````\n```\nunclosed inner fence\n````"
    assert check("t", GOOD.replace("The problem and the outcome.", example)) == ([], [])


def test_experiment_diff_wants_a_results_section() -> None:
    warning = check_pr_message.NO_RESULTS
    assert check("t", GOOD, ["projects/x/run.py"])[1] == [warning]
    assert check("t", GOOD, ["src/jepa_agent/configs/train.yaml"])[1] == [warning]
    assert check("t", GOOD, ["src/jepa_agent/configs/train.yml"])[1] == []
    assert check("t", GOOD, ["src/jepa_agent/hub.py"])[1] == []
    with_results = GOOD.replace("## Test plan", "## Results\n\nNot run yet.\n\n## Test plan")
    assert check("t", with_results, ["projects/x/run.py"]) == ([], [])


def test_headings_inside_a_code_example_do_not_count() -> None:
    warning = check_pr_message.NO_RESULTS
    example = "````markdown\n## Results\n\nNot run yet.\n````\n\n## Test plan"
    fenced = GOOD.replace("## Test plan", example)
    assert check("t", fenced, ["projects/x/run.py"]) == ([], [warning])
    fenced_checklist = GOOD.replace("## Checklist", "```\n## Checklist\n```\n\n## Checklist")
    assert errors("t", fenced_checklist) == []


def test_a_section_of_only_fenced_code_is_not_empty() -> None:
    fenced_plan = GOOD.replace("- `uv run pytest` passes.", "```\nuv run pytest\n```")
    assert check("t", fenced_plan) == ([], [])
    for empty in ("```\n```", "```\n   \n```", "~~~\n\n~~~"):
        body = GOOD.replace("- `uv run pytest` passes.", empty)
        assert "section '## Test plan' is empty; fill it or drop it" in errors("t", body)


def test_issue_reference_alone_is_not_a_paragraph() -> None:
    message = "Summary needs a paragraph and at least one bullet"
    assert message in errors("t", GOOD.replace("The problem and the outcome.\n\n", ""))
    fenced = GOOD.replace("The problem and the outcome.", "```\ncode\n```")
    assert message in errors("t", fenced)
    assert errors("t", GOOD.replace("Part of #1.", "Part of #1 and #2, closes #3.")) == []


def test_indented_code_is_not_a_checklist() -> None:
    lines = [("    " + line if line.startswith("- [x]") else line) for line in GOOD.splitlines()]
    indented = "\n".join(lines)
    assert "Checklist lacks a ticked box about secrets" in errors("t", indented + "\n")
    assert errors("t", GOOD.replace("- [x] No binaries", "  - [x] No binaries")) == []
    nested = GOOD.replace("- [x] No binaries", "    - [ ] pending\n- [x] No binaries")
    assert "1 checklist box(es) unticked" in errors("t", nested)
    nested_ok = GOOD.replace("- [x] No binaries", "    - [x] done\n- [x] No binaries")
    assert errors("t", nested_ok) == []
    tabbed = [("\t" + line if line.startswith("- [x]") else line) for line in GOOD.splitlines()]
    assert "Checklist lacks a ticked box about secrets" in errors("t", "\n".join(tabbed) + "\n")
    fence_in_item = "    ```text\n    example\n    ```\n    - [ ] pending\n- [x] No binaries"
    with_fence = GOOD.replace("- [x] No binaries", fence_in_item)
    assert "1 checklist box(es) unticked" in errors("t", with_fence)


def test_an_indented_fence_is_code_not_a_fence() -> None:
    literal = "The problem and the outcome.\n\n    ```\n    a literal fence in a code block"
    assert check("t", GOOD.replace("The problem and the outcome.", literal)) == ([], [])


def test_a_comment_shown_inside_a_fence_is_content() -> None:
    example = "The problem and the outcome.\n\n```html\n<!-- an example comment -->\n```"
    assert check("t", GOOD.replace("The problem and the outcome.", example)) == ([], [])


def test_body_starts_with_summary() -> None:
    assert "body must start with '## Summary', nothing before it" in errors("t", "intro\n\n" + GOOD)


def test_summary_needs_a_paragraph_and_a_bullet() -> None:
    assert "Summary needs a paragraph and at least one bullet" in errors(
        "t", GOOD.replace("- `a.py`: does this now.\n", "Another sentence.\n")
    )
    heading_only = GOOD.replace("The problem and the outcome.", "### Detail")
    heading_only = heading_only.replace("Part of #1.\n", "")
    assert "Summary needs a paragraph and at least one bullet" in errors("t", heading_only)
    assert errors("t", GOOD.replace("- `a.py`", "+ `a.py`")) == []


def padded(bullets: int) -> tuple[str, int]:
    padding = "".join(f"- bullet {i}\n" for i in range(bullets))
    body = GOOD.replace("Part of #1.", padding + "Part of #1.")
    return body, sum(1 for line in body.splitlines() if line.strip())


def test_long_body_warns_then_fails() -> None:
    body, n = padded(40)
    assert 40 < n <= 60
    assert check("t", body) == ([], [f"body has {n} non-blank lines; aim under 40"])
    body, n = padded(60)
    assert n > 60
    assert errors("t", body) == [f"body has {n} non-blank lines, max 60"]


def test_title_repeated_as_a_heading_fails() -> None:
    assert "title repeated as a heading" in errors("Add a thing", "## Add a thing\n\n" + GOOD)


def test_history_section_and_template_comment_fail() -> None:
    body = GOOD.replace("## Test plan", "## Review history\n\nr1\n\n## Test plan")
    assert "section '## Review history' does not belong in a PR message" in errors("t", body)
    comment = "HTML comments left in the body (the template's, or any other)"
    assert comment in errors("t", GOOD + "<!-- x -->\n")


def test_missing_issue_reference_is_a_warning() -> None:
    warning = "no issue reference in Summary (Closes #N or Part of #N, when there is one)"
    assert check("t", GOOD.replace("Part of #1.", "Done."))[1] == [warning]
    moved = GOOD.replace("Part of #1.", "Done.").replace(
        "## Checklist", "Part of #1.\n\n## Checklist"
    )
    assert check("t", moved)[1] == [warning]
