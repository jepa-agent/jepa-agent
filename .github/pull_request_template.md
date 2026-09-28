<!-- Rules: CONTRIBUTING.md, "The PR message". Delete every comment before opening; the checker rejects them. A missing issue link and more than 40 non-blank lines are warnings, everything else it reports is an error. -->

## Summary

<!-- The problem and the outcome in two or three sentences, then one bullet per change naming the file or component and what it does now. End with `Closes #N` or `Part of #N` when there is an issue. Describe the diff as it is, not how it got there (CONTRIBUTING.md, "The PR message"). -->

## Choices to check

<!-- Optional: decisions a reviewer may weigh differently, one bullet each with the reason. Delete the section if empty. -->

## Test plan

<!-- What ran beyond CI, where, and the result. Commands in code formatting, cluster jobs by ID. If CI covers everything, say so. -->

## Checklist

- [ ] No secrets, credentials, or cluster-specific personal paths
- [ ] No binaries or files >500 KB (checkpoints/datasets belong on the Hub, see docs/roadmap.md)
- [ ] `uv.lock` regenerated if dependencies changed
- [ ] CHANGELOG.md updated under [Unreleased] for user-visible changes
