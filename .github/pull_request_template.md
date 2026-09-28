<!-- Rules: CONTRIBUTING.md, "The PR message". Delete every comment before opening; the checker rejects them. A missing issue link, more than 40 non-blank lines, and a missing Results section on a diff that touches `projects/` or a `configs/*.yaml` file are warnings, everything else it reports is an error. -->

## Summary

<!-- The problem and the outcome in two or three sentences, then one bullet per change naming the file or component and what it does now. End with `Closes #N` or `Part of #N` when there is an issue. Describe the diff as it is, not how it got there (CONTRIBUTING.md, "The PR message"). -->

## Choices to check

<!-- Optional: decisions a reviewer may weigh differently, one bullet each with the reason. Delete the section if empty. -->

## Results

<!-- Only when the PR adds or changes an experiment, a config or a reported number: what ran (config, seeds, hardware, wall time), the numbers in a table against the baseline, links to the runs and artifacts, and the command that reproduces them. Not run yet: say so and what is pending. Delete the section otherwise. -->

## Test plan

<!-- What ran beyond CI, where, and the result. Commands in code formatting, cluster jobs by ID. If CI covers everything, say so. -->

## Checklist

- [ ] No secrets, credentials, or cluster-specific personal paths
- [ ] No binaries or files >500 KB (checkpoints/datasets belong on the Hub, see docs/roadmap.md)
- [ ] `uv.lock` regenerated if dependencies changed
- [ ] CHANGELOG.md updated under [Unreleased] for user-visible changes
