# Security and repo hygiene

The full git history of `main` becomes public at the first release, and it
**can never be rewritten afterward**. Prevention is the only defense, so
gitleaks runs in pre-commit and in CI, and a pre-commit hook blocks files over
500 KB.

## Never-commit list

- Credentials of any kind: API keys (W&B, HF, OpenAI, Anthropic), SSH keys,
  tokens, `.netrc` and `.env` files.
- Personal cluster paths or usernames, such as `/scratch/<netid>` or
  `/home/<netid>`, where config values or environment variables belong instead.
- Data containing PII or human-subject content (IRB-covered material).
- Reviewer identities, review text or rebuttal drafts.
- Unpublished paper text or figures, which belong in Overleaf.
- Binaries or files over 500 KB, since checkpoints, datasets and videos go to the
  Hub (docs/roadmap.md, phase 5).
- Broad-permission share links, such as Drive folders open to anyone with the
  link.

## Local credentials

Keep local credentials in the git-ignored `env.sh`, with mode 0600, as the
environment variables `WANDB_API_KEY` and `HF_TOKEN`. Don't run `wandb login` or
`hf auth login`, because they write `~/.netrc` and a token file under `HF_HOME`,
which is in the home directory by default.

## Large-file exemption

`uv.lock` is exempt from the 500 KB limit. It is text, it is the record that
makes every install reproducible, and it grows past the limit on its own as
extras are added.

## Leaked secrets

If a secret lands in a commit, follow these steps:

1. **Rotate it immediately.** Assume it is compromised the moment it is pushed.
2. Tell the PI about the leak.
3. While the repository is still private, a coordinated history rewrite is
   possible. After the public flip it is not, and rotation is the only remedy.

## Vulnerability reports

To report a vulnerability, email the PI at mengye@nyu.edu.
