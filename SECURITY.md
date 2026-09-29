# Security and repo hygiene

This repo's full git history becomes public at first release and **can never be
rewritten afterward** (history is shared with the private mirror). Prevention is the
only defense — hence gitleaks in pre-commit and CI, and the 500 KB file blocker.

## Never commit

- Credentials of any kind: API keys (W&B, HF, OpenAI/Anthropic), SSH keys, tokens,
  `.netrc`, `.env` files.
  Local credentials go in the git-ignored `env.sh`, mode 0600, as environment
  variables (`WANDB_API_KEY`, `HF_TOKEN`); never `wandb login` or `hf auth login`,
  which write `~/.netrc` and a token file under `HF_HOME` (the home directory
  by default).
- Personal cluster paths or usernames (`/scratch/<netid>`, `/home/<netid>`) — use
  config values or environment variables.
- Data containing PII or human-subject content (IRB-covered material).
- Reviewer identities, review text, or rebuttal drafts.
- Unpublished paper text or figures (that belongs in Overleaf).
- Binaries or files >500 KB — checkpoints, datasets, videos go to the Hub
  (docs/roadmap.md phase 5). The pre-commit hook blocks these. **`uv.lock` is
  exempt**: it is text, it is the record that makes every install reproducible,
  and it grows past the limit on its own as extras are added.
- Broad-permission share links (e.g. anyone-with-link Drive folders).

## If a secret lands in a commit

1. **Rotate it immediately** — assume it is compromised the moment it is pushed.
2. Tell the PI.
3. While the repo is still private, a coordinated history rewrite is possible.
   After the public flip it is not; rotation is the only remedy.

## Reporting a vulnerability

Email the PI: mengye@nyu.edu.
