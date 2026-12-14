# Security and repo hygiene

The full git history of `main` becomes public at the first release, and it
cannot be rewritten afterward, so gitleaks runs in pre-commit and in CI, and a
pre-commit hook blocks files over 500 KB.

## Never-commit list

- Credentials of any kind: API keys (W&B, HF, OpenAI, Anthropic), SSH keys,
  tokens, `.netrc` and `.env` files.
- Personal cluster paths or usernames, such as `/scratch/<netid>` or
  `/home/<netid>`. Use config values or environment variables instead.
- Data containing PII or human-subject content (IRB-covered material).
- Reviewer identities, review text or rebuttal drafts.
- Unpublished paper text or figures, which belong in Overleaf.
- Binaries or files over 500 KB, except `uv.lock`, which outgrows the limit as
  extras are added. Checkpoints, datasets and videos go to the Hub.
- Broad-permission share links, such as Drive folders open to anyone with the
  link.

## Local credentials

Keep your credentials in the git-ignored `env.sh`. Don't run `wandb login` or
`hf auth login`, because they write `~/.netrc` and a token file under
`HF_HOME`, which defaults to the home directory.

```bash
# in env.sh, after chmod 600 env.sh
export WANDB_API_KEY=<wandb-api-key>
export HF_TOKEN=<hf-token>
```

## Leaked secrets

If you commit a secret:

1. Rotate it immediately. Assume it is compromised the moment you push it.
2. Tell the PI.

While the repository is private, a coordinated history rewrite can also remove
the secret. After the public release, rotation is the only remedy.

## Vulnerability reports

To report a vulnerability, email the PI at mengye@nyu.edu.
