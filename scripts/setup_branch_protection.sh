#!/usr/bin/env bash
# Apply branch protection to main. Requires GitHub Team (or public repo) and admin rights.
#
# Usage:
#   bash scripts/setup_branch_protection.sh                    # defaults, approvals=0 (solo phase)
#   bash scripts/setup_branch_protection.sh <owner/repo> 1     # once students contribute
#
# Notes:
# - required_linear_history stays FALSE: this repo merges with merge commits only
#   (squash/rebase are disabled at the repo level) so hashes remain shared with the
#   private -dev mirror after the public flip. Linear history would forbid that.
# - The checks list must match the job names in .github/workflows/ci.yml.
set -euo pipefail

REPO="${1:-agentic-learning-ai-lab/jepa-agent}"
APPROVALS="${2:-0}"

gh api --method PUT -H "Accept: application/vnd.github+json" \
  "repos/${REPO}/branches/main/protection" --input - <<EOF
{
  "required_status_checks": {
    "strict": false,
    "checks": [
      {"context": "lint"},
      {"context": "types"},
      {"context": "test"},
      {"context": "lock"},
      {"context": "gitleaks"}
    ]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "required_approving_review_count": ${APPROVALS},
    "require_code_owner_reviews": false,
    "dismiss_stale_reviews": false
  },
  "restrictions": null,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_conversation_resolution": true
}
EOF

echo "Branch protection applied to ${REPO}:main (required approvals: ${APPROVALS})."
