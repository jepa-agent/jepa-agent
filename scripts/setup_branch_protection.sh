#!/usr/bin/env bash
# Apply branch protection to main. Requires GitHub Team (or public repo) and admin rights.
#
# Usage:
#   bash scripts/setup_branch_protection.sh [owner/repo] [approvals] [enforce_admins]
#   bash scripts/setup_branch_protection.sh                              # defaults: 1 approval, admins enforced
#   bash scripts/setup_branch_protection.sh jepa-agent/jepa-agent 1 false
#                                                                        # setup phase: PI can bypass
#
# Review gate: approvals must come from a CODE OWNER (.github/CODEOWNERS), so only
# code-owner approvals count. enforce_admins=false lets repo admins (org owners)
# bypass the gate — use only during repo setup, then re-run with the default (true).
#
# Notes:
# - required_linear_history stays FALSE: this repo merges with merge commits only
#   (squash/rebase are disabled at the repo level) so hashes remain shared with the
#   private -dev mirror after the public flip. Linear history would forbid that.
# - The checks list must match the job names in .github/workflows/ci.yml.
set -euo pipefail

REPO="${1:-jepa-agent/jepa-agent}"
APPROVALS="${2:-1}"
ENFORCE_ADMINS="${3:-true}"

gh api --method PUT -H "Accept: application/vnd.github+json" \
  "repos/${REPO}/branches/main/protection" --input - <<EOF
{
  "required_status_checks": {
    "strict": false,
    "checks": [
      {"context": "lint"},
      {"context": "types"},
      {"context": "test"},
      {"context": "test-extras"},
      {"context": "lock"},
      {"context": "gitleaks"},
      {"context": "docs"},
      {"context": "wheel"}
    ]
  },
  "enforce_admins": ${ENFORCE_ADMINS},
  "required_pull_request_reviews": {
    "required_approving_review_count": ${APPROVALS},
    "require_code_owner_reviews": true,
    "dismiss_stale_reviews": false
  },
  "restrictions": null,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "required_conversation_resolution": true
}
EOF

echo "Branch protection applied to ${REPO}:main (approvals: ${APPROVALS}, code-owner review required, enforce_admins: ${ENFORCE_ADMINS})."
