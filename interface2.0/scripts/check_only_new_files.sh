#!/usr/bin/env bash
set -euo pipefail

# Ensures ONLY new (Added) files inside interface2.0/ exist compared to origin/main,
# including both committed diff (origin/main...HEAD) and uncommitted/untracked files.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

FAILED=0

echo "Checking committed changes against origin/main..."
while IFS=$'\t' read -r status path rest; do
  [[ -z "$status" ]] && continue
  if [[ "$status" != "A" || "$path" != interface2.0/* ]]; then
    echo "ERROR [committed]: $status $path ${rest:-}"
    FAILED=1
  fi
done < <(git diff --name-status origin/main...HEAD)

echo "Checking staged and unstaged changes in working tree..."
while IFS=$'\t' read -r status path rest; do
  [[ -z "$status" ]] && continue
  if [[ "$status" != "A" || "$path" != interface2.0/* ]]; then
    echo "ERROR [working-tree]: $status $path ${rest:-}"
    FAILED=1
  fi
done < <(git diff --name-status HEAD)

while IFS=$'\t' read -r status path rest; do
  [[ -z "$status" ]] && continue
  if [[ "$status" != "A" || "$path" != interface2.0/* ]]; then
    echo "ERROR [staged]: $status $path ${rest:-}"
    FAILED=1
  fi
done < <(git diff --cached --name-status)

echo "Checking untracked files..."
while IFS= read -r path; do
  [[ -z "$path" ]] && continue
  if [[ "$path" != interface2.0/* ]]; then
    echo "ERROR [untracked]: $path"
    FAILED=1
  fi
done < <(git ls-files --others --exclude-standard)

if [[ "$FAILED" -ne 0 ]]; then
  echo "FAILED: Changes outside interface2.0/ or non-added modifications detected."
  exit 1
fi

echo "PASS: Only added files under interface2.0/."
