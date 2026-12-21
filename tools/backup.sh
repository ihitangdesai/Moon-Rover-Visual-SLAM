#!/usr/bin/env bash
# Write every branch and tag to one file on the E: drive, and check it can be restored.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=${1:-/mnt/e/moon-rover-slam-backups}
mkdir -p "$folder"
file="$folder/$(date +%Y%m%d_%H%M%S).bundle"
git bundle create --quiet "$file" --all
git bundle verify --quiet "$file"
test_copy=$(mktemp -d)
trap 'rm -rf "$test_copy"' EXIT
git clone --quiet --mirror "$file" "$test_copy/copy"
[ "$(git -C "$test_copy/copy" rev-parse refs/heads/"$(git branch --show-current)")" = "$(git rev-parse HEAD)" ]
echo "$file $(du -h "$file" | cut -f1), $(git branch | wc -l) branches, restore checked"
