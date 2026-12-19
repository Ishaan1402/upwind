#!/usr/bin/env bash
# Public fixture results are data only. Never execute artifact contents on the host.
set -euo pipefail
key="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
[[ "$key" =~ ^[0-9]+-[0-9]+$ ]]
python -m backend.evidence_run
ssh_key="$(mktemp)"
trap 'rm -f "$ssh_key"' EXIT
printf '%s\n' "$SSH_PRIVATE_KEY" > "$ssh_key"
opts=(-i "$ssh_key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)
host="$SSH_USER@$SSH_HOST"
ssh "${opts[@]}" "$host" "set -eu; umask 077; mkdir -p ~/upwind-evidence; cd ~/upwind-evidence; cat > .$key.tmp; ln .$key.tmp $key.json; unlink .$key.tmp" < "$key.json"
