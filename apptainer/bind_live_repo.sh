#!/bin/bash
# Prints one --bind flag per top-level repo entry, for mounting the live
# checkout over the image's baked-in snapshot at /opt/repo (see
# apptainer/README.md, "Why bind-mount instead of rebuild"). The venv lives at
# /opt/venv, outside /opt/repo, so these binds never shadow it -- but `tackai`
# is installed *editable*, so the code actually executed is whatever these
# binds put at /opt/repo/tackai.
#
# .git/.venv/__pycache__/.worktrees are skipped as irrelevant inside the
# container; cache/ and .cache/ are skipped because the embedding cache is
# passed explicitly instead (TACKAI_CACHE, which may live outside the repo --
# see apptainer/README.md, "The embedding cache is not baked in").
#
# Usage:
#   apptainer exec $(bash apptainer/bind_live_repo.sh) [--nv] IMAGE.sif CMD...
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXCLUDE=(.git .venv __pycache__ .worktrees cache .cache .pytest_cache)

# Dotfiles are bound too, which is what makes `.env` reach the container: the scripts load
# <repo>/.env themselves (TACKAI_CACHE, HF_HOME, HF_TOKEN), and without it they find none and
# fall back to ~/.cache -- on a full $HOME that half-works silently. Needed explicitly because
# `*` alone never matches a dotfile, which also left the dotfile EXCLUDE entries above dead.
shopt -s dotglob

binds=()
for entry in "$REPO_ROOT"/*; do
    name="$(basename "$entry")"
    skip=false
    for x in "${EXCLUDE[@]}"; do
        [[ "$name" == "$x" ]] && skip=true && break
    done
    $skip && continue
    binds+=("--bind" "$entry:/opt/repo/$name")
done

printf '%s\n' "${binds[*]}"
