#!/bin/bash
# Pack each system's predicted structures into one zip per system, then delete
# the loose .cif files.
#
# Why: Boltz writes 25 structures per seed, so one system at three seeds leaves
# 75 .cif files, and a full run of ~12.5k systems would leave ~940k of them --
# on a filesystem with a hard inode ceiling (5.8M, already 66% used). Packing
# per system takes that to one file per system while keeping per-structure
# random access, which a single giant archive would lose.
#
# What is NOT touched:
#   * pooled_*.npz -- the task script's idempotency check globs for it, so
#     removing or burying it would make finished systems re-run.
#   * confidence_*.json -- small, and read by collect_boltz_embeddings.py.
#   * pae/pde/plddt_*.npz -- see --drop-conf-matrices below.
#
# Safety: the zip is tested (`unzip -t`) and its member count compared against
# the file count before a single original is deleted. A system whose zip
# already exists is skipped, so the script is idempotent and interruptible.
#
# Usage:
#     TACK/scripts/boltz/archive_structures.sh --root <run-dir> --system ternary
#     TACK/scripts/boltz/archive_structures.sh --root <run-dir> --all --dry-run
#
# Machine-dependent: --root defaults to this workspace's run tree.
set -uo pipefail

ROOT=/proj/berzelius-2026-62/users/x_steri/boltz-runs-msa
SYSTEMS=()
DRY=0
DROP_CONF=0
ARCHIVE=structures.zip

usage () { sed -n '2,30p' "$0"; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --root) ROOT="$2"; shift 2 ;;
        --system) SYSTEMS+=("$2"); shift 2 ;;
        --all) SYSTEMS=(e3_recruiter warhead_target ternary); shift ;;
        --dry-run) DRY=1; shift ;;
        --drop-conf-matrices) DROP_CONF=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "unknown argument: $1" >&2; usage 1 ;;
    esac
done

[ ${#SYSTEMS[@]} -eq 0 ] && { echo "nothing to do: pass --system or --all" >&2; exit 1; }
command -v zip >/dev/null || { echo "zip not found on PATH" >&2; exit 1; }

# One archiver per run tree. Two would race on the same <system>/.part file.
# Lustre honours flock here; the lock frees itself when the process dies, so a
# killed run (this is routinely restarted after a login session ends) never
# wedges it.
if [ "$DRY" -eq 0 ]; then
    mkdir -p "$ROOT/_jobs"
    exec 9>"$ROOT/_jobs/.archive-structures.lock"
    if ! flock -n 9; then
        echo "another archiver is running on $ROOT -- exiting" >&2
        exit 0
    fi
fi

total_packed=0 total_skipped=0 total_failed=0 total_freed=0

for system in "${SYSTEMS[@]}"; do
    base="$ROOT/$system"
    [ -d "$base" ] || { echo "== $system: no such directory, skipping"; continue; }
    echo "== $system"

    for dir in "$base"/*/; do
        name=$(basename "$dir")
        [ "$name" = logs ] && continue
        [ -e "$dir/$ARCHIVE" ] && { total_skipped=$((total_skipped + 1)); continue; }

        # Relative paths, so the zip records seed<N>/.../<file>.cif and the
        # tree can be reconstructed exactly where it came from.
        mapfile -t cifs < <(cd "$dir" && find . -name '*.cif' -type f -printf '%P\n' 2>/dev/null)
        [ ${#cifs[@]} -eq 0 ] && continue

        bytes=$(cd "$dir" && du -cb "${cifs[@]}" 2>/dev/null | tail -1 | cut -f1)

        if [ "$DRY" -eq 1 ]; then
            echo "  would pack ${#cifs[@]} structures ($((bytes / 1048576)) MB) -> $name/$ARCHIVE"
            total_packed=$((total_packed + 1)); total_freed=$((total_freed + bytes))
            continue
        fi

        # Build to a temporary name so an interrupted run never leaves a
        # half-written archive that the skip check would trust.
        # -6 rather than -9: on CIF text the extra ratio is under a percent and
        # costs several times the CPU, and there are ~12.5k systems to get
        # through.
        if ! (cd "$dir" && printf '%s\n' "${cifs[@]}" | zip -q -6 -@ "$ARCHIVE.part"); then
            echo "  FAILED to build archive for $name" >&2
            rm -f "$dir/$ARCHIVE.part"
            total_failed=$((total_failed + 1)); continue
        fi

        if ! unzip -tqq "$dir/$ARCHIVE.part" >/dev/null 2>&1; then
            echo "  FAILED integrity test for $name" >&2
            rm -f "$dir/$ARCHIVE.part"
            total_failed=$((total_failed + 1)); continue
        fi

        members=$(unzip -Z1 "$dir/$ARCHIVE.part" 2>/dev/null | grep -c '\.cif$')
        if [ "$members" -ne "${#cifs[@]}" ]; then
            echo "  FAILED count check for $name: $members archived vs ${#cifs[@]} on disk" >&2
            rm -f "$dir/$ARCHIVE.part"
            total_failed=$((total_failed + 1)); continue
        fi

        mv "$dir/$ARCHIVE.part" "$dir/$ARCHIVE"
        (cd "$dir" && rm -f -- "${cifs[@]}")

        if [ "$DROP_CONF" -eq 1 ]; then
            find "$dir" -type f \( -name 'pae_*.npz' -o -name 'pde_*.npz' \
                 -o -name 'plddt_*.npz' \) -delete 2>/dev/null
        fi

        total_packed=$((total_packed + 1)); total_freed=$((total_freed + bytes))
    done
done

printf '\npacked %d  skipped(existing) %d  failed %d  structure bytes repacked %.1f GB\n' \
    "$total_packed" "$total_skipped" "$total_failed" \
    "$(awk -v b="$total_freed" 'BEGIN{print b/1073741824}')"
[ "$total_failed" -gt 0 ] && exit 1
exit 0
