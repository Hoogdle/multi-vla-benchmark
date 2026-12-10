#!/usr/bin/env bash
set -euo pipefail
release_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$release_root"
python3 tools/manage_artifacts.py prepare-lfs "$@"
python3 tools/manage_artifacts.py check-transport
python3 tools/refresh_source_manifest.py
if [[ -f .support/runtime_env.sh && -x ./standalone ]]; then
  ./standalone install --apply
fi
printf '%s\n' 'Transport artifacts are ready locally. No remote upload was performed.'
