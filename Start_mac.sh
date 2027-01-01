#!/usr/bin/env bash
# VisoMaster Fusion for macOS: sets everything up on the first run, then starts
# the app. Run it again at any time to start the app.
#
#   ./Start_mac.sh            start (installing first if needed)
#   ./Start_mac.sh --update   reinstall requirements and re-check every model first

set -euo pipefail

# The Qt stylesheet loading in main.py depends on running from the repo root.
cd "$(dirname "${BASH_SOURCE[0]}")"

# Homebrew is not on PATH when the script is started from Finder.
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"

PYTHON=.venv/bin/python
STAMP=.venv/requirements_mac.txt
UPDATE=0
if [[ "${1:-}" == "--update" ]]; then
    UPDATE=1
    shift
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "[FATAL] This script is for macOS only." >&2
    exit 1
fi

ARCH=$(uname -m)
if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; then
    ARCH=arm64 # uname says x86_64 in a Rosetta terminal
    if (($(sw_vers -productVersion | cut -d. -f1) < 14)); then
        echo "[FATAL] macOS 14 (Sonoma) or later is required on Apple Silicon." >&2
        exit 1
    fi
fi

if [[ -x $PYTHON ]] && ! arch "-$ARCH" $PYTHON -c 'pass' 2>/dev/null; then
    echo "[FATAL] .venv was made for a different processor type. Delete the .venv" >&2
    echo "        folder and run this script again. An Intel Python on Apple Silicon" >&2
    echo "        runs under Rosetta, which has no GPU acceleration." >&2
    exit 1
fi

if [[ ! -x $PYTHON ]] || ((UPDATE)) || ! cmp -s requirements_mac.txt "$STAMP"; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "[FATAL] uv is needed for the installation. Install it with:" >&2
        echo "          brew install uv" >&2
        exit 1
    fi
    if [[ ! -x $PYTHON ]]; then
        PLATFORM=x86_64
        [[ $ARCH == arm64 ]] && PLATFORM=aarch64
        uv venv --python "cpython-3.12-macos-$PLATFORM-none" .venv
    fi
    echo "[INFO] Installing requirements..."
    # --no-config: pyproject.toml points uv at the CUDA package indexes.
    uv pip install --no-config --python $PYTHON -r requirements_mac.txt
    cp requirements_mac.txt "$STAMP"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[WARN] ffmpeg not found: recording and video export will fail." >&2
    echo "       Install it with: brew install ffmpeg" >&2
fi

if ((UPDATE)) || ! $PYTHON - <<'PY'; then
import sys
from pathlib import Path
from app.processors.models_data import models_list

sys.exit(any(not Path(m["local_path"]).is_file() for m in models_list))
PY
    echo "[INFO] Downloading models (about 20+ GB the first time)..."
    $PYTHON download_models.py
fi

exec $PYTHON main.py "$@"
