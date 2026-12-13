#!/usr/bin/env bash
# Install Autopsy and its development dependencies. Pass additional uv sync options as arguments.
set -euo pipefail

cd "$(dirname "$0")/.."
exec uv sync --extra dev "$@"
