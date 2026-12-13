#!/usr/bin/env bash
# Fast installer for autopsy + fsdatalab/quail from main.
#
# Pulls the CI-prebuilt _quail_native Rust wheel for fsdatalab/quail@main when
# available so installation takes seconds without compiling DataFusion in Rust.
# On machines without a CUDA GPU, skips the multi-GB vLLM/CUDA stack while
# still installing real `quail` + `_quail_native` from main.
# Pass --compile to force a full local Rust build at main HEAD via `uv sync`.
#
# Usage: tools/install.sh [--compile] [uv sync options]
set -euo pipefail

cd "$(dirname "$0")/.."

compile=""
if [ "${1:-}" = "--compile" ]; then
  compile=1
  shift
fi

case "$(uname -sm)" in
  "Linux x86_64") platform="linux-x86_64" ;;
  "Linux aarch64") platform="linux-aarch64" ;;
  "Darwin arm64") platform="macos-arm64" ;;
  *) platform="" ;;
esac

if [ -n "$compile" ] || [ -z "$platform" ]; then
  exec uv sync --extra dev --extra quail "$@"
fi

QUAIL_DIR=".quail-main"
QUAIL_REPO="${QUAIL_REPO_URL:-https://github.com/fsdatalab/quail.git}"
WHEELS_URL="${QUAIL_NATIVE_WHEELS_URL:-https://github.com/fsdatalab/quail/releases/download/native-wheels}"

if [ -d "$QUAIL_DIR/.git" ]; then
  git -C "$QUAIL_DIR" fetch --depth 15 origin main
  git -C "$QUAIL_DIR" checkout -q origin/main
else
  git clone --depth 15 --branch main "$QUAIL_REPO" "$QUAIL_DIR"
fi

WHEEL_TMP="$(mktemp)"
trap 'rm -f "$WHEEL_TMP"' EXIT

matched_commit=""
matched_key=""
for rev in $(git -C "$QUAIL_DIR" rev-list --max-count=10 origin/main); do
  git -C "$QUAIL_DIR" checkout -q "$rev"
  key="$(uv run --no-project python "$QUAIL_DIR/tools/native_key.py")"
  if curl -fsSL -o "$WHEEL_TMP" "$WHEELS_URL/quail_native-$key-$platform.whl" 2>/dev/null; then
    matched_commit="$rev"
    matched_key="$key"
    break
  fi
done

if [ -n "$matched_commit" ]; then
  echo "prebuilt: _quail_native for fsdatalab/quail@main (${matched_commit:0:8}, key $matched_key, $platform)"
  if command -v nvidia-smi >/dev/null 2>&1; then
    uv sync --extra dev --extra quail --no-install-package quail-engine "$@"
  else
    # CPU machine: install autopsy + quail's client/planner deps without multi-GB vLLM/CUDA wheels
    uv venv --allow-existing --python 3.12 .venv
    python3 - "$PWD" "$PWD/$QUAIL_DIR" <<'PY' | uv pip install --python .venv/bin/python -r -
import sys, tomllib
from pathlib import Path

root, quail_dir = Path(sys.argv[1]), Path(sys.argv[2])
autopsy_meta = tomllib.loads((root / "pyproject.toml").read_text())
quail_meta = tomllib.loads((quail_dir / "pyproject.toml").read_text())

reqs = []
for dep in autopsy_meta["project"]["dependencies"]:
    if dep.startswith("quail-engine"):
        continue
    reqs.append(dep)
for dep in autopsy_meta["project"].get("optional-dependencies", {}).get("dev", []):
    reqs.append(dep)
for dep in quail_meta["project"]["dependencies"]:
    if dep.lower().startswith("vllm"):
        continue
    reqs.append(dep)
print("\n".join(reqs))
PY
    uv pip install --python .venv/bin/python --no-deps -e .
  fi

  .venv/bin/python - "$WHEEL_TMP" "$PWD/$QUAIL_DIR" <<'PY'
import pathlib, shutil, sys, sysconfig, zipfile

site = pathlib.Path(sysconfig.get_paths()["platlib"])
shutil.rmtree(site / "_quail_native", ignore_errors=True)
with zipfile.ZipFile(sys.argv[1]) as wheel:
    wheel.extractall(site, [n for n in wheel.namelist() if n.startswith("_quail_native/")])
(site / "quail_main.pth").write_text(sys.argv[2] + "\n", encoding="utf-8")
script = pathlib.Path(sys.executable).parent / "quail-server"
script.write_text(f"#!{sys.executable}\nfrom quail.remote.server import main\nmain()\n", encoding="utf-8")
script.chmod(0o755)
PY
  .venv/bin/python -c "import _quail_native, quail, autopsy; print('Ready: autopsy + quail from main:', quail.__file__)"
  echo "Run commands with 'uv run --no-sync autopsy ...' (or set UV_NO_SYNC=1)."
  exit 0
fi

git -C "$QUAIL_DIR" checkout -q origin/main
echo "No prebuilt _quail_native wheel found on recent main commits ($platform); compiling via uv sync."
exec uv sync --extra dev --extra quail "$@"
