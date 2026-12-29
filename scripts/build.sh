#!/usr/bin/env bash
# Build dist/chisel-<version>.zip (Blender add-on) and the chisel-mcp wheel and sdist.
set -euo pipefail
cd "$(dirname "$0")/.."
blender="${BLENDER:-$HOME/.cache/blender-test/5.3.0/blender}"
rm -rf dist && mkdir dist
"$blender" --command extension build --source-dir addon/chisel --output-dir dist
"$blender" --command extension validate dist/chisel-*.zip
"${PYTHON:-python3}" -m build --outdir dist .
ls -l dist
