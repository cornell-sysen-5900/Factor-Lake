#!/usr/bin/env bash
set -euo pipefail

# Builds the Linux x86_64 Lambda deployment bundle inside interface2.0/build/
# (git-ignored by interface2.0/.gitignore).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

PACKAGES=("fastapi>=0.115.0" "jinja2>=3.1.4" "mangum>=0.19.0")

echo "Installing Linux x86_64 Python 3.12 wheels into $BUILD_DIR..."
if command -v uv >/dev/null 2>&1; then
  # uv needs no pip in the environment
  uv pip install \
    --python-platform x86_64-manylinux2014 \
    --python-version 3.12 \
    --only-binary :all: \
    --target "$BUILD_DIR" \
    "${PACKAGES[@]}"
else
  python3 -m pip install \
    --platform manylinux2014_x86_64 \
    --implementation cp \
    --python-version 3.12 \
    --only-binary=:all: \
    --target "$BUILD_DIR" \
    "${PACKAGES[@]}"
fi

echo "Copying fl_web package (code, templates, static assets, GICS catalog)..."
cp -R "$ROOT_DIR/fl_web" "$BUILD_DIR/fl_web"
find "$BUILD_DIR" -name "__pycache__" -type d -exec rm -rf {} +

echo "Lambda bundle ready in $BUILD_DIR"
