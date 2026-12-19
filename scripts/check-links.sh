#!/bin/bash
# 外部链接有效性检查脚本
# 基于 Sphinx linkcheck builder
#
# 用法:
#   ./scripts/check-links.sh          # 检查外部链接，存在死链时返回非零
#   ./scripts/check-links.sh --warn   # 存在死链时仅告警，不返回非零

set -uo pipefail

WARN_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --warn) WARN_ONLY=1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
SOURCE_DIR="$PROJECT_DIR/source"
BUILD_DIR="$PROJECT_DIR/_build/linkcheck"

cd "$PROJECT_DIR"
mkdir -p "$BUILD_DIR"

echo "=== Running Sphinx linkcheck ==="
if ! python3 -c "import sphinx" 2>/dev/null; then
    echo "Warning: Sphinx not installed. Skipping link check."
    exit 0
fi

sphinx-build -b linkcheck "$SOURCE_DIR" "$BUILD_DIR" 2>&1 | tee "$BUILD_DIR/linkcheck.log"
STATUS=${PIPESTATUS[0]}

if [ -f "$BUILD_DIR/output.txt" ]; then
    echo ""
    echo "=== Dead Link Report ==="
    grep -E "failed|broken" "$BUILD_DIR/output.txt" || echo "No dead links found."
fi

if [ "$STATUS" -ne 0 ] && [ "$WARN_ONLY" -eq 0 ]; then
    echo "✗ Link check failed."
    exit 1
fi

echo "✓ Link check completed."
exit 0
