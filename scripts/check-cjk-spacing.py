#!/usr/bin/env python3
"""CJK 间距检查与自动修复脚本。

检查 RST 文件中 inline markup（``**bold**``、`` `literal` ``、``:role:`xxx```）
与中日韩（CJK）字符之间是否缺少空格，并提供 ``--fix`` 模式自动修复。

用法:
    python3 check-cjk-spacing.py                 # 检查 source/ 下所有 RST 文件
    python3 check-cjk-spacing.py --fix           # 自动修复
    python3 check-cjk-spacing.py path/to/a.rst   # 只检查指定文件（可多个）
"""

import argparse
import os
import re
import sys

# CJK 表意文字（汉字）。中日韩标点（如 U+3000–U+303F）与全角标点不参与
# 空格判定——中文标点与 markup 相邻是正确排版，不应插入空格。
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
MARKUP_RE = re.compile(r"(\*\*[^*]+\*\*|``[^`]+``|`[^`]+`|:[a-zA-Z_]+:`[^`]+`)")

# 指令块起始行，如 ``.. toctree::``、``.. code-block:: python``
DIRECTIVE_RE = re.compile(r"^\s*\.\.\s+[\w-]+::")


def _indent(line):
    return len(line) - len(line.lstrip())


def iter_content_lines(lines):
    """逐行产出 (行号, 内容, 是否跳过)，指令块与代码块内部的行标记为跳过。"""
    block_indent = None  # 当前被跳过块的缩进基准
    for lineno, raw in enumerate(lines, 1):
        line = raw.rstrip("\n")
        stripped = line.strip()
        skipped = False

        if block_indent is not None:
            if not stripped or _indent(line) > block_indent:
                skipped = True
            else:
                block_indent = None

        if not skipped and DIRECTIVE_RE.match(line):
            block_indent = _indent(line)
            skipped = True

        yield lineno, line, skipped


def check_line(line):
    """返回该行的问题列表：[列号, 说明]。"""
    issues = []

    for match in MARKUP_RE.finditer(line):
        start, end = match.start(), match.end()
        markup = match.group(1)

        # markup 前紧邻 CJK 字符 → 需要空格
        if start > 0 and CJK_RE.match(line[start - 1]):
            issues.append((start, f"CJK 与 markup 之间缺少空格: ...{line[start - 1]}{markup[:20]}..."))

        # markup 后紧邻 CJK 字符 → 需要空格
        if end < len(line) and CJK_RE.match(line[end]):
            issues.append((end, f"markup 与 CJK 之间缺少空格: ...{markup[:20]}{line[end]}..."))

    return issues


def fix_line(line):
    """在 markup 与 CJK 字符之间插入空格，返回修复后的行。"""
    result = line
    found = True
    while found:
        found = False
        for match in MARKUP_RE.finditer(result):
            start, end = match.start(), match.end()
            if start > 0 and CJK_RE.match(result[start - 1]):
                result = result[:start] + " " + result[start:]
                found = True
                break
            if end < len(result) and CJK_RE.match(result[end]):
                result = result[: end + 1] + " " + result[end + 1 :]
                found = True
                break
    return result


def collect_files(paths, root_dir):
    if paths:
        return [p for p in paths if p.endswith(".rst")]
    source_dir = os.path.join(root_dir, "source")
    files = []
    for dirpath, _, filenames in os.walk(source_dir):
        for name in filenames:
            if name.endswith(".rst"):
                files.append(os.path.join(dirpath, name))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description="检查 RST 文件中 CJK 与 inline markup 的间距")
    parser.add_argument("files", nargs="*", help="待检查的 RST 文件（默认扫描 source/）")
    parser.add_argument("--fix", action="store_true", help="自动修复间距问题")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = collect_files(args.files, root_dir)

    total_issues = 0
    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as fh:
            lines = fh.readlines()

        relpath = os.path.relpath(filepath, root_dir)
        new_lines = []
        modified = False

        for lineno, line, is_directive in iter_content_lines(lines):
            issues = [] if is_directive else check_line(line)
            for col, msg in issues:
                total_issues += 1
                print(f"  {relpath}:{lineno}:{col} {msg}")
            if args.fix and issues:
                new_lines.append(fix_line(line) + "\n")
                if new_lines[-1] != line + "\n":
                    modified = True
            else:
                new_lines.append(line + "\n")

        if modified:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.writelines(new_lines)
            print(f"  [FIXED] {relpath}")

    if total_issues == 0:
        print("No CJK spacing issues found.")
    else:
        print(f"\nTotal: {total_issues} issue(s)")
        if not args.fix:
            print("Run with --fix to auto-correct.")

    return 0 if total_issues == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
