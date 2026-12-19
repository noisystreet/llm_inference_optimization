#!/usr/bin/env python3
"""术语表覆盖率检查脚本。

检查正文中使用的术语是否在 ``source/glossary.rst`` 中有定义，
以及 ``glossary.rst`` 中的定义是否在正文中被引用（双向校验）。

用法:
    python3 validate-glossary.py            # 检查
    python3 validate-glossary.py --ci       # CI 模式（始终返回 0，仅打印报告）
"""

import argparse
import os
import re
import sys

GLOSSARY_FILE = os.path.join("source", "glossary.rst")
SOURCE_DIR = "source"

# 正文中的结构性标签，不是术语，检查时忽略
IGNORED_LABELS = {
    "本章概述",
    "前置知识",
    "说明",
}

BOLD_TERM_RE = re.compile(r"\*\*([^*]+)\*\*")


def extract_glossary_terms(root_dir):
    """从 glossary.rst 提取所有术语。"""
    glossary_path = os.path.join(root_dir, GLOSSARY_FILE)
    if not os.path.exists(glossary_path):
        print(f"Error: {GLOSSARY_FILE} not found.")
        return set()

    terms = set()
    with open(glossary_path, "r", encoding="utf-8") as fh:
        content = fh.read()

    in_glossary = False
    for line in content.split("\n"):
        if line.strip().startswith(".. glossary::"):
            in_glossary = True
            continue
        if not in_glossary:
            continue
        if not line.strip():
            continue
        # 术语条目固定 3 空格缩进，其下定义行缩进更多，属续行而非新术语
        indent = len(line) - len(line.lstrip())
        if indent < 3:
            in_glossary = False
        elif indent == 3:
            terms.add(line.strip().rstrip(":"))

    return terms


def extract_terms_from_source(root_dir):
    """从正文 RST 文件中提取使用到的术语（以加粗标记）。"""
    source_dir = os.path.join(root_dir, SOURCE_DIR)
    if not os.path.exists(source_dir):
        print(f"Warning: {SOURCE_DIR} not found.")
        return set()

    glossary_name = os.path.basename(GLOSSARY_FILE)
    used_terms = set()

    for dirpath, _, filenames in os.walk(source_dir):
        for name in filenames:
            if not name.endswith(".rst") or name == glossary_name:
                continue
            with open(os.path.join(dirpath, name), "r", encoding="utf-8") as fh:
                content = fh.read()
            for match in BOLD_TERM_RE.finditer(content):
                term = match.group(1).strip()
                # 去掉英文原文注释，保留纯中文术语
                term = re.sub(r"[（(][^)）]*[)）]", "", term).strip()
                if term and term not in IGNORED_LABELS:
                    used_terms.add(term)

    return used_terms


def main():
    parser = argparse.ArgumentParser(description="术语表覆盖率检查")
    parser.add_argument("--ci", action="store_true", help="CI 模式：仅报告，始终返回 0")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    glossary_terms = extract_glossary_terms(root_dir)
    used_terms = extract_terms_from_source(root_dir)

    # 正文使用但 glossary 未定义
    undefined_terms = set()
    for term in used_terms:
        low = term.lower()
        if not any(low in gt.lower() or gt.lower() in low for gt in glossary_terms):
            undefined_terms.add(term)

    # glossary 定义但正文未引用
    unreferenced_terms = set()
    for gt in glossary_terms:
        key = gt.lower().split("（")[0]
        if not any(key in ut.lower() or ut.lower() in gt.lower() for ut in used_terms):
            unreferenced_terms.add(gt)

    issues = 0
    if undefined_terms:
        print("=== 正文中使用但 glossary 未定义的术语 ===")
        for t in sorted(undefined_terms):
            print(f"  - {t}")
        issues += len(undefined_terms)

    if unreferenced_terms:
        print("=== glossary 中定义但正文未引用的术语 ===")
        for t in sorted(unreferenced_terms):
            print(f"  - {t}")
        issues += len(unreferenced_terms)

    if issues == 0:
        print("术语覆盖率检查通过：正文术语均有定义，且 glossary 条目均被引用。")
        return 0

    print(f"\n共发现 {issues} 个问题。")
    if args.ci:
        print("（CI 模式：骨架阶段术语尚未在正文中展开，此检查暂不阻塞。）")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
