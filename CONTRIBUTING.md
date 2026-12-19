# 贡献指南

欢迎参与《浅入深出大模型推理优化》的写作与修订。

## 环境准备

```bash
python3 -m pip install -r requirements-dev.txt
pre-commit install
make check
```

## 贡献流程

1. 从 `main` 创建短生命周期的分支（如 `content/chapter-06`）。
2. 完成聚焦的修改；新增或调整章节结构时同步更新对应 `part*/index.rst`。
3. 提交前运行 `make check` 与 `python3 -m sphinx -b html -W --keep-going source _build/html`。
4. 发起 PR，说明动机、修改摘要与自检结果。

## 提交与评审约定

- 提交信息使用 Conventional Commits（如 `docs(chapter-08): 补充 AWQ 量化分析`）。
- 一次 PR 聚焦一个主题，避免混合大范围重排与内容改动。
- 新增术语时同步维护 `source/glossary.rst`。
- 涉及章节顺序、目录结构或构建配置的改动需先说明理由。
- 不提交密钥、真实 token、本机绝对路径或构建产物。

## 写作检查

- 中文与 inline markup（`**加粗**`、`行内代码`、`:role:`）之间需保留空格。
- 中文标点使用全角，英文标点使用半角。
- 性能数据需注明测试条件与来源，代码示例需说明依赖与验证方式。
- Markdown 文档单行显示宽度不超过 120 列。

## 安全问题

请勿在公开 Issue 中报告安全问题，处理方式见 [SECURITY.md](SECURITY.md)。
