# AGENTS.md — 浅入深出大模型推理优化

## 项目身份

本书系统讲解大模型推理的原理、机制与工程优化，使用 reStructuredText（`.rst`）撰写，基于
Sphinx + `sphinx_rtd_theme` 构建，目标平台为静态文档站点与 Read the Docs。

- 文档源目录：`source/`
- 构建输出：`_build/html/`（`make html` 后生成，不纳入版本库）
- 目标读者：了解 Transformer 基本结构、希望系统掌握推理优化的工程师、算法工程师与技术负责人
- AI 协作规范：本文件；写作与提交约定见 [CONTRIBUTING.md](CONTRIBUTING.md)

## 目录结构

```
浅入深出大模型推理优化/
├── source/
│   ├── conf.py                     # Sphinx 配置
│   ├── index.rst                   # 根文档（toctree 入口）
│   ├── glossary.rst                # 全书术语表
│   ├── preface/index.rst           # 前言
│   ├── _static/custom.css          # 自定义样式
│   ├── part1_foundations/          # 第一篇 基础（第 1-4 章）
│   ├── part2_mechanisms/           # 第二篇 机制（第 5-10 章）
│   ├── part3_systems/              # 第三篇 系统（第 11-15 章）
│   ├── part4_practice/             # 第四篇 实战（第 16-21 章）
│   ├── part5_outlook/              # 第五篇 展望（第 22-23 章）
│   └── appendix/                   # 附录（术语表入口、压测工具、环境、参考资料）
├── scripts/
│   ├── check-rst.sh                # RST 语法检查（Sphinx dummy builder + 内联标记检查）
│   ├── check-cjk-spacing.py        # CJK 与 inline markup 间距检查/自动修复
│   ├── check-links.sh              # 外部链接有效性检查（linkcheck）
│   └── validate-glossary.py        # 术语表覆盖率检查
├── tools/
│   └── check_markdown_width.py     # Markdown 行宽检查（默认 120 显示列）
├── Makefile                        # 统一质量入口（make html / make check / make clean）
├── requirements.txt                # 构建依赖
├── requirements-dev.txt            # 开发工具（sphinx-lint、ruff）
├── pyproject.toml                  # ruff 配置
├── .readthedocs.yaml               # Read the Docs 构建配置
├── .github/workflows/ci.yml        # CI：检查 + 构建 + 定时链接检查
├── .github/workflows/docs.yml      # Docs：构建并部署 GitHub Pages
├── .pre-commit-config.yaml         # pre-commit 钩子配置
├── .editorconfig                   # 编辑器格式约定
├── .gitignore                      # 版本控制忽略规则
├── LICENSE                         # CC BY-SA 4.0
├── README.md                       # 项目说明与快速开始
├── CONTRIBUTING.md                 # 贡献流程与写作检查
├── SECURITY.md                     # 安全问题上报方式
├── CHANGELOG.md                    # 变更日志
└── AGENTS.md                       # 本文件：AI 助手协作规范
```

## 必跑验证命令

修改完成后依次运行，全部通过才算完成：

```bash
make check         # RST 语法 + CJK 间距 + 术语覆盖率 + Markdown 行宽 + sphinx-lint + ruff
python3 -m sphinx -b html -W --keep-going source _build/html  # 警告视为错误
```

工作区导航站点相关命令（在 `/home/gzz/deepbooks` 执行）：

```bash
python3 web/build_all.py --only 浅入深出大模型推理优化
python3 web/generate.py --check
```

其他常用命令：

```bash
make html                                  # 构建 HTML
make clean                                 # 清理构建输出
python3 scripts/check-cjk-spacing.py --fix # 自动修复间距问题
pre-commit install                         # 安装提交前钩子
```

## 写作规范

- **可复现的性能分析**：涉及性能结论时，尽量给出硬件型号、模型规模、精度、并发数、输入输出
  长度、框架版本与压测工具；引用他人数据时标明来源，无法核实的内容不要当作事实陈述
- **结合真实系统**：原理阐述优先对应到具体推理框架、论文或算子实现（如 vLLM、SGLang、
  TensorRT-LLM、llama.cpp、FlashAttention、PagedAttention、SGLang），标注版本或 commit
- **代码示例可运行**：示例代码需说明依赖与运行前提，关键命令给出验证输出的方法
- **公式规范**：数学公式使用 LaTeX（`.. math::` 或行内 `:math:`），注意符号首次出现时的定义
- 使用简体中文，术语首次出现时附英文原文，如：**首字延迟（Time to First Token, TTFT）**
- 中英文混排时，中文与 inline markup（`**加粗**`、`` `行内代码` ``、`:role:`）之间必须加空格
- 中文标点使用全角，英文标点使用半角
- 每章遵循“本章概述 → 学习目标 → 正文 → 常见陷阱 → 本章小结”的结构
- 每章以 `.. todo::` 标记尚未完成的段落，完成后删除
- 提示、注意事项、警告分别使用 `.. tip::`、`.. note::`、`.. warning::`
- 图表优先使用 Mermaid 内嵌在 RST 中；性能对比优先使用表格
- 内部引用使用 `:ref:` 或 `:doc:`；文件路径使用相对于项目根目录的路径
- Markdown 文档单行显示宽度不超过 120 列（CJK 字符按 2 列计）

## 术语规范

- 术语定义统一维护在 `source/glossary.rst`（`.. glossary::` directive）
- 正文中**加粗文本保留给术语使用**，与术语表做双向校验
- 新增术语后运行 `python3 scripts/validate-glossary.py`，确保正文与术语表互相覆盖

## 协作边界与红线

- **禁止**写入密钥、真实 token、个人凭据或本机绝对路径
- **禁止**手工编辑 `_site/` 与 `web/index.html` 等生成产物
- **禁止**绕过 CI 检查或提交未通过 `make check` 的改动
- 修改 `source/conf.py`、主题、CI 流程、章节顺序或目录结构前，先向维护者说明并确认
- 新增或重命名章节时，同步更新对应 `part*/index.rst`、本书 `AGENTS.md` 与 `README.md`
- 不直接向 `main` 分支推送未经审查的改动；先建分支并自检
- 文档需通过 <http://127.0.0.1:18888/> 访问，`file://` 下 Mermaid 与 MathJax 会加载失败
- 修改 `source/conf.py` 时保留 `mathjax4_config` 的本地字体配置，避免重新走 CDN

## 常见问题

1. **RST 加粗与中文紧邻**：`**术语**` 与中文之间缺少空格会导致标记失效，先跑
   `python3 scripts/check-cjk-spacing.py --fix`
2. **glossary 缺少标题**：`glossary.rst` 必须包含 RST 标题，否则 Sphinx 报 `toc.no_title` 警告
3. **空 toctree 条目**：新增章节时同步在对应 `part*/index.rst` 登记，避免 `toc.not_included` 警告
4. **Markdown 超宽**：长句手动换行，不要为绕过检查改写表格或代码块结构
