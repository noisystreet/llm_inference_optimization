# 浅入深出大模型推理优化

从原理到系统，构建高吞吐、低延迟的大模型推理服务。

本书遵循“浅入深出”的写作路线：先从请求生命周期、延迟与吞吐量指标讲起，再深入 KV 缓存、
批处理调度、注意力算子、量化、并行与投机解码等核心机制，最后落到单机多卡、集群扩缩容、
成本规划、端侧与多模态等真实部署场景。

目标读者：已经了解 Transformer 基本结构、希望系统掌握大模型推理优化的工程师，包括推理服务
开发者、AI 基础设施工程师、算法工程师与技术负责人。

## 目录结构

```
source/
├── index.rst                    # 根文档
├── glossary.rst                 # 术语表
├── preface/index.rst            # 前言
├── part1_foundations/           # 第一篇 基础（第 1-4 章）
├── part2_mechanisms/            # 第二篇 机制（第 5-10 章）
├── part3_systems/               # 第三篇 系统（第 11-15 章）
├── part4_practice/              # 第四篇 实战（第 16-21 章）
├── part5_outlook/               # 第五篇 展望（第 22-23 章）
└── appendix/                    # 附录（压测工具、环境、参考资料）

scripts/                         # RST / CJK 间距 / 术语 / 链接检查脚本
tools/                           # Markdown 行宽检查脚本
```

## 本地构建

```bash
python3 -m pip install -r requirements-dev.txt
make html          # 构建 HTML
make serve         # 构建并在 localhost:8000 启动预览
make check         # RST 语法 + CJK 间距 + 术语覆盖率 + Markdown 行宽 + lint
```

可选安装 pre-commit 钩子：`pre-commit install`。

协作规范与写作约定见 [AGENTS.md](AGENTS.md)，贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
