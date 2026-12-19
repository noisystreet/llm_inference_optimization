# 变更日志

本项目遵循 Keep a Changelog 风格记录重要变更。

## [Unreleased]

### Added

- 初始化 Sphinx 文档工程骨架与五篇二十三章的目录结构。
- 建立 RST 语法、CJK 间距、术语覆盖率、Markdown 行宽、sphinx-lint 与 ruff 检查链路。
- 配置 CI、Read the Docs 与 GitHub Pages 文档部署工作流。
- 新增术语表初稿，以及压测工具、环境检查与参考资料附录骨架。
- 完成前言与第 1 章《大模型推理概述》正文，补充请求生命周期、性能指标体系、真实系统案例与延伸阅读。
- 扩充术语表，新增端到端延迟、有效吞吐量、分页注意力、Chunked Prefill 等术语定义。
- 完成第 2 章《硬件与显存基础》正文，补充 GPU 架构与存储层次、Roofline 模型、
  常见 GPU 规格对比、显存账本脚本与容量规划案例，并加入 Roofline 示意图。
- 术语表新增流式多处理器、张量核心、高带宽显存、显存容量、Roofline 模型、激活值与张量并行等术语。
- 完成第 3 章《推理框架巡览》正文，梳理 vLLM、SGLang、TensorRT-LLM、TGI、llama.cpp 与
  Ollama 的设计定位、关键能力、选型方法与性能数字解读。
- 术语表新增推理引擎、服务等级目标、前缀缓存、基数注意力、量化、CUDA Graph、算子融合、
  流水线并行、专家并行、约束解码与 GGUF 等术语。
- 完成第 4 章《快速上手：部署与压测》正文，补充 vLLM 与 SGLang 部署、流式验证、压测设计、
  指标解读、瓶颈定位、压测报告模板与容量估算方法。
- 术语表新增基准测试、闭环压测、开环压测、预热、队列等待时间与尾延迟等术语。
- 完成第 5 章《Transformer 推理与 KV Cache》正文，补充 Prefill 与 Decode 计算流程、
  KV 缓存显存公式、MHA/MQA/GQA/MLA 对比、分页与共享机制、带宽下界分析及容量与并发关系。
- 术语表新增因果掩码、多头注意力、多查询注意力、分组查询注意力、多头潜在注意力、
  FlashAttention 与抢占等术语。

### Changed

- 统一使用 Prefill、Decode、Chunked Prefill 与 Prefill-Decode 分离等英文术语。
