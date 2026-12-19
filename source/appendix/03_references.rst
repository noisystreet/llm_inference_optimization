.. _appendix-references:

==========================================
附录 C 参考资料
==========================================

本附录按主题汇总全书反复引用的论文、官方文档、源码仓库与工程资料，便于按主题查阅。
每一章末尾的延伸阅读提供了更完整的清单与阅读提示；正文在引用具体结论或实验数据时均
给出对应来源。

推理系统与调度
==============

- `Orca: A Distributed Serving System for Transformer-Based Generative Models
  <https://www.usenix.org/system/files/osdi22-yu.pdf>`_ （OSDI 2022）：迭代级调度与
  连续批处理。
- `Efficient Memory Management for Large Language Model Serving with PagedAttention
  <https://arxiv.org/abs/2309.06180>`_ （SOSP 2023）：分页注意力与 KV 缓存管理。
- `DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large
  Language Model Serving <https://arxiv.org/abs/2401.09670>`_ （OSDI 2024）：
  Prefill-Decode 分离与有效吞吐。
- `SGLang: Efficient Execution of Structured Language Model Programs
  <https://arxiv.org/abs/2312.07104>`_ （NeurIPS 2024）：RadixAttention、前缀复用与
  结构化生成。
- `Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve
  <https://arxiv.org/abs/2403.02310>`_ （OSDI 2024）：Chunked Prefill 与无停顿批处理。
- `vLLM V1 引擎指南 <https://docs.vllm.ai/en/latest/usage/v1_guide/>`_、`vLLM 文档
  <https://docs.vllm.ai/>`_：调度器、KV 缓存、服务部署与调优配置。
- `SGLang 文档 <https://docs.sglang.io/>`_：运行时、路由器、分布式部署与压测指南。
- `TensorRT-LLM 1.3.0 架构概览
  <https://nvidia.github.io/TensorRT-LLM/1.3.0/developer-guide/overview.html>`_ 与
  `性能总览
  <https://nvidia.github.io/TensorRT-LLM/1.3.0/developer-guide/perf-overview.html>`_。
- `TGI 仓库 <https://github.com/huggingface/text-generation-inference>`_：
  Hugging Face 推理服务的历史实现与维护状态说明。
- `llama.cpp <https://github.com/ggml-org/llama.cpp>`_：本地与端侧 C/C++ 推理引擎。

模型结构与注意力
================

- `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`_ （2017）：
  Transformer 与缩放点积注意力。
- `Fast Transformer Decoding: One Write-Head is All You Need
  <https://arxiv.org/abs/1911.02150>`_ （2019）：MQA 与解码阶段 KV 读取瓶颈。
- `GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints <https://arxiv.org/abs/2305.13245>`_ （EMNLP 2023）：分组查询注意力。
- `DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language
  Model <https://arxiv.org/abs/2405.04434>`_ （2024）：MLA 与 KV 压缩。
- `FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
  <https://arxiv.org/abs/2205.14135>`_ （NeurIPS 2022）：分块注意力与 IO 复杂度。
- `FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
  <https://arxiv.org/abs/2307.08691>`_ （2023）：并行度与工作切分改进。
- `FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision
  <https://arxiv.org/abs/2407.08608>`_ （2024）：Hopper 异步流水与低精度。
- `Flash-Decoding for long-context inference
  <https://crfm.stanford.edu/2023/10/12/flashdecoding.html>`_ （2023）：Decode 阶段
  沿 KV 维度的并行切分。

量化
====

- `Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only
  Inference <https://arxiv.org/abs/1712.05877>`_ （CVPR 2018）：整数仿射量化基础。
- `LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
  <https://arxiv.org/abs/2208.07339>`_ （NeurIPS 2022）：激活离群值与混合精度分解。
- `GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
  <https://arxiv.org/abs/2210.17323>`_ （ICLR 2023）：逐层误差补偿权重量化。
- `AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
  <https://arxiv.org/abs/2306.00978>`_ （MLSys 2024）：激活感知的通道缩放。
- `SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language
  Models <https://arxiv.org/abs/2211.10438>`_ （ICML 2023）：W8A8 与通道平滑。
- `QLoRA: Efficient Finetuning of Quantized LLMs <https://arxiv.org/abs/2305.14314>`_
  （NeurIPS 2023）：NF4 与双重量化。
- `FP8 Formats for Deep Learning <https://arxiv.org/abs/2209.05433>`_ （2022）：
  E4M3 与 E5M2 格式设计。
- `KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
  <https://arxiv.org/abs/2402.02750>`_ （ICML 2024）：KV 缓存量化。
- `llama.cpp 仓库 <https://github.com/ggml-org/llama.cpp>`_ 与 `vLLM 量化文档
  <https://docs.vllm.ai/en/latest/features/quantization/index.html>`_：工程实现与
  支持的量化方案。

并行、MoE 与长上下文
====================

- `Megatron-LM: Training Multi-Billion Parameter Language Models Using Model
  Parallelism <https://arxiv.org/abs/1909.08053>`_ （2019）：张量并行经典实现。
- `Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM
  <https://arxiv.org/abs/2104.04473>`_ （SC 2021）：张量、流水线与数据并行组合。
- `GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism
  <https://arxiv.org/abs/1811.06965>`_ （NeurIPS 2019）：流水线并行与微批次气泡。
- `DeepSpeed-Inference: Enabling Efficient Inference of Transformer Models at
  Unprecedented Scale <https://arxiv.org/abs/2207.00032>`_ （SC 2022）：推理并行与内核。
- `NVIDIA NCCL 文档 <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/>`_ 与
  `NCCL Tests <https://github.com/NVIDIA/nccl-tests>`_：集合通信与拓扑验证。
- `GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding
  <https://arxiv.org/abs/2006.16668>`_ （ICLR 2021）：MoE 与专家并行。
- `Switch Transformers: Scaling to Trillion Parameter Models with Simple and
  Efficient Sparsity <https://arxiv.org/abs/2101.03961>`_ （JMLR 2022）：路由与负载均衡。
- `DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language
  Models <https://arxiv.org/abs/2401.06066>`_ （2024）与 `DeepSeek-V3 Technical Report
  <https://arxiv.org/abs/2412.19437>`_ （2024）：细粒度专家与大规模 MoE 部署。
- `Mixtral of Experts <https://arxiv.org/abs/2401.04088>`_ （2024）与 `MegaBlocks:
  Efficient Sparse Training with Mixture-of-Experts <https://arxiv.org/abs/2211.15841>`_
  （2022）：稀疏专家模型与块稀疏实现。
- `Qwen3 Technical Report <https://arxiv.org/abs/2505.09388>`_ （2025）：新一代开源
  模型技术报告。
- `RoFormer: Enhanced Transformer with Rotary Position Embedding
  <https://arxiv.org/abs/2104.09864>`_ （2024）：RoPE 位置编码。
- `Extending Context Window of Large Language Models via Positional Interpolation
  <https://arxiv.org/abs/2306.15595>`_ 与 `YaRN: Efficient Context Window Extension
  of Large Language Models <https://arxiv.org/abs/2309.00071>`_ （2024）：位置插值与
  频率缩放。
- `Ring Attention with Blockwise Transformers for Near-Infinite Context
  <https://arxiv.org/abs/2310.01889>`_ 与 `DeepSpeed Ulysses
  <https://arxiv.org/abs/2309.14509>`_ （2023）：长序列并行。
- `Efficient Streaming Language Models with Attention Sinks
  <https://arxiv.org/abs/2309.17453>`_ （2024）与 `H2O: Heavy-Hitter Oracle for
  Efficient Generative Inference of Large Language Models
  <https://arxiv.org/abs/2306.14048>`_ （NeurIPS 2023）：流式长输入与 KV 驱逐。
- `Mistral 7B <https://arxiv.org/abs/2310.06825>`_ （2023）、`Mamba: Linear-Time
  Sequence Modeling with Selective State Spaces <https://arxiv.org/abs/2312.00752>`_
  （2023）：滑动窗口注意力与状态空间模型路线。
- `RULER: What's the Real Context Size of Your Long-Context Language Models?
  <https://arxiv.org/abs/2404.06654>`_ （2024）与 `LongBench: A Bilingual, Multitask
  Benchmark for Long Context Understanding <https://arxiv.org/abs/2308.14508>`_
  （ACL 2024）：长上下文评测基准。

投机解码与结构化生成
====================

- `Fast Inference from Transformers via Speculative Decoding
  <https://arxiv.org/abs/2211.17192>`_ （ICML 2023）：投机解码提出与验证框架。
- `Accelerating Large Language Model Decoding with Speculative Sampling
  <https://arxiv.org/abs/2302.01318>`_ （2023）：并行验证与接受规则。
- `Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads
  <https://arxiv.org/abs/2401.10774>`_ （ICML 2024）：多头草稿与树状候选。
- `EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty
  <https://arxiv.org/abs/2401.15077>`_ （ICML 2024）与 `EAGLE-2: Faster Inference of
  Language Models with Dynamic Draft Trees <https://arxiv.org/abs/2406.16858>`_
  （2024）：特征级草稿与动态草稿树。
- `The Curious Case of Neural Text Degeneration <https://arxiv.org/abs/1904.09751>`_
  （ICLR 2020）：核采样与 Top-p。
- `Efficient Guided Generation for Large Language Models
  <https://arxiv.org/abs/2307.09702>`_ （2023）：语法约束解码与有限状态机。
- `vLLM 投机解码文档 <https://docs.vllm.ai/en/latest/features/spec_decode.html>`_：
  支持的方法与配置。

编译、算子与性能剖析
====================

- `PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation
  and Graph Compilation <https://arxiv.org/abs/2402.13327>`_ （ASPLOS 2024）与
  `torch.compile 文档 <https://pytorch.org/docs/stable/torch.compiler.html>`_：
  TorchDynamo、Inductor 与动态形状。
- `Triton 文档 <https://triton-lang.org/>`_ 与 `CUTLASS 文档
  <https://docs.nvidia.com/cutlass/>`_：算子语言、GEMM 与张量核心内核开发。
- `CUDA C++ Programming Guide
  <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>`_：
  线程层次、共享内存、Tensor Core 与 CUDA Graphs。
- `NVIDIA TensorRT 文档 <https://docs.nvidia.com/deeplearning/tensorrt/latest/>`_：
  引擎构建、图优化与量化。
- `Nsight Systems <https://docs.nvidia.com/nsight-systems/>`_、`Nsight Compute
  <https://docs.nvidia.com/nsight-compute/>`_ 与 `DCGM
  <https://docs.nvidia.com/datacenter/dcgm/latest/>`_：时间线、单内核剖析与运行时监控。
- `PyTorch Profiler 文档 <https://pytorch.org/docs/stable/profiler.html>`_：
  算子耗时、内存与调度分析。
- `CUDA C++ Best Practices Guide
  <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>`_：访存合并、占用率与
  设备端优化原则。

部署、运维与成本
================

- `Site Reliability Engineering <https://sre.google/books/>`_、
  `The Site Reliability Workbook <https://sre.google/workbook/table-of-contents/>`_ 与
  `Implementing SLOs <https://sre.google/workbook/implementing-slos/>`_：SLO、错误预算
  与可靠性工程。
- `The Tail at Scale <https://queue.acm.org/detail.cfm?id=2927301>`_ （CACM 2013）：
  尾延迟与请求对冲。
- `Kubernetes 文档 <https://kubernetes.io/docs/>`_ 与 `设备插件
  <https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/>`_、
  `KEDA <https://keda.sh/docs/>`_：编排、GPU 设备调度、自动扩缩容与事件驱动扩缩。
- `NVIDIA MIG 用户指南
  <https://docs.nvidia.com/datacenter/tesla/mig-user-guide/>`_ 与 `NVIDIA Container
  Toolkit <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/>`_：
  GPU 切分与容器运行时。
- `Envoy 文档 <https://www.envoyproxy.io/docs/>`_、`NGINX 文档
  <https://nginx.org/en/docs/>`_ 与 `Prometheus 文档 <https://prometheus.io/docs/>`_：
  网关、流式代理与监控。
- `OpenTelemetry 文档 <https://opentelemetry.io/docs/>`_ 与 `Google Cloud Architecture
  Framework <https://cloud.google.com/architecture/framework>`_：可观测性与架构框架。
- `FinOps Framework <https://www.finops.org/framework/>`_ 与 `MLPerf Inference
  Benchmarks <https://mlcommons.org/benchmarks/inference-datacenter/>`_：成本治理与
  标准基准。

端侧、多模态与硬件架构
======================

- `ONNX Runtime 文档 <https://onnxruntime.ai/docs/>`_、`Apple Core ML 文档
  <https://developer.apple.com/documentation/coreml>`_、`Google AI Edge 文档
  <https://ai.google.dev/edge>`_：跨平台与移动端部署。
- `ExecuTorch <https://github.com/pytorch/executorch>`_、`MNN
  <https://github.com/alibaba/MNN>`_、`MLX <https://ml-explore.github.io/mlx/>`_ 与
  `NVIDIA Jetson 文档 <https://developer.nvidia.com/embedded-computing>`_：端侧运行时
  与边缘平台。
- `MLPerf Mobile and Edge Inference
  <https://mlcommons.org/benchmarks/inference-mobile/>`_：端侧推理基准。
- `CLIP: Learning Transferable Visual Models From Natural Language Supervision
  <https://arxiv.org/abs/2103.00020>`_ 与 `Whisper: Robust Speech Recognition via
  Large-Scale Weak Supervision <https://arxiv.org/abs/2212.04356>`_：视觉与语音编码器。
- `Hugging Face Transformers 文档 <https://huggingface.co/docs/transformers/>`_ 与
  `WebRTC 文档 <https://webrtc.org/>`_：多模态处理器与实时音视频传输。
- Computer Architecture: A Quantitative Approach（第 6 版）与 `A New Golden Age for
  Computer Architecture
  <https://cacm.acm.org/research/a-new-golden-age-for-computer-architecture/>`_：
  领域专用架构与软硬件协同。
- `Roofline: An Insightful Visual Performance Model for Multicore Architectures
  <https://cacm.acm.org/research/roofline-an-insightful-visual-performance-model/>`_：
  性能模型与带宽、算力拐点。
- `ROCm 文档 <https://rocm.docs.amd.com/>`_、`OpenXLA <https://openxla.org/>`_ 与
  `MLIR <https://mlir.llvm.org/>`_：异构硬件与编译基础设施。

相关章节
========

- 各主题的入门顺序与阅读提示见各章末尾的延伸阅读。
- 术语定义见 :doc:`../glossary`。
- 实验环境与版本基线见 :doc:`02_environment`。
- 压测与性能剖析工具见 :doc:`01_benchmark_tools`。
