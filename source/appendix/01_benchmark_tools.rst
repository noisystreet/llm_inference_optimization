.. _appendix-benchmark-tools:

==========================================
附录 A 压测与基准工具
==========================================

本附录汇总大模型推理常用的压测、剖析与监控工具，给出指标口径、最小压测流程和统一的
实验记录模板。具体命令示例见 :ref:`第 4 章 <chapter-04>`，指标体系与瓶颈定位方法见
:ref:`第 15 章 <chapter-15>`。

工具清单
========

.. list-table:: 常用压测与剖析工具
   :header-rows: 1
   :widths: 22 14 42 22

   * - 工具
     - 层次
     - 主要用途
     - 典型入口
   * - vLLM 基准客户端
     - 服务级
     - 与 vLLM 服务端同源；支持随机与共享前缀数据集、延迟分位数、SLO 有效吞吐与 JSON 归档
     - ``vllm bench serve``
   * - SGLang bench_serving
     - 服务级
     - 服务级压测；支持数据集、到达率、并发与多类延迟指标
     - ``python -m sglang.bench_serving``
   * - NVIDIA GenAI-Perf
     - 服务级
     - 面向 Triton 与 OpenAI 兼容端点的标准压测，可采集延迟与资源指标
     - ``genai-perf profile``
   * - MLPerf Inference
     - 标准基准
     - 跨平台、跨框架对比的行业基准套件，适合作为规范化验收参考
     - MLCommons 套件
   * - Nsight Systems
     - 系统级
     - GPU 时间线、CPU 与 GPU 重叠、内核启动间隔与同步等待分析
     - ``nsys profile``
   * - Nsight Compute
     - 内核级
     - 单个内核的停顿原因、访存事务、占用率与 Roofline 分析
     - ``ncu``
   * - PyTorch Profiler
     - 框架级
     - 算子耗时、显存分配、CPU 调度与通信等待分析
     - ``torch.profiler``
   * - NCCL Tests
     - 通信级
     - 多卡集合通信的带宽与延迟验证，排查拓扑与并行配置问题
     - ``all_reduce_perf``
   * - DCGM 与 Prometheus
     - 运行时监控
     - 持续采集 GPU 利用率、显存、功耗、温度与服务端自定义指标
     - DCGM Exporter、``/metrics``

选择工具时可以按问题分层：业务对比先用服务级压测，怀疑调度或内核问题时下钻到时间线
与单内核剖析，多卡异常则先验证集合通信带宽。

指标口径
========

.. list-table:: 服务级压测中的常用指标
   :header-rows: 1
   :widths: 24 38 38

   * - 指标
     - 含义
     - 观察要点
   * - TTFT
     - 首 Token 延迟，从请求发出到收到第一个流式 Token
     - 包含排队、Prefill 与网络传输，长输入和高并发下最容易恶化
   * - TPOT
     - 每输出 Token 延迟，通常定义为首 Token 之后的平均间隔
     - 受批次大小、KV 缓存读取与显存带宽限制，需结合 P50 与 P99
   * - ITL
     - 相邻 Token 间隔，按每个 Token 间隔统计分位数
     - 直接反映流式输出的卡顿；Chunked Prefill 与抢占会拉高尾部
   * - E2EL
     - 端到端请求延迟，从请求发出到最后一个 Token 返回
     - 近似为 TTFT 与 ``(输出 Token 数 - 1) × TPOT`` 之和
   * - 请求吞吐
     - 单位时间内完成的请求数
     - 受输出长度影响明显，跨实验比较时必须固定生成长度
   * - 输出 Token 吞吐
     - 单位时间内生成的 Token 总数，可进一步区分总吞吐与单请求吞吐
     - 与并发曲线一起看，才能判断是否进入算力或带宽饱和区
   * - 有效吞吐（Goodput）
     - 同时满足 TTFT、TPOT 等 SLO 约束的请求吞吐或 Token 吞吐
     - 过载时总吞吐仍可能上升，但有效吞吐会先下降，是容量规划的核心指标

线上服务还应同时观察失败请求数、超时数、排队等待时间、KV 缓存占用、抢占次数与重试
次数；只看客户端延迟分位数容易把服务端容量问题误判为网络抖动。

标准压测流程
============

1. 固定变量：模型与版本、权重精度、引擎版本、驱动与 CUDA 版本、服务端参数、硬件数量
   与型号；任何一项变化都要作为新的实验记录。
2. 干净启动服务，通过健康检查与一条最小请求确认可用，并从启动日志记录 KV 缓存容量与
   最大并发等关键运行参数。
3. 执行预热请求，排除 CUDA Graph 捕获、内核选择与缓存初始化等一次性开销；预热请求与
   正式样本使用不同输入或随机种子。
4. 选择负载模型：闭环压测用于扫描并发与吞吐曲线，开环压测用于模拟真实到达率与排队
   过程；固定输入输出长度或明确记录其分布。
5. 控制前缀缓存影响：对比优化前后配置时，关闭前缀缓存、重启服务或更换种子；若目标
   场景本身包含共享前缀，应单独设计能命中缓存的工作负载。
6. 按梯度增加负载，而不是直接拉满并发；每个梯度重复多次，记录中位数与 P95、P99，并
   统计失败请求。
7. 保存压测工具输出的原始 JSON 与完整命令，配合实验记录模板归档，保证结果可追溯。

基准记录模板
============

下面是最小记录字段示例，实际使用时把占位值替换为本次实验的真实配置与结果。字段
命名可以根据团队习惯调整，但硬件、软件、模型、服务参数与负载五类信息不要省略。

.. code-block:: yaml

   experiment:
     date: 2026-12-19
     purpose: baseline-concurrency-sweep
   hardware:
     gpu_model: H100-SXM-80GB
     gpu_count: 1
     interconnect: NVLink
     driver_version: "<nvidia-smi 中显示的驱动版本>"
     cuda_toolkit: "<nvcc 或容器内显示的版本>"
   software:
     os: Ubuntu 24.04
     engine: vLLM
     engine_version: v0.35.0
     image: vllm/vllm-openai:v0.35.0
     client: vllm bench serve
   model:
     name: Qwen2.5-7B-Instruct
     revision: "<commit 或 tag>"
     precision: bf16
     max_model_len: 4096
   serve_args:
     - "--max-num-seqs 64"
   workload:
     dataset: random
     input_len: 1024
     output_len: 128
     num_prompts: 200
     max_concurrency: 32
     ignore_eos: true
     prefix_caching: disabled
     warmups: 5
   results:
     ttft_ms: {p50: 0.0, p95: 0.0, p99: 0.0}
     tpot_ms: {p50: 0.0, p95: 0.0, p99: 0.0}
     itl_ms: {p50: 0.0, p95: 0.0, p99: 0.0}
     e2el_ms: {p50: 0.0, p95: 0.0, p99: 0.0}
     output_token_throughput: 0.0
     goodput: 0.0
     error_count: 0
     raw_file: "bench-results/baseline-c32.json"
   notes: "记录异常现象、环境差异与与上次实验的不同之处"

常见误区
========

- 只看平均延迟或单一吞吐数字，不记录 P95、P99 与失败数。
- 不预热就采样，把首次编译与缓存分配开销混入正式结果。
- 多轮压测共用同一组提示词，前缀缓存命中导致后一轮结果虚高。
- 把闭环压测的并发设置等同于真实业务到达率，忽略排队过程。
- 使用固定随机种子却不记录，导致不同实验之间负载不可复现。
- 优化前后同时升级驱动、框架与模型精度，无法判断收益来自哪一项改动。
- 忽略输出长度约束，模型提前生成结束符后仍按固定长度解读吞吐。
- 只跑一次就下结论，没有检查同一配置在多次运行间的波动范围。

与其他章节的关系
================

- 第一次部署、服务启动与基础压测命令见 :ref:`第 4 章 <chapter-04>`。
- 压测指标的数学定义与延迟拆分见 :ref:`第 1 章 <chapter-01>`。
- 系统化调优流程、瓶颈定位与剖析方法见 :ref:`第 15 章 <chapter-15>`。
- 容量规划、成本模型与 SLO 设计见 :ref:`第 18 章 <chapter-18>`。
