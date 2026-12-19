.. _appendix-benchmark-tools:

==========================================
附录 A 压测与基准工具
==========================================

.. note::

   本附录处于骨架阶段，内容待补充。

本附录汇总大模型推理常用的压测与性能分析工具，并给出统一的测试记录模板。

工具清单
========

.. list-table:: 常用压测与剖析工具
   :header-rows: 1

   * - 工具
     - 主要用途
   * - vLLM benchmark_serving
     - 服务级吞吐量与延迟压测
   * - sglang.bench_serving
     - SGLang 服务压测
   * - NVIDIA GenAI-Perf
     - 多框架标准压测
   * - Nsight Systems
     - GPU 时间线与算子级剖析
   * - PyTorch Profiler
     - 算子与内存分析

基准记录模板
============

.. todo::

   补充硬件、模型、精度、并发、输入输出长度与工具版本等统一记录字段。
