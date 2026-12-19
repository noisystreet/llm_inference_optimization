.. _appendix-environment:

==========================================
附录 B 环境搭建与 GPU 检查
==========================================

本附录提供实验环境的基础检查步骤与本书的版本基线，包括驱动、CUDA、显存、互联拓扑
与推理框架安装前的确认事项。环境不一致是性能对比失真和启动失败最常见的原因，建议在
每次实验前保留一次完整记录。

基线版本表
==========

下表汇总 :ref:`第 3 章 <chapter-03>` 与 :ref:`第 4 章 <chapter-04>` 使用的版本锚点，
时间为 2026 年 12 月。框架版本用于保证书中命令、参数与行为可对照，不代表必须使用
相同版本才能运行；升级前应查阅对应版本的发布说明与支持矩阵。

.. list-table:: 本书写作时的版本基线
   :header-rows: 1
   :widths: 26 26 48

   * - 组件
     - 基线版本
     - 说明
   * - vLLM
     - v0.35.0
     - 本书主要示例引擎，使用 ``vllm/vllm-openai:v0.35.0`` 镜像或同版本 Python 包
   * - SGLang
     - v1.0.1
     - 前缀复用、结构化输出与分布式服务示例
   * - TensorRT-LLM
     - v1.3.0
     - NVIDIA GPU 深度优化路径的参考版本
   * - TGI
     - v3.3.7
     - 已进入维护模式，书中的说明仅用于旧系统理解
   * - llama.cpp
     - v1.2.0
     - 端侧与本地部署示例
   * - Ollama
     - v0.40.24
     - 本地模型管理与开发者服务示例
   * - Python
     - 3.14
     - 第 4 章使用 ``uv venv --python 3.14`` 的示例；实际以框架支持矩阵为准
   * - PyTorch 与 CUDA Toolkit
     - 随框架官方镜像锁定
     - 不建议手工拼装；安装后在环境中记录实际版本
   * - NVIDIA 驱动
     - 满足所选 CUDA Toolkit 要求
     - 驱动版本应不低于所用 Toolkit 版本，尤其是加载 PTX 需要驱动侧 JIT 时

GPU 与驱动检查
==============

先确认系统能看到预期的 GPU、显存容量与驱动版本：

.. code-block:: bash

   nvidia-smi
   nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current \
     --format=csv
   nvcc --version        # 未安装 CUDA Toolkit 时可跳过，以容器内版本为准
   nvidia-smi topo -m    # 多卡互联拓扑，单卡可跳过

解读这些输出时注意区分三个版本层次：

- ``nvidia-smi`` 右上角的 ``CUDA Version`` 表示当前驱动最高支持的 CUDA 运行时版本，
  不是已安装的 Toolkit 版本。
- ``nvcc --version`` 表示宿主机的 CUDA Toolkit 版本；框架镜像内可能安装了不同版本的
  Toolkit 与运行时。
- PyTorch 的 ``torch.version.cuda`` 表示编译该 PyTorch 包时使用的 CUDA 版本。三者不必
  完全相同，但应满足所选框架的兼容矩阵。

同时检查主机资源，避免在加载权重或第一次推理时才暴露环境问题：

.. code-block:: bash

   lscpu | head -20
   free -h
   df -h
   df -h /dev/shm         # 容器内共享内存过小会影响数据加载与部分通信路径
   ulimit -n              # 高并发服务需关注文件描述符上限

Python 环境自检
===============

如果使用 Python 环境而非容器，建议先用一小段代码确认 GPU、显存与精度支持：

.. code-block:: python

   import torch

   print("torch:", torch.__version__, "cuda:", torch.version.cuda)
   print("available:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
   if torch.cuda.is_available():
       props = torch.cuda.get_device_properties(0)
       print("name:", props.name)
       print("memory_gib:", round(props.total_memory / 1024**3, 1))
       print("capability:", f"{props.major}.{props.minor}")
       print("bf16:", torch.cuda.is_bf16_supported())

多卡环境还应验证卡间通信是否正常，并记录实际可用的并行路径；如果集合通信测试的带宽
明显低于拓扑预期，先排查容器权限、PCIe 与 NVLink 拓扑、NCCL 环境变量，再排查推理
框架配置。

框架安装方式
============

容器方式最不容易受到宿主机 Python、编译器和 CUDA 版本干扰，也是第 4 章推荐的方式：

.. code-block:: bash

   docker pull vllm/vllm-openai:v0.35.0
   docker run --rm --gpus all --ipc=host -p 8000:8000 \
     vllm/vllm-openai:v0.35.0 \
     --model Qwen/Qwen2.5-7B-Instruct

如果使用 Python 环境，按 vLLM 官方文档建议用 uv 创建隔离环境并安装固定版本：

.. code-block:: bash

   uv venv --python 3.14 --seed
   source .venv/bin/activate
   uv pip install "vllm==0.35.0" --torch-backend=auto

SGLang、TensorRT-LLM 与端侧框架的安装矩阵差异较大：SGLang 和 TensorRT-LLM 对 NVIDIA
驱动、CUDA 与 GPU 架构有各自的支持范围，端侧框架还依赖目标平台 SDK。安装前先在对应
版本的官方文档中确认支持矩阵，并把安装来源、版本号与镜像摘要写入实验记录；不要把多个
框架装进同一个 Python 环境后再比较性能。

环境检查清单
============

- GPU 型号、数量与显存容量符合实验设计，``nvidia-smi`` 可见全部设备。
- 驱动版本满足所选 CUDA Toolkit 与框架要求，并记录驱动、Toolkit 与 PyTorch CUDA
  版本。
- 多卡互联方式与拓扑已确认，集合通信测试结果正常。
- Python 版本、框架版本、镜像标签或镜像摘要已固定并记录。
- 容器启动时带有 ``--gpus all`` 与足够的共享内存（常用 ``--ipc=host``）。
- 模型权重来源可追溯，固定模型 commit 或 tag，磁盘空间足够容纳权重与编译缓存。
- 服务端口未被占用，防火墙、代理与 Hugging Face 访问配置符合所在环境要求。
- 压测用客户端与服务端位于同一网络环境，避免把客户端瓶颈误认为服务端瓶颈。

常见问题与排查
==============

- 显卡不可见或数量不对：检查驱动、容器运行时、``--gpus`` 参数与资源配额。
- 启动时报 CUDA 初始化失败：对照 ``nvidia-smi``、``nvcc`` 与框架版本，优先确认驱动
  是否满足要求，而不是直接升级框架。
- 第一次推理异常缓慢：确认权重加载与 CUDA Graph 捕获是否仍在进行，预热后再测量。
- 多卡吞吐异常：检查拓扑与 NCCL 配置，确认张量并行或流水线并行参数与 GPU 数量匹配。
- 容器内显存或内存不足：区分 GPU 显存与主机内存，检查共享内存大小与权重缓存目录。
- 同一命令在不同机器上结果不同：先对比驱动、CUDA、框架版本、GPU 型号与精度设置，
  再比较压测负载与客户端参数。

记录与归档
==========

建议把环境信息保存为独立文件，最少包含 ``nvidia-smi`` 输出、``nvidia-smi topo -m``
输出、Python 包列表（或镜像标签与摘要）、模型版本、框架版本以及实验日期。这样在回归
对比时，能够快速判断性能差异来自代码与配置改动，还是来自环境漂移。

相关章节
========

- 第一个服务的部署、启动与压测见 :ref:`第 4 章 <chapter-04>`。
- 单机多卡与容器化部署的更多细节见 :ref:`第 16 章 <chapter-16>`。
- 集群与多机环境的拓扑、通信与运维见 :ref:`第 17 章 <chapter-17>`。
- 端侧与异构平台的部署环境见 :ref:`第 19 章 <chapter-19>`。
