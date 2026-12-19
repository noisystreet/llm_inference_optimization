.. _chapter-04:

==========================================
第 4 章 快速上手：部署与压测
==========================================

本章概述
========

:ref:`第 3 章 <chapter-03>` 从框架版图的角度介绍了主流推理引擎，这一章把视角落到一台机器上：启动一个真正
能接收请求的服务，用可复现的方式向它施压，并从延迟、吞吐和运行指标中读出第一个瓶颈。
部署与压测是后续所有优化工作的基础，因为任何优化都必须先有一个稳定、可重复的基线，否则
改动前后的数字没有可比性。

本章以 vLLM v0.35.0 和单张 24 GB NVIDIA GPU 为主路径，模型选用
``Qwen/Qwen2.5-7B-Instruct`` 的 BF16 权重。你会在这一章完成四件事：检查环境并启动
OpenAI 兼容服务；用 ``curl`` 验证非流式与流式接口；设计固定输入输出长度、并发与到达模式的
压测；读取延迟与吞吐指标，并判断问题出在排队、KV 缓存容量、显存带宽还是计算。最后还会
给出 SGLang 的等价压测方式，以及一份可以直接套用的压测报告模板。

学习目标
========

- 会用 Docker 或 Python 环境启动固定版本的 vLLM 服务，并能从启动日志读出 KV 缓存容量。
- 会通过 ``/v1/models``、``/v1/chat/completions`` 验证服务，并理解流式响应中的 TTFT。
- 会设计一次可复现的压测：固定模型、精度、输入输出长度、数据集、预热与并发，区分闭环与
  开环负载。
- 会读懂 TTFT、TPOT、ITL、E2EL、吞吐量、有效吞吐量与 P99 尾延迟，并能结合引擎指标定位
  第一个瓶颈。
- 会把一次压测整理成包含完整条件的报告，并据此做最基本的容量估算。

实验环境与记录
==============

本节先把实验条件固定下来。推理性能对硬件、软件版本、模型精度和显存配置极其敏感，任何
一项缺少记录，后面的数字都很难复现。

硬件与模型
----------

下表给出本章的最小实验环境。这里的“最小”是指能够完整跑通本章命令，不表示生产环境的
推荐配置。

.. list-table:: 单卡实验环境
   :header-rows: 1

   * - 组件
     - 建议配置
     - 说明
   * - GPU
     - 1 张 24 GB 及以上显存的 NVIDIA GPU，如 L4、A10 或 RTX 4090
     - ``Qwen2.5-7B-Instruct`` 的 BF16 权重约 15 GB；16 GB 显存需要换更小模型或
       **量化（Quantization）** 模型
   * - 驱动与容器
     - 与目标 CUDA 版本匹配的 NVIDIA 驱动；Docker 与 NVIDIA Container Toolkit
     - 先用 ``nvidia-smi`` 确认 GPU 可见，再验证容器内能看到 GPU
   * - CPU 与内存
     - 8 核及以上 CPU，32 GB 内存
     - 分词、请求调度和压测客户端都要占用 CPU；同机压测时客户端会与服务争抢资源
   * - 磁盘
     - 至少 50 GB 空闲空间
     - 镜像、模型权重与 Hugging Face 缓存需要本地磁盘
   * - 推理引擎
     - vLLM v0.35.0 官方镜像；或按官方文档安装同版本 Python 包
     - 记录精确版本号或镜像标签，不要用 ``latest`` 作为长期基线

模型选择上，``Qwen2.5-7B-Instruct`` 的参数量约 7.6 B，BF16 权重约 15 GB，在 24 GB 单卡上
可以留出几 GB 给 KV 缓存和运行时开销。如果手头只有 16 GB 显存，可以改用
``Qwen/Qwen2.5-3B-Instruct``，或者使用 :ref:`第 3 章 <chapter-03>` 提到的量化版本；不要把 7B BF16 硬塞进
16 GB 后把启动失败归因于框架本身。模型的实际显存占用还会受到分词器、CUDA 上下文、
激活值和 CUDA Graph 等因素影响，最终以服务启动日志为准。

需要记录什么
------------

一次 **基准测试（Benchmark）** 的目的不是得到“某个数”，而是在明确条件下得到可比较、可
复现的结果。下面这些信息建议在实验开始前就写入记录，而不是事后凭印象补。

.. list-table:: 可复现压测至少记录的信息
   :header-rows: 1

   * - 类别
     - 需要记录的内容
     - 不记录的后果
   * - 硬件
     - GPU 型号、显存、数量；CPU 型号与核数；客户端是否与服务同机
     - 换一张卡或让客户端抢 CPU 后，结果可能差出数倍
   * - 软件版本
     - GPU 驱动与 CUDA 版本；推理引擎版本、镜像标签；压测工具版本
     - 引擎的调度器、内核和默认参数会随版本变化
   * - 模型与精度
     - 模型 ID 与仓库 revision；权重精度或量化格式；分词器版本
     - 同名模型更新后权重或模板可能变化，精度也直接决定显存与算力
   * - 服务端配置
     - 上下文长度上限、最大并发序列数、张量并行度、前缀缓存开关等
     - 同一张卡上不同参数配置代表不同的服务能力
   * - 负载
     - 数据集与样本数；输入输出长度分布；请求到达率与突发性；并发上限；预热次数
     - 负载形状一变，延迟与吞吐的关系就会改变
   * - 结果
     - 成功与失败请求数；延迟分位数；吞吐与有效吞吐；压测 JSON 文件或日志位置
     - 只留平均值和一张截图，无法复核异常点，也无法计算容量

启动第一个推理服务
==================

用 Docker 启动 vLLM
-------------------

vLLM v0.35.0 提供预装依赖的官方镜像，是第一次部署最省事的路径。先拉取固定标签，避免
``latest`` 随时间指向新版本：

.. code-block:: bash

   docker pull vllm/vllm-openai:v0.35.0

确认容器能看到 GPU 后，再启动服务：

.. code-block:: bash

   docker run --rm --gpus all --ipc=host \
     -p 8000:8000 \
     -v ~/.cache/huggingface:/root/.cache/huggingface \
     vllm/vllm-openai:v0.35.0 \
     Qwen/Qwen2.5-7B-Instruct \
     --served-model-name qwen2.5-7b-instruct \
     --max-model-len 4096 \
     --max-num-seqs 64

这条命令把宿主机的 8000 端口映射到容器内，并把 Hugging Face 缓存挂载进容器，后续重建
容器时不必重复下载权重。主要参数的作用如下。

.. list-table:: 启动参数的选择
   :header-rows: 1

   * - 参数
     - 本章取值
     - 作用与注意点
   * - ``--gpus all``
     - 暴露全部 GPU
     - 单卡环境默认使用一张卡；需要限制设备时可写成 ``--gpus '"device=0"'``
   * - ``--ipc=host``
     - 共享主机 IPC
     - 避免多进程 worker 在共享内存通信时受限
   * - ``-v ~/.cache/huggingface:...``
     - 挂载模型缓存
     - 避免每次启动都重新下载权重；权重较大时建议放在空间充足的磁盘
   * - ``--served-model-name``
     - ``qwen2.5-7b-instruct``
     - 客户端请求中的 ``model`` 字段使用这个别名；以后更换模型版本时客户端不必改
   * - ``--max-model-len 4096``
     - 4096 Token
     - 限制单条请求的上下文长度与 KV 缓存上限；本章只需要 1K 输入和 128 输出
   * - ``--max-num-seqs 64``
     - 最多 64 条并发序列
     - 这是调度器允许同时在跑的序列上限，不保证 64 条满长度请求都能同时装进 KV 缓存
   * - ``--gpu-memory-utilization``
     - 默认不设置
     - vLLM v0.35.0 在受支持配置上默认尝试使用空闲显存做可扩展 KV 缓存；同卡有其他进程时
       可显式设为 0.85 到 0.90

第一次启动会下载并加载权重，时间取决于网络和磁盘。加载完成后，日志中会出现 KV 缓存
容量与并发上限的提示，例如：

.. code-block:: text

   GPU KV cache size: 15,728,640 tokens
   Maximum concurrency for 8,192 tokens per request: 1920

上面两行是 vLLM v0.35.0 文档中的示例值，实际数字取决于 GPU 显存、模型结构和
``--max-model-len``。第一行表示所有并发序列共享的 KV 缓存总共能容纳多少 Token；第二行
表示如果每条请求都塞满 8,192 Token，理论最多能同时容纳多少条请求。它是一个理论上限，
实际并发还会受到 ``--max-num-seqs``、激活值、CUDA Graph 和调度策略的限制。对本章的
1K 输入加 128 输出，KV 缓存可以容纳的并发通常会远高于这个满长度数字。

看到类似 ``Application startup complete.`` 的就绪日志后，再开始发送请求。模型加载期间
不仅不能正确响应，失败重试和缓存增长也会污染后续压测。

.. warning::

   如果启动阶段报显存不足，不要直接忽略日志去调大并发。先确认没有其他进程占用显存，
   再降低 ``--max-model-len``、换更小的模型或使用量化权重。KV 缓存不足时，服务可能
   仍能启动，但在高压下会频繁回收甚至拒绝请求，表现为延迟突然恶化。

用 Python 环境安装（备用）
--------------------------

如果不想使用容器，也可以按 vLLM v0.35.0 文档的方式，用 uv 创建隔离环境并安装固定版本：

.. code-block:: bash

   uv venv --python 3.14 --seed
   source .venv/bin/activate
   uv pip install "vllm==0.35.0" --torch-backend=auto
   vllm download-kernels
   vllm serve Qwen/Qwen2.5-7B-Instruct \
     --served-model-name qwen2.5-7b-instruct \
     --max-model-len 4096 \
     --max-num-seqs 64

Python 安装需要自己处理 CUDA 驱动、编译器和 Python 版本匹配问题。如果是第一次部署，
优先使用官方镜像；如果在已有 GPU 训练环境中安装，务必确认 ``vllm==0.35.0`` 没有被其他
依赖替换，并在记录中写明 Python 与 CUDA 版本。

验证服务
========

模型列表
--------

先确认服务已经注册了预期的模型别名：

.. code-block:: bash

   curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool

返回的模型列表中应当包含 ``qwen2.5-7b-instruct``。如果这里看不到模型，后续请求的
``model`` 字段不会匹配，通常会收到 404 或模型不存在的错误。

非流式对话请求
--------------

用一条短请求验证端到端功能：

.. code-block:: bash

   curl -s http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen2.5-7b-instruct",
       "messages": [
         {"role": "user", "content": "用一句话解释 KV 缓存。"}
       ],
       "max_tokens": 64,
       "temperature": 0
     }' | python3 -m json.tool

响应中值得检查的字段有：

- ``choices[0].message.content``：模型生成的文本，确认不是空串或报错信息。
- ``choices[0].finish_reason``：正常结束通常是 ``stop``；如果是 ``length``，说明
  ``max_tokens`` 太小，回答被截断。
- ``usage.prompt_tokens``、``usage.completion_tokens`` 与 ``usage.total_tokens``：服务端
  分词器统计的 Token 数。聊天模板会额外加入角色标记，因此输入 Token 数通常大于用户
  文本单独分词的长度。
- ``model``：返回的是服务端配置的模型别名，而不是权重目录的完整路径。

这条请求只用于功能验证，不用于性能结论。``temperature: 0`` 让采样尽量确定，但不同批次、
不同内核和不同并行配置仍可能带来细微数值差异，不应把逐字一致当作压测前提。

流式请求
--------

要观察首字延迟，必须使用流式响应。``-N`` 关闭 curl 的输出缓冲，让每个增量块尽快显示：

.. code-block:: bash

   curl -N -s http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen2.5-7b-instruct",
       "messages": [
         {"role": "user", "content": "从 1 数到 20。"}
       ],
       "max_tokens": 64,
       "temperature": 0,
       "stream": true,
       "stream_options": {"include_usage": true}
     }'

服务端返回 Server-Sent Events：每行以 ``data:`` 开头，内容是一个增量 JSON；生成结束时
发送 ``data: [DONE]``。如果指定了 ``stream_options``，最后一个数据块还会携带
``usage`` 统计。第一个增量块到达的时间就是客户端观测到的 TTFT，相邻块的间隔对应后续
Token 的到达节奏。

.. note::

   非流式响应把 Prefill 和全部 Decode 都完成后才返回，因此只能测到端到端延迟；
   用非流式方式测出的“响应时间”不能拆成 TTFT 与 TPOT。流式不会减少总计算量，它只是
   更早地把已生成的 Token 返回给客户端。压测工具和线上网关都必须保持流式转发，否则
   客户端看到的 TTFT 会被网关缓冲重新拉长。

压测设计：固定变量与选择负载
============================

服务能响应，接下来要回答的是：在给定硬件、模型、精度、输入输出长度和到达模式下，服务
能提供多少满足延迟约束的吞吐，延迟分布又是什么样。评价服务不能只看一个数字。

核心指标
--------

**首字延迟（Time to First Token, TTFT）** 是从客户端发出请求到收到首个流式 Token 的
时间，包含客户端排队、服务端排队、Prefill 计算和网络传输。**每输出 Token 延迟
（Time Per Output Token, TPOT）** 衡量首字之后每个输出 Token 平均花多久；
**端到端延迟（End-to-End Latency）** 是请求从发出到最后一个 Token 到达的总时间。
**吞吐量（Throughput）** 表示单位时间内完成多少请求或输出多少 Token；
**有效吞吐量（Goodput）** 则只统计同时满足所有 **服务等级目标（Service Level Objective, SLO）**
的请求。**队列等待时间（Queue Time）** 是请求到达后到真正被调度执行之间的等待，它是
TTFT 的一部分，也是区分“服务算得慢”和“请求进不来”的关键。

.. list-table:: 本章使用的延迟与吞吐指标
   :header-rows: 1

   * - 指标
     - 采集或计算方式
     - 回答的问题
   * - TTFT
     - 请求发出到首个流式 Token 到达的时间
     - 用户多久看到第一个字
   * - TPOT
     - 每条请求按 ``(E2EL - TTFT) / (输出 Token 数 - 1)`` 计算后汇总
     - 首字之后每个 Token 平均多慢
   * - ITL
     - 相邻两个流式输出块之间的时间间隔
     - Token 到达是否均匀；流式体验是否卡顿
   * - E2EL
     - 请求发出到最后一个 Token 到达的时间
     - 非流式调用的总等待时间
   * - 吞吐量
     - 请求数每秒、输出 Token 每秒或总 Token 每秒
     - 系统整体能处理多少工作量
   * - 有效吞吐量
     - 满足全部 SLO 阈值（如 TTFT 和 TPOT）的请求数每秒
     - 在不破坏体验的前提下能接多少流量
   * - 队列等待时间
     - 服务端队列等待，或客户端并发受限导致的排队
     - 延迟增加是因为排队还是计算

TPOT 的定义可以写成：

.. math::

   \mathrm{TPOT} = \frac{\mathrm{E2EL} - \mathrm{TTFT}}{N_{\mathrm{out}} - 1}

在普通 Decode 中，每个流式块通常只包含一个 Token，因此 ITL 与 TPOT 往往接近。如果开启
投机解码，一个流式块可能包含多个被接受的 Token，ITL 只记录块与块之间的间隔，而 TPOT
会把整段解码时间平均到每个 Token 上，两者就可能明显不同。不同压测工具对 TTFT、ITL 与
TPOT 的命名和取点并不完全一致，比较结果时要先对齐定义，而不是只对齐字段名。

延迟分布通常向右偏：大多数请求很快，少数请求因为排队、长 Prefill 或显存回收而变慢。
只报告平均值容易被长尾掩盖，因此至少要同时看中位数、P95 和 P99。P99 处的延迟称为
**尾延迟（Tail Latency）**，反映最慢的百分之一请求的体验。样本量太小时 P99 噪声很大：
200 条请求的 P99 大约只对应 2 条最慢请求，做配置对比时建议有几百到几千条请求，并同时
检查失败请求数。

闭环、开环与并发
----------------

压测的负载形状决定了数字的含义。最常见的两种方式是闭环和开环。

**闭环压测（Closed-loop Benchmark）** 固定客户端并发数：每个请求完成后立刻发送下一个，
任一时刻在途请求数不超过设定值。vLLM 的 ``--request-rate inf --max-concurrency 32``
就是这种模式。它能快速得到不同并发下的延迟与吞吐曲线，但请求的实际压力会跟随服务速度
变化：服务变慢时，单位时间发出的请求也自动变少，因此它更接近“固定并发用户数”的场景，
而不是“流量按照固定速率到达”的场景。

**开环压测（Open-loop Benchmark）** 按预设的到达过程独立发送请求，不等待前一个请求完成。
例如 ``--request-rate 8 --burstiness 1`` 表示平均每秒到达 8 条请求、到达间隔呈泊松分布。
开环负载会真实地产生排队：当到达率超过服务能力时，队列会持续增长，延迟和超时随之上升。
需要注意，如果客户端还设置了较低的 ``--max-concurrency``，超过并发上限的请求会在客户端
排队，这部分时间不是服务端延迟。压测结果中要同时查看客户端排队时间与包含客户端排队的
端到端延迟，避免把客户端限制误判为服务端变慢。

.. list-table:: 第一组实验的固定变量
   :header-rows: 1

   * - 变量
     - 基线设置
     - 为什么固定
   * - 模型与精度
     - ``Qwen/Qwen2.5-7B-Instruct``，BF16
     - 权重与 KV 结构决定显存占用和主要计算量
   * - 输入与输出长度
     - 输入 1024 Token，输出 128 Token
     - 长度直接影响 Prefill 时间、KV 占用与 Decode 时长
   * - 数据集
     - 合成随机数据，固定随机种子
     - 避免真实语料长度波动和特殊内容的干扰
   * - 服务端配置
     - ``--max-model-len 4096 --max-num-seqs 64``，前缀缓存保持默认
     - 调度与缓存行为会影响排队和显存回收
   * - 负载方式
     - 闭环，最大并发 32；正式采样前预热 5 条请求
     - 到达模式不同，同一服务的延迟与吞吐不可直接比较
   * - 输出约束
     - 忽略 EOS，强制生成 128 Token
     - 否则模型提前结束会让输出长度随样本变化，吞吐和 TPOT 难以对照
   * - 版本与记录
     - 引擎、驱动、压测命令和 JSON 结果文件固定归档
     - 支撑复现和后续回归对比

**预热（Warmup）** 不能省略。模型权重加载完成不等于服务已经进入稳定状态：最初几组请求
会触发 CUDA Graph 捕获、内核选择、显存分配和缓存增长，这些一次性开销如果混入正式样本，
会让前几条请求的延迟明显偏高。vLLM 的压测客户端提供 ``--num-warmups 5``，先发送几条
预热请求再开始计时；这些预热请求使用不同的缓存盐，不会替正式请求预热前缀缓存。

另一个常被忽略的污染源是 **前缀缓存（Prefix Caching）**。在同一服务上重复运行相同提示词
时，后一次可能直接命中前一次留下的 KV 缓存，使 TTFT 和吞吐虚高。使用固定种子的合成数据
集时尤其容易复现这种情况。严格对比两个配置时，可以重启服务、更换随机种子，或在 vLLM
v0.35.0 中显式加上 ``--no-enable-prefix-caching`` 关闭前缀缓存，并在报告中写明处理方式。
如果压测目标本身就是多轮对话或共享长系统提示，则应当使用能产生共享前缀的负载，而不是
用互不相关的随机提示评估前缀缓存收益。

用 vLLM 自带的基准客户端跑第一组数据
====================================

vLLM v0.35.0 推荐使用 ``vllm bench serve`` 而不是旧版脚本。下面的命令以 1024 输入、
128 输出、200 条请求、最大并发 32 为例：

.. code-block:: bash

   vllm bench serve \
     --backend vllm \
     --model qwen2.5-7b-instruct \
     --host 127.0.0.1 \
     --port 8000 \
     --endpoint /v1/completions \
     --dataset-name random \
     --random-input-len 1024 \
     --random-output-len 128 \
     --random-range-ratio 0.0 \
     --num-prompts 200 \
     --max-concurrency 32 \
     --ignore-eos \
     --num-warmups 5 \
     --percentile-metrics ttft,tpot,itl,e2el \
     --metric-percentiles 50,95,99 \
     --goodput ttft:1000 tpot:50 \
     --seed 1 \
     --save-result \
     --result-dir ./bench-results

关键参数的含义如下。

.. list-table:: 压测命令中的关键参数
   :header-rows: 1

   * - 参数
     - 含义
     - 对结果的影响
   * - ``--backend vllm``
     - 使用 vLLM 的压测客户端协议连接服务
     - 负责流式接收、分词统计和延迟采样；换引擎时要确认对应后端
   * - ``--endpoint /v1/completions``
     - 调用补全接口
     - 合成随机 Token 不依赖聊天模板；接口不同不代表计算路径不同
   * - ``--dataset-name random``
     - 使用合成随机输入
     - 不下载语料、长度可控；但不代表真实文本的 Token 分布和重复度
   * - ``--random-range-ratio 0.0``
     - 长度不抖动，严格等于设定输入输出长度
     - 便于对照延迟和 Token 吞吐；验证真实分布时可改为非零比例
   * - ``--ignore-eos``
     - 不因模型输出结束符而提前停止
     - 保证每条请求都生成 128 个 Token；真实业务中模型可能提前结束
   * - ``--max-concurrency 32``
     - 客户端最多同时有 32 条在途请求
     - 在这种闭环模式下，它决定服务端看到的并发压力
   * - ``--num-warmups 5``
     - 正式计时前先发 5 条预热请求
     - 排掉首次编译、缓存分配等一次性开销
   * - ``--percentile-metrics`` 与 ``--metric-percentiles``
     - 为 TTFT、TPOT、ITL、E2EL 输出 P50、P95、P99
     - 同时保留中位数和尾延迟，避免只看平均值
   * - ``--goodput ttft:1000 tpot:50``
     - 只把 TTFT 不超过 1000 ms 且 TPOT 不超过 50 ms 的请求计为有效
     - 让吞吐量与体验约束绑定，过载时有效吞吐会先于总吞吐下降
   * - ``--save-result --result-dir``
     - 把本次结果保存为 JSON
     - 便于之后画曲线、做回归对比和复核异常

建议按下面的梯度跑三轮，而不是一上来就把并发拉满。每一轮都从干净的服务状态开始，或者
使用不同的随机种子，避免前缀缓存跨轮污染。

.. list-table:: 第一轮压力梯度
   :header-rows: 1

   * - 运行
     - 关键参数
     - 目的
   * - 单流基线
     - ``--max-concurrency 1 --num-prompts 50``
     - 在几乎无批处理竞争的情况下观察单条请求的 TTFT、TPOT 和 E2EL
   * - 目标并发
     - ``--max-concurrency 32 --num-prompts 200``
     - 作为主工作点，检查吞吐、延迟分布和有效吞吐是否满足预期
   * - 过载探测
     - ``--max-concurrency 128 --num-prompts 400``
     - 观察队列增长、KV 缓存压力、抢占和有效吞吐下降，找到服务开始劣化的拐点

在最大并发 128 的过载探测中，服务端 ``--max-num-seqs 64`` 会限制同时在跑的序列数，
多出来的请求会在服务端等待，这正是我们想观察的排队行为。不要把客户端并发数直接当成
模型实际并行执行的批大小。

读一份压测输出
--------------

``vllm bench serve`` 的输出分为吞吐、TTFT、TPOT、ITL 等几个区块。下面是 vLLM v0.35.0
文档中的一段在线压测输出示例：

.. code-block:: text

   ============ Serving Benchmark Result ============
   Successful requests:                     10
   Benchmark duration (s):                  5.78
   Total input tokens:                      1369
   Total generated tokens:                  2212
   Request throughput (req/s):              1.73
   Output token throughput (tok/s):         382.89
   Total token throughput (tok/s):          619.85
   ---------------Time to First Token----------------
   Mean TTFT (ms):                          71.54
   Median TTFT (ms):                        73.88
   P99 TTFT (ms):                           79.49
   -----Time per Output Token (excl. 1st token)------
   Mean TPOT (ms):                          7.91
   Median TPOT (ms):                        7.96
   P99 TPOT (ms):                           8.03
   ---------------Inter-token Latency----------------
   Mean ITL (ms):                           7.74
   Median ITL (ms):                         7.70
   P99 ITL (ms):                            8.39
   ==================================================

这段输出摘自 vLLM v0.35.0 文档的 ShareGPT 示例（10 条请求），文档未给出完整的 GPU 与
精度条件，因此它只用于说明字段格式和量级含义，不能当作本章其他实验的基线或选型依据。

读结果时先看三件事：

1. 成功率与请求数。``Successful requests`` 是否等于发起的请求数，失败请求会让平均值和
   吞吐失去意义；先排查超时、上下文超限、显存不足或接口错误。
2. 总吞吐与单请求延迟是否对应。固定 128 输出时，输出 Token 吞吐应接近完成的输出 Token
   总数除以压测时长。若数字对不上，先检查是否有请求提前结束或被截断。
3. 延迟分布的形状。中位数代表典型体验，P95 与 P99 代表尾延迟。如果均值远高于中位数，
   说明少数慢请求在拖尾，需要结合队列和 KV 缓存指标排查，而不是只盯着平均值。

指定 ``--goodput`` 后，输出还会给出满足 SLO 的有效吞吐；它总是小于等于总请求吞吐。
随着并发从 32 加到 128，总吞吐可能继续上升，但如果队列等待和 TPOT 超标，有效吞吐会
下降。这正是容量规划要以有效吞吐而不是峰值吞吐为目标的理由。

如果使用了有限请求到达率，结果中还会出现客户端排队时间以及包含客户端排队的端到端延迟；
这两项用来区分“服务端慢”和“客户端把请求压在自己手里”。需要进一步拆分服务端排队时，
可以在启动服务时加上 ``--enable-per-request-metrics``，在压测时加上 ``--save-detailed``，
详细结果中会保留每个请求的服务端排队时间与 TTFT，适合排查单条慢请求。

换一个引擎验证同样的指标
------------------------

SGLang v1.0.1 也提供在线压测工具 ``python3 -m sglang.bench_serving``。先按 :ref:`第 3 章 <chapter-03>` 的
方式启动服务，例如使用 ``sglang serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 30000``，
再在压测客户端执行：

.. code-block:: bash

   python3 -m sglang.bench_serving \
     --backend sglang \
     --host 127.0.0.1 \
     --port 30000 \
     --model Qwen/Qwen2.5-7B-Instruct \
     --dataset-name random \
     --num-prompts 200 \
     --random-input-len 1024 \
     --random-output-len 128 \
     --max-concurrency 32 \
     --warmup-requests 5 \
     --flush-cache

``--flush-cache`` 会在正式压测前请求服务端清空缓存，避免上一轮的基数树前缀缓存影响结果。
需要注意，两个工具的 ``random`` 数据集并不是同一种实现：vLLM 使用随机 Token 构造固定
长度输入，SGLang 的 ``random`` 会从语料长度分布中采样文本，默认的 EOS 忽略行为、流式
方式和统计口径也可能不同。因此不要把两条命令的输出直接相减得出“谁更快”，而应在相同
长度分布、相同接口和相同预热/清缓存策略下重新对齐实验。

TensorRT-LLM、TGI 和 llama.cpp 也各自提供基准工具或服务端统计接口，但入口参数和指标
定义并不统一。无论使用哪个工具，报告中都应记录实际命令与版本，并回到 TTFT、TPOT、
有效吞吐和尾延迟这几个可比较的概念上。

定位第一个瓶颈
==============

压测数字变差时，先不要急着改内核参数。按照“先确认负载和失败，再看排队，再看显存，
最后看计算”的顺序，通常能在几分钟内定位第一个瓶颈。

下图给出一次压测迭代的闭环：固定变量、预热、施加负载、判断是否满足 SLO，不满足时只改
一个变量再回到预热阶段。

.. mermaid::

   flowchart LR
       A[固定版本与负载] --> B[预热服务]
       B --> C[施加负载并采样]
       C --> D[检查失败、延迟与吞吐]
       D --> E{是否满足 SLO}
       E -- 否 --> F[用指标定位一个瓶颈]
       F --> B
       E -- 是 --> G[归档基线并提高一级压力]

观察 GPU 与引擎指标
-------------------

压测运行时，在另一个终端观察 GPU 与 vLLM 指标。先用 ``nvidia-smi`` 的监控模式看利用率、
显存和功耗：

.. code-block:: bash

   nvidia-smi dmon -s pucm -d 1

vLLM 在 ``/metrics`` 暴露 Prometheus 指标；压测期间可以反复查看下面几项：

.. code-block:: bash

   watch -n 1 "curl -s http://127.0.0.1:8000/metrics | \
     grep -E 'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions|prefix_cache_queries|prefix_cache_hits)'"

这些指标的名字来自 vLLM v0.35.0，升级版本后可能变化；在报告中同时写明版本，避免把指标
名称差异当成行为差异。常见的对应关系如下。

.. list-table:: 从指标判断第一个瓶颈
   :header-rows: 1

   * - 观察到的现象
     - 更可能的原因
     - 下一步验证
   * - ``num_requests_waiting`` 持续升高，``num_requests_running`` 接近
       ``--max-num-seqs``
     - 调度并发上限或计算能力不足
     - 提高最大并发序列数并逐步加压，看吞吐是否继续上升、GPU 利用率是否已接近饱和
   * - ``kv_cache_usage_perc`` 接近 100%，``num_preemptions`` 增长
     - KV 缓存容量不足
     - 降低 ``--max-model-len`` 或并发；缩短上下文；换更小模型、量化权重或增加 GPU
   * - GPU 利用率高、队列持续存在、KV 未满
     - 计算受限，可能是长 Prefill 或高 batch 下的算力瓶颈
     - 查看 Prefill 与 Decode 时间占比；增加前缀命中、启用 Chunked Prefill 或优化内核
   * - GPU 利用率高但 TPOT 偏高，实际并发不大
     - 显存带宽受限，Decode 每步搬运权重和 KV 的成本高
     - 增加批大小或并发以提高复用；对权重做量化；检查张量并行切分是否合理
   * - GPU 利用率低，运行与等待请求都很少，但延迟不低
     - 负载没打满服务，瓶颈在客户端、网络或有限请求率
     - 提高到达率或并发；检查压测客户端 CPU、代理缓冲与连接超时
   * - TTFT 高而 TPOT 正常
     - 排队或 Prefill 阶段慢
     - 对比客户端排队与服务端排队；检查输入长度、前缀缓存命中与 Chunked Prefill
   * - TTFT 正常而 TPOT 高
     - Decode 阶段慢，或长请求与其他请求争用 batch
     - 检查并发、KV 占用、批内序列长度差异；考虑量化、投机解码或张量并行
   * - 大量请求失败或超时
     - 稳定性问题，任何性能数字都暂不可信
     - 先排查 OOM、上下文超限、客户端超时和服务端异常日志

读取这些指标时有几个容易误判的地方：

- ``nvidia-smi`` 显示的 GPU 利用率是“有内核在运行的时间比例”，显存带宽受限时也可能接近
  100%。高利用率不等于算力用满，要结合 **Roofline 模型（Roofline Model）**、批大小和
  TPOT 判断。
- 显存占用接近上限不一定是坏事，KV 缓存本来就应该尽量利用空闲显存；真正需要警惕的是
  频繁回收、抢占和等待，而不是单纯的高占用。
- 前缀缓存查询数和命中数要结合负载看。互不相关的随机提示本来就不该有高命中率；用共享
  系统提示的负载测试时，命中率才有意义。
- 一次只改一个变量。同时调大并发、换内核、关掉前缀缓存，即使结果变好也不知道是哪一项
  起作用，更无法复现。

压测报告与容量估算
==================

把一次压测变成别人能复核的报告
------------------------------

下面的模板对应本章的主路径。表格中的“示例填写”只演示如何记录配置，不包含性能结果；
真正的结果来自你自己的 JSON 文件和日志。

.. list-table:: 一页压测报告模板
   :header-rows: 1

   * - 字段
     - 示例填写
     - 说明
   * - 实验目的
     - 评估单卡 7B 模型在 1K 输入、128 输出下的服务能力
     - 先说明要回答的问题，避免堆砌无关数字
   * - 日期与环境
     - 2026-12，Ubuntu，NVIDIA 驱动版本，Docker 版本
     - 记录驱动和操作系统，方便排查环境差异
   * - 硬件
     - 1 张 24 GB NVIDIA GPU，单卡，客户端同机
     - 写明 GPU 型号、数量和客户端位置
   * - 软件与模型
     - vLLM v0.35.0；``Qwen/Qwen2.5-7B-Instruct``，BF16，仓库 revision 或提交号
     - 固定版本和模型 revision，避免同名模型变化
   * - 服务端参数
     - ``--max-model-len 4096 --max-num-seqs 64``，前缀缓存默认开启
     - 连同启动命令一起归档
   * - 压测命令
     - 本章 ``vllm bench serve`` 命令，随机种子 1，预热 5 条
     - 直接粘贴实际执行的命令
   * - 负载摘要
     - 输入 1024、输出 128、200 条、并发 32、闭环
     - 到达模式、长度分布和并发定义
   * - 结果摘要
     - 成功/失败数；TTFT、TPOT、ITL、E2EL 的中位数与 P95/P99；输出吞吐；有效吞吐
     - 从 JSON 和终端输出中摘取，并链接原始文件
   * - 结论与限制
     - 是否满足 SLO；瓶颈初步判断；未覆盖的场景
     - 说明实验不能回答的问题，例如真实流量或长上下文

从压测到容量
------------

容量规划的核心不是“这台机器最多能跑多少 Token”，而是在满足 SLO 的前提下需要多少副本。
如果已经测得单副本在目标 SLO 下的有效吞吐为 :math:`G_{\mathrm{req}}` 请求每秒，业务峰值
到达率为 :math:`\lambda` 请求每秒，那么副本数的起点是：

.. math::

   N_{\mathrm{replica}} \ge \frac{\lambda}{G_{\mathrm{req}}}

实际部署还要乘上冗余系数，用来覆盖故障、滚动升级、流量突刺和监控延迟，具体取值取决于
业务对可用性的要求和扩缩容速度。比如假设某个副本在目标 SLO 下有效吞吐为 8 请求每秒，
而业务峰值为 40 请求每秒（仅为算术示意，不是实测数据），则至少需要 5 个副本，再按冗余
要求上浮。如果按峰值总吞吐选型而忽略 SLO，得到的副本数可能看起来更少，但高压下大量
请求超出 TTFT 或 TPOT 约束，真正被用户接受的请求反而更少。

估算时还要注意三个边界。第一，有效吞吐是在特定输入输出长度和到达模式下测得的，换成长
上下文或突发流量后需要重新测；第二，多卡 **张量并行（Tensor Parallelism）** 能增加
显存和算力，但每层集合通信会带来额外延迟，单卡吞吐不能简单乘以卡数；第三，压测覆盖的
是稳定状态，冷启动、模型更新和故障切换需要单独验证。

本章的基线可以直接作为后续章节的对照：读 :ref:`第 5 章 <chapter-05>` 时，你会看到 KV 缓存如何占用显存并影响
并发上限；读 Prefill 与 Decode 优化时，可以用同一套压测命令验证 TTFT、TPOT 和有效吞吐
的变化。

常见陷阱
========

- 拿不同到达模式的数字横比。闭环并发 32 与开环每秒 8 条请求衡量的是不同压力；
  比较两个引擎时必须用相同的到达模式、输入输出长度和预热策略。
- 没有预热就采样。模型加载完成后的前几条请求包含 CUDA Graph 捕获和缓存分配开销，
  会把 TTFT 和 TPOT 拉高；正式计时前先预热并丢弃预热样本。
- 忽略前缀缓存造成的重复命中。同一服务反复压测固定数据集，后面的轮次可能复用前一次的
  KV 缓存；对比配置时重启服务、换种子或关闭前缀缓存，并在报告中注明。
- 把 ``--ignore-eos`` 的固定输出长度当成真实业务。它适合做受控对照，但生产请求会因
  EOS 提前结束，输出长度分布更短且更不均匀；做容量估算时应换成真实输出长度分布。
- 忽略客户端排队。有限到达率配合较低的客户端并发上限，会让请求先排在客户端；看到
  延迟升高时应同时检查客户端排队时间与服务端队列指标。
- 只看平均延迟和单一吞吐数字。平均值会掩盖长尾，总吞吐会掩盖 SLO 失败；至少报告
  中位数、P95、P99、失败数和有效吞吐。
- 把 100% GPU 利用率等同于算力用满。Decode 阶段常受显存带宽限制，GPU 利用率很高
  并不代表计算单元饱和；要结合每步延迟、批大小和 Roofline 分析。
- 在服务端机器上同时跑重型压测客户端。客户端分词、日志和网络收发会与服务争抢 CPU
  与内存带宽；生产评估时把客户端放到独立机器，或至少监控客户端 CPU 是否打满。

延伸阅读
========

- vLLM v0.35.0 基准测试 CLI 文档：在线压测参数、指标定义与输出示例
  <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/benchmarking/cli.md>
- vLLM v0.35.0 快速开始：模型加载、``vllm serve`` 与对话请求
  <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/quickstart.md>
- vLLM v0.35.0 OpenAI 兼容服务接口说明
  <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/online_serving/openai_compatible_server.md>
- vLLM v0.35.0 生产指标：``/metrics`` 与各指标含义
  <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/metrics.md>
- vLLM v0.35.0 Docker 部署说明
  <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/deployment/docker.md>
- SGLang 在线压测指南：``bench_serving`` 的数据集、到达率与指标
  <https://docs.sglang.io/developer_guide/bench_serving.html>
- SGLang 快速开始：安装、启动服务与验证请求
  <https://docs.sglang.io/docs/get-started/quickstart>
- DistServe 论文（OSDI 2024）：有效吞吐与延迟约束下的服务配置
  <https://arxiv.org/abs/2401.09670>

本章小结
========

- 先固定模型、精度、引擎版本和服务端参数，再启动服务并记录启动日志中的 KV 缓存容量，
  这是所有性能实验的前提。
- 用 ``/v1/models`` 与 ``/v1/chat/completions`` 验证功能；只有流式响应才能把 TTFT 与
  后续 Decode 时间分开。
- 压测要固定输入输出长度、数据集、输出约束、预热与到达模式。闭环适合看并发曲线，开环
  更适合观察排队和真实到达过程。
- 报告延迟时同时给出中位数、P95、P99 与失败数，报告吞吐时区分总吞吐、Token 吞吐和满足
  SLO 的有效吞吐。
- 定位瓶颈时先看排队与失败，再看 KV 缓存占用与抢占，最后结合 GPU 利用率和延迟拆分判断
  计算或显存带宽限制；每次只改一个变量。
- 把每次实验的条件、命令和 JSON 结果一起归档，后续章节的优化才有可比较的基线。

下一章进入 Transformer 推理的内部机制，从注意力计算与 **KV 缓存（KV Cache）** 开始，解释
本章看到的显存容量、并发上限和 TPOT 为什么由这些因素决定，参见
:ref:`第 5 章 <chapter-05>`。
