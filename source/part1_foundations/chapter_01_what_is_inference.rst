.. _chapter-01:

==========================================
第 1 章 大模型推理概述
==========================================

本章概述
========

当用户在聊天窗口中输入问题并按下回车，他感知到的是“多久开始出字”和“出字是否流畅”；
而系统内部发生的是分词、排队、**Prefill**、**Decode**、流式返回与缓存回收。
不同阶段消耗的硬件资源并不相同，优化目标也彼此冲突。本章从一次请求的生命周期出发，
介绍两个阶段的负载差异，定义 **首字延迟（Time to First Token, TTFT）**、
**每输出 Token 延迟（Time Per Output Token, TPOT）** 等核心指标，并用公开论文和硬件参数
说明真实推理系统为什么需要 **连续批处理（Continuous Batching）**、
**分页注意力（PagedAttention）** 与 **Prefill-Decode 分离（Prefill-Decode Disaggregation）**。

读完本章，读者应能为一套推理服务写出清晰的指标口径，并对“下一步该优化什么”给出有依据
的判断，而不是停留在“换一个更快的框架”这样的直觉上。

学习目标
========

- 描述一次自回归推理请求的完整生命周期，区分 Prefill 与 Decode 阶段的负载特征。
- 掌握首字延迟、每输出 Token 延迟、端到端延迟、吞吐量与有效吞吐量的定义和换算关系。
- 能够用显存、带宽与算术强度做基础估算，判断瓶颈在算力、显存带宽还是显存容量。
- 理解连续批处理、分页注意力、Chunked Prefill 与 Prefill-Decode 分离各自解决什么问题，以及代价是什么。
- 针对交互式、离线批处理等不同场景，选择合适的优化目标与指标口径。

从一次请求说起
==============

先不考虑复杂的并行与调度。假设客户端向推理服务发送了一个启用流式输出的请求，包含一段
提示词、最大输出长度和采样参数。下图展示了一次请求从进入系统到返回完整响应的主要步骤：

.. mermaid::

   sequenceDiagram
       participant C as 客户端
       participant GW as API 网关
       participant T as 分词器
       participant S as 调度器
       participant GPU as GPU 推理引擎
       participant KV as KV 缓存

       C->>GW: 发送 prompt（max_tokens、stream=true）
       GW->>T: 鉴权、限流后转发
       T->>T: 文本转换为 token IDs
       T->>S: 提交请求，输入长度为 L
       S->>S: 排队，等待显存与执行批次
       S->>GPU: 调度 Prefill
       GPU->>KV: 写入全部输入 token 的 K/V
       GPU->>GPU: 并行处理 L 个 token，采样第 1 个输出 token
       GPU-->>C: 流式返回首 token（TTFT 在此刻被观测）
       loop Decode 直到遇到 EOS 或达到 max_tokens
           S->>GPU: 调度下一迭代步
           GPU->>KV: 读取历史 K/V，追加新 token 的 K/V
           GPU->>GPU: 计算并采样下一个 token
           GPU-->>C: 流式返回 token（相邻 token 间隔为 ITL 或 TPOT）
       end
       GPU->>KV: 释放请求占用的缓存块
       GPU-->>C: 结束响应

这张图里有两个容易混淆的地方。

第一，**首字延迟** 并不等于 Prefill 的计算时间。它从请求提交开始计时，包含网关与网络开销、
分词、排队等待、Prefill 计算以及首 token 的传输。系统过载时，排队时间可能远大于计算时间；
输入很长而 GPU 很快时，Prefill 才是主要部分。

第二，**Decode** 阶段返回的是一个个 token，用户感知到的“出字速度”由相邻 token 的时间间隔
决定，而不是由整个响应的总时长单独决定。一个总耗时 10 秒但每 20 毫秒就稳定输出一个 token
的响应，与一个前 9 秒没有输出、最后 1 秒一次性吐出全部内容的响应，体感完全不同。

下表把一次请求拆成几个阶段，标出每个阶段主要消耗的资源和直接影响的指标：

.. list-table:: 请求生命周期中的主要阶段
   :header-rows: 1

   * - 阶段
     - 系统在做什么
     - 主要资源
     - 直接影响的指标
   * - 接入与分词
     - 鉴权、限流、文本转 token IDs
     - CPU、网络
     - 首字延迟
   * - 排队与调度
     - 等待显存空间与 GPU 执行机会
     - 显存容量、调度策略
     - 首字延迟、尾延迟
   * - Prefill
     - 并行处理输入 token，写入 KV 缓存
     - 算力、显存带宽
     - 首字延迟
   * - Decode
     - 每步生成一个 token，读取历史 KV
     - 显存带宽、算力
     - 每输出 Token 延迟
   * - 后处理与传输
     - detokenize、流式发送、计费与日志
     - CPU、网络
     - 端到端延迟、吞吐量

.. note::

   不同推理框架对“首 token”的统计位置略有差异：有的在模型采样出 token 时打点，有的在
   网络层发出第一个响应字节时打点。上报指标时应固定打点位置，并在对比不同工具时核对
   口径，否则几十毫秒的网络与序列化开销就可能被误读为优化收益。

Prefill 与 Decode：两种不同的负载
=================================

从图上看，Prefill 和 Decode 只是两个先后执行的阶段；从硬件角度看，它们是两种性质完全不同的
计算负载。很多优化手段之所以有效，正是因为针对了其中某一种负载的瓶颈。

两种阶段的负载差异
------------------

Prefill 一次处理长度为 :math:`L` 的全部输入 token。线性层接收的是一个 :math:`L \times d`
的矩阵，权重矩阵与它做矩阵乘矩阵运算，所有输入 token 可以并行计算；同时，每一层的注意力
会计算输入内部的注意力关系，并把所有输入 token 的 K、V 写入 **KV 缓存（KV Cache）**。
Prefill 结束时，模型得到第一个输出 token 的 logits，采样后即可流式返回首 token。

Decode 则不同。每个迭代步里，每条请求只新增一个 token，线性层更像矩阵乘向量：权重需要为
这一个 token（在批处理中则是若干条请求的若干 token）读取一次。模型必须读取历史 KV 缓存，
计算当前 token 对全部历史位置的注意力，再追加当前 token 的 K、V。输出长度越长，Decode 步数
越多，KV 缓存的读取量也越大。

.. list-table:: Prefill 与 Decode 的对比
   :header-rows: 1

   * - 维度
     - Prefill
     - Decode
   * - 一次处理的对象
     - 长度为 L 的整段输入
     - 每条请求当前步的 1 个 token
   * - 典型矩阵形态
     - 矩阵乘矩阵
     - 矩阵乘向量，批处理时为小矩阵乘矩阵
   * - 主要瓶颈
     - 长输入时偏向算力；短输入时也受权重读取影响
     - 小批次时受显存带宽限制
   * - 关键显存操作
     - 读取权重，写入 KV 缓存
     - 读取权重与历史 KV，追加新 K/V
   * - 产生的输出
     - 首 token 的 logits 与完整输入 KV
     - 下一个 token 的 logits
   * - 直接影响的指标
     - 首字延迟
     - 每输出 Token 延迟
   * - 常见优化方向
     - 注意力算子、前缀缓存、Chunked Prefill
     - 连续批处理、分页注意力、投机解码、量化

算一笔账：显存、带宽与算力
--------------------------

为了理解瓶颈为什么不同，可以做一个数量级估算。记模型参数量为 :math:`N`，输入长度为
:math:`L`。只看线性层权重的主要乘加运算，Prefill 与单步 Decode 的浮点运算量近似为：

.. math::

   \mathrm{FLOPs}_{\text{prefill}} \approx 2 N L, \qquad
   \mathrm{FLOPs}_{\text{decode}} \approx 2 N

其中每个参数做一次乘加计为 2 次浮点运算，忽略了注意力随长度平方增长的部分、激活函数与
归一化等开销。对于大模型，这个近似足以解释数量级差异。

再假设权重以 :math:`b` 字节存储（FP16 或 BF16 时为 2 字节），并且每个权重在一步中只从
显存读取一次，那么 **算术强度（Arithmetic Intensity）** 表示“每读取 1 字节数据做多少次
浮点运算”，近似为：

.. math::

   I_{\text{prefill}} \approx \frac{2 N L}{N b} = \frac{2L}{b}, \qquad
   I_{\text{decode}} \approx \frac{2 N}{N b} = \frac{2}{b}

当 :math:`b = 2` 时，Prefill 的算术强度约为 :math:`L` FLOP/byte，而单请求单步 Decode 只有约
1 FLOP/byte。GPU 的峰值算力与 **显存带宽（Memory Bandwidth）** 的比值给出了屋顶线模型的
拐点：

.. math::

   I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}

以 NVIDIA 公开规格为例，H100 SXM 80GB 的 BF16 稠密算力约为 989 TFLOPS，显存带宽为
3.35 TB/s，拐点约为 295 FLOP/byte；A100 SXM 80GB 的 BF16 稠密算力约为 312 TFLOPS，
显存带宽约为 2.0 TB/s，拐点约为 156 FLOP/byte。当输入长度达到 1000 时，Prefill 的算术
强度约为 1000 FLOP/byte，远高于两张卡的拐点，属于算力受限；而单请求单步 Decode 的算术强度
只有约 1 FLOP/byte，远远低于拐点，即使 GPU 算力很强，也会因为等权重而从显存搬不过来而
饿着。换句话说，Decode 的瓶颈往往不是“算得不够快”，而是“搬得不够快”。

.. list-table:: 两个阶段的算术强度与硬件拐点对比
   :header-rows: 1

   * - 指标
     - Prefill（L = 1000）
     - Decode（单请求单步）
   * - 近似算术强度
     - 约 1000 FLOP/byte
     - 约 1 FLOP/byte
   * - H100 SXM 拐点
     - 约 295 FLOP/byte
     - 约 295 FLOP/byte
   * - A100 SXM 80GB 拐点
     - 约 156 FLOP/byte
     - 约 156 FLOP/byte
   * - 典型瓶颈
     - 算力
     - 显存带宽

.. note::

   批处理会改变这个账本。若一个 Decode 批次同时包含 :math:`B` 条请求，权重读一次可以服务
   :math:`B` 个 token，Decode 的算术强度大致随 :math:`B` 增长；当批次足够大时，Decode 也可能
   转向算力受限。这正是批处理能显著提升吞吐的原因，但单条请求的延迟并不一定随之下降。

接下来用具体模型把显存账本算出来。Llama 3 8B 有 32 层、8 个 KV 头、每个注意力头维度为
128，权重以 FP16 存储时约占 16 GB。采用分组查询注意力（GQA）后，每个 token 的 KV 缓存
大小为：

.. math::

   M_{\text{KV/token}} = 2 \times n_{\mathrm{layer}} \times n_{\mathrm{kvhead}}
   \times d_{\mathrm{head}} \times b

代入上述参数与 :math:`b = 2`：

.. math::

   M_{\text{KV/token}} = 2 \times 32 \times 8 \times 128 \times 2
   = 131072\ \text{bytes} = 128\ \text{KiB}

一条 4096 token 的序列需要 512 MiB 的 KV 缓存；32 条这样的序列同时在线，需要 16 GiB。
作为对比，8B 参数的 FP16 权重约 16 GB（十进制约 14.9 GiB），也就是说，高并发长上下文
场景中 KV 缓存已经与模型权重处于同一量级。如果模型不使用 GQA 而是 32 个 KV 头，单 token
的 KV 缓存会增大到 512 KiB，32 条 4096 token 序列需要 64 GiB，还没算权重就接近单卡容量
极限。这个例子说明，KV 缓存的结构与显存管理不是“实现细节”，而是决定并发上限的核心约束。

.. list-table:: 8B 模型 FP16 推理的理论估算（理想上界）
   :header-rows: 1

   * - 项目
     - 计算方式
     - H100 SXM 80GB
     - A100 SXM 80GB
   * - 权重显存
     - 8B 参数 × 2 字节
     - 约 16 GB
     - 约 16 GB
   * - 单流 Decode 速度上界
     - 显存带宽 ÷ 16 GB，忽略 KV 读取与开销
     - 约 209 tokens/s
     - 约 125 tokens/s
   * - 1000 token Prefill 时间
     - 2 × 8B × 1000 ÷ 稠密 BF16 峰值
     - 约 16 ms
     - 约 51 ms

表中的数字都是理论上界：没有计入 KV 缓存读取、注意力计算、kernel 启动开销、显存延迟、
张量核心利用率不足以及实际可持续带宽低于标称值等因素，因此不能直接当作实测性能承诺。
它们的价值在于帮助判断方向：单流 Decode 的上界由显存带宽和权重体积决定，想提高单用户生成
速度，就要减少每步必须搬运的数据，或者减少目标模型前向的次数；想提高整体吞吐，则要让
每次权重读取服务更多 token，并控制批处理带来的延迟与显存开销。

下面这段脚本只用 Python 标准库，可以直接复算上面的数量级：

.. code-block:: python
   :caption: 8B 模型推理账本速算

   N = 8e9               # 参数量
   weight_bytes = 2      # FP16/BF16 每个参数 2 字节
   layers = 32           # Transformer 层数
   kv_heads = 8          # KV 头数（GQA）
   head_dim = 128        # 每个头的维度
   seq_len = 4096
   input_len = 1000

   weight_gb = N * weight_bytes / 1e9
   print(f"权重显存（FP16）: {weight_gb:.2f} GB")

   for name, bandwidth_tbs in [("H100 SXM", 3.35), ("A100 SXM", 2.0)]:
       tps = bandwidth_tbs * 1e12 / (N * weight_bytes)
       print(f"{name} 单流 Decode 理想上界: {tps:.1f} tokens/s")

   kv_per_token = 2 * layers * kv_heads * head_dim * weight_bytes
   kv_seq = kv_per_token * seq_len
   print(f"每 token KV 缓存: {kv_per_token / 1024:.1f} KiB")
   print(f"{seq_len} token 序列 KV 缓存: {kv_seq / 1024**2:.1f} MiB")

   flops = 2 * N * input_len
   for name, peak_tflops in [("H100 SXM", 989), ("A100 SXM", 312)]:
       ms = flops / (peak_tflops * 1e12) * 1000
       print(f"{name} {input_len} token Prefill 理想时间: {ms:.2f} ms")

预期输出为：

.. code-block:: text

   权重显存（FP16）: 16.00 GB
   H100 SXM 单流 Decode 理想上界: 209.4 tokens/s
   A100 SXM 单流 Decode 理想上界: 125.0 tokens/s
   每 token KV 缓存: 128.0 KiB
   4096 token 序列 KV 缓存: 512.0 MiB
   H100 SXM 1000 token Prefill 理想时间: 16.18 ms
   A100 SXM 1000 token Prefill 理想时间: 51.28 ms

性能指标：把体感翻译成数字
==========================

明确了请求的阶段划分，还需要一套稳定的语言来描述性能。下面这些指标在论文、框架文档与
压测工具中反复出现，但它们的定义和口径并不完全一致，使用时必须写清楚。

首字延迟：用户第一次看到输出的时间
----------------------------------

**首字延迟（Time to First Token, TTFT）** 指从请求提交到收到第一个输出 token 的时间。
按照 NVIDIA NIM 基准测试文档的定义，它包含请求排队、Prefill 计算以及网络传输等部分。
因此，首字延迟是一个端到端的用户指标，而不是单纯的 GPU 计算时间。

对于非流式接口，客户端在完整响应返回前看不到任何 token，此时仍然可以在服务内部对首 token
采样或发送时刻打点，用来观测 TTFT。交互式应用通常最关心首字延迟，因为它决定了用户按下
发送后要等多久才能看到“系统开始回应”。

每输出 Token 延迟：出字是否流畅
--------------------------------

**每输出 Token 延迟（Time Per Output Token, TPOT）** 又称平均输出 token 间隔，衡量 Decode
阶段平均每生成一个 token 需要多久。它与业界常说的 Inter-Token Latency（ITL）密切相关。
NVIDIA NIM 基准测试文档给出的关系是：

.. math::

   \mathrm{ITL} = \frac{\mathrm{E2E} - \mathrm{TTFT}}{N_{\text{out}} - 1}

其中 :math:`N_{\text{out}}` 是输出 token 总数。注意分母是 :math:`N_{\text{out}} - 1`：
第一个 token 的等待时间已经计入 TTFT，TPOT/ITL 描述的是后续 token 之间的间隔。当
:math:`N_{\text{out}} = 1` 时，分母为零，此时 TPOT 没有定义，工程上通常记为 0 或空值。

TPOT 决定流式输出的“流畅度”。当 TPOT 为 20 毫秒时，用户看到的大致是每秒 50 个 token
的输出速度；当 TPOT 抖动到 200 毫秒时，即使平均速度不差，也会出现明显卡顿。因此除了
平均值，还应观察 P90、P99 等分位数，或者直接基于每个 token 的间隔统计尾延迟。

端到端延迟：整次请求花了多久
----------------------------

**端到端延迟（End-to-End Latency）** 指从请求提交到收到最后一个输出 token 的总时间。
若每个 Decode 步的间隔近似相同，则有：

.. math::

   \mathrm{E2E} = \mathrm{TTFT} + \sum_{i=2}^{N_{\text{out}}} \mathrm{ITL}_i
   \approx \mathrm{TTFT} + (N_{\text{out}} - 1) \times \mathrm{TPOT}

这个公式说明，优化 E2E 可以从三处入手：降低首字延迟、降低每个 Decode 步的耗时、减少输出
token 数。前两者是推理系统的工作，第三者往往涉及提示词设计、最大输出长度限制与模型
行为，需要结合业务判断。

吞吐量：单位时间能产出多少
--------------------------

**吞吐量（Throughput）** 衡量系统在单位时间内完成的工作量。常见口径有三类：

- 输出 token 吞吐量：每秒生成的输出 token 总数，单位 tokens/s。
- 总 token 吞吐量：输入 token 与输出 token 之和除以时间，常用于评估 Prefill 占比较高的场景。
- 请求吞吐量：每秒完成的请求数，单位 requests/s，也称请求速率。

报告吞吐量时必须说明统计的是输入、输出还是两者之和，以及统计窗口从哪里开始、到哪里
结束。对于单条请求，其平均输出速率为：

.. math::

   R_{\text{user}} = \frac{N_{\text{out}}}{\mathrm{E2E}}
   = \frac{N_{\text{out}}}{\mathrm{TTFT} + (N_{\text{out}} - 1) \times \mathrm{TPOT}}

当输出很长、TTFT 占比很小时，单请求速率逐渐逼近 :math:`1 / \mathrm{TPOT}`。这也解释了
一个常见现象：提高并发可以显著增加系统总吞吐量，但单条用户看到的生成速度可能下降，
因为 GPU 要在更多请求之间共享算力与带宽。

有效吞吐量：在延迟约束下达成的吞吐
----------------------------------

只看原始吞吐量容易得出错误结论：把批次无限做大，GPU 利用率会上升，每秒处理的 token
变多，但请求的排队时间和延迟可能已经突破业务底线。因此需要使用 **有效吞吐量**
（Goodput）这一指标。

DistServe 论文（OSDI 2024）把有效吞吐量定义为：在满足服务等级目标（Service Level
Objective，SLO）达标率要求的前提下，每张 GPU 能承载的最大请求速率。举例来说，若约束
是“至少 90% 的请求满足 TTFT ≤ 500 ms 且 TPOT ≤ 50 ms”，那么只有在满足该达标率时
统计出的请求速率才算有效吞吐量。它把“快”与“够用”结合起来，特别适合容量规划与方案
对比。

与有效吞吐量配套的还有分位数。平均值会被少数极快或极慢的请求掩盖，而线上超时、重试与
用户投诉通常来自尾部。常用的观测方式是分别统计 TTFT、TPOT 与端到端延迟的 P50、P90、
P99，并明确每个分位数对应的达标阈值。

.. note::

   不同压测工具的统计口径可能不同。以 NVIDIA 的基准测试文档为例，GenAI-Perf 在统计
   ITL 时不计入 TTFT，而 LLMPerf 的统计口径包含 TTFT；在系统吞吐的统计窗口上，
   GenAI-Perf 从首个请求发出计到最后一个响应结束，LLMPerf 则覆盖整个压测起止时间。
   单并发短请求下，固定开销会放大这些差异。因此对比结果时，应同时报告工具名称、版本、
   统计窗口、预热方式与输入输出长度设置。

算例：把指标串起来
------------------

假设某次请求输入 1024 个 token、输出 200 个 token，观测到 TTFT 为 300 毫秒、TPOT
为 25 毫秒，那么：

.. math::

   \mathrm{E2E} &= 300 + (200 - 1) \times 25 = 5275\ \text{ms} \approx 5.28\ \text{s} \\
   R_{\text{user}} &= \frac{200}{5.275} \approx 37.9\ \text{tokens/s}

如果系统稳定维持 32 条在途请求，且每条请求的平均服务时间都是 5.275 秒，根据利特尔法则
（Little's Law）可以写出 :math:`L = \lambda W`，其中 :math:`L` 为在途请求数、
:math:`\lambda` 为请求到达速率、:math:`W` 为平均停留时间，于是可以估算：

.. math::

   \lambda = \frac{L}{W} = \frac{32}{5.275\ \text{s}} \approx 6.1\ \text{requests/s}

对应的输出 token 吞吐量约为 :math:`6.1 \times 200 \approx 1213` tokens/s。这只是一个
理想化的稳态估算：它假设 32 条请求始终在途、服务时间相同且忽略调度开销。实际系统的
请求长度分布、并发波动与尾延迟都会让结果偏离这个数字，但它提供了一个快速检查容量假设
是否自洽的方法。

.. list-table:: 核心指标速查
   :header-rows: 1

   * - 指标
     - 回答的问题
     - 常见单位或口径
     - 典型场景
   * - 首字延迟 TTFT
     - 用户多久看到第一个字
     - ms，常看 P50/P90/P99
     - 交互式问答、搜索摘要
   * - 每输出 Token 延迟 TPOT
     - 生成过程是否流畅
     - ms/token，不含首 token
     - 流式聊天、代码补全
   * - 端到端延迟 E2E
     - 整次请求多久完成
     - ms 或 s
     - 离线任务、事务型接口
   * - 吞吐量
     - 单位时间产出多少
     - tokens/s 或 requests/s
     - 容量规划、成本评估
   * - 有效吞吐量
     - 达标前提下能承载多少
     - requests/s/GPU，附带 SLO 与达标率
     - 方案对比、集群规划

真实系统为什么这样设计
======================

如果每个请求都单独执行，GPU 的大量算力会被浪费；如果简单地把请求攒成一批，短请求又要
等待长请求结束。现代推理系统的许多关键设计，都是围绕“如何在延迟约束下提高有效吞吐量”
展开的。

批处理与迭代级调度
------------------

最直接的想法是 **批处理（Batching）**：把多个请求组成一批一起计算，让一次权重读取服务
更多 token，从而提升吞吐量。静态批处理会等待一批请求全部完成后再接收下一批，问题在于
同一批里的请求输出长度可能差异很大：一个只需要 10 个 token 的请求，可能被一个需要 1000
个 token 的请求拖住，GPU 在短请求结束后也会出现空转。

Orca 系统（OSDI 2022）提出了 **迭代级调度（Iteration-Level Scheduling）** 与选择性
批处理。调度器不再以“整个请求”为粒度，而是以每个 Decode 迭代步为粒度：已经结束的序列在
下一步退出批次，新到达的请求可以在下一步加入；对于不同长度的注意力计算，选择性批处理
把需要一起执行的算子合并，其余部分分别处理。论文报告，在 GPT-3 175B 模型上，相同延迟
水平下 Orca 相比 NVIDIA FasterTransformer 的吞吐提升了 36.9 倍。今天推理引擎普遍提供
的 **连续批处理**，正是这一思想的工程化延续。

.. seealso::

   Orca 的论文与实现细节参见 `Orca: A Distributed Serving System for Transformer-Based Generative Models <https://www.usenix.org/system/files/osdi22-yu.pdf>`_ （OSDI 2022）。
   :ref:`第 6 章 <chapter-06>` 会结合调度器实现继续讨论迭代级调度与连续批处理。

分页注意力与 KV 缓存管理
------------------------

连续批处理让更多请求可以同时驻留在 GPU 中，但每个请求都要占一块 KV 缓存，显存管理随即
成为瓶颈。vLLM 团队在 SOSP 2023 的 PagedAttention 论文中分析了当时的推理系统：KV 缓存
显存中只有 20.4% 至 38.2% 真正用于存放 token 的 K/V 状态，其余空间消耗在预留最大长度的
内部碎片、分配器造成的外部碎片，以及并行采样等场景中重复保存的相同前缀上。

**分页注意力（PagedAttention）** 借鉴操作系统的虚拟内存分页思想，把 KV 缓存切分成固定
大小的块，用块表把逻辑上的 token 位置映射到不一定连续的物理块。这样一来，请求只需在生成
过程中按需申请块，碎片显著减少；多个请求共享相同前缀时还可以通过块引用计数实现共享，
在需要修改时再写时复制。论文报告，在相同延迟下，vLLM 相比 FasterTransformer 与 Orca
可实现 2 至 4 倍的吞吐提升，序列越长、模型越大、Decode 算法越复杂，收益越明显。

.. note::

   分页注意力解决的是“显存怎么装得更满、更灵活”的问题，而不是减少模型本身的 KV 计算量。
   它也需要额外的块表管理、间接寻址与内核实现支持。:ref:`第 5 章 <chapter-05>` 会推导 KV 缓存大小，:ref:`第 7 章 <chapter-07>`
   与 :ref:`第 12 章 <chapter-12>` 会分别讨论注意力算子和前缀复用的进一步优化。

Chunked Prefill：让长输入不阻塞短输出
-------------------------------------

即使采用连续批处理，Prefill 和 Decode 放在同一个迭代批次里仍会相互影响。一条输入长度为 4096
的请求进入 Prefill 时，可能在一个迭代步里占用大量计算资源；同批次中原本只需计算一个 token
的 Decode 请求，不得不等待这个长 Prefill 完成，表现为 TPOT 突然出现尖峰。

**Chunked Prefill** 把长输入拆成若干块，分多个迭代步完成，并在每个调度步
中把 Prefill 块与 Decode token 混合编排。这样可以把单步的计算量控制在预算内，减少 Decode 请求的
尾延迟波动，同时让 GPU 在 Prefill 与 Decode 之间保持较高的利用率。代价是长输入的 Prefill 需要
更多步骤才能完成，可能拉长该请求的首字延迟；块大小与调度优先级因此成为调节 TTFT 与
TPOT 的旋钮，需要根据业务 SLO 选择，而不是固定一个“最优值”。

Prefill-Decode 分离
-------------------

Prefill 偏算力、Decode 偏显存带宽，把两种负载放在同一组 GPU 上，会带来资源争用与调度冲突。
**Prefill-Decode 分离** 把两个阶段部署到不同的 GPU 池：Prefill 实例专注于并行处理输入，Decode
实例专注于逐 token 生成；两者可以采用不同的并行策略、不同的模型切分与扩缩容比例，中间
通过高速网络传输 KV 缓存。

DistServe 论文（OSDI 2024）给出了一个具体例子：在 13B 模型、单张 A100、输入 512 token、
输出 64 token 的设置下，共置部署在 P90 TTFT 与 TPOT 约束下的有效吞吐量约为 1.6 rps；
将 Prefill 与 Decode 分离后，2 张 Prefill GPU 加 1 张 Decode GPU 的组合可达到约 10 rps，折合每张
GPU 约 3.3 rps，约为共置方案的 2.1 倍。分离的代价是 KV 缓存需要跨节点传输，部署与运维
复杂度上升；当请求很短、KV 传输开销占比高，或者两类负载比例难以预测时，收益可能缩小。

.. list-table:: 四类系统机制解决的问题
   :header-rows: 1

   * - 机制
     - 主要解决的问题
     - 直接改善
     - 主要代价
   * - 连续批处理
     - 静态批处理等待与 GPU 空转
     - 吞吐、尾延迟、利用率
     - 调度复杂度、显存竞争
   * - 分页注意力
     - KV 缓存碎片与重复存储
     - 显存利用率、并发能力
     - 块表管理与间接寻址开销
   * - Chunked Prefill
     - 长 Prefill 阻塞 Decode
     - TPOT 稳定性、混合负载利用率
     - 可能拉长 TTFT，增加调参成本
   * - Prefill-Decode 分离
     - 两类负载资源争用
     - 有效吞吐量、独立扩缩容
     - KV 传输、部署复杂度

优化的取舍：没有免费的午餐
==========================

推理优化不是把每个开关都打开。延迟、吞吐、显存、质量与成本相互牵制，任何一项优化都
会改变至少另一项约束。下面是一些常见的取舍：

- 增大批次或并发可以提高吞吐量，但会增加排队时间、显存压力与单条请求的延迟。
- Chunked Prefill 可以稳定 TPOT，却可能让长输入的 TTFT 变长，块太小还会增加调度与 kernel
  启动开销。
- 量化可以降低权重与 KV 缓存的显存占用和带宽需求，但会改变数值结果，需要针对目标任务
  评估质量与鲁棒性。
- **投机解码（Speculative Decoding）** 让小模型先草拟若干候选 token，再由目标模型并行
  验证；候选接受率高时可以降低 TPOT，但在高并发下会与正常请求争抢算力，接受率低时反而
  可能变慢。
- Prefill-Decode 分离能在严格 SLO 下提升有效吞吐量，却把问题从单机调度扩展成了跨节点数据
  传输与容量配比问题。
- 多卡并行可以装下更大的模型、降低单步时间，但会引入通信开销；并行度越高，单卡效率
  未必线性提升。

因此，优化之前应先明确业务目标与工作负载：

.. list-table:: 不同场景的优化优先级
   :header-rows: 1

   * - 场景
     - 首要目标
     - 次要约束
     - 优先关注的方向
   * - 实时聊天
     - TTFT 与 TPOT 的分位数
     - 单请求成本、稳定性
     - 调度策略、前缀缓存、注意力算子、投机解码
   * - 长文摘要与离线批处理
     - 吞吐量与有效吞吐量
     - 端到端完成时间
     - 大批次、Chunked Prefill、量化、并行
   * - 检索增强与长上下文
     - 长输入下的 TTFT 与 KV 显存
     - TPOT、上下文长度
     - 前缀复用、分页管理、长上下文注意力、KV 量化
   * - 高并发 API 服务
     - SLO 下的有效吞吐量与尾延迟
     - 成本与弹性
     - 准入控制、扩缩容、负载均衡、Prefill-Decode 分离

一个可操作的流程是：

1. 定义 SLO：明确 TTFT、TPOT、端到端延迟的分位数阈值，以及质量与成本底线。
2. 建立基线：固定硬件、模型、精度、框架版本、压测工具与输入输出长度分布，记录完整条件。
3. 定位开销：拆出排队、Prefill、Decode 与网络时间，观察 GPU 利用率、显存占用、KV 缓存使用率
   与批次形态，判断是算力、带宽、显存容量还是调度问题。
4. 单变量改动：一次只改变一个机制或参数，用同一套压测与口径重新测量，避免多个改动互相
   掩盖。
5. 检查护栏：除了目标指标，还要确认质量评测、P99 尾延迟、显存水位与故障恢复没有退化。

:ref:`第 15 章 <chapter-15>` 会把这条流程展开为完整的性能剖析方法；本章只需要记住一个原则：没有测量与
瓶颈判断的“优化”，很容易只是把开销从一个阶段搬到另一个阶段。

常见陷阱
========

- 只看平均延迟与平均 TPOT，忽略 P90、P99 尾延迟以及超时、重试请求。
- 把首字延迟等同于 Prefill 计算时间，忽略排队、分词、网络与序列化开销。
- 对比不同工具的压测结果，却没有核对 TTFT、ITL、吞吐量的统计口径与统计窗口。
- 用固定输入输出长度推断线上容量，忽略真实请求的长度分布和长尾。
- 把提高并发等同于提高吞吐，不检查 SLO 达标率与有效吞吐量。
- 只关注 GPU 算子，忽略调度排队、KV 缓存碎片与显存容量上限。
- 混淆 Prefill 与 Decode 的瓶颈，用算力优化手段处理显存带宽受限的单流 Decode。
- 报告性能数字时缺少硬件、模型、精度、并发、长度与工具版本，导致结果无法复现。

延伸阅读
========

- `Orca: A Distributed Serving System for Transformer-Based Generative Models <https://www.usenix.org/system/files/osdi22-yu.pdf>`_ （OSDI 2022）：迭代级调度与选择性批处理的经典论文。
- `Efficient Memory Management for Large Language Model Serving with PagedAttention <https://arxiv.org/abs/2309.06180>`_ （SOSP 2023）：vLLM 的 KV 缓存分页管理与实测分析。
- `DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving <https://arxiv.org/abs/2401.09670>`_ （OSDI 2024）：Prefill-Decode 分离与有效吞吐量定义。
- `NVIDIA NIM LLM Benchmarking Metrics <https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/metrics.md>`_：TTFT、ITL、TPOT 与吞吐指标的官方定义及工具口径差异。
- `NVIDIA H100 Tensor Core GPU <https://www.nvidia.com/en-us/data-center/h100/>`_ 与 `NVIDIA A100 Tensor Core GPU <https://www.nvidia.com/en-us/data-center/a100/>`_：显存带宽与峰值算力规格。
- `Meta Llama 3 8B 模型卡 <https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md>`_：本章估算使用的层数、KV 头数与注意力维度参数。

本章小结
========

- 一次推理请求经过分词、排队、Prefill、Decode 与流式返回等阶段。首字延迟包含排队、Prefill 与
  网络传输；每输出 Token 延迟描述首个 token 之后相邻 token 的间隔；端到端延迟近似为
  TTFT 加上 :math:`N_{\text{out}} - 1` 个 TPOT。
- Prefill 并行处理全部输入 token，长输入时偏向算力受限；Decode 逐 token 生成，小批次时受显存
  带宽限制。算术强度、显存带宽与模型权重体积可以帮助快速判断瓶颈方向。
- KV 缓存随上下文长度与并发数线性增长，可能达到与模型权重相同的量级；它的容量与碎片
  管理直接决定系统能同时服务多少请求。
- 吞吐量必须结合 SLO 与分位数来看；有效吞吐量衡量在延迟约束下达标的能力，是容量规划与
  方案比较的更可靠指标。
- 连续批处理、分页注意力、Chunked Prefill 与 Prefill-Decode 分离分别针对调度、显存管理、阶段干扰
  与资源争用问题；每项优化都有代价，应先建立可复现基线，再基于瓶颈做取舍。

下一章将从 :ref:`第 2 章 <chapter-02>` 开始，把本章使用的显存、带宽与
算力概念落到具体的 GPU 架构和显存账本上。
