.. _chapter-02:

==========================================
第 2 章 硬件与显存基础
==========================================

本章概述
========

:ref:`第 1 章 <chapter-01>` 用“显存、带宽与算力”给推理性能搭了一个粗略的坐标系，但很多工程判断仍停留在
直觉层面：为什么一张标称 989 TFLOPS 的卡，跑单流 Decode 只有每秒两百个 token？为什么
8B 模型在 80 GB 显卡上并发几十条 4K 序列就显存告急？为什么换一张算力相近但带宽只有
一半的卡，Prefill 变化不大而 Decode 直接腰斩？

这些问题都需要回到 GPU 的硬件结构与显存账本。本章从 **流式多处理器（Streaming Multiprocessor, SM）**、
**张量核心（Tensor Core）** 与分级存储出发，解释 **显存容量（GPU Memory Capacity）**、
**显存带宽（Memory Bandwidth）** 和计算吞吐分别在什么条件下成为瓶颈；随后用
**Roofline 模型（Roofline Model）** 把“算力受限还是带宽受限”变成可计算、可画图的判断；
最后建立一套覆盖权重、KV 缓存、激活值与运行时开销的显存预算方法，并用 Llama 3 8B 与
70B 两个真实模型算清并发上限。

本章的目标不是让读者背下显卡参数表，而是学会在选型、容量规划和性能排查时，用数量级
估算快速排除错误假设，再决定是否值得做一轮压测。

学习目标
========

- 理解 SM、Tensor Core 与寄存器、共享内存、L2、显存之间的层次关系，知道数据搬运为什么
  通常比计算更昂贵。
- 掌握 Roofline 模型的公式与拐点含义，能为 Prefill、单流 Decode、批量 Decode 与长上下文 Decode
  估计算术强度并判断瓶颈所在。
- 能正确阅读 GPU 规格表：区分稠密与稀疏算力、峰值与持续性能、显存容量与带宽，以及
  不同形态与互联方式带来的差异。
- 能够列出权重、KV 缓存、激活值、运行时与预留空间的显存账本，估算单卡或张量并行下的
  最大并发序列数。
- 理解为什么“算力翻倍”不等于“推理速度翻倍”，并能结合负载特征给出合理的硬件选型判断。

从一次 GPU 执行说起
====================

GPU 为什么适合大模型
--------------------

GPU 是为吞吐量设计的处理器。以 NVIDIA GPU 为例，它把大量计算单元组织成若干个 SM，
线程以 32 个为一组的 warp 进行调度；当一组线程等待显存返回时，调度器可以切换到其他
就绪的 warp，用大量并发来隐藏显存访问延迟。CPU 则更偏向低延迟与复杂控制流，核心数少
但单核能力强，二者并不是简单的“快慢”关系，而是为不同负载做的取舍。

神经网络推理的主体是大量矩阵乘法，数据并行度高、控制流简单，正好适合 GPU 的吞吐型
架构。在 SM 内部，主要资源可以分成三块：

- CUDA Core：执行通用标量与向量浮点运算，也负责地址计算、比较、类型转换等非矩阵任务。
- Tensor Core：执行小块矩阵乘累加运算，是 BF16、FP16、FP8 等低精度矩阵乘算力的主要来源。
  它通常要求数据按特定瓦片形状和布局组织，并配合共享内存与寄存器分块，才能接近标称吞吐。
- 共享内存与寄存器：位于 SM 内部的高速存储。寄存器供线程私有使用，共享内存供同一
  线程块协作；它们带宽高、延迟低，但容量有限，需要由 kernel 显式管理数据搬运与复用。

这些资源与片外显存的关系可以用下图概括：

.. mermaid::

   flowchart TB
       HBM["高带宽显存 HBM / GDDR"] --> L2["L2 缓存"]
       L2 --> SMEM["共享内存"]
       L2 --> RF["寄存器文件"]
       subgraph SM["流式多处理器 SM"]
           SMEM --> CC["CUDA Core"]
           SMEM --> TC["张量核心"]
           RF --> CC
           RF --> TC
       end

越靠近计算单元，带宽越高、延迟越低，但容量越小、单位成本越高。一次推理前向要把权重
从显存经 L2 搬到 SM 的共享内存或寄存器，算完之后往往再把结果写回显存。对于大模型，
权重远大于片上缓存，几乎每一步都要从显存重新读取；因此“搬了多少字节”经常比“算了多少
次乘加”更能决定耗时。

.. note::

   共享内存与寄存器的管理方式取决于 kernel 实现。以注意力为例，朴素实现会把中间矩阵
   写回显存再读回，而 FlashAttention（arXiv:2205.14135）通过分块计算与在线 softmax，
   把中间结果尽量保留在片上存储，减少显存读写次数。这类 IO 感知的算子设计，正是理解
   Roofline 模型之后自然出现的优化方向。

显存层次与三个关键指标
----------------------

推理服务关心的硬件指标可以归结为三个，它们分别约束不同的问题：

.. list-table:: 三个关键硬件指标的约束对象
   :header-rows: 1

   * - 指标
     - 典型单位
     - 决定什么
     - 不足时的表现
   * - 显存容量
     - GB 或 GiB
     - 模型能否放下、KV 缓存能容纳多少并发序列
     - 无法加载模型，或并发受限、请求排队，甚至 OOM
   * - 显存带宽
     - GB/s 或 TB/s
     - 小批次、长上下文 Decode 时数据搬运的上限
     - 单流 TPOT 高、GPU 利用率看着不高但延迟下不去
   * - 计算吞吐
     - TFLOPS
     - 大批量、长输入 Prefill 时计算的上限
     - Prefill 慢、大批量吞吐上不去，Tensor Core 利用率低

**高带宽显存（High Bandwidth Memory, HBM）** 是当前数据中心 GPU 的主流选择。它通过
堆叠 DRAM 与很宽的存储总线提供高带宽，例如 H100 SXM 的 80 GB HBM3 标称带宽为
3.35 TB/s，A100 SXM 80GB 的 HBM2e 标称带宽为 2,039 GB/s。消费级或部分推理卡仍使用
GDDR6，例如 L40S 使用 48 GB GDDR6 ECC，标称带宽 864 GB/s。HBM 在单位带宽功耗和
高温稳定性上更有优势，GDDR6 则在成本与容量配置上更灵活。

需要特别区分“容量”与“带宽”：容量回答“能放多少”，带宽回答“每秒能搬多少”。一个
模型可以完整放进 24 GB 显存，但如果显存带宽只有几百 GB/s，单流 Decode 依然会被数据搬运
卡住；反过来，一张带宽很高的卡也可能因为容量不足，连模型权重加 KV 缓存都装不下。后面
的 Roofline 模型与显存账本，正是分别处理这两个问题。

Roofline 模型：算力受限还是带宽受限
===================================

Roofline 模型由 Williams、Waterman 与 Patterson 在 2009 年提出，用来判断一个计算负载
在给定硬件上能达到的性能上界。它把问题拆成两个约束：计算单元最快能算多快，以及显存
最快能搬多快。

模型的两个上界
--------------

记负载的 **算术强度（Arithmetic Intensity）** 为 :math:`I`，定义为浮点运算量与数据
搬运量之比，单位为 FLOP/byte；记硬件峰值计算吞吐为 :math:`P_{\text{peak}}`，显存带宽
为 :math:`B_{\text{mem}}`。理想情况下，可达到的性能 :math:`P` 受两者共同约束：

.. math::

   P \le \min\left(P_{\text{peak}},\ I \times B_{\text{mem}}\right)

在双对数坐标下，:math:`P = I \times B_{\text{mem}}` 是一条斜线，代表带宽受限时的天花
板；:math:`P = P_{\text{peak}}` 是一条水平线，代表算力受限时的天花板。两条线的交点
称为拐点（ridge point）：

.. math::

   I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}

当负载的算术强度低于拐点时，性能上界由“强度乘以带宽”决定，属于显存带宽受限；高于
拐点时，性能上界由峰值算力决定，属于算力受限。下图以 :ref:`第 1 章 <chapter-01>` 的 Llama 3 8B 估算为例，
画出 H100 SXM 80GB 与 A100 SXM 80GB 在 BF16 下的理想 Roofline，并标出单流 Decode、
批量 Decode 与长输入 Prefill 所在的位置：

.. image:: ../_static/images/roofline.svg
   :width: 100%
   :alt: H100 SXM 与 A100 SXM 的 BF16 Roofline 示意图

.. note::

   图中 A100 SXM 按 2.0 TB/s 取整计算，拐点约为 156 FLOP/byte；若使用官方规格页的
   2,039 GB/s，拐点约为 153 FLOP/byte。H100 SXM 的拐点约为 295 FLOP/byte。
   拐点附近的取整差异只会影响边界附近的判断，不改变单流 Decode 远在带宽受限区、长输入预
   填充远在算力受限区的事实。

把常见负载放上 Roofline
-----------------------

:ref:`第 1 章 <chapter-01>` 已经给出线性层主导下的近似算术强度：FP16/BF16 权重（每参数 2 字节）时，
Prefill 约为 :math:`L` FLOP/byte，单请求单步 Decode 约为 1 FLOP/byte；若一个 Decode 批次有
:math:`B` 条请求，权重读一次服务 :math:`B` 个 token，算术强度近似随 :math:`B` 增长。
下表把这些位置与两张卡的拐点放在一起：

.. list-table:: 不同推理负载在 Roofline 上的位置（BF16，忽略 KV 读取）
   :header-rows: 1

   * - 负载
     - 近似算术强度
     - H100 SXM（拐点约 295）
     - A100 SXM（拐点约 156）
     - 优化重点
   * - 单流 Decode（B = 1）
     - 约 1 FLOP/byte
     - 带宽受限
     - 带宽受限
     - 减少每步搬运字节数
   * - 批量 Decode（B = 64）
     - 约 64 FLOP/byte
     - 带宽受限
     - 带宽受限
     - 提高批次利用率，控制 KV 流量
   * - 大批量 Decode（B = 512）
     - 约 512 FLOP/byte
     - 算力受限
     - 算力受限
     - 提升 Tensor Core 利用率
   * - 长输入 Prefill（L = 1000）
     - 约 1000 FLOP/byte
     - 算力受限
     - 算力受限
     - 注意力与矩阵乘 kernel 效率

这张表解释了两个常见现象。第一，单流 Decode 时 GPU 的 Tensor Core 大量闲置，显存带宽
却在满负荷搬运权重，所以“换算力更强的卡”带来的单流提速往往接近带宽提升比例，而不是
算力提升比例。第二，增大 **批处理（Batching）** 会同时提高算术强度与吞吐量，但批次越大，
KV 缓存的读取量也越大，算术强度的实际上限并不像理想公式那样无限增长。

KV 缓存会把 Decode 拉回带宽受限区
---------------------------------

上面的估算忽略了历史 KV 的读取。实际 Decode 每一步除了读权重，还要读取每条在线序列的
全部历史 K、V。以 Llama 3 8B（32 层、8 个 KV 头、头维度 128、FP16）为例，每个 token
的 KV 缓存为 128 KiB；如果同时有 32 条序列、每条上下文长度 4096 token，那么：

.. math::

   M_{\text{KV}} = 32 \times 4096 \times 128\ \text{KiB} = 16\ \text{GiB}

而 FP16 权重只有约 14.9 GiB。也就是说，这一个 Decode 迭代步需要从显存读取约 30.9 GiB 的
数据（权重 14.9 GiB 加 KV 16 GiB），而线性层计算量约为 :math:`2 \times 8\times 10^9
\times 32 = 512` GFLOP。由此得到有效算术强度约为 15.4 FLOP/byte，仍然远低于任何一张
现代数据中心 GPU 的拐点。把数字代进 H100 SXM 的带宽上界：

.. math::

   t_{\text{step}} \ge \frac{30.9\ \text{GiB}}{3.35\ \text{TB/s}} \approx 9.9\ \text{ms}

同样条件在 A100 SXM 上约为 16.6 ms。相比之下，只读权重忽略 KV 时 H100 的下界是
4.8 ms，KV 读取几乎把单步时间翻了一倍。这也说明为什么长上下文服务不能只算权重体积：
上下文越长、并发越高，KV 读取在每步流量中的占比越大。

.. note::

   上述计算把 KV 读取视为每个 Decode 步都要完整读一遍的数据流，取的是带宽上界。真实注意力
   kernel 还会受 tile 形状、批大小、L2 命中与分块调度影响，但数量级关系成立：长上下文
   与高并发会显著推高 Decode 阶段的显存流量，降低有效算术强度。

GPU 规格表怎么读
================

下面这张表汇总了几款常被拿来比较的数据中心与推理 GPU。表中算力均取稠密（dense）口径，
数据来自 NVIDIA 官方产品页；不同页面可能把稀疏算力写在前面并用星号标注，阅读时必须先
统一口径。

.. list-table:: 常见 GPU 官方规格对比（稠密口径）
   :header-rows: 1

   * - GPU
     - 显存类型与容量
     - 显存带宽
     - BF16 稠密算力
     - FP8 稠密算力
     - TDP
   * - H100 SXM 80GB
     - 80 GB HBM3
     - 3.35 TB/s
     - 989 TFLOPS
     - 1,979 TFLOPS
     - 最高 700 W（可配置）
   * - A100 SXM 80GB
     - 80 GB HBM2e
     - 2,039 GB/s
     - 312 TFLOPS
     - 不支持
     - 400 W
   * - A100 PCIe 80GB
     - 80 GB HBM2e
     - 1,935 GB/s
     - 312 TFLOPS
     - 不支持
     - 300 W
   * - L40S
     - 48 GB GDDR6 ECC
     - 864 GB/s
     - 362 TFLOPS
     - 733 TFLOPS
     - 350 W

.. note::

   官方页面上的算力常以“稠密算力 | 2 倍稀疏算力”或带星号的形式给出。例如 H100 SXM
   的 BF16 标注为 1,979* TFLOPS，星号表示开启结构化稀疏，稠密算力为 989 TFLOPS；
   A100 的 BF16 为 312 TFLOPS、稀疏 624 TFLOPS；L40S 的 BF16 为 362.05 TFLOPS、
   稀疏 733 TFLOPS。除非推理栈与模型都明确启用了 2:4 结构化稀疏并验证过精度，容量
   规划应使用稠密数字，否则会把算力上界高估一倍。

读规格表时至少有四个口径需要核对：

- 稠密还是稀疏：稀疏算力是稠密的两倍，但它依赖特定硬件指令、稀疏权重格式与 kernel
  支持，普通部署不能默认享受。
- 哪种精度：BF16、FP16、FP8、FP4 与 INT8 的峰值差异可达数倍。比较两张卡时应固定
  精度，并确认推理栈是否真的用到了对应精度的 Tensor Core 路径。
- 峰值还是持续：规格页给出的是理论峰值，实际性能受功耗墙、散热、加速频率、显存
  控制器效率与 kernel 形态影响。SXM 与 PCIe 版本的功耗上限不同，例如 A100 SXM 为
  400 W，PCIe 版本为 300 W，持续频率与性能也会有差异。
- 形态与互联：H100 与 A100 的 SXM 版本支持 NVLink，适合多卡高频通信；
  **张量并行（Tensor Parallelism）** 需要每层做 all-reduce 或 all-gather，跨卡走
  PCIe 往往成为瓶颈。L40S 是 PCIe Gen4 x16 卡，没有 NVLink，也没有 MIG 切分能力，
  更适合单卡部署或多副本数据并行。

容量同样不能只看数字大小。80 GB 卡能放下 FP16 的 70B 模型权重（约 130 GiB）的一部分，
单卡仍然装不下，至少需要 2 张卡做张量并行；若再考虑 KV 缓存、激活值与运行时开销，
实际往往需要 4 卡或 8 卡，或者改用 FP8/INT4 量化。L40S 的 48 GB 显存适合 7B 到 13B
级别的 FP16 模型或经过量化的更大模型，但 48 GB 与 864 GB/s 这两个数字同时限制了它的
并发容量与 Decode 速度。

从规格到真实性能
----------------

把上一节的规格代进 :ref:`第 1 章 <chapter-01>` 的简单模型，可以得到 8B 模型 FP16 推理的理想上界。下表只
计算权重读取与线性层矩阵乘，忽略 KV 读取、注意力计算与所有运行时开销：

.. list-table:: 8B 模型 FP16 推理的理想上界对比
   :header-rows: 1

   * - GPU
     - 显存
     - 单流 Decode 上界（带宽 ÷ 16 GB）
     - 1000 token Prefill 上界（2NL ÷ 峰值）
     - BF16 拐点
   * - H100 SXM 80GB
     - 80 GB
     - 约 209 tokens/s
     - 约 16.2 ms
     - 295 FLOP/byte
   * - A100 SXM 80GB
     - 80 GB
     - 约 125 tokens/s
     - 约 51.3 ms
     - 156 FLOP/byte（按 2.0 TB/s）
   * - L40S
     - 48 GB
     - 约 54 tokens/s
     - 约 44.2 ms
     - 约 419 FLOP/byte

这张表最能说明 Roofline 的价值。H100 SXM 的 BF16 峰值算力约为 A100 SXM 的 3.17 倍
（989 ÷ 312），显存带宽约为 1.64 倍（3.35 ÷ 2.039 或 2.0）；相应地，1000 token Prefill
的理想时间从 51.3 ms 降到 16.2 ms，接近算力倍数，而单流 Decode 上界只从 125 tokens/s 提到
209 tokens/s，接近带宽倍数。如果只看算力参数，很容易误判 Decode 场景的升级收益。

再看 L40S 与 A100 SXM：L40S 的 BF16 峰值（362 TFLOPS）略高于 A100 SXM（312 TFLOPS），
Prefill 理想时间甚至略短（44.2 ms 对 51.3 ms）；但它的显存带宽只有 864 GB/s，约为 A100
SXM 的 42%，单流 Decode 上界随之降到 54 tokens/s。对于交互式聊天这种以 Decode 体验为主的负载，
L40S 的 Decode 延迟会明显吃亏；对于长输入、短输出的离线批处理，它的算力与成本反而可能有
竞争力。这正是“同一张卡适合什么负载”需要按 Roofline 位置判断的原因。

表中的数字仍然是理想上界，真实系统还要付出以下代价：

- 算子形态与利用率：Tensor Core 只有在矩阵形状合适、数据对齐、分块与流水线安排合理
  时才能接近峰值。注意力中的 softmax、层归一化、RoPE、激活函数与逐元素运算大多是带宽
  受限的小算子，无法享受峰值算力。
- kernel 启动与调度开销：Decode 每步要执行大量小 kernel，启动与调度开销在小批次时
  占比不低。推理框架常用 CUDA Graph 捕获整段 Decode 计算，以摊薄这部分成本。
- 显存访问效率：标称带宽是理论值，实际可达带宽取决于访问模式、合并访问、L2 命中与
  读写比例；不规则或碎片化访问会明显降低有效带宽。
- 功耗、频率与散热：持续高负载下 GPU 可能因功耗或温度限制降频，TDP 可配置的型号
  在不同功耗档位下性能也不同。
- 通信与并行开销：多卡张量并行每层都要做 all-reduce 或 all-gather，通信时间与
  网络带宽、并行度、消息大小密切相关；并行度越高，单卡有效算力未必线性增长。

因此，规格表适合回答“理论上界在哪个量级、瓶颈更可能在算力还是带宽”，不适合直接当作
性能承诺。真实选型仍需在目标模型、精度、并发与输入输出长度下做可复现压测。

显存账本：容量到底花在哪里
==========================

**显存容量（GPU Memory Capacity）** 决定了一张卡能同时容纳什么。推理时的显存占用可以
拆成五项：

.. math::

   M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{act}}
   + M_{\text{runtime}} + M_{\text{reserve}}

其中权重、KV 缓存与 **激活值（Activation）** 由模型和负载决定，运行时开销由框架与并行配置决定，预留空间
则用于吸收碎片和峰值波动。逐项来看：

.. list-table:: 推理显存账本的五个组成部分
   :header-rows: 1

   * - 组成部分
     - 主要决定因素
     - Llama 3 8B、FP16、4096 token 的示例
     - 说明
   * - 权重 :math:`M_{\text{weights}}`
     - 参数量 :math:`N` 与每参数字节数 :math:`b_w`
     - 约 14.9 GiB
     - FP8 约 7.5 GiB，INT4 约 3.7 GiB，均不含缩放因子与对齐开销
   * - KV 缓存 :math:`M_{\text{KV}}`
     - 层数、KV 头数、头维度、序列长度、并发数
     - 每 token 128 KiB，每条序列 0.5 GiB
     - 随上下文长度与并发数线性增长，是最容易被低估的一项
   * - 激活值 :math:`M_{\text{act}}`
     - 每步处理的 token 数、隐藏维度、注意力临时缓冲
     - 随批次与实现变化
     - Prefill 长输入时峰值更高，CUDA Graph 还会保留捕获用的内存池
   * - 运行时 :math:`M_{\text{runtime}}`
     - CUDA 上下文、算子库、通信缓冲、框架数据结构
     - 数百 MB 到数 GB 不等
     - 张量并行、流水线并行与多进程服务会增加通信缓冲
   * - 预留 :math:`M_{\text{reserve}}`
     - 显存碎片、请求长度波动、瞬时峰值
     - 常按总显存的 5% 到 10% 规划
     - vLLM 的 ``gpu_memory_utilization`` 默认值为 0.9，即按 90% 规划

权重体积的估算最简单：

.. math::

   M_{\text{weights}} = N \times b_w

例如 8B 参数、FP16 每参数 2 字节，理论体积为 16 GB，即 14.9 GiB；70B 参数、FP16 为
140 GB，即约 130.4 GiB。量化会同时降低权重体积与每步权重读取量，但缩放因子、零点、
分组对齐和 kernel 的支持范围会带来额外开销，标称的 4 bit 并不等于精确的 0.5 字节。

KV 缓存的通用公式为：

.. math::

   M_{\text{KV}} = 2 \times n_{\text{layer}} \times n_{\text{kvhead}}
   \times d_{\text{head}} \times b_{\text{kv}} \times S \times C

其中 :math:`S` 是每条序列的最大上下文长度（输入加输出），:math:`C` 是并发序列数，
:math:`b_{\text{kv}}` 是 KV 缓存每个元素的字节数，前面的 2 表示 K 与 V 各存一份。
对 Llama 3 8B 代入 :math:`n_{\text{layer}}=32`、:math:`n_{\text{kvhead}}=8`、
:math:`d_{\text{head}}=128`、:math:`b_{\text{kv}}=2`，得到每 token 128 KiB；4096 token
的序列占 0.5 GiB。对 Llama 3 70B 代入 80 层、8 个 KV 头、头维度 128，每 token 为
320 KiB，8192 token 的序列占 2.5 GiB。

.. note::

   **分页注意力（PagedAttention）** 把 KV 缓存切成固定大小的块，按需分配。块大小通常
   为 16 个 token 或更多，因此每条序列的占用会向上取整到块边界。例如本身需要 4100 个
   token 的序列，在 16 token 块下要占 4112 个 token 的空间，最多浪费 15 个 token。
   单条序列的取整浪费不大，但加上块表、未用满的显存池与外部碎片，实际可用并发通常低于
   按字节直接相除得到的理论上限。

激活值的大小更难用一条公式概括。Prefill 阶段一次处理的 token 数、隐藏维度、前馈层的
中间维度、注意力分数矩阵以及算子临时缓冲都会影响瞬时峰值；Decode 阶段的激活值通常小得多，
但推理框架为了降低 kernel 启动开销，会用 CUDA Graph 为常见批次大小捕获计算图，并保留
对应的显存池。工程上不建议精确推算激活值，而是把框架启动后的显存水位与 KV 缓存容量
作为依据。

并行策略也会改变账本：

- 张量并行：权重按行或列切分到多张卡，每卡权重约为原来的 :math:`1/TP`；KV 头在
  可整除时也按 TP 切分，每卡 KV 缓存约为原来的 :math:`1/TP`。代价是每层都需要
  all-reduce 或 all-gather，通信量与延迟随并行度上升。当张量并行度超过 KV 头数时，
  KV 头需要在多卡间复制，单卡 KV 占用不再按 TP 线性下降。
- 流水线并行：按层切分到不同阶段，每卡持有部分层的权重与这些层的 KV 缓存；代价是
  阶段间的激活传输与流水线气泡，Decode 时需要更细粒度的调度。
- 数据并行：每张卡或每个副本持有完整模型与各自的 KV 缓存，权重被复制，但总并发
  容量随副本数扩展；适合模型能放进单卡或单组卡、追求吞吐的场景。

算两个例子：Llama 3 8B 与 70B
------------------------------

下面的脚本只用 Python 标准库，把上面的账本算成每条序列占用的 KV、可用于 KV 的显存以及
最大并发序列数。脚本假设每卡显存利用率为 90%、运行时与激活值合计预留 2 GiB、KV 缓存
使用 FP16，并假设 KV 头可以按张量并行度均匀切分。

.. code-block:: python
   :caption: 显存账本与并发上限速算

   GIB = 1024 ** 3


   def kv_per_token(layers, kv_heads, head_dim, bytes_per_elem=2):
       """返回每个 token 的 KV 缓存字节数（K 与 V 各一份）。"""
       return 2 * layers * kv_heads * head_dim * bytes_per_elem


   def analyze(name, params_b, layers, kv_heads, head_dim, seq_len,
               gpu_gib, num_gpus, weight_bytes=2, util=0.9, runtime_gib=2.0):
       weight_full = params_b * 1e9 * weight_bytes / GIB
       weight_gpu = weight_full / num_gpus

       kv_tok_full = kv_per_token(layers, kv_heads, head_dim)
       kv_tok_gpu = kv_tok_full / num_gpus  # 假设 KV 头按张量并行均匀切分
       kv_seq_full = kv_tok_full * seq_len
       kv_seq_gpu = kv_tok_gpu * seq_len

       usable = gpu_gib * util - weight_gpu - runtime_gib
       max_seqs = int(usable * GIB // kv_seq_gpu) if usable > 0 else 0

       print(f"== {name}（{num_gpus} × {gpu_gib} GiB，序列 {seq_len} token）==")
       print(f"权重：全模型 {weight_full:.2f} GiB，每卡 {weight_gpu:.2f} GiB")
       print(f"每 token KV：全模型 {kv_tok_full / 1024:.0f} KiB，每卡 {kv_tok_gpu / 1024:.0f} KiB")
       print(f"每序列 KV：全模型 {kv_seq_full / GIB:.2f} GiB，每卡 {kv_seq_gpu / GIB:.2f} GiB")
       print(f"每卡可留给 KV 的显存：{usable:.2f} GiB")
       print(f"按序列数估算的最大并发：{max_seqs} 条")


   analyze("Llama 3 8B FP16", 8, 32, 8, 128, 4096, 80, 1)
   analyze("Llama 3 70B FP16 TP=4", 70, 80, 8, 128, 8192, 80, 4)

预期输出为：

.. code-block:: text

   == Llama 3 8B FP16（1 × 80 GiB，序列 4096 token）==
   权重：全模型 14.90 GiB，每卡 14.90 GiB
   每 token KV：全模型 128 KiB，每卡 128 KiB
   每序列 KV：全模型 0.50 GiB，每卡 0.50 GiB
   每卡可留给 KV 的显存：55.10 GiB
   按序列数估算的最大并发：110 条
   == Llama 3 70B FP16 TP=4（4 × 80 GiB，序列 8192 token）==
   权重：全模型 130.39 GiB，每卡 32.60 GiB
   每 token KV：全模型 320 KiB，每卡 80 KiB
   每序列 KV：全模型 2.50 GiB，每卡 0.62 GiB
   每卡可留给 KV 的显存：37.40 GiB
   按序列数估算的最大并发：59 条

这两个结果的用法要分清“理论上限”与“可上线配置”。110 条与 59 条都是把每一 GiB 可用于
KV 的显存都分配给 4096 或 8192 token 满长序列后的结果，没有扣除分页取整、调度水位、
多卡通信缓冲与序列长度不均带来的波动。真实部署中，如果同时存在短请求与长请求，框架
会按实际块使用量动态分配，总并发可以更高；如果所有请求都接近最大长度，实际并发会接近
甚至略低于这个估算。规划容量时可以把这类计算当作上限校验，再留出安全余量。

有一个容易混淆的地方：KV 缓存大小按 :math:`S` 计算时，:math:`S` 是输入长度加最大输出
长度，而不是只算输入。若服务把最大输出长度设为 2048，那么一条 4096 token 输入的请求
在最坏情况下需要预留 6144 token 的 KV 空间；分页机制允许按生成进度逐步分配，但在估算
“最坏并发”时必须按最长可能序列来算。反过来，如果业务输入长度分布集中且输出很短，
按实际分位数而不是最大值估算，往往能让同样一张卡服务更多请求。

.. tip::

   做容量规划时，建议先用本章脚本算出“最大长度、满并发”的悲观上限，再用真实请求长度
   分布模拟 KV 块占用，最后用压测验证。三者差异很大时，优先检查长度分布假设，而不是
   急着换硬件。

真实系统如何验证显存账本
------------------------

以 vLLM 为例，服务启动时会先探测显存，再根据剩余空间分配 KV 缓存块，并在日志里报告
可容纳的 KV token 总数，以及指定序列长度下的最大并发。不同版本的字段名和表述略有差异，
但含义与上面的账本是同一件事。例如按照脚本中 8B 模型的参数，每卡 55.10 GiB 可用于 KV，
按每 token 128 KiB 计算约能容纳 451,370 个 token；换算到每条 4096 token，就是约 110
倍并发。实际日志中的数字会因模型实现、激活与运行时占用、块大小和框架版本而有所不同，
正好可以用来校验我们的估算假设是否过于乐观。

启动后，推理框架还会根据运行时的块使用情况动态分配 KV。启用前缀缓存时，多个请求共享
相同系统提示词或文档前缀的 KV 块，实际可承载的并发可能高于按“每序列独占全部 KV”得到
的估算；反之，请求长度参差不齐、频繁创建和释放块，或者开启推测 Decode 与多路并行采样时，
KV 占用会进一步上升。分析线上容量时，应以监控中的 KV 缓存使用率、块分配失败或抢占次数
为准，而不是只看模型参数量。

KV 缓存的精度选择也是容量与带宽的调节旋钮。以 vLLM 为例，它提供 ``--kv-cache-dtype``
参数，在支持的 GPU 上可以把 KV 缓存存为 FP8，使 KV 字节数减半，也把 Decode 阶段读取历史
KV 的流量减半。代价是数值精度下降，需要在目标任务上评测效果，并确认所用 GPU、注意力
后端与模型结构都支持。类似地，权重从 FP16 量化到 FP8 或 INT4 会直接减少每步权重读取量，
提高小批次 Decode 的带宽上界，但不会自动减少 KV 缓存的流量；长上下文场景中，KV 量化往往
比权重量化更能改善单步耗时。

把本章用于排查
--------------

遇到推理性能问题时，可以用下面的顺序快速判断瓶颈类别：

1. 模型与并发序列能否放进显存？若启动失败或并发受 KV 预算限制，问题是显存容量。
2. 长输入 Prefill 慢还是 Decode 慢？Prefill 慢先看算力与注意力 kernel 效率；Decode 慢先看每步
   显存流量，特别是 KV 读取。
3. 单流 Decode 慢时，观察 GPU 利用率是否偏低、显存带宽是否接近上限；此时换更强算力通常
   收益有限，减少每步搬运数据（权重或 KV 量化、GQA、减少上下文）更直接。
4. 高并发吞吐上不去时，检查批次大小与 Tensor Core 利用率；若仍未吃满算力，再看是否
   受 KV 容量限制而无法扩大批次。
5. 多卡部署时，确认通信时间占比；若张量并行的 all-reduce 占了显著比例，增加并行度
   未必能降低延迟。

这些问题会在后续章节展开成具体的分析工具与优化方法，本章只需要建立一条稳定的判断链：
先算容量，再算流量，最后看算力。

常见陷阱
========

- 把官方规格中的稀疏算力当作稠密算力做容量与吞吐规划，高估一倍。
- 只比较 TFLOPS，忽略显存带宽，结果在单流 Decode 与长上下文场景得到错误的硬件选型结论。
- 以为模型权重能放下就能部署，忽略 KV 缓存、激活值、运行时开销与显存碎片。
- 用最大上下文长度乘以最大并发时，忘记最大输出长度也会占用 KV 缓存。
- 混淆 GB 与 GiB：8B 参数 FP16 权重是 16 GB，但只有约 14.9 GiB，容量规划时口径不一
  会在边界配置上造成误判。
- 认为张量并行度越高单步越快，忽略 all-reduce 通信、KV 头复制与并行效率下降。
- 把理论上界当成实测性能，报告结果时缺少硬件、模型、精度、并发、输入输出长度与框架
  版本。
- 用平均带宽或平均算力估算尾延迟，忽略批次形状、缓存命中与功耗限制带来的波动。

延伸阅读
========

- `Roofline: An Insightful Visual Performance Model for Multicore Architectures <https://dl.acm.org/doi/10.1145/1498765.1498785>`_ （CACM 2009）：Roofline 模型的原始论文，也可阅读 `Berkeley 技术报告版本 <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf>`_。
- `NVIDIA H100 Tensor Core GPU <https://www.nvidia.com/en-us/data-center/h100/>`_、`NVIDIA A100 Tensor Core GPU <https://www.nvidia.com/en-us/data-center/a100/>`_ 与 `NVIDIA L40S GPU <https://www.nvidia.com/en-us/data-center/l40s/>`_：本章硬件规格的官方来源。
- `NVIDIA CUDA C++ Programming Guide <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>`_：线程层次、共享内存、寄存器与 Tensor Core 编程模型。
- `FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness <https://arxiv.org/abs/2205.14135>`_ （2022）：从 IO 角度优化注意力的代表工作。
- `Meta Llama 3 模型卡 <https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md>`_：本章估算使用的层数、KV 头数与上下文长度参数。

本章小结
========

- GPU 通过大量 SM、warp 调度、CUDA Core 与 Tensor Core 提供吞吐能力；寄存器、共享内存、
  L2 与 HBM/GDDR 构成分级存储，容量越大离计算单元越远。大模型推理每步都要搬运权重与
  KV，显存流量经常比计算更关键。
- **显存容量（GPU Memory Capacity）**、**显存带宽（Memory Bandwidth）** 与计算吞吐分别
  限制并发容量、小批次 Decode 速度和大批量 Prefill 速度。读规格表必须统一稠密/稀疏、精度、
  峰值/持续与卡形态等口径。
- **Roofline 模型（Roofline Model）** 用 :math:`P \le \min(P_{\text{peak}}, I \times
  B_{\text{mem}})` 给出性能上界，拐点 :math:`I_{\text{ridge}} = P_{\text{peak}} /
  B_{\text{mem}}` 区分带宽受限区与算力受限区。单流 Decode 约为 1 FLOP/byte，长输入 Prefill
  约为 :math:`L` FLOP/byte。
- KV 读取会显著降低批量 Decode 的有效算术强度：Llama 3 8B 在 32 条 4096 token 序列下，
  权重加 KV 的每步流量约为 30.9 GiB，H100 的带宽下界约为 9.9 ms，远高于只看权重时的
  4.8 ms。
- 显存账本由权重、KV 缓存、激活值、运行时与预留空间构成。Llama 3 8B 在单张 80 GiB 卡上
  按 4096 token 估算可容纳约 110 条序列；Llama 3 70B 在 4 卡张量并行、8192 token 下
  每卡约可容纳 59 条。真实并发还需扣除分页取整、碎片与运行时波动。
- 算力提升对不同负载的收益不同：H100 相比 A100 的 BF16 峰值约为 3.17 倍，带宽约为
  1.64 倍，因此 Prefill 理想时间接近按算力缩放，而单流 Decode 上界更接近按带宽缩放。

下一章将进入 :ref:`第 3 章 <chapter-03>`，看看 vLLM、SGLang、TensorRT-LLM、
llama.cpp 等框架如何把这些硬件约束转化为具体的调度、显存管理与算子实现。
