.. _chapter-07:

==========================================
第 7 章 注意力算子优化
==========================================

本章概述
========

:ref:`第 5 章 <chapter-05>` 用显存账本解释了 KV 缓存为什么会成为长上下文与高并发的瓶颈，:ref:`第 6 章 <chapter-06>` 又看到调度器
如何把 Prefill 块与 Decode Token 拼进同一个迭代步。但调度器只决定“算哪些 Token”，真正
把它们变成 GPU 上的指令、并且尽量不让显存带宽白跑的是注意力算子。同一个模型、同样的
Token 数，换一个注意力实现，Prefill 耗时与长上下文 Decode 的每步延迟可能相差数倍。

本章从注意力的计算形状出发，先分清 Prefill 与 Decode 的瓶颈为何不同，再沿两条路线展开：
一条是改模型结构以压缩 KV 缓存，涵盖 **多头注意力（Multi-Head Attention, MHA）**、
**多查询注意力（Multi-Query Attention, MQA）**、
**分组查询注意力（Grouped-Query Attention, GQA）** 与
**多头潜在注意力（Multi-Head Latent Attention, MLA）**；另一条
是改算子实现以减少 HBM 读写与提升并行度，涵盖 **FlashAttention**、**FlashDecoding** 与
面向 **分页注意力（PagedAttention）** 的变长内核。贯穿全章仍以 ``Qwen/Qwen2.5-7B-Instruct``
的 BF16 配置为主例，并在必要时用 DeepSeek-V2 的 MLA 配置做对照；所有性能数字都是带假设的
算术估算，不是实测基准。

学习目标
========

- 能写出注意力在 Prefill 与 Decode 下的张量形状、计算量与访存量，并解释两者瓶颈的差异。
- 掌握 MHA、MQA、GQA 与 MLA 的 KV 缓存公式，能根据模型配置计算每 Token 缓存大小。
- 理解 GQA 的查询头分组与 MLA 的低秩压缩、解耦旋转位置编码和矩阵吸收。
- 理解 FlashAttention 的分块计算与在线 Softmax，能说明它为什么减少 HBM 流量而不改变数学结果。
- 理解 Decode 阶段为何需要 FlashDecoding 或 Split-KV 归约，以及分页 KV 内核面对的特殊约束。
- 能结合上下文长度、批大小与硬件带宽，估算注意力在 Prefill 与 Decode 中的时间占比并选择优化方向。

注意力算子的计算特征
====================

标准注意力公式与形状
--------------------

对单个注意力头，设查询矩阵为 :math:`Q \in \mathbb{R}^{L_q \times d_h}`，键和值矩阵分别为
:math:`K, V \in \mathbb{R}^{S \times d_h}`，其中 :math:`L_q` 是本步的查询 Token 数，
:math:`S` 是查询可见的键值总长度，:math:`d_h` 是头维度。缩放点积注意力写成：

.. math::

   \mathrm{Attention}(Q, K, V)
   = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_h}} + M\right) V

其中 :math:`M` 是 **因果掩码（Causal Mask）** 对应的加性掩码，未来位置被置为负无穷，
保证位置 :math:`i` 只能关注 :math:`j \le i` 的键值。乘以 :math:`1/\sqrt{d_h}` 是为了
避免点积随维度增长而过大，导致 Softmax 进入饱和区。

注意力的计算可以拆成两个矩阵乘和一个逐行 Softmax：先算分数矩阵 :math:`S = QK^{\top}`
并缩放、掩码，再对每一行做 Softmax 得到注意力概率 :math:`P`，最后算 :math:`PV`。在
Prefill 阶段，查询是整个输入序列，:math:`L_q \approx S = L`，分数矩阵是 :math:`L \times L`
的方阵；在 Decode 阶段，每条序列本步只生成一个查询，:math:`L_q = 1`，:math:`S` 是已有
上下文长度，分数矩阵退化为一个长度为 :math:`S` 的行向量。

Prefill 与 Decode 的算术强度
----------------------------

先看计算量。矩阵乘法的浮点运算次数约为乘加次数的两倍，因此单头注意力在完整方阵下需要
:math:`2L^2 d_h` 次运算计算 :math:`QK^{\top}`，再需要 :math:`2L^2 d_h` 次运算计算
:math:`PV`，合计 :math:`4L^2 d_h`。把 :math:`H_q` 个查询头相加，并利用
:math:`H_q d_h = d_{\mathrm{model}}`，单层完整注意力的计算量为：

.. math::

   \mathrm{FLOPs}_{\mathrm{attn,prefill}}^{\mathrm{full}}
   \approx 4 L^2 d_{\mathrm{model}}

考虑因果掩码后只有下三角部分参与有效计算，有效计算量近似减半：

.. math::

   \mathrm{FLOPs}_{\mathrm{attn,prefill}}^{\mathrm{causal}}
   \approx 2 L^2 d_{\mathrm{model}}

这一项按 :math:`L^2` 增长，而线性层计算量只按 :math:`L` 增长，所以上下文越长，注意力在
Prefill 总计算中的占比越高，具体估算见后面的定量小节。

再看访存。朴素实现会把 :math:`L \times L` 的分数矩阵写入 HBM，Softmax 再把它读回来，
概率矩阵写回后再由 :math:`PV` 读取。对 Qwen2.5-7B 单层、BF16、:math:`L = 8192` 的完整
分数矩阵，仅存一份就需要：

.. math::

   28 \times 8192^2 \times 2\ \mathrm{Bytes}
   \approx 3.76\ \mathrm{GB}

因果掩码只使用下三角，约 1.88 GB 仍远超单层激活的合理范围。更关键的是这些字节要在
HBM 与片上缓存之间反复搬运，长序列下访存时间会超过矩阵乘本身。

Decode 阶段的计算量小得多。每条序列每层只有一个查询 Token，完整注意力计算量为
:math:`4 S d_{\mathrm{model}}` 次运算，而它必须读取该序列已缓存的全部 K 与 V。设
KV 头数为 :math:`H_{kv}`，每层读取字节数为 :math:`2 \times S \times H_{kv} \times d_h
\times b`，其中 :math:`b` 是每个元素的字节数，第一个 2 对应 K 和 V。于是单层 Decode
注意力的算术强度近似为：

.. math::

   I_{\mathrm{attn,decode}}
   = \frac{4 S d_{\mathrm{model}}}
   {2 \times S \times H_{kv} d_h \times b}
   = \frac{4 S H_q d_h}
   {2 S H_{kv} d_h b}
   = \frac{2}{b} \cdot \frac{H_q}{H_{kv}}

在 BF16（:math:`b = 2`）下，这个比值正好等于每个 KV 头服务的查询头数
:math:`G = H_q / H_{kv}`。Qwen2.5-7B 的 :math:`H_q = 28`、:math:`H_{kv} = 4`，因此
Decode 注意力的算术强度只有约 7 FLOP/Byte，远低于 L4 的约 403 FLOP/Byte 与 H100 的约
295 FLOP/Byte 的 Roofline 拐点。结论很直接：即使使用 GQA，Decode 注意力仍然强烈受显存
带宽限制；MHA 更糟，每个 KV 元素只换来 1 FLOP。

.. list-table:: Prefill 与 Decode 注意力特征的对比
   :header-rows: 1

   * - 维度
     - Prefill
     - Decode
   * - 查询长度 :math:`L_q`
     - 整段输入 :math:`L`，常为数百到数万 Token
     - 每条序列 1 个 Token（投机解码等场景为少量 Token）
   * - 分数矩阵形状
     - :math:`L \times L`，随长度平方增长
     - :math:`1 \times S`，每步线性扫描历史 KV
   * - 单层计算量
     - :math:`2 L^2 d_{\mathrm{model}}` （因果）
     - 每序列 :math:`4 S d_{\mathrm{model}}`
   * - 主要数据来源
     - Q、K、V 与中间分数矩阵的读写
     - 历史 KV 缓存的读取
   * - 算术强度（BF16）
     - 随序列长度增长，长序列趋于算力受限
     - 近似等于 :math:`G = H_q / H_{kv}`，典型值 1 到 8，强带宽受限
   * - 并行度来源
     - 序列长度、查询头与批次
     - 批次、查询头与 KV 切分；小批次时并行度不足
   * - 主要优化手段
     - FlashAttention、分块与因果跳块、算子融合
     - FlashDecoding、Split-KV、分页 KV 内核、GQA/MLA
   * - 对 KV 缓存的依赖
     - 写入新 Token 的 KV，并读取同批已验证前缀
     - 每步完整读取历史 KV，缓存大小直接决定延迟

一张图概括两条优化路线。第一条改模型，让每 Token 需要缓存的 K、V 变少，从源头降低显存
占用和读取量；第二条改算子，让同样的计算尽量留在片上 SRAM，减少中间结果在 HBM 中的往返，
并在 Decode 时把有限的查询并行度摊到更多线程块上。

.. mermaid::

   flowchart TD
       A[注意力算子] --> B{瓶颈在哪里}
       B -->|Prefill：L² 计算与中间矩阵访存| C[FlashAttention 分块与在线 Softmax]
       B -->|Decode：读取历史 KV 的带宽| D[压缩 KV 的结构]
       B -->|Decode：小批次并行度不足| E[FlashDecoding / Split-KV]
       D --> D1[MHA → MQA → GQA]
       D --> D2[MLA 低秩压缩与解耦 RoPE]
       A --> F[分页 KV 与变长批次内核]
       C --> F
       E --> F

压缩 KV：从 MHA 到 GQA 与 MLA
==============================

每 Token 的 KV 缓存公式
-----------------------

:ref:`第 5 章 <chapter-05>` 已经给出标准注意力的 KV 缓存公式。对层数为 :math:`N_l`、KV 头数为
:math:`H_{kv}`、头维度为 :math:`d_h`、每元素 :math:`b` 字节的模型，每个 Token 在全部层
需要缓存的字节数为：

.. math::

   \mathrm{Bytes}_{\mathrm{KV\ per\ token}}
   = 2 \times N_l \times H_{kv} \times d_h \times b

公式前的 2 分别对应 K 和 V。注意这里说的是“每个 Token 在全部层的总量”，单层、单条序列
长度 :math:`S` 的缓存再乘以层数与 :math:`S` 即可。对 MLA 这类改变缓存表示的结构，这个
标准公式不再直接适用，后文单独讨论。

多头注意力：标准结构
--------------------

**多头注意力（Multi-Head Attention, MHA）** 中，每个查询头都拥有自己独立的键头和值头，
即 :math:`H_{kv} = H_q`。它的表达能力经过长期验证，实现也最直接，但 KV 缓存随查询头数
线性增长。以一个与 Qwen2.5-7B 层数和维度相同、但把 KV 头数设为 28 的假想 MHA 模型为例，
每 Token 缓存为：

.. math::

   2 \times 28 \times 28 \times 128 \times 2\ \mathrm{Bytes}
   = 401{,}408\ \mathrm{Bytes} \approx 392\ \mathrm{KiB}

这比 Qwen2.5-7B 实际 GQA 配置的 56 KiB 大 7 倍。长上下文、高并发下，多出来的缓存既挤占
显存容量，也按同样倍数增加每步 Decode 的 KV 读取量。需要注意的是，改用 MHA 并不会让
注意力的计算量按同样倍数增加，因为查询头数不变；它主要放大的是 KV 的存储与带宽开销。

多查询注意力：共享到极致
------------------------

**多查询注意力（Multi-Query Attention, MQA）** 走另一个极端：所有查询头共享同一组键和值，
即 :math:`H_{kv} = 1`。Shazeer 在 2019 年的论文中提出这一结构，用少量模型质量换取显著的
Decode 提速。对同样的假想配置，每 Token 缓存降到：

.. math::

   2 \times 28 \times 1 \times 128 \times 2\ \mathrm{Bytes}
   = 14{,}336\ \mathrm{Bytes} = 14\ \mathrm{KiB}

相比 MHA 缩小到 1/28，Decode 注意力的算术强度则提高到 28 FLOP/Byte。但把所有查询头压到
同一组 KV 上，会限制不同头关注不同表示的能力，实际模型常出现训练不稳定或质量下降；
把已有 MHA 模型直接改造成 MQA 也需要重新训练，不能只在推理时改配置。

分组查询注意力：中间路线
------------------------

**分组查询注意力（Grouped-Query Attention, GQA）** 把 :math:`H_q` 个查询头分成
:math:`H_{kv}` 组，每组共享一组键和值，组内查询头数为 :math:`G = H_q / H_{kv}`。当
:math:`G = 1` 时退化为 MHA，当 :math:`H_{kv} = 1` 时退化为 MQA，因此 GQA 是两者的统一
形式。Qwen2.5-7B、Llama 2 70B、Llama 3 8B 与 Mistral 7B 等模型都采用 GQA。

GQA 的原始论文来自 Ainslie 等人 2023 年的工作，重点讨论了如何把已有 MHA 检查点“升级”
为 GQA：把每组内的多个 KV 头按通道平均池化成一组，再做少量继续预训练。论文报告这样得到
的模型质量接近 MHA，而推理速度接近 MQA。这个“继续预训练”步骤很重要，说明 GQA 不是纯
推理时的无损开关，而是需要模型在训练阶段适配的结构。对 Qwen2.5-7B 来说，28 个查询头
分成 4 组，每组 7 个查询头共享一组 KV：

.. math::

   2 \times 28 \times 4 \times 128 \times 2\ \mathrm{Bytes}
   = 57{,}344\ \mathrm{Bytes} = 56\ \mathrm{KiB}

与 MHA 相比缓存降到 1/7，与 MQA 相比仍保留 4 组不同的键值表示。对推理引擎而言，GQA
还带来一个内核层面的机会：同一组内的 7 个查询头读取相同的 K、V，内核可以把一次 KV 读取
广播给组内多个查询头，避免为每个查询头重复搬运。是否真正实现这一点，取决于注意力内核
是否为 GQA 做了特化，以及查询头在内存中的布局。

.. list-table:: 不同注意力结构的 KV 缓存对比（算术值，非实测）
   :header-rows: 1

   * - 模型与结构
     - 层数
     - 查询头 / KV 头
     - 头维度
     - 每 Token KV 缓存
     - 相对同配置 MHA
   * - 假想 MHA（Qwen2.5-7B 维度）
     - 28
     - 28 / 28
     - 128
     - 392 KiB
     - 1×
   * - Qwen2.5-7B（GQA）
     - 28
     - 28 / 4
     - 128
     - 56 KiB
     - 1/7
   * - 假想 MQA（Qwen2.5-7B 维度）
     - 28
     - 28 / 1
     - 128
     - 14 KiB
     - 1/28
   * - Llama-2-7B（MHA）
     - 32
     - 32 / 32
     - 128
     - 512 KiB
     - 1×
   * - Llama-3-8B（GQA）
     - 32
     - 32 / 8
     - 128
     - 128 KiB
     - 1/4
   * - Mistral-7B（GQA）
     - 32
     - 32 / 8
     - 128
     - 128 KiB
     - 1/4
   * - DeepSeek-V2（MLA）
     - 60
     - 128 / 不适用
     - 潜在维度 512 + RoPE 64
     - 约 67.5 KiB
     - 约 1/57

表中数据由公开模型配置代入公式计算得到，不同版本的配置可能略有差异；MLA 一行的计算口径
在下一小节说明，它不能套用 :math:`2 N_l H_{kv} d_h b` 的标准公式。

多头潜在注意力：压缩潜在表示
----------------------------

GQA 与 MQA 的思路是减少 KV 头的数量，本质上仍在缓存每个 KV 头的完整键值向量。
**多头潜在注意力（Multi-Head Latent Attention, MLA）** 走的是另一条路：先把隐藏状态
压缩成一个低维潜在向量，只缓存这个潜在向量，需要时再投影回各头的键和值。DeepSeek-V2
与 DeepSeek-V3 采用了这一结构。

设某层输入隐藏状态为 :math:`h_t \in \mathbb{R}^{d_{\mathrm{model}}}`，MLA 的键值路径
可以概括为：

.. math::

   c_t^{KV} = W_{DKV} h_t \in \mathbb{R}^{d_c}

.. math::

   K_t^{C} = W_{UK} c_t^{KV}, \qquad V_t^{C} = W_{UV} c_t^{KV}

其中 :math:`d_c` 是 KV 潜在维度（DeepSeek-V2 中 ``kv_lora_rank = 512``），
:math:`W_{DKV}` 做下投影，:math:`W_{UK}` 与 :math:`W_{UV}` 做上投影并生成各头的键值。
查询侧同样先投影到低维查询潜在向量，再拆成内容部分与位置部分。为了保留位置信息，MLA
采用解耦的旋转位置编码（RoPE）：额外从 :math:`h_t` 生成一个维度为 :math:`d_h^R` 的
旋转键向量 :math:`k_t^R` （DeepSeek-V2 中 ``qk_rope_head_dim = 64``），它不经过低秩压缩，
直接与潜在向量一起缓存。于是每 Token 每层真正写入缓存的只有两部分：

.. math::

   \underbrace{c_t^{KV}}_{d_c\ \text{维潜在向量}}
   \quad + \quad
   \underbrace{k_t^R}_{d_h^R\ \text{维 RoPE 键}}

DeepSeek-V2 有 60 层，:math:`d_c = 512`，:math:`d_h^R = 64`，按 BF16 计算每 Token 的
KV 缓存为：

.. math::

   60 \times (512 + 64) \times 2\ \mathrm{Bytes}
   = 69{,}120\ \mathrm{Bytes} \approx 67.5\ \mathrm{KiB}

这个数字不能与 Qwen2.5-7B 的 56 KiB 直接比较，因为两者的层数、宽度与容量定位完全不同。
有意义的对照是同一配置下的标准多头结构：若 DeepSeek-V2 的 60 层、128 个查询头、头维度
128 使用 MHA，每 Token 缓存约为 :math:`2 \times 60 \times 128 \times 128 \times 2 = 3.75
\mathrm{MiB}`，MLA 的理论缓存约为其 1/57。论文报告相对上一代 DeepSeek 67B 有大幅 KV
缓存下降，具体比例取决于基线配置与统计口径；从公式出发核算自己的模型配置，比记住某个
宣传数字更可靠。

缓存变小的同时，MLA 把计算变成了另一种形状。若每步都把 :math:`c_t^{KV}` 上投影成完整
的 K、V 再做注意力，就会重新产生与标准注意力相当的投影计算和中间张量。为此，MLA 的
推理实现通常采用 **矩阵吸收（Matrix Absorption）**：利用注意力对线性变换的结合律，把
生成键的 :math:`W_{UK}` 吸收进查询投影，把生成值的 :math:`W_{UV}` 吸收进输出投影，
直接在潜在空间 :math:`c^{KV}` 上计算注意力分数和加权和；位置相关的 :math:`k_t^R`
无法被吸收，仍按解耦 RoPE 的方式单独计算后相加。这样既保留了低秩压缩的缓存优势，
又避免在每层物化完整的 K、V 张量。

.. note::

   MLA 不是一个可以套到任意模型上的“量化”开关。它改变了注意力的参数结构，需要模型在
   预训练阶段就按 MLA 设计，并且推理引擎的注意力内核要支持潜在向量、解耦 RoPE 与矩阵
   吸收的计算方式。评估 MLA 模型时，应分别确认缓存大小、内核是否走吸收路径以及精度
   表现，不能只看参数量或发布时的吞吐数字。

FlashAttention：减少 HBM 往返
=============================

朴素注意力为什么慢
------------------

:ref:`第 5 章 <chapter-05>` 已经从显存占用的角度介绍了 FlashAttention，这里从算子执行的角度重新展开。GPU 的
存储层次中，HBM 容量大但带宽有限，片上 SRAM（寄存器与共享内存）带宽高但容量很小。以
H100 为例，HBM3 带宽约 3.35 TB/s，而单个 SM 的共享内存只有约 228 KiB；注意力头维度
:math:`d_h = 128` 时，一个 :math:`128 \times 128` 的 BF16 分数块就要 32 KiB，可以放进
共享内存，但整行长度 8192 的分数矩阵有 2 MiB，只能放在 HBM。

朴素实现的问题在于它把中间结果反复写回 HBM。以 PyTorch 的逐算子写法为例，一次前向至少
经历：计算分数矩阵并写入 HBM，读回做缩放与掩码，写入掩码后的分数，读回做 Softmax 并
写回概率矩阵，再由 :math:`PV` 读回。对 8192 Token、28 个头的 Qwen2.5-7B 单层，完整
分数矩阵约 3.76 GB；即使按因果掩码只算一半，多次往返的流量也达到数十 GB 量级，并且
还会产生同样量级的临时显存峰值。这些流量并不改变数学结果，却让 GPU 把大量时间花在搬运
而不是计算上。

FlashAttention 的核心主张是“IO 感知”：改变计算顺序和中间结果的存放位置，让分数矩阵
始终留在片上，不落回 HBM；同时保持结果与标准注意力精确一致，不做近似。

分块计算与在线 Softmax
----------------------

**分块计算（Tiling）** 是 FlashAttention 的执行骨架。它把查询矩阵按行切成大小为
:math:`B_r` 的块，把键值矩阵按列切成大小为 :math:`B_c` 的块；每个线程块负责一个查询块，
依次遍历所有键值块。在每个小块内，先把 :math:`Q_i`、:math:`K_j`、:math:`V_j` 载入
SRAM，计算 :math:`S_{ij} = Q_i K_j^{\top}`，在片上完成缩放、掩码与部分 Softmax，再
立刻乘以 :math:`V_j` 累加到输出。

难点在于 Softmax 需要整行的归一化因子：分母是整行所有 :math:`\exp(S_{ij})` 的和，
而遍历键值块时不可能一次性看到整行。FlashAttention 用 **在线 Softmax（Online Softmax）**
解决这个问题：对每个查询行维护三个滑动状态——当前最大值 :math:`m`、指数和
:math:`l`、未归一化的输出累加器 :math:`O`。当处理新的分数块 :math:`S_{ij}` 时，先更新
最大值：

.. math::

   m_{\mathrm{new}} = \max\left(m_{\mathrm{old}},\ \max_{k \in \text{块 } j} S_{ik}\right)

再用缩放因子 :math:`\alpha = \exp(m_{\mathrm{old}} - m_{\mathrm{new}})` 修正旧状态，
并加入本块的贡献：

.. math::

   l_{\mathrm{new}} = \alpha \, l_{\mathrm{old}}
   + \sum_{k \in \text{块 } j} \exp(S_{ik} - m_{\mathrm{new}})

.. math::

   O_{\mathrm{new}} = \alpha \, O_{\mathrm{old}}
   + \sum_{k \in \text{块 } j} \exp(S_{ik} - m_{\mathrm{new}}) \, V_j[k]

遍历完所有键值块后，最终输出为 :math:`O / l`。减掉当前最大值再取指数保证数值稳定，
而“先按旧最大值累加、发现更大值后整体缩放”的修正方式使各块结果可以按任意顺序合并，
无需预知整行最大值。这一算法最早由 Milakov 与 Gimelshein 在 2018 年提出，FlashAttention
把它带到了 IO 感知的分块 kernel 中。

.. mermaid::

   flowchart LR
       subgraph HBM[高带宽显存 HBM]
           Q[查询块 Q_i]
           KV1[键值块 K_j, V_j]
           KV2[下一键值块]
       end
       subgraph SRAM[片上 SRAM]
           S[分数块 S_ij]
           M[在线 Softmax 状态<br/>m, l]
           O[输出累加器 O_i]
       end
       Q --> S
       KV1 --> S
       S --> M
       S --> O
       M -->|缩放因子 α| O
       KV2 -->|继续遍历| S
       O --> OUT[最终写回 HBM：O_i / l]

图中每个查询块只把 Q、K、V 的小块搬进 SRAM，分数块与概率块从不写入 HBM，最后只写回
输出块与每行的统计量。因果掩码也有额外好处：当某个键值块的所有位置都位于当前查询块之后时，
整个块可以直接跳过，不加载也不计算；对角线上的块才需要逐个位置施加掩码。

与朴素实现相比，FlashAttention 不减少 :math:`O(L^2)` 的矩阵乘计算量，也不减少 KV 缓存
容量，它减少的是中间矩阵的 HBM 读写与峰值显存。额外显存从与 :math:`L^2` 成正比降为
与 :math:`L` 成正比（保存输出和每行最大值、指数和）。由于前面算出 8K Prefill 的单层
分数矩阵可达数 GB，这一变化不仅是速度优化，也是长序列 Prefill 能否在单卡上执行的前置
条件。对于短序列或小模型，朴素实现与融合实现的差距可能不大，分块与掩码处理还会带来
固定开销；FlashAttention 的收益随序列长度和带宽压力增大而更明显。

FlashAttention 的版本演进
-------------------------

原始 FlashAttention 论文由 Dao 等人发表于 2022 年，重点是 IO 感知的分块前向与反向算法，
并利用重算避免在反向传播中保存 :math:`L \times L` 的中间矩阵。随后 FlashAttention-2
改进了工作划分与并行策略，减少非矩阵乘操作、提高长序列下的占用率，论文报告在 A100 上
相对第一代有明显的端到端加速。FlashAttention-3 面向 Hopper 架构，利用 TMA 异步拷贝、
WGMMA 与 warp 专门化，把矩阵乘与 Softmax 计算流水重叠，并探索了 FP8 下的精度与速度
权衡。

这些版本都保持精确注意力的数学语义，差异主要在目标 GPU 架构、指令流水、分块策略与
支持的数据类型。对使用者来说，更重要的是确认所用推理引擎在当前 GPU、头维度、数据类型、
因果掩码与分页布局下是否真正启用了对应的内核，而不是只在配置里看到 ``flash_attn`` 字样。
某些头维度或 KV 布局可能回退到非融合路径，性能会与预期不同。

Decode 阶段的注意力：并行度与分页
=================================

Decode 的并行度困境
-------------------

FlashAttention 解决了 Prefill 的中间矩阵问题，但直接把它用到 Decode 上会遇到另一个瓶颈：
并行度不足。Decode 时每条序列只有一个查询 Token，查询矩阵只有一行，分块时只有一个查询块。
若核函数的线程块网格只按“批次 × 查询头”划分，那么单条序列、28 个头的 Qwen2.5-7B 只能
产生 28 个线程块，而 H100 有 132 个 SM，L4 也有 58 个 SM；在长上下文下每个线程块还要
顺序扫描全部 :math:`S` 个 KV。结果是大批 SM 空转，显存带宽也打不满。

批次增大可以增加线程块数量，但线上服务经常遇到低并发或单条长上下文请求；即使批次为
32，28 个头乘以 32 条序列虽然足以填满 SM，每条序列的 KV 读取仍可能因为头数较少或 GQA
共享而出现负载不均。**FlashDecoding** 提出的办法是沿 KV 序列维度做切分，用更多并行
线程块分担同一条序列的长历史。

Split-KV 与归约
---------------

具体做法是把长度为 :math:`S` 的 KV 缓存切成 :math:`P` 段，每段由一个独立的线程块处理。
每个线程块对自己的 KV 段计算局部最大 :math:`m_p`、局部指数和 :math:`l_p` 与局部输出
累加器 :math:`O_p`；随后由一个轻量的归约步骤把所有分段的结果合并：

.. math::

   m = \max_p m_p, \qquad
   l = \sum_p \exp(m_p - m) \, l_p

.. math::

   O = \sum_p \exp(m_p - m) \, O_p, \qquad
   \mathrm{out} = O / l

这和在线 Softmax 的合并规则完全一致，只是合并的对象从“键值块”变成了“并行线程块的
部分结果”。切分后，即使批次为 1、查询头只有 28 个，也能产生 :math:`28P` 个线程块，
把长历史分配给所有 SM。分段数量 :math:`P` 是关键参数：太小不足以填满 GPU，太大则每个
线程块只处理很短一段，重复加载 Q、归约中间的 :math:`O_p` 以及启动额外内核的开销都会
上升。实际引擎通常根据批次大小、序列长度、头数与目标 GPU 的 SM 数量做启发式选择；
vLLM、FlashInfer 与 TensorRT-LLM 都提供了各自的 Split-KV 或分块 Decode 注意力实现。

.. mermaid::

   flowchart LR
       K0[KV 段 0] --> B0[线程块 0<br/>m0, l0, O0]
       K1[KV 段 1] --> B1[线程块 1<br/>m1, l1, O1]
       K2[KV 段 2] --> B2[线程块 2<br/>m2, l2, O2]
       K3[KV 段 P-1] --> B3[线程块 P-1<br/>mP-1, lP-1, OP-1]
       B0 --> R[归约内核<br/>合并 m, l, O]
       B1 --> R
       B2 --> R
       B3 --> R
       R --> OUT[归一化输出 O / l]

图中 P 个线程块并行读取同一序列的不同 KV 段，每个块只产生自己的局部统计量与输出，
归约内核再按在线 Softmax 的规则合并。这一模式特别适合长上下文、低并发的 Decode；当
批次已经很大时，并行度往往由批次和头数提供，增加切分段数反而可能增加开销。

分页 KV、变长批次与混合批次
---------------------------

真实推理引擎的注意力内核还要同时处理三类复杂情况，它们来自 :ref:`第 5 章 <chapter-05>` 与 :ref:`第 6 章 <chapter-06>` 的显存管理和
调度机制。

第一是分页 KV。KV 缓存按固定大小的块管理，例如每块存放 16 个 Token，逻辑上连续的序列
在物理显存中由多个不连续的块组成，内核在遍历 KV 时需要通过块表把逻辑位置映射到物理地址。
这不能改变注意力的数学结果，但会影响内存访问模式：块内仍然连续，适合向量化加载；块与块
之间可能不连续，需要额外的间接寻址。内核通常把块表一次性读入共享内存或寄存器，并按块
组织循环，尽量让同一 warp 的访存落在连续地址上。

第二是变长批次。同一批次中不同序列的上下文长度各异，朴素做法是按最长序列补齐并用掩码
屏蔽，会浪费带宽与计算。高性能内核使用每条序列的实际长度与起始偏移，只为有效 KV 发起
读取和计算；对于长度差异很大的批次，还可以按长度分桶或在调度层做选择。分页 KV 让每个
序列拥有独立的块表，天然适合这种变长表示。

第三是混合批次与 Chunked Prefill。:ref:`第 6 章 <chapter-06>` 提到，一个迭代步里可能同时有若干条 Decode
序列和若干块 Prefill。对内核来说，这些请求的查询长度不同：Decode 的 :math:`L_q = 1`，
Prefill 块的 :math:`L_q` 可能是一两千个 Token，并且 Chunked Prefill 的块还要读取前面
已经写入缓存的前缀、对本块内部施加因果掩码。引擎通常为每个请求维护查询起始位置、上下文
长度与块表等元数据，由统一或特化的内核按元数据执行；不同引擎与后端的拆分方式不同，有的
在一次启动中混合处理，有的把 Prefill 与 Decode 拆成不同内核再合并批次结果，具体行为
应以其版本文档和性能分析为准。

第四是 GQA 的 KV 共享。对同一组内的多个查询头，K、V 只需加载一次。若内核没有利用这一
点，而是为每个查询头重复读取同一份 KV，就把 GQA 的带宽收益浪费掉了一部分。成熟内核会把
KV 加载到共享内存或寄存器后供组内查询头复用，但查询头与 KV 头在张量中的排布、是否使用
融合 QKV 投影、以及是否支持异步拷贝，都会影响实际表现。

性能估算：以 Qwen2.5-7B 为例
============================

Prefill 中注意力占多少计算
--------------------------

把前面公式代入 Qwen2.5-7B 的配置：:math:`N_l = 28`，:math:`d_{\mathrm{model}} = 3584`，
参数量约为 7.6 B。线性层的计算量约为 :math:`2 N L`，因果注意力的有效计算量约为
:math:`2 N_l L^2 d_{\mathrm{model}}`。不同输入长度下的算术估算如下表，所有数字都是理想
算术量，不是延迟预测，也没有计入 Softmax 中的指数运算、归一化与掩码开销。

.. list-table:: 不同 Prefill 长度下的注意力与线性层计算量（Qwen2.5-7B BF16，算术估算）
   :header-rows: 1

   * - 输入长度 :math:`L`
     - 线性层计算量
     - 因果注意力计算量
     - 注意力占两者之和
     - 线性层占比
   * - 1K
     - 约 15.6 TFLOP
     - 约 0.21 TFLOP
     - 约 1.3%
     - 98.7%
   * - 4K
     - 约 62.3 TFLOP
     - 约 3.4 TFLOP
     - 约 5.2%
     - 94.8%
   * - 8K
     - 约 124.5 TFLOP
     - 约 13.5 TFLOP
     - 约 9.8%
     - 90.2%
   * - 32K
     - 约 498 TFLOP
     - 约 216 TFLOP
     - 约 30%
     - 70%
   * - 128K
     - 约 1,992 TFLOP
     - 约 3,456 TFLOP
     - 约 63%
     - 37%

有两点值得注意。第一，在 1K 到 8K 的常见上下文里，注意力的矩阵乘计算量只占整体的一小部分，
大头仍在 QKV 投影、输出投影与前馈网络等线性层；但注意力对显存带宽和临时显存的压力远高于
它的计算占比，朴素实现仍可能拖慢 Prefill。第二，当上下文进入 32K、128K，注意力计算量按
长度平方增长，很快超过线性层成为主要计算来源；此时 FlashAttention 的减少访存收益、因果
掩码跳块与分块策略会直接决定长上下文 Prefill 的可行性和速度。

Decode 中注意力占多少带宽
--------------------------

Decode 的账本更直接。仍以 Qwen2.5-7B BF16 在 L4（峰值带宽约 300 GB/s）为例，权重读取
约 14.2 GiB，对应下界约 50.7 ms；KV 读取量随活跃序列数 :math:`B` 与每条序列上下文长度
:math:`S` 线性增长，每 Token 缓存 56 KiB。下表固定 :math:`B = 32`，只计算注意力需要读取的
KV 字节数与其带宽下界，不包含权重读取、注意力计算与内核开销。

.. list-table:: 32 条序列 Decode 时注意力 KV 读取下界（Qwen2.5-7B BF16，L4 300 GB/s，算术估算）
   :header-rows: 1

   * - 每条序列长度 :math:`S`
     - 单步 KV 读取量
     - KV 读取时间下界
     - 权重读取时间下界
     - KV 相对权重的倍数
   * - 1K
     - 约 1.75 GiB
     - 约 6.3 ms
     - 50.7 ms
     - 约 0.12×
   * - 4K
     - 约 7 GiB
     - 约 25 ms
     - 50.7 ms
     - 约 0.49×
   * - 8K
     - 约 14 GiB
     - 约 50 ms
     - 50.7 ms
     - 约 0.99×
   * - 32K
     - 约 56 GiB
     - 约 201 ms
     - 50.7 ms
     - 约 4.0×

这张表与 :ref:`第 6 章 <chapter-06>` 的批大小表相互补充：短上下文时，权重读取占主导，增大批次主要是把权重读取
摊薄；当上下文达到 8K 左右，32 条序列的 KV 读取量已经与权重相当；到 32K 时 KV 读取是
权重的 4 倍，单步时间下界超过 200 ms，远超交互式服务能接受的 TPOT。这也解释了为什么
长上下文服务需要同时从多个方向优化：GQA 或少头数降低每 Token 缓存，KV 量化进一步缩小
每元素字节数，分页与前缀缓存提高显存利用率，MLA 则从结构上压缩每 Token 的缓存表示。
注意力算子本身无法改变这张表中的 KV 字节数，它能做的是让这些读取更接近峰值带宽，并且
在 Decode 时用 Split-KV 等方式把并行度补足。

.. note::

   表中的 GiB 与 GB 混用沿用了前文的算术口径：56 KiB × 1024 × 32 按二进制单位得到
   1.75 GiB，再按 300 GB/s 的峰值带宽折算时间，数量级用于说明趋势而非精确预测。真实
   内核的有效带宽通常低于峰值，且注意力还包括 Softmax、指数运算、归约与块表寻址开销，
   实际延迟会高于表中下界。

引擎中的注意力后端与调优
========================

不同推理引擎会封装多个注意力后端，常见组合包括 FlashAttention 系列、FlashInfer、Triton
实现的融合内核以及针对特定硬件的厂商内核。以 vLLM 为例，较新的版本提供可选择的注意力
后端配置，具体选项名称与默认值随版本变化；SGLang 常通过 FlashInfer 或 FlashAttention
后端执行注意力；TensorRT-LLM 使用为 NVIDIA GPU 深度定制的融合注意力内核；llama.cpp
则提供 FlashAttention 开关与量化 KV 支持。选择后端时，需要关注以下条件是否被支持：

- GPU 架构与 CUDA 版本：Hopper 的异步拷贝与 WGMMA、Ada 的 FP8、Ampere 的 BF16 等特性
  并非所有内核都覆盖。
- 头维度与数据类型：常见的 64、128 头维度支持最好，特殊维度可能触发回退；FP8 或 INT8
  注意力需要内核与缩放因子支持。
- KV 布局：分页块大小、GQA 头分组、连续与非连续 KV，都会影响内核能否走快速路径。
- 查询形态：Prefill、Decode、Chunked Prefill 混合批次、投机解码的多查询验证，可能需要
  不同的特化内核。
- 是否启用 CUDA Graph：小批次 Decode 下，内核启动开销可能显著影响端到端时间，性能分析
  时需说明是否使用图捕获。

调优时不要只看端到端 Token 吞吐。建议用 Nsight Systems 或 PyTorch Profiler 采集若干
典型请求，确认注意力内核在总时间中的占比、实际达到的显存带宽、SM 占用率与内核名称；
再对比不同上下文长度与批次下的变化。如果端到端延迟高但注意力内核只占很小一部分，优化
方向可能在线性层、调度或 CPU 开销；如果注意力占比高且带宽利用率低，才值得检查分块参数、
Split-KV 策略、GQA 实现与后端选择。观测时应固定模型、精度、输入输出长度、并发与预热
状态，与 :ref:`第 4 章 <chapter-04>` 的压测方法保持一致。

常见陷阱
========

- 认为 FlashAttention 减少了注意力的计算量或 KV 缓存。它保持 :math:`O(L^2)` 的精确注意力
  计算，也不改变每 Token 的 KV 大小，减少的是中间矩阵的 HBM 读写与峰值显存。
- 把在线 Softmax 当成近似算法。它只是改变分块累加与归一化的顺序，数学结果与标准
  Softmax 等价，数值误差来自浮点舍入而非算法近似。
- 认为 GQA、MQA 可以随时替换。它们改变模型结构，需要模型在训练或继续预训练阶段适配；
  在推理时直接把 MHA 权重改成 GQA 会破坏模型输出。
- 用标准公式计算 MLA 的 KV 缓存。MLA 缓存的是潜在向量与解耦 RoPE 键，不能代入
  :math:`2 N_l H_{kv} d_h b`；同时要确认实现是否使用矩阵吸收，避免重复物化 K、V。
- 只看注意力计算量而忽略访存。Prefill 在短序列下注意力计算占比不高，但朴素实现的
  :math:`L^2` 中间矩阵可能成为显存与带宽瓶颈；Decode 的算术强度只有组大小量级，
  几乎总是带宽受限。
- 忽略 Decode 的并行度。小批次、单条长上下文时，仅按批次和头数划分线程块可能让大量 SM
  空转，Split-KV 或 FlashDecoding 的收益正是在这种场景出现；大批次下盲目增大分块数反而
  增加归约开销。
- 把公开 benchmark 的数字直接外推到自己的模型。注意力内核表现依赖 GPU 架构、头维度、
  KV 布局、批次、上下文长度与后端版本，必须在目标环境实测。
- 忽略分页 KV 与混合批次的内核支持。调度器支持 Chunked Prefill 不代表注意力内核能高效
  执行混合批次；若实现回退到逐个请求处理或补齐到最长序列，收益可能被抵消。
- 以为量化 KV 可以无条件叠加在所有内核上。KV 量化会改变数据类型与缩放因子的计算方式，
  需要注意力内核支持；启用后还应重新检查精度与注意力数值稳定性。

延伸阅读
========

- Dao 等人，FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness，
  NeurIPS 2022：分块注意力与 IO 感知算法
  <https://arxiv.org/abs/2205.14135>
- Dao，FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning，
  2023：工作划分与并行度改进
  <https://arxiv.org/abs/2307.08691>
- Shah 等人，FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision，
  2024：Hopper 架构上的异步流水与低精度
  <https://arxiv.org/abs/2407.08608>
- Dao 等人，Flash-Decoding for long-context inference，2023：Decode 阶段沿 KV 维度
  切分的并行注意力
  <https://crfm.stanford.edu/2023/10/12/flashdecoding.html>
- Ainslie 等人，GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints，EMNLP 2023：GQA 结构与从 MHA 升级的方法
  <https://arxiv.org/abs/2305.13245>
- Shazeer，Fast Transformer Decoding: One Write-Head is All You Need，2019：MQA
  <https://arxiv.org/abs/1911.02150>
- DeepSeek-AI，DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts
  Language Model，2024：MLA 结构、解耦 RoPE 与推理优化
  <https://arxiv.org/abs/2405.04434>
- Kwon 等人，Efficient Memory Management for Large Language Model Serving with
  PagedAttention，SOSP 2023：分页 KV 与其注意力内核
  <https://arxiv.org/abs/2309.06180>
- vLLM v0.35.0 仓库：注意力后端与分页 KV 实现参考
  <https://github.com/vllm-project/vllm/tree/v0.35.0>

本章小结
========

- 注意力在 Prefill 阶段计算量按序列长度平方增长，朴素实现还会物化 :math:`L \times L`
  中间矩阵并反复读写 HBM；在 Decode 阶段每条序列每步只读取历史 KV，算术强度约为
  :math:`2 G / b`，BF16 下等于每组查询头数，典型值为 1 到 8，强烈受显存带宽限制。
- 压缩 KV 的结构沿“减少 KV 头数、降低每头维度或压缩表示”展开：MHA 每头独立，MQA 全部共享，
  GQA 按组共享；GQA 在质量与缓存之间取得折中，Qwen2.5-7B 用 4 个 KV 头服务 28 个查询头，
  每 Token 缓存 56 KiB。
- MLA 用低秩潜在向量缓存键值，并额外缓存维度较小的解耦 RoPE 键；其缓存公式与标准注意力
  不同，推理实现通常配合矩阵吸收避免物化完整 K、V，需模型结构与内核共同支持。
- FlashAttention 通过分块计算与在线 Softmax，把分数矩阵保留在片上 SRAM，不改变数学结果与
  KV 容量，但把中间显存从 :math:`O(L^2)` 降到 :math:`O(L)`，并显著减少 HBM 往返访问。
- Decode 阶段的小批次并行度不足，FlashDecoding 或 Split-KV 沿 KV 序列维度切分，再按在线
  Softmax 规则归约；分页 KV、变长批次、混合批次与 GQA 共享读取是真实内核必须处理的约束。
- 定量估算表明，Qwen2.5-7B 在 8K 上下文中注意力计算约占 Prefill 总量的一成，但 Decode
  时 32 条序列的 KV 读取已与权重相当，32K 时达到权重的数倍；优化需结合长度、并发与硬件
  带宽，在结构压缩、算子实现与调度之间选择，并用目标环境实测验证。

下一章讨论量化：它既能降低权重与 KV 的数据类型宽度，也会改变注意力内核的计算路径与数值
特性，参见 :ref:`第 8 章 <chapter-08>`。
