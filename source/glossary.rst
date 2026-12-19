==========================================
术语表
==========================================

本表收录全书反复出现的核心术语，正文首次出现时以加粗形式给出。

.. glossary::

   首字延迟（Time to First Token, TTFT）
      从请求提交到收到第一个输出 Token 的时间，包含排队、Prefill 与网络传输等开销，
      决定交互式应用开始响应的时间。

   每输出 Token 延迟（Time Per Output Token, TPOT）
      Decode 阶段平均每生成一个输出 Token 的耗时，与 ITL 密切相关，通常不包含首 Token
      的等待时间。

   端到端延迟（End-to-End Latency）
      从请求提交到收到最后一个输出 Token 的总时间，近似等于 TTFT 加上后续
      N - 1 个 Token 间隔之和。

   吞吐量（Throughput）
      单位时间内系统完成的请求数或生成的 Token 数，通常以 tokens/s 或 requests/s
      计量；报告时需说明输入、输出或总量的口径。

   有效吞吐量（Goodput）
      在满足服务等级目标（SLO）达标率要求的前提下，系统或每张 GPU 能达到的最大吞吐，
      用于避免只看原始吞吐而忽略延迟约束。

   Prefill
      推理的第一个阶段，并行处理输入提示词并填充 KV 缓存，生成首 Token 的 logits。

   Decode
      推理的第二个阶段，逐 Token 自回归生成输出，小批次时通常受显存带宽限制。

   KV 缓存（KV Cache）
      缓存每一层注意力键（Key）与值（Value）张量，避免 Decode 阶段重复计算历史 Token；
      其大小随层数、KV 头数、头维度、序列长度与并发数增长。

   批处理（Batching）
      把多个请求合并为一个批次共同计算，使一次权重读取服务更多 Token，以提高吞吐量
      和 GPU 利用率。

   连续批处理（Continuous Batching）
      以迭代步为粒度动态加入和移出请求的调度策略，避免静态批处理中短请求等待长请求，
      用于提升推理吞吐量。

   迭代级调度（Iteration-Level Scheduling）
      以每个 Decode 迭代步而不是整条请求为粒度做调度决策，使完成的序列及时退出、
      新请求及时加入。

   分页注意力（PagedAttention）
      借鉴虚拟内存分页思想，将 KV 缓存切分为固定大小的块并通过块表管理，以减少碎片
      并支持跨请求共享。

   Chunked Prefill
      把长输入的 Prefill 拆成多个块，分步与 Decode 请求混合调度，以降低长 Prefill 对
      Decode 延迟的冲击。

   Prefill-Decode 分离（Prefill-Decode Disaggregation）
      将 Prefill 与 Decode 部署到不同的 GPU 池，独立扩缩容与并行，并通过网络传输 KV 缓存，
      以减少两类负载的资源争用。

   算术强度（Arithmetic Intensity）
      计算操作的浮点运算量与此过程所需的数据搬运量之比，用于判断负载属于算力受限
      还是显存带宽受限。

   显存带宽（Memory Bandwidth）
      GPU 显存与计算单元之间单位时间可传输的数据量，决定小批次 Decode 等数据搬运受限
      负载的速度上限。

   投机解码（Speculative Decoding）
      用小模型或启发式方法先生成候选 Token，再由目标模型并行验证的加速方法，在候选
      接受率高时可减少目标模型的前向次数。

   高带宽显存（High Bandwidth Memory, HBM）
      通过堆叠 DRAM 与宽总线提供高显存带宽的存储技术，是数据中心 GPU 的主流显存类型，
      容量与带宽分别约束模型并发和每步数据搬运速度。

   显存容量（GPU Memory Capacity）
      单张 GPU 可用的显存总量，决定模型权重、KV 缓存、激活值与运行时开销能否同时容纳，
      直接影响最大并发序列数。

   流式多处理器（Streaming Multiprocessor, SM）
      NVIDIA GPU 中组织计算与存储资源的基本单元，内部包含 CUDA Core、Tensor Core、
      共享内存与寄存器，并由调度器以 warp 为单位调度线程。

   张量核心（Tensor Core）
      NVIDIA GPU 中执行小块矩阵乘累加运算的专用单元，是 BF16、FP16、FP8 等低精度矩阵
      算力的主要来源，需要 kernel 按瓦片形状组织数据才能接近峰值吞吐。

   Roofline 模型（Roofline Model）
     以算术强度为横轴、可达性能为纵轴的性能上界模型，用峰值算力与显存带宽两条约束
     判断负载属于算力受限还是显存带宽受限。

   激活值（Activation）
     前向传播中各层产生的中间张量，推理时随每步处理的 Token 数、隐藏维度与临时缓冲
     变化，Prefill 长输入时峰值较高。

   张量并行（Tensor Parallelism）
     将单层矩阵乘的权重按行或列切分到多张 GPU 并协同计算的并行方式，可降低每卡权重
     与 KV 缓存占用，但每层需要集合通信交换部分结果。
