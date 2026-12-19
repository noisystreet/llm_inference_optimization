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

   推理引擎（Inference Engine）
     负责把模型权重与请求转化为 Token 输出的核心运行时，包含请求调度、KV 缓存管理、
     模型执行与采样等组件；服务框架通常在其上封装 API、鉴权、监控与部署能力。

   服务等级目标（Service Level Objective, SLO）
     对服务延迟、吞吐或可用性设定的量化目标，例如 P99 首字延迟低于某阈值、TPOT 不超过
     某值；压测与容量规划通常以同时满足延迟约束的有效吞吐量为优化目标。

   前缀缓存（Prefix Caching）
     缓存已处理过的提示词前缀对应的 KV 缓存，使共享相同前缀的新请求跳过重复的 Prefill
     计算；多轮对话、少样本提示与检索增强生成等场景的复用率较高。

   基数注意力（RadixAttention）
     SGLang 提出的 KV 缓存复用机制，用基数树组织请求前缀并自动匹配、复用与淘汰共享
     前缀的缓存块，把前缀缓存的命中与回收纳入统一数据结构。

   量化（Quantization）
     用更低比特的整数或浮点格式表示模型权重、激活值或 KV 缓存，以降低显存占用与数据
     搬运量；常见格式包括 INT4、INT8、FP8、FP4，需在精度、吞吐与硬件支持间权衡。

   CUDA Graph
     NVIDIA CUDA 提供的图捕获机制，把一组 kernel 启动与内存操作记录为图后一次性提交，
     以减少小批次 Decode 中 Python 与驱动层的启动开销。

   算子融合（Operator Fusion）
     把多个相邻算子合并为一次 kernel 执行，减少中间张量读写与 kernel 启动次数；编译器
     与推理框架常用它降低访存开销并提高 GPU 利用率。

   流水线并行（Pipeline Parallelism）
     按层把模型切分到多张 GPU，各阶段以微批次流水执行；与张量并行相比通信量较小，
     但会引入流水线气泡并增加端到端延迟。

   专家并行（Expert Parallelism）
     把混合专家模型中的不同专家分布到多张 GPU，每个 Token 只路由到少量专家计算，
     用于在超大参数规模下分摊显存与计算；需要处理路由带来的负载不均与跨卡通信。

   约束解码（Constrained Decoding）
     在采样阶段按语法、JSON Schema 或正则表达式限制可选 Token，使输出满足预先给定的
     结构；实现方式包括语法状态机、掩码与压缩有限状态机等。

   GGUF
     llama.cpp 生态使用的模型文件格式，把权重、量化数据、分词器与元数据封装在单个文件中，
     便于在 CPU、Apple Silicon 与消费级 GPU 之间分发和加载。
