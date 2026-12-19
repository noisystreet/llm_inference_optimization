==========================================
术语表
==========================================

本表收录全书反复出现的核心术语，正文首次出现时以加粗形式给出。

.. glossary::

   首字延迟（Time to First Token, TTFT）
      从请求发出到收到第一个输出 Token 的时间，决定交互式应用的响应速度。

   每输出 Token 延迟（Time Per Output Token, TPOT）
      连续输出阶段平均每个 Token 的耗时，直接影响生成速度与用户体感。

   吞吐量（Throughput）
      单位时间内系统完成的请求数或生成的 Token 数，通常以 tokens/s 或 requests/s 计量。

   预填充（Prefill）
      推理的第一个阶段，并行处理输入提示词并填充 KV 缓存。

   解码（Decode）
      推理的第二个阶段，逐 Token 自回归生成输出，通常受显存带宽限制。

   KV 缓存（KV Cache）
      缓存每一层注意力键（Key）与值（Value）张量，避免解码阶段重复计算历史 Token。

   连续批处理（Continuous Batching）
      以迭代步为粒度动态加入和移出请求的调度策略，用于提升推理吞吐量。

   投机解码（Speculative Decoding）
      用小模型或启发式方法先生成候选 Token，再由目标模型并行验证的加速方法。
