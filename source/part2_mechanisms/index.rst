.. _part-2:

==========================================
第二篇 机制：理解推理的每一毫秒
==========================================

本篇目标：拆开推理引擎的内部，理解 KV 缓存、批处理调度、注意力算子、量化、并行与投机解码各自解决什么问题，以及它们的代价。

.. toctree::
   :maxdepth: 1

   chapter_05_transformer_inference
   chapter_06_batching_scheduling
   chapter_07_attention_optimization
   chapter_08_quantization
   chapter_09_parallelism
   chapter_10_speculative_decoding
