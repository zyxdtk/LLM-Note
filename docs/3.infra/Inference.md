# 1. 大模型推理学习资料

- [LLM推理优化技术详解](https://zhuanlan.zhihu.com/p/655557420) 推理加速方法
- [github:vLLM](https://github.com/vllm-project/vllm) 高性能推理框架
- [NVIDIA/FasterTransformer](https://github.com/NVIDIA/FasterTransformer)
- [分析transformer模型的参数量、计算量、中间激活、KV cache](https://zhuanlan.zhihu.com/p/624740065)

# 大模型部署框架

- [54.7k] [vllm](https://github.com/vllm-project/vllm)
- [16.8k] [sglang](https://github.com/sgl-project/sglang)
- [150k] [ollama](https://github.com/ollama/ollama)
- [84.5] [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [21.9] [mlx](https://github.com/ml-explore/mlx)
- [14.8k] [ktransformers](https://github.com/kvcache-ai/ktransformers)
- [0] [lmstudio](https://lmstudio.ai/)


# 2. 大模型推理优化


大模型推理关注：延迟、吞吐和成本，优化分：改模型参数、单机优化、分布式优化。

- 改模型参数。
    - 量化
    - attention结构(mha、mqa、mla、sparse attention、 liner attention)
    - ffn结构(moe)
    - 其他结构(silu、rmsnorm)
    - 随机解码。
- 单机优化。LLM是io约束的。
    - 算子融合。qkv融合，bias融合。
    - 高性能算子。flash attention、高性能矩阵运算gemm。需要深入到kernel层面。
    - 内存管理。continuous batching、paged attention。
- 分布式优化。
    - 模型并行。tensor并行、pipeline并行、专家并行
    - 数据并行。zero3
    - 硬件特化。prefill和generate分离。

## 2.1. 改模型参数

### 2.1.1. 量化

#### 论文
- [2025.01] [Qrazor: Reliable and Effortless 4-bit LLM Quantization by Significant Data Razoring](https://arxiv.org/abs/2501.13331)
- [2024.08] [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](https://arxiv.org/abs/2408.11743)
- [2023.10] [LLM-FP4: 4-Bit Floating-Point Quantized Transformers](https://arxiv.org/abs/2310.16836)
- [2023.09] [Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs](https://arxiv.org/abs/2309.05516) AutoRound
    - [intel/auto-round](https://github.com/intel/auto-round)
- [2023.06] [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) AWQ
- [2022.10] [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) GPTQ
- [2022.08] [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
    - [LLM.int8(): 8-bit量化推理](https://arxiv.org/abs/2208.07339)
    - [LLM大模型之精度问题（FP16，FP32，BF16）详解与实践](https://zhuanlan.zhihu.com/p/657886517)
#### 工具
- [1.8k] [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor/)
- [730] [ModelCloud/GPTQModel](https://github.com/ModelCloud/GPTQModel)


### 2.1.2. attention结构

- [FlashMLA](https://github.com/deepseek-ai/FlashMLA) 

KV cache 压缩 / 稀疏注意力（2026）：

- [2026.10] [A Self-Pruning Transformer: Extreme KV-Cache Compression with Universal Attention](https://arxiv.org/pdf/2610.09051) 统一 decay 机制做自适应 KV 剪枝，10x 压缩且性能超未剪枝 oracle，16k 上下文 25x 压缩（IBM）
- [2026.09] [AVSG: Accelerated Vectorized Sparse Gather for Efficient KV Cache Offload in Sparse-Attention LLM Serving](https://arxiv.org/html/2609.37538v1) DSA 稀疏注意力的 KV offload 算子，向量化哈希匹配 + 跨步复用，94.8% buffer 命中率（华为）
- [2026.04] [HieraSparse: Hierarchical Semi-Structured Sparse KV Attention](https://arxiv.org/html/2604.16864v1) 分层半结构化稀疏 KV，利用 GPU 稀疏 tensor core，同稀疏度下 4.57x attention 加速（NTU）
- [2026.03] [Self-Indexing KVCache: Predicting Sparse Attention from Compressed Keys](https://arxiv.org/html/2603.14224v1) 1-bit VQ 压缩与检索统一，免外部索引，自定义 CUDA kernel 与 FlashAttention 集成

### 2.1.3. 并行解码

块扩散并行起草（2026 新范式，起草不再是自回归瓶颈）：

- [2026.10] [DLite: History-Free Speculative Decoding for Agentic AI](https://arxiv.org/abs/2610.23787) 无历史上下文起草，agentic 多轮场景接受长度比 DSpark 高 70%（SJTU）
    - [SJTU-DAI-Sys/DLite](https://github.com/SJTU-DAI-Sys/DLite)
- [2026.10] [SHARPDRAFT: Accelerating Long-Context Speculative Decoding with Cardinality-Aware Query Scaling](https://arxiv.org/pdf/2610.05106) 训练免调，修正长上下文 attention-mass 稀释，套在 DFlash/PARD/EAGLE3.1 上 2.59~3.19x（UNIST）
- [2026.09] [DSpine: Draft in Parallel, Condition Through Depth](https://arxiv.org/pdf/2609.36173v2) 因果条件注入贯穿 backbone 每层，Qwen3-8B 接受长度 3.77→4.82（+27.8%），SGLang 吞吐 +23.3%（腾讯优图）
    - [dspine-project.github.io](https://dspine-project.github.io)
- [2026.09] [ASPIRE: Asynchronous Batched Self-Speculative Decoding for Long-Context LLM Inference](https://arxiv.org/abs/2609.17943) 非同步批调度，每请求独立决定验证时机，1.70~4.58x（COLM 2026）
- [2026.08] DFlash 2（Inco AI + Z Lab）：DFlash 二代，块内 two-tap 动态卷积 + top-k 候选路径选择器。Qwen3.8-27B 单并发达 3.43x，接受长度 5.46 vs MTP 5.02
    - [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/)
    - [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
    - [NVIDIA NeMo DFlash2 在线训练](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/speculative/dflash/dflash2_core.md)
- [2026.07] [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/pdf/2607.05147.pdf) 半自回归起草 + 置信度调度验证（按存活概率动态裁剪验证长度），DeepSeek-V4 生产部署，比 MTP-1 提速 60~85%（DeepSeek）
    - 开源 DeepSpec 训练仓库；vLLM 已集成自适应验证（[vLLM Blog](https://vllm-project.github.io/2026/08/14/dspark-adaptive-verification.html)，并发 256 仍有收益）
    - [dspark-mlx](https://pypi.org/project/dspark-mlx/) Apple Silicon 移植
- [2026.06] [LMSYS: The next generation of speculative decoding: DFlash and Spec V2](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2) SGLang Spec V2 默认引擎 + overlap 调度消除 host 开销，Qwen3.5-397B 上 4.3x baseline、1.5x MTP
- [2026.06] [NVIDIA: Boost Inference Performance up to 15x on Blackwell Using DFlash](https://developer.nvidia.com/blog/boost-inference-performance-up-to-15x-on-nvidia-blackwell-using-dflash-speculative-decoding) gpt-oss-120b 15x；已发布 20 个 DFlash checkpoints（Qwen/Kimi/Llama/Gemma/gpt-oss），集成 SGLang/vLLM/TRT-LLM
- [2026.02] [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) 块扩散起草开山：单次前向并行生成整块草稿，KV 注入对齐目标模型，6x 无损加速、2.5x 优于 EAGLE-3（Z Lab/UCSD, ICML 2026）
    - [z-lab/dflash](https://github.com/z-lab/dflash)
    - [NeurIPS 2026 综述: Speculative Decoding 演化](https://neurips2026-speculative-decoding.vercel.app/)
- [2025.03] [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) 5.6倍加速
    - [hemingkx/SpeculativeDecodingPapers](https://github.com/hemingkx/SpeculativeDecodingPapers)
    - [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE) eagle-3相比原始有5.6倍加速
    - [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge)
    - [angelslim-benchmark](https://angelslim.readthedocs.io/zh-cn/latest/performance/speculative_decoding/benchmarks.html)
    - [eagle3部署：A100-cuda12.6-sglang0.4.6](https://zhuanlan.zhihu.com/p/1938989829766509156)
- [2024.01] [Unlocking Efficiency in Large Language Model Inference:A Comprehensive Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851) 综述
    - [万字综述 10+ 种 LLM 投机采样推理加速方案](https://www.53ai.com/news/finetuning/2024071109285.html)
- [2024.01] [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) 预估特征层
    - [论文解读】EAGLE：在特征层进行自回归的投机采样框架](https://zhuanlan.zhihu.com/p/15955544919)
    - [vllm-spec_decode](https://docs.vllm.ai/en/v0.9.0/features/spec_decode.html)
- [2024.01] [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) 加多个解码头，用topk解码多个token，用tree attention判定是否采纳。
- [2023.10] [Lookahead: An Inference Acceleration Framework for Large Language Model with Lossless Generation Accuracy](https://arxiv.org/abs/2312.12728) 用2D窗口维护多个ngram
- [2022.11] [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) 小模型预估，大模型判定是否采纳。计算量不变，但是可以并行化了。


## 2.2. 单机优化

### 2.2.1. attention

- [2025.01] [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005)
    - [flashinfer](https://github.com/flashinfer-ai/flashinfer)
- [2023.09] [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) PagedAttention,虚拟内存技术，分页。比朴素batch快22倍吞吐，比ft快4倍。
    - [vllm-project/vllm](https://github.com/vllm-project/vllm)
    - [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference)
- [2023.08] [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills
](https://arxiv.org/abs/2308.16369) Chunk Prefills 
    - [LLM推理优化 - Chunked prefills](https://zhuanlan.zhihu.com/p/14689463165)
- [2022.05] [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) FlashAttention，提速2.4倍
 

### 2.2.2. FFN


- [2023.06] [MoE: An Efficient Mixture of Experts for Large Language Models](URL_ADDRESS- [2023.06] [MoE: An Efficient Mixture of Experts for Large Language Models](https://arxiv.org/abs/2306.05087)
- [GEMM](https://github.com/iVishalr/GEMM) 矩阵算子优化
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) FP8矩阵算子优化
- [DeepEP](https://github.com/deepseek-ai/DeepEP) 专家并行


## 2.3. 分布式优化

生产部署实践（2026，vLLM/SGLang 博客）：

- [2026.10] [Serving DeepSeek-V4.1-Flash at Scale: P/D + Wide-EP on GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) 954K tok/s/GPU、7.9x 单机提升；prefill 小 DEP、decode Wide-EP + EPLB 负载均衡，通用引擎追平官方 DeepInfer
- [2026.10] [DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput](https://vllm-project.github.io/2026/10/07/deepseek-v41-flash.html) SWA bounded replay（prefix 命中只重放最后 128 token，TTFT -30%）+ MegaAttention/Mega-mHC 等 kernel 融合
- [2026.10] [Mistral Large 4 on vLLM](https://vllm.ai/blog/2026-10-29-mistral-large-4) NIXL P/D 分离、DCP/PCP 上下文并行扩 KV 容量 7.9x、HiSparse host 内存稀疏 KV offload、内置 DSpark
- [2026.07] [Kimi K3 day-0 on vLLM](https://vllm.ai/blog/2026-07-27-k3) KDA 混合线性注意力的 prefix cache（物理状态块与匹配粒度解耦）、MXFP4 MoE、TEP prefill 序列并行、agentic 场景 KV 保留策略
- [2026.08] [vLLM: DSpark adaptive verification](https://vllm-project.github.io/2026/08/14/dspark-adaptive-verification.html) 置信度调度把推测解码收益延展到并发 256，varlen decode CUDA graph

- [3FS](https://github.com/deepseek-ai/3FS) 分布式文件系统
- [2022.12] [Overlap Communication with Dependent Computation via Decomposition in Large Deep Learning Models](https://dl.acm.org/doi/abs/10.1145/3567955.3567959)
- [2022.11] [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) 
    - [大模型并行推理的太祖长拳：解读Jeff Dean署名MLSys 23杰出论文](https://zhuanlan.zhihu.com/p/660715870)
- [2022.07] [Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning](https://www.usenix.org/system/files/osdi22-zheng-lianmin.pdf)
- [大模型推理序列并行](https://zhuanlan.zhihu.com/p/9816504195)
- [序列并行DeepSpeed-FPDT](https://zhuanlan.zhihu.com/p/720387198)
- [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) PD分离
    - [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)