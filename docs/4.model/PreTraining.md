
## 1. 大模型学习资料

- [LLM学习1：大模型架构要点总结](https://zhuanlan.zhihu.com/p/648050614) 回忆基础知识
- [github:llm-viz](https://github.com/bbycroft/llm-viz)/[网页:bbycroft](https://bbycroft.net/llm)大模型结构可视化


## 2. 论文和开源库

### Qwen

- [2025.09] [Qwen3-Next：迈向更极致的训练推理性价比](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list)
- [2025.05] [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

### 2.1. DeepSeek

- [2026.06] [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) Manifold-constrained Hyper-Connections、混合注意力(CSA+HCA)、Muon优化器，面向百万token上下文
    - Hyper-Connections (HC/mHC): DeepSeek 内部技术报告，未公开。后续第三方扩展：[xHC (arXiv:2607.14530)](https://arxiv.org/abs/2607.14530)、[Stream Collapse Analysis (arXiv:2606.03483)](https://arxiv.org/abs/2606.03483)
    - DSA (DeepSeek Sparse Attention): 来自 DeepSeek-V3.2，无独立论文。后续优化：[LongCat Sparse Attention (arXiv:2608.01662)](https://arxiv.org/abs/2608.01662)、[PIVOT (arXiv:2607.24593)](https://arxiv.org/abs/2607.24593)
- [2024.12] [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437)/[github:DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) MLA、MOE、MTP、GRPO等
- [2024.05] [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
    - [工业界主流大语言模型后训练(Post-Training)技术总结](https://zhuanlan.zhihu.com/p/987052830)
- [2024.01] [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/pdf/2401.06066)
- [2024.01] [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) 

### 2.2. Google

- [2025.03] [Gemma 3 Technical Report](https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf) 多模态理解、蒸馏和量化

### 2.3. Openai

- [2025.08] [GPT-5 System Card](https://cdn.openai.com/gpt-5-system-card.pdf)
- [2024.03] [GPT-4 Technical Report](https://arxiv.org/pdf/2303.08774) 


### 2.4. 智谱AI

- [2026.02] [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) 从 Vibe Coding 到智能体工程
- [2024.07] [ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools](https://arxiv.org/pdf/2406.12793)
    - [GLM-4](https://github.com/THUDM/GLM-4)
- 注：GLM-5.1/5.2 暂无独立技术报告

### 2.5. Moonshot (Kimi)

- [2025.07] [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) MoE架构，Muon优化器实践(QK-Clip)
- 注：Kimi K3 暂无技术报告

### 2.6. MiniMax

- [2026.05] [The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence](https://arxiv.org/abs/2605.26494) MoE，229.9B总参数/9.8B激活，面向agentic部署
- 注：MiniMax-M3 暂无技术报告

### 2.7. 字节

- [ByteDance-Seed/seed-oss](https://github.com/ByteDance-Seed/seed-oss)

## 3. 大模型预训练核心模块

### 3.1. 数据预处理
- 数据清洗
    - [kenlm](https://kheafield.com/code/kenlm/) 速度快，占用内存小，支持多线程。用优质语料训练模型，然后用来过滤低质量语料。
        - [自然语言处理之数据平滑方法](https://blog.csdn.net/fuermolei/article/details/81353746) 第一种类型为政府给大家每人一笔或者几笔钱（如1和2），第二种为找父母要（如3和4），最后一种就是劫富济贫（如5-7）。比喻很好，最后kn平滑的公式图不对。
        - [Kenlm中使用的Modified Kneser-Ney 平滑方法和计算过程推演](https://zhuanlan.zhihu.com/p/406029473) 把kn的公式推演了一遍，跟上面文章的结合看会比较好理解。
        - [github:kenlm](https://github.com/kpu/kenlm) kenlm的c++实现,官方库
        - [github:kneser-ney](https://github.com/smilli/kneser-ney) kn的python实现
        - [Scalable Modified Kneser-Ney Language Model Estimation](https://kheafield.com/papers/edinburgh/estimate_paper.pdf) 比srilm用7.7%的ram和14%的时间。介绍了kn的优化。
        - [KenLM: Faster and Smaller Language Model Queries](https://kheafield.com/papers/avenue/kenlm.pdf) 介绍了kenlm的优化。trie数存储n-gram概率降序排列，bit-level压缩存储概率和backoff，变长编码存储n-gram索引。与计算边界条件概率、用sse指令并行计算、延迟backoff计算。mmio实现零拷贝加载。
- 数据去重 
- 文本标准化（大小写、标点等）
- 数据增强
    - [2024.12] [How to Synthesize Text Data without Model Collapse?](https://arxiv.org/abs/2412.14689) 合成数据比例与模型性能负相关，提出避免model collapse的合成数据策略
    - [2024.04] [Fewer Truncations Improve Language Modeling](https://arxiv.org/abs/2404.10830)
    - [2022.07] [Efficient Training of Language Models to Fill in the Middle](https://arxiv.org/abs/2207.14255)

### 3.2. Tokenization

介绍和代码库：

- [大模型基础组件 - Tokenizer](https://zhuanlan.zhihu.com/p/651430181)  详细介绍了bpe、bbpe、wordpiece、sentencepiece
- [huggingface/tokenizers](https://github.com/huggingface/tokenizers)

算法：

- byte-pair-encoding (BPE)  
    - [2016] [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) bpe用subword来处理oov问题。把词打散成char，词尾需要添加特殊字符<\w>。 通过合并最频繁出现的相邻子词对来迭代地构建更大的子词单元。
    - [github:subword-nmt](https://github.com/rsennrich/subword-nmt)
- WordPiece
    - [2016.10] [Google’s Neural Machine Translation System: Bridging the Gap
between Human and Machine Translation](https://arxiv.org/pdf/1609.08144) 基于lstm的8层encoder-decoder模型处理翻译任务,用到了残差。提出了wordpiece, 在词首添加_词首符号。通过概率最大化选择子词对。
- BBPE
    - [2019.09] [Neural Machine Translation with Byte-Level Subwords](https://arxiv.org/abs/1909.03341)
- SentencePiece
    - [github:google/sentencepiece](https://github.com/google/sentencepiece)  NFKC-based normalization, 
    - [2018.08] [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226) 
    - [2018.04] [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959) 每次训练时从概率分布中随机采样一种分割方式作为输入，而非固定使用最高概率分割。
    - [2019.10] [BPE-Dropout: Simple and Effective Subword Regularization](https://arxiv.org/abs/1910.13267)  以概率 p 随机跳过某些合并步骤。


### 3.3. 模型架构
- Transformer结构选择（Encoder/Decoder/Encoder-Decoder）
- 位置编码方案（绝对/相对位置编码）
    - [2024.01] [Extending LLMs’ Context Window with 100 Samples](https://arxiv.org/pdf/2401.07004)
    - rope
        - [2021.03] [Transformer升级之路：2、博采众长的旋转式位置编码](https://kexue.fm/archives/8265) 每2位做一个旋转，旋转角度为1/2^k, 其中k为位置。qk相乘之后相对距离越远，qk的乘积越小。
        - [旋转矩阵及左右乘的意义，看这一篇就够了](https://blog.csdn.net/weixin_45632220/article/details/117735223) 
- 归一化层选择（LayerNorm/RMSNorm）
    - [LayerNorm VS BatchNorm VS RMSNorm](https://zhuanlan.zhihu.com/p/694909672)
    - [Group Normalization](https://arxiv.org/pdf/1803.08494) 这里是图像中的norm，跟nlp中的还不太一样
    - [2019.10] [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) RMSNorm性能和LayerNorm相当，但是可以节省7%到64%的运算。
- 激活函数
    - [激活函数 Relu,Gelu,Mish,SiLU,Swish,Tanh,Sigmoid](https://blog.csdn.net/weixin_38649779/article/details/127647257) deepseek使用silu，SiLU具备无上界有下界、平滑、非单调的特性。SiLU在深层模型上的效果优于 ReLU。可以看做是平滑的ReLU激活函数。
- 长上下文
    - [2024.02] [Training-Free Long-Context Scaling of Large Language Models](https://arxiv.org/abs/2402.17463) dca
    - [2023.08] [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
        - [论文YaRN: Efficient Context Window Extension of Large Language Models笔记](https://zhuanlan.zhihu.com/p/683863159)


### 激活函数


- [2020.02] [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) SwiGLU。论文提到预训练不用dropout效果更好。GLU效果更好，作者解释不了，所以归因于上天眷顾
- [2017.10] [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)
- [2016.06] [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)


### 3.4. 注意力机制


- [缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA](https://spaces.ac.cn/archives/10091) 节约kv cache空间。
- [2024.01] [Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models](https://arxiv.org/abs/2401.04658)
    - [OpenNLPLab/lightning-attention](https://github.com/OpenNLPLab/lightning-attention)
    - [新一代注意力机制Lightning Attention-2：无限序列长度、恒定算力开销、更高建模精度](https://zhuanlan.zhihu.com/p/678552539)
- [2023.07] [TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer](https://arxiv.org/abs/2307.14995)
- [2020.01] [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) 线性注意力
    - [线性Attention的探索：Attention必须有个Softmax吗？](https://spaces.ac.cn/archives/7546)
    - [笔记：简单图解一下线性注意力机制](https://zhuanlan.zhihu.com/p/718156896) SSM(State Space Model) 实现了对每一个历史步骤的记录和压缩，但是忽略了具体的步数索引。
- [2019.04] [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) 稀疏注意力
    - [openai/sparse_attention](https://github.com/openai/sparse_attention)
    - [为节约而生：从标准Attention到稀疏Attention](https://spaces.ac.cn/archives/6853) 
    - [Transformer综述（一）：稀疏注意力](https://zhuanlan.zhihu.com/p/691296437)
    - [Sliding Window Attention（滑动窗口注意力）](https://blog.csdn.net/shizheng_Li/article/details/145809397)
    - [2023.09] [Mistral 7B](https://mistral.ai/news/announcing-mistral-7b)

### 3.5. 训练策略

- 优化器
    - [2025.02] [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) Muon优化器规模化训练
        - [KellerJordan/Muon](https://github.com/KellerJordan/Muon) 原始Muon (博客)
        - [muon blog](https://kellerjordan.github.io/posts/muon/)
    - [2025.07] [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) Moonshot Muon工程实践(QK-Clip)
    - [2026.01] [Convergence of Muon with Newton-Schulz](https://arxiv.org/abs/2601.19156) Muon+Newton-Schulz收敛性理论分析
    - [2026.05] [MONA: Muon Optimizer with Nesterov Acceleration](https://arxiv.org/abs/2605.26842) Muon+Nesterov加速
    - 优化器选择（Adam/AdamW/LAMB）
- 学习率调度（线性预热+余弦衰减）
- 批次策略（动态批处理/梯度累积）
- 混合精度训练（FP16/BF16）



### 3.6. 分布式训练

- [huggingface: Model Parallelism](https://huggingface.co/docs/transformers/v4.15.0/en/parallelism)
- 数据并行（Data Parallelism）
- 流水线并行（Pipeline Parallelism）
- 张量并行（Tensor Parallelism）
- 3D并行策略组合

### 3.7. 损失函数
- 语言建模损失（标准交叉熵）
- 掩码语言建模（MLM）
- 序列到序列损失
- 特殊token处理策略

### 3.8. 监控与调试
- 训练动态监控（损失/梯度/激活值）
- 显存使用分析
- 异常检测（梯度爆炸/消失）
- 模型检查点管理

### 3.9. 扩展技术
- 课程学习（Curriculum Learning）
- 模型增长（渐进式训练）
- 知识蒸馏（Teacher-Student）
    - [2023.06] [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649) GKD：学生模型在自生成序列上训练，解决训练/推理分布不匹配问题
- 持续预训练


## 可解释性

- [2025.05] [Open-sourcing circuit tracing tools](https://www.anthropic.com/research/open-source-circuit-tracing)
    - [safety-research/circuit-tracer](https://github.com/safety-research/circuit-tracer)
    - [neuronpedia](https://www.neuronpedia.org/gemma-2-2b/graph)
- [2025.03] [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- [2021.12] [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

## 4. 2026 下半年进展

> MoE 的细化沿正交维度继续（分组 + 分块，不能只靠更细的专家切分）；扩散语言模型也开始补 MoE。预训练侧的结构创新整体进入低烈度阶段——这与 [ScalingLaws.md](ScalingLaws.md) 的"旋钮轮转"判断一致，增量更多来自 post-training 与推理时。

- [2026.11] [Grouped Mixture-of-Experts](https://arxiv.org/abs/2611.36205) 在细粒度专家分割之外再加一维分组
- [2026.09] [E-MoE: Enhanced Mixture-of-Experts for Non-Factorized Diffusion Language Models](https://arxiv.org/abs/2609.37533) 扩散 LM 的非因子化 MoE
