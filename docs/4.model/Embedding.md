# Embedding 技术（文本 + 多模态）

## 学习资料

- [sbert](https://www.sbert.net/) 
    - [用1B个对比对训练最好的句向量模型](https://discuss.huggingface.co/t/train-the-best-sentence-embedding-model-ever-with-1b-training-pairs/7354) 源于这样的认知：更多更多样的数据+更大BatchSize可以训练出更好的Embedding模型。
    - [sentence-transformers](https://github.com/UKPLab/sentence-transformers)

## benchmark

- [MTEB评估基准](https://github.com/embeddings-benchmark/mteb)
    - [mteb/leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

## 论文

### 基于Transformer架构

- [2025.03] [Gemini Embedding: Generalizable Embeddings from Gemini](https://www.arxiv.org/abs/2503.07891) google sota效果。难负例、合成数据蒸馏大模型、用LLM初始化。引入task prompts and a pre-finetuning stage进一步提高效果。用Model Soup来融合多个checkpoint的效果。mean polling 然后过一个linear到目标维度。nce。
- [2024.09] [C-Pack: Packed Resources For General Chinese Embeddings](https://arxiv.org/pdf/2309.07597) 智源开源。分三个阶段：预训练、对比对学习、任务精调。预训练使用retroMAE，用in-batch负采样，batchsize 19200，任务精调用ann挑选难负样本。
    - [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding)
    - [bge-large-zh-v1.5](https://huggingface.co/BAAI/bge-large-zh-v1.5)
    - [bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large)
    - [2022.10] [RetroMAE: Pre-Training Retrieval-oriented Language Models Via Masked Auto-Encoder](https://arxiv.org/pdf/2205.12035)
- [2023.08] [Towards General Text Embeddings with Multi-stage Contrastive Learning](https://arxiv.org/abs/2308.03281) 阿里开源。infoNCE。mean polling，两阶段：大batchsize的in-batch训练。难负样本训练。
   - [gte-large-zh](https://huggingface.co/thenlper/gte-large-zh)
- [2022.08] [https://arxiv.org/pdf/2202.08904v5](SGPT: GPT Sentence Embeddings for Semantic Search) 清华，对比了 cross-encoder vs bi-encoder，使用位置加权的mean polling，只是fine-tunning了bias
- [2022.01] [Text and Code Embeddings by Contrastive Pre-Training](https://arxiv.org/pdf/2201.10005) openai 1. 预训练模型作为初始化模型 2. 大batch的对比学习logit，相似度+交叉熵+in-batch负采样 3. Fine-tuning (非必须)
- [2021.04] [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821)
    - [github:SimCSE](https://github.com/princeton-nlp/SimCSE#model-list)
- [2020.09] [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/pdf/2004.04906) meta
    - https://huggingface.co/docs/transformers/model_doc/dpr#overview
    - [github:DPR](https://github.com/facebookresearch/DPR)


## 训练技术
### 1. 目标函数
- 对比损失(Contrastive Loss)
- 三重损失(Triplet Loss)
- 余弦相似度损失

### 2. 数据增强
- 回译(Back Translation)
- 词语删除/替换
- 对抗样本生成
- 难例挖掘(Hard Negative Mining)
- 合成数据
    - [2024.5] [Improving Text Embeddings with Large Language Models](https://arxiv.org/abs/2401.00368) 用LLM合成93种语言的finetune数据。
    - [2024.03] [Gecko: Versatile Text Embeddings Distilled from Large Language Models](https://arxiv.org/abs/2403.20327) 从LLM蒸馏知识。用LLM生成QA对，然后对每一个query精挑A，标注正例和难负例。
    - [2022.09] [Promptagator: Few-shot Dense Retrieval From 8 Examples](https://arxiv.org/abs/2209.11755) 用few-shot的prompt来生成query

### 3. 训练技巧

- 层归一化策略
- 温度系数调节
- 输出维度
    - [2022.04] [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) 用一个Embedding上构建不同的loss，每个loss使用不同数量和组合的维度。

## 评估指标
| 指标名称       | 说明                  | 典型数据集       |
|----------------|-----------------------|------------------|
| Spearman相关性 | 排名相关性            | STS-B            |
| Recall@K       | 检索召回率            | MS-MARCO         |
| 聚类纯度       | 聚类效果评估          | AG News          |

## 多模态 Embedding

> 三句话讲清位置：① CLIP 的双塔（图文对比）是这一脉的起点，VGG 更早但只是图像侧编码器；② 2026 年前沿已经从"对比学习训一个专用 embedding 模型"移到"把 VLM 直接当 embedding"+开放权重——文本 embedding 的技术路线正在被吸收，底座用 VLM，文本检索退化为图文的特例；③ 2026 年 12 月开源侧第一次出现与闭源 API 同代的家族（OpenEmbed：开放数据 + 代码 + 权重）。另有一支独立研究在问：前沿 LLM 本身算不算好 embedding。

### 开源资源（奠基）

- VGG
    - [2014.09] [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
    - https://pytorch.org/vision/stable/models/vgg.html
- [CLIP](https://github.com/openai/CLIP)
    - [2021.02] [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) 文本图片对比训练，双塔范式的起点

### 2026 下半年：开源权重与能力对标

- [2026.12] [OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights](https://arxiv.org/abs/2612.02432) 开源数据/代码/权重的前沿多模态 embedding 家族，第一次在权重层面追平闭源 API 路线
- [2026.08] [Can Frontier LLMs Match Natively Multimodal Embeddings? A Comparison on Hard-Negative Text-to-Image Retrieval](https://arxiv.org/abs/2608.11343) 结论式提问：难负样本检索下，前沿 LLM 离原生 embedding 还差多少

### 从 VLM 复用（不做专用 embedding 模型）

- [2026.07] [LookME: Lookup-Based Multimodal Embeddings for Layer Injection in Vision-Language Models](https://arxiv.org/abs/2607.16305) 把 embedding 当"注入层"而非独立模型
- [2026.07] [Stream-aware Side Adaptation for Large Pre-trained Multimodal Embedding Models in Sequential Recommendation](https://arxiv.org/abs/2607.10909) Qwen3-VL Embedding 直接复用到序列推荐，侧证"VLM 即 embedding"

### 应用侧

- [2026.12] [GMM-RAG: A Cross-Modal RAG Framework via Graph Enhancement and Unified Multimodal Embedding](https://arxiv.org/abs/2612.14382) 跨模态 RAG
- [2026.08] [Geo-Embed: Towards Unified Multimodal Embeddings for Urban Understanding](https://arxiv.org/abs/2608.03826) 城市/遥感垂直域
