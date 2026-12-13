# 多模态Embedding


## 开源资源
- VGG
    - [2014.09] [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
    - https://pytorch.org/vision/stable/models/vgg.html
- [CLIP](https://github.com/openai/CLIP)
    - [2021.02] [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) 文本图片对比训练，

## 2026 下半年进展

> 阶段判断：CLIP 的双塔范式仍是基础（下图），但前沿已经从"对比学习训一个 embedding 模型"移到"把 VLM 直接当 embedding"与"开放权重"。2026 年 12 月开源侧出现与闭源 API 同代的家族，是这个方向第一次在权重层面开源。

### 开源权重与能力对标

- [2026.12] [OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights](https://arxiv.org/abs/2612.02432) 开源数据/代码/权重的前沿多模态 embedding 家族
- [2026.08] [Can Frontier LLMs Match Natively Multimodal Embeddings? A Comparison on Hard-Negative Text-to-Image Retrieval](https://arxiv.org/abs/2608.11343) 结论式提问：前沿 LLM 在难负样本检索上离原生 embedding 还差多少

### 从 VLM 复用（不做专用 embedding 模型）

- [2026.07] [LookME: Lookup-Based Multimodal Embeddings for Layer Injection in Vision-Language Models](https://arxiv.org/abs/2607.16305) 把 embedding 当"注入层"而非独立模型
- [2026.07] [Stream-aware Side Adaptation for Large Pre-trained Multimodal Embedding Models in Sequential Recommendation](https://arxiv.org/abs/2607.10909) Qwen3-VL Embedding 直接复用到序列推荐

### 应用侧

- [2026.12] [GMM-RAG: A Cross-Modal RAG Framework via Graph Enhancement and Unified Multimodal Embedding](https://arxiv.org/abs/2612.14382) 跨模态 RAG
- [2026.08] [Geo-Embed: Towards Unified Multimodal Embeddings for Urban Understanding](https://arxiv.org/abs/2608.03826) 城市/遥感垂直域
