# 模型

> 本目录原为 `4.text-model`（文本模型）与 `5.multimodal`（多模态）两个目录，2026-12 合并。
> 理由：模态是底座的扩展口，不是并列品类——VLM = 文本底座 + 视觉编码 + 对齐，VLA = VLM + action head；按模态切目录会随模型演进（加音频、加 action）年年抖动，按训练阶段与方法切才稳定。

## 一、训练科学：方法与规律

先看这两篇立框架，其余按需展开。

| 文档 | 回答什么 |
|:--|:--|
| [ScalingLaws.md](ScalingLaws.md) | 有哪些旋钮、每个旋钮的技术依据（Kaplan → post-training scaling） |
| [ScalingEconomics.md](ScalingEconomics.md) | 每个旋钮值多少钱（CapEx / OpEx / 收入三本账，κ 系数） |
| [PreTraining.md](PreTraining.md) | 预训练架构与论文 |
| [PostTraining.md](PostTraining.md) | SFT / 偏好优化 / RL 对齐 |
| [LongContext.md](LongContext.md) | 长上下文扩展与注意力优化 |
| [TTT.md](TTT.md) | 测试时训练、fast weights、持续学习 |

## 二、模型品类：能力与模态扩展

| 文档 | 回答什么 |
|:--|:--|
| [Embedding.md](Embedding.md) | 文本 embedding（sbert / MTEB） |
| [MultiModalEmbedding.md](MultiModalEmbedding.md) | 多模态 embedding（CLIP 线 + 2026 开源权重家族） |
| [CodeLLM.md](CodeLLM.md) | 代码模型 |
| [VLM.md](VLM.md) | 多模态理解、图像 CoT、OCR |
| [T2V.md](T2V.md) | 扩散 / 流匹配生成（与 LLM 不同技术线） |
| [VLA.md](VLA.md) | 视觉-语言-动作 |
| [PhysicalAI.md](PhysicalAI.md) | 具身与世界模型论文索引（产业地图见 [9.people/PhysicalAI-Landscape.md](../9.people/PhysicalAI-Landscape.md)） |

## 三、模型档案

| 文档 | 说明 |
|:--|:--|
| [Ox-Alpha.md](Ox-Alpha.md) | 匿名模型身份取证（疑似智谱 GLM 变体） |
