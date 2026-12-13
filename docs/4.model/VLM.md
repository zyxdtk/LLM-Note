# 多模态大模型

## 学习资料

- [2025.05] [Pixel Reasoner: Incentivizing Pixel-Space Reasoning with Curiosity-Driven Reinforcement Learning](https://arxiv.org/abs/2505.15966)
- [2025.05] [Thinking with Images for Multimodal Reasoning:Foundations, Methods, and Future Frontiers](https://arxiv.org/abs/2506.23918) 
- [2025.05] [DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning](https://arxiv.org/abs/2505.14362) 小红书，带图片cot，放大图片
- [2024.08] [Multimodal Causal Reasoning Benchmark: Challenging Vision Large Language Models to Discern Causal Links Across Modalities](https://arxiv.org/abs/2408.08105)
    - [HCPLab-SYSU/CausalVLR](https://github.com/HCPLab-SYSU/CausalVLR)

### OCR

- [2025.10] [Glyph: Scaling Context Windows via Visual-Text Compression](https://arxiv.org/pdf/2510.17800) 智谱
- [2025.10] [DeepSeek-OCR: Contexts Optical Compression](https://www.arxiv.org/abs/2510.18234)
    - [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR)
- [2024.09] [General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model](https://arxiv.org/abs/2409.01704) 旷视。端到端架构，encoder-decoder。

## 开源项目


- [2025.04] [Kimi-VL Technical Report](https://arxiv.org/abs/2504.07491)
    - [MoonshotAI/Kimi-VL](https://github.com/MoonshotAI/Kimi-VL)
- [2025.01] [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313)
    - [MiniMax-AI/MiniMax-01](https://github.com/MiniMax-AI/MiniMax-01)
- [2024.03] [VisionLLaMA: A Unified LLaMA Backbone for Vision Tasks](https://arxiv.org/abs/2403.00522)  RoPE-2D的引入有助于提升模型效果尤其是变分辨率输入的效果
    - [Meituan-AutoML/VisionLLaMA](https://github.com/Meituan-AutoML/VisionLLaMA)
- [minimind-v](https://github.com/jingyaogong/minimind-v) 极简vlm模型
- [LLaVA](https://github.com/haotian-liu/LLaVA)
    - [2023.10] [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)  
    - [2023.04] [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)




### Qwen

- [2025.11] [Qwen3-VL Technical Report](https://arxiv.org/pdf/2511.21631)
- [2025.02] [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)
    - [QwenLM/Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)
- [2023.08] [Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond](https://arxiv.org/abs/2308.12966)
    - [Qwen-VL](https://github.com/QwenLM/Qwen-VL)

### Deepseek


- [DeepSeek-VL](https://github.com/deepseek-ai/DeepSeek-VL)


## 核心模块

### Encoder-Decoder

- [2021.02] [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
    - [openai-clip](https://openai.com/index/clip/)
    - [clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16)

### 位置编码

- [2024.09] [“闭门造车”之多模态思路浅谈（三）：位置编码](https://spaces.ac.cn/archives/10352/comment-page-1)
- [2024.03] [RoPE-Tie Transformer升级之路：17、多模态位置编码的简单思考](https://spaces.ac.cn/archives/10040)

---

## 2026 下半年进展

> 重心从"接上视觉"转到三件事：① 推理从分阶段流水线（先描述再思考）走向统一迭代状态；② RL 的红利从"答案对不对"扩到"感知是否真的用上了图"，并出现专门的失衡诊断；③ 统一理解 + 生成的模型（UMM）成为架构主流，理解与生成共享一套视觉表征。

### 统一迭代推理

- [2026.10] [From Stages to States: Unified Iterative Reasoning for MLLMs](https://arxiv.org/abs/2610.15620) MCoT 由多阶段流水线改为统一迭代状态更新，减少阶段间信息丢失
- [2026.10] [PEAR: Adaptive Advantage Reshaping for Perception and Exploration in LVLMs](https://arxiv.org/abs/2610.32216) RL 中对"用了图"与"探索了路径"分别重塑优势，治"不看图也能答对"
- [2026.12] [Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models](https://arxiv.org/abs/2612.13392) 系统诊断：推理能力涨得比感知快，感知成为瓶颈

### 统一理解 + 生成（UMM）

- [2026.09] [PixelUMM: Encoder-Free Unified Image and Video Understanding and Generation](https://arxiv.org/abs/2609.38597) 去掉独立视觉 encoder，理解与生成共用同一套视觉表征
- [2026.11] [HiUni: Harmonizing Understanding and Generation in Shared Visual Space](https://arxiv.org/abs/2611.26107) 同一问题的另一解：在共享视觉空间内对齐两任务
- [2026.10] [DiFuse: Fusing Native Diffusion Representations for Spatial Reasoning in Unified Multimodal Models](https://arxiv.org/abs/2610.39609) 把扩散模型的原生表征接进空间推理

### Agent 化与自进化

- [2026.12] [C-Vis: Targeted Self-Evolution of VLMs via Autonomous Curriculum Synthesis](https://arxiv.org/abs/2612.15338) 模型自行合成课程做自进化
- [2026.12] [MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search](https://arxiv.org/abs/2612.17347) 多图 agentic 检索基准
