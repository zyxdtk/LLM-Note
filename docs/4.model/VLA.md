# VLA

## 开源工作

- [2025.06] [AutoVLA: A Vision-Language-Action Model for End-to-End Autonomous Driving with Adaptive Reasoning and Reinforcement Fine-Tuning](https://arxiv.org/abs/2506.13757)
- [2025.06] [Unified Vision-Language-Action Model](https://www.arxiv.org/abs/2506.19850)
- [2025.05] [Vision-Language-Action Models: Concepts, Progress, Applications and Challenges](https://arxiv.org/abs/2505.04769)
- [2025.03] [CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models](https://arxiv.org/abs/2503.22020)
    - [https://cot-vla.github.io/](https://cot-vla.github.io/)
- [2024.06] [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)
    - [https://github.com/openvla/openvla](https://github.com/openvla/openvla)
- [2024.03] [Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213)
    - [https://octo-models.github.io/](https://octo-models.github.io/) 
- [2023.07] [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)
- [2023.03] [PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)
- [2023.03] [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137v4) 
- [2022.12] [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)
- [2022.08] [Do As I Can, Not As I Say:Grounding Language in Robotic Affordances](https://arxiv.org/pdf/2204.01691)
    - [https://say-can.github.io/](https://say-can.github.io/)
- [2022.05] [Gato: A Generalist Agent](https://arxiv.org/abs/2205.06175)

## 数据集

- [2023.10] [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864)
    - [https://robotics-transformer-x.github.io/](https://robotics-transformer-x.github.io/)

## 2026 下半年进展

> 论文重心从"新架构刷分"转到"部署可信"：鲁棒性、安全性、对抗攻击基准集中出现；动作表示从固定 action chunk 走向自适应时间分辨率；VLM 的未来预测能力开始作为 VLA 的预训练信号。

### 动作表征与预测式 VLA

- [2026.10] [Vela: Scaling Vision-Language-Action Models with Adaptive Action Curve Parametrization](https://arxiv.org/abs/2610.05230) 动作由固定 rate 的 chunk 改为自适应曲线参数化，解耦时间分辨率与预测视野
- [2026.10] [ATI-VLA: Action-Centric Predictive VLA via Actionable Alignment Then Adaptive Injection](https://arxiv.org/abs/2610.01741) 先把未来预测对齐到"可执行"再注入，避免世界模型预测与动作脱节
- [2026.05] [Test-Time Training for Visual Foresight Vision-Language-Action Models](https://arxiv.org/abs/2605.08215) 用 TTT 修部署期世界模型漂移

### 鲁棒性与安全（新出现的一整类）

- [2026.11] [LIBERO-MOR: A Multimodal Robustness Benchmark Across the Vision-Language-Action Pipeline](https://arxiv.org/abs/2611.28867) 沿感知-语言-动作全链路拆解鲁棒性
- [2026.09] [Exploiting Vulnerabilities: Universal Adversarial Attacks on VLA Models in Robotics](https://arxiv.org/abs/2609.39178) 通用对抗扰动可跨任务迁移
- [2026.10] [Beyond Behaviour: A Stimulus-Response Safety Evaluation of Vision-Language-Action Models](https://arxiv.org/abs/2610.34837) 借生物式刺激-反应框架评 VLA 安全

### 基座与数据

- [2026.10] [BiGym 2.0: Benchmarking Learned and Agent-Developed Policies for Humanoid Household Manipulation](https://arxiv.org/abs/2610.07594) 人形家务操作基准
