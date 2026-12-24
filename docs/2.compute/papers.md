# 算力技术论文地图（2026-12）

> 数据快照：2026-12-13 | 收录：8 个方向 203 篇（经典 105 / 增量 98），每条一行「一句判断」 | 标题、ID、日期均按 arXiv abs 页三核对后入表
> 定位：`2.compute` 的技术底座——[GPU-Price.md](GPU-Price.md) 回答卡多少钱、[Training-Cost.md](Training-Cost.md) 回答训一次多少钱、[LLM-Pricing.md](LLM-Pricing.md) 回答卖 token 多少钱、[Compute-Economics.md](Compute-Economics.md) 回答这门生意赚不赚钱；**本篇回答：这些账背后的技术变量，学术界已经推进到哪一步、还能再省多少**
> 本目录：GPU-Price（单卡价格）· LLM-Pricing（token 计价）· Training-Cost（训练账）· Compute-Economics（两本账）· **papers（本篇）**
> 收录判据：进得了成本公式的收，进不了的除非是方法学源头一律不收（判据与检索式见附录 C）

## 0 怎么读这篇

### 0.1 一句话结论

1. **成本公式只有五个抓手**：峰值算力、每 token 的 FLOPs、MFU（含通信与工程折扣）、显存/带宽墙、单位电价与利用率。八个方向全部落在这五个变量上，没有第六个。
2. **2025–2026 最大的位移在「精度」和「KV」两处**：FP4 从推理可用走到原生训练可用（含 RL rollout 与 MoE），KV cache 从「压一压」走到「机架级池化 + 原生 FP4 解码」。这两条同时压成本公式的分母和分子。
3. **通信正在从「优化项」变成「架构项」**：OCS、超节点、异构厂商混训（国产卡）三条线并行，选拓扑等价于选未来的最大集群规模。
4. **推理侧的系统论文已经比训练侧多**：PD 分离 → CXL/光网络搬 KV → SLO 多路复用，这条链就是「卖 token 的毛利从哪来」的技术解释。
5. **分配理论（方向 7）是需求侧的唯一入口**：它决定「明年要买多少卡」；而 test-time scaling 在 2025 下半年已经出现明确的收益平台期证据，不要拿 2024 的曲线外推预算。

### 0.2 八个方向 × 成本公式的接口

`每百万 token 成本 =（硬件摊销 + 电 + 网 + 人）÷ 有效吞吐`，`有效吞吐 = 峰值 FLOPs × MFU ÷ 每 token FLOPs`

| 方向 | 动的公式项 | 一句话判据 | 挂靠文档 |
|:--|:--|:--|:--|
| §1 硬件与数字格式 | 峰值 FLOPs、$/卡、瓦特 | 单位瓦特能出多少有效算力 | GPU-Price 主表 |
| §2 集群网络与通信 | 通信时间占比 → 可用集群规模 | 一万卡能不能当一台机器 | Compute-Economics §5 |
| §3 训练系统与并行 | 训练 MFU、有效训练时长 | 模型怎么摊开、气泡怎么补 | Training-Cost §1.4 |
| §4 推理服务系统 | 推理 goodput、SLO 命中率 | 同一批卡能卖多少 token | LLM-Pricing |
| §5 高效计算算法 | 每 token FLOPs、KV 字节数 | 同样效果能不能少算少读 | Training-Cost / LLM-Pricing |
| §6 编译内核与算子 | 实现折扣（MFU 的工程项） | 同一张卡差 2–3 倍的地方 | Training-Cost 自检对照 |
| §7 算力分配理论 | 需求总量 D | 算力该花在预训练、后训练还是推理 | Compute-Economics §4 |
| §8 经济调度与能耗 | 利用率、折旧、电价 | 买来的卡有多少时间在干活 | Compute-Economics §0–§2 |

### 0.3 两层标注

每节分两层，**打地基（≤2024）** 是定范式的那批（公式、系统骨架、格式定义），**增量（2025–2026）** 是这一轮真正在改数字的那批。读法建议：先读打地基里的 3–5 篇建立坐标系，再读增量里的结论——增量篇的边际价值几乎都在「它把哪个变量又压低了多少」。

## 1 硬件与数字格式

**定义**：从硅和数据格式两层回答「一张卡能出多少有效算力」。子问题：数据格式（FP8/FP4/MX）、带宽墙与近存/存内计算、互连与 chiplet、专用数据流。

### 1.1 打地基（≤2024）

- [2024.01] [A Survey on Hardware Accelerators for Large Language Models](https://arxiv.org/abs/2401.09890) 按数据流/稀疏/存内三条线铺开的入门地图，适合当索引而不是结论读。
- [2022.09] [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) E4M3/E5M2 两个格式的原始定义，H100 之后所有「FP8 训练/推理」论文的口径起点。
- [2022.08] [FP8 Quantization: The Power of the Exponent](https://arxiv.org/abs/2208.09225) 指数位比尾数位更值钱——这是低精度能落地而非崩掉的数值解释。
- [2023.10] [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/abs/2310.18313) 权重/梯度/优化器状态全流程 FP8 的组合方案，显存与带宽同时降一档。
- [2023.09] [Training and inference of large language models using 8-bit floating point](https://arxiv.org/abs/2309.17224) 端到端 8 位可行性的第一份完整证据，含精度损失的定位。
- [2024.09] [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517) 把 FP8 从「小规模能跑」推到万亿 token 不崩，给出必须付出的工程条件。
- [2024.10] [COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training](https://arxiv.org/abs/2410.19313) 优化器状态与激活也压到 FP8，直接改训练账里的显存档位。
- [2023.10] [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) MX 共享缩放格式，把 4 位从「实验」变成「可用」的关键一层，OCP 标准的前身。
- [2023.10] [BitNet: Scaling 1-bit Transformers for Large Language Models](https://arxiv.org/abs/2310.11453) 1 位权重训练，把「精度换算力」推到极端并给出可训练的缩放行为。
- [2024.02] [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) 三值权重（-1/0/1），把乘法变加法——算力需求本身被重定义的那条线。
- [2024.12] [Nanoscaling Floating-Point (NxFP)](https://arxiv.org/abs/2412.19821) 纳尾数 + 自适应微指数，4 位以下格式的空间探索。

### 1.2 增量（2025–2026）

- [2025.02] [PAPI: Exploiting Dynamic Parallelism in LLM Decoding with a Processing-In-Memory Architecture](https://arxiv.org/abs/2502.15470) decode 是带宽题不是算力题，用 PIM 吃带宽、用动态并行补利用率。
- [2025.03] [PIM-LLM: A High-Throughput Hybrid PIM Architecture for 1-bit LLMs](https://arxiv.org/abs/2504.01994) 模拟 PIM + 数字逻辑混合，专为 1-bit 权重设计——1.58 bit 线的硬件落地。
- [2025.07] [LIMINAL: Exploring The Frontiers of LLM Decode Performance](https://arxiv.org/abs/2507.14397) 把 decode 的性能上限按 roofline 拆开量，回答「还能快多少」而不是「怎么再快一点」。
- [2025.09] [LEAP: LLM Inference on Scalable PIM-NoC Architecture](https://arxiv.org/abs/2509.14781) PIM 阵列 + 片上网络的数据流均衡，解决 PIM 的扩展性问题。
- [2025.11] [PICNIC: Silicon Photonic Interconnected Chiplets](https://arxiv.org/abs/2511.04036) 3D 堆叠 chiplet + 硅光互连 + 存内计算，把「内存墙」往封装内挪。
- [2025.11] [A Scalable NorthPole System with End-to-End Vertical Integration](https://arxiv.org/abs/2511.15950) 288 卡推理系统的垂直整合实测——专用推理芯片第一次给出整机级能效数字。
- [2025.12] [Agentic Operator Generation for ML ASICs](https://arxiv.org/abs/2512.10977) 用 agent 批量生成 Triton kernel 适配新加速器，直接压「新卡没算子」的迁移成本。
- [2026.01] [Challenges and Research Directions for LLM Inference Hardware](https://arxiv.org/abs/2601.05047) 2026 年的官方路线图：decode 与训练本质不同，硬件要按 decode 的带宽/时延特性设计。
- [2026.02] [PAM: Processing Across Memory Hierarchy for Efficient KV-centric LLM Serving](https://arxiv.org/abs/2602.11521) 以 KV 为中心重新组织存储层级，把 HBM 压力摊到整条层级上。
- [2026.05] [Design Conductor 2.0: An agent builds a TurboQuant inference accelerator in 80 hours](https://arxiv.org/abs/2605.05170) agent 80 小时做完一颗推理加速器的设计闭环——加速器设计成本本身在降。
- [2026.07] [CIMERA: Compute-in-Interconnect and Memory with Reconfigurable Precision](https://arxiv.org/abs/2607.13649) 互连/存储内计算 + 可重构精度，把「精度按层配」做进硬件。
- [2026.07] [Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms](https://arxiv.org/abs/2607.25498) 指出 PD 分离 + roofline 摆放在异构平台上不够用，给出更细的算子级切分。
- [2026.08] [AI Hardware Accelerators for Large Language Models: Architectures and the Memory Wall](https://arxiv.org/abs/2608.28048) 最新综述，主线是内存墙而非算力墙——与方向 5 的 KV 线互为表里。
- [2026.12] [PACER: Accelerating Mixture-of-Experts LLM Inference on High Bandwidth Flash Memory](https://arxiv.org/abs/2612.02987) 用高带宽闪存放 MoE 权重，绕开 HBM 容量约束——「容量换带宽」的第三条路。

### 1.3 读法

- 精度这条线的边际收益已经不在「省显存」，而在「省带宽」：decode 受 HBM 带宽约束，权重每少一位，吞吐近似线性上去。
- FP4 的真正门槛是激活与梯度的异常值，不是格式本身；判断一篇 FP4 论文值不值得读，看它有没有报告「不收敛时的补救手段」。
- PIM/光互连/近存这些路线的共同问题是「通用性」，读的时候只信整机级实测（NorthPole、PACER 这类），单元级仿真数字不要直接进成本模型。

## 2 集群网络与通信

**定义**：把 N 张卡焊成一台机器的成本与上限。子问题：拓扑（fat-tree / 超节点 / nD 网格）、集合通信实现、通信计算重叠、光交换、跨 DC、异构厂商混训。

### 2.1 打地基（≤2024）

- [2020.06] [Enabling Compute-Communication Overlap in Distributed Deep Learning Training Platforms](https://arxiv.org/abs/2007.00156) 「通信藏进计算」的系统化开端，后面所有 overlap 工作的基准问题设定。
- [2021.10] [Themis: A Network Bandwidth-Aware Collective Scheduling Policy](https://arxiv.org/abs/2110.04478) 集合通信按可用带宽调度，证明「同一张网，调度不同，完成时间差很多」。
- [2021.11] [TACCL: Guiding Collective Algorithm Synthesis using Communication Sketches](https://arxiv.org/abs/2111.04867) 用通信草图合成拓扑定制的集合通信算法，NCCL 之外的定制路线。
- [2022.01] [GC3: An Optimizing Compiler for GPU Collective Communication](https://arxiv.org/abs/2201.11840) 把集合通信当编译问题解，理论最优解与硬件实现的差距被量化。
- [2023.04] [TPU v4: An Optically Reconfigurable Supercomputer](https://arxiv.org/abs/2304.01433) OCS 光交换做可重构拓扑的工业一手：换拓扑不换线，故障隔离靠光路。
- [2023.08] [gZCCL: Compression-Accelerated Collective Communication Framework](https://arxiv.org/abs/2308.05199) 梯度压缩与集合通信合并实现，带宽不够时的通用逃生口。
- [2024.02] [MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://arxiv.org/abs/2402.15627) 万卡训练的工程真相：故障率、慢节点、通信开销三条主线，MFU 从哪掉下来的实录。
- [2024.06] [Enhancing Large-Scale AI Training Efficiency: The C4 Solution](https://arxiv.org/abs/2406.04594) 通信异常的实时检测与定位——集群规模上去后「隐性变慢」比「直接挂」更贵。
- [2024.07] [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) 24k H100 集群的网络与并行选择（含 RoCE 的取舍），工业界最完整的一次拓扑披露。
- [2024.07] [STrack: A Reliable Multipath Transport for AI/ML Clusters](https://arxiv.org/abs/2407.15266) 多路径传输在 AI 集群的可靠性设计，解决「一条链路抖动拖慢整个 all-reduce」。
- [2024.08] [HiCCL: A Hierarchical Collective Communication Library](https://arxiv.org/abs/2408.05962) 分层集合通信库，把跨节点/节点内两级带宽差显式建模。
- [2024.10] [Understanding Data Movement in AMD Multi-GPU Systems with Infinity Fabric](https://arxiv.org/abs/2410.00801) 非 NV 体系的数据搬运实测，国产/异构路线的参照系。
- [2024.12] [Echo: Simulating Distributed Training At Scale](https://arxiv.org/abs/2412.12487) 训练仿真器，可在买卡之前把「不同拓扑下的通信账」跑一遍。

### 2.2 增量（2025–2026）

- [2025.03] [UB-Mesh: a Hierarchically Localized nD-FullMesh Datacenter Network Architecture](https://arxiv.org/abs/2503.20377) 分层本地化的 nD 全网格，思路与超节点一致：把高带宽域做小、做近。
- [2025.04] [Vermilion: A Traffic-Aware Reconfigurable Optical Interconnect with Formal Throughput Guarantee](https://arxiv.org/abs/2504.09892) 可重构光互连第一次给出吞吐的形式化保证，光交换从「能连」到「敢用」。
- [2025.07] [System-performance and cost modeling of Large Language Model training and inference](https://arxiv.org/abs/2507.02456) 把性能模型与成本模型接起来的方法论文——与本目录四篇账本的接口最直接。
- [2025.10] [Toward Co-adapting Machine Learning Job Shape and Cluster Topology](https://arxiv.org/abs/2510.03891) 多租户 torus 集群里任务形状与拓扑联合适配，直接对应集群利用率。
- [2026.01] [HetCCL: Efficient LLM Training on Heterogeneous Vendor GPUs](https://arxiv.org/abs/2601.22585) 多厂商 GPU 混训的集合通信——国产卡 + 存量卡的现实解法，异构不再是纸上方案。
- [2026.06] [Google's Training Supercomputers from TPU v2 to Ironwood](https://arxiv.org/abs/2606.15870) 五代 TPU 的架构稳定性、规模与可靠性取舍，自研体系里最值得对照的一篇。
- [2026.06] [Compass: Dissecting Communication and Computation Operators for Efficient LLM Training](https://arxiv.org/abs/2609.10549) 把通信/计算算子拆到更细的粒度做重叠，指出粗粒度 overlap 的天花板。
- [2026.08] [Collective Communication for Distributed LLM Systems: Planning, Runtime Adaptation, and Computation Coordination](https://arxiv.org/abs/2608.15118) 集合通信的路线图型综述：规划、运行时自适应、与计算的协同三层。
- [2026.08] [NIXT: A NCCL Inspector Exporter Tool for Observability](https://arxiv.org/abs/2608.01449) 集合通信的可观测性工具，工程上「先能看见才能优化」的那一步。
- [2026.09] [Flux: Optimal Scheduling of Optical Circuit Switches for LLM Training](https://arxiv.org/abs/2609.25949) OCS 的重配置时延是硬约束，本文给出在此约束下的最优调度。
- [2026.10] [T-CCL: Resource Efficient and Performant Collective Communication using Tensor Memory Accelerator](https://arxiv.org/abs/2610.07098) 用 TMA 降 SM 占用，把通信对计算资源的挤占降下来。
- [2026.10] [An Optical KV Cache Network for Disaggregated LLM Serving](https://arxiv.org/abs/2610.18444) PD 分离之后 KV 搬运成新瓶颈，光网络搬 KV——网络论文第一次以 KV 为主角。

### 2.3 读法

- 判断一个集群能不能撑住某个模型，看的是「全互联域有多大」而不是卡数：超节点的意义在于把 TP/EP 的通信关在机柜内。
- 通信论文里的加速比几乎都相对「NCCL 默认」，读的时候要问基线；真正的绝对指标是「通信占 step 时间的比例」。
- 异构混训（HetCCL）是国产算力路线的关键拼图：它决定存量 NV 集群能不能和新增国产卡拼成一台机器用。

## 3 训练系统与并行

**定义**：模型摊到集群上的方法学，直接决定训练 MFU 与一次 run 的 GPU·h。子问题：三维并行组合、显存优化（重计算/卸载）、流水线气泡、MoE 训练、弹性与容错。

### 3.1 打地基（≤2024）

- [2018.11] [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) 流水线并行的起点，气泡率与 micro-batch 的关系在此定式。
- [2019.09] [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) 张量并行的参考实现，之后所有大模型训练系统的公共祖先。
- [2019.10] [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) 把优化器状态/梯度/参数分片，显存墙第一次被系统性地绕开。
- [2021.01] [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) 稀疏激活的经济学原型：参数涨、FLOPs 不涨。
- [2020.06] [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668) 专家并行的工程起点，MoE 的分片与路由第一次做成系统。
- [2021.04] [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) 三维并行（DP+TP+PP）的组合公式与实测效率，MFU 分档标定的原始出处之一。
- [2021.04] [ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857) 把 NVMe 拉进显存层级，卸载（offload）路线的上限讨论。
- [2021.05] [Sequence Parallelism: Long Sequence Training from System Perspective](https://arxiv.org/abs/2105.13120) 序列维切分，长上下文训练的必备件。
- [2021.10] [Colossal-AI: A Unified Deep Learning System For Large-Scale Parallel Training](https://arxiv.org/abs/2110.14883) 并行策略的统一抽象层，工程上最完整的一套开源实现之一。
- [2022.01] [Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning](https://arxiv.org/abs/2201.12023) 自动并行：把「几维并行怎么配」变成编译期搜索问题。
- [2022.05] [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) 重计算的显存-算力换算表，激活重算到底省多少、赔多少，这里给了可用的数。
- [2023.04] [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) 工业级全分片的实践报告，含真实的失败模式与调参经验。
- [2023.11] [DiLoCo: Distributed Low-Communication Training of Language Models](https://arxiv.org/abs/2311.08105) 低通信的分布式训练，把「跨 DC 训练」从不可行变成可用。
- [2024.01] [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241) 把流水线气泡压到接近零的调度改造，直接抬 MFU。
- [2024.06] [Seq1F1B: Efficient Sequence-Level Pipeline Parallelism for Large Language Model Training](https://arxiv.org/abs/2406.03488) 按序列切分的流水线调度，长序列场景下比按层切更省。
- [2024.12] [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) DualPipe 与 FP8 训练的一手披露，MoE 训练系统目前最值得逐节读的一份。

### 3.2 增量（2025–2026）

- [2025.01] [FSMoE: A Flexible and Scalable Training System for Sparse Mixture-of-Experts Models](https://arxiv.org/abs/2501.10714) 把 MoE 训练拆成四个模块分别调度，灵活性优先于峰值效率。
- [2025.04] [HeterMoE: Efficient Training of Mixture-of-Experts Models on Heterogeneous GPUs](https://arxiv.org/abs/2504.03871) 异构卡训练 MoE，为了省钱接受不均衡——对应「新旧卡混编」的成本方案。
- [2025.05] [MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models](https://arxiv.org/abs/2505.11432) 生产级 MoE 训练的通信优化，把 EP 的 all-to-all 压到可接受。
- [2025.10] [HybridEP: Scaling Expert Parallelism to Cross-Datacenter Scenario](https://arxiv.org/abs/2510.19470) 单 DC 装不下时 EP 跨 DC，混合专家/数据流量的传输方案。
- [2026.02] [LAER-MoE: Load-Adaptive Expert Re-layout for Efficient Mixture-of-Experts Training](https://arxiv.org/abs/2602.11686) 专家动态重排，解决 EP 下的负载倾斜（也是显存波动的源头）。
- [2026.05] [DisagMoE: Computation-Communication overlapped MoE Training via Disaggregated AF-Pipe Parallelism](https://arxiv.org/abs/2605.11005) AF 分离 + 流水化，把 MoE 的通信开销藏进计算。
- [2026.05] [DynaTrain: Fast Online Parallelism Switching for Elastic LLM Training](https://arxiv.org/abs/2605.18815) 训练中在线切换并行方案——RLHF 阶段切换、集群弹性都能吃到这个能力。
- [2026.09] [Mixture-of-Kittens: MoE Megakernel for NVL72s](https://arxiv.org/abs/2609.36070) 超节点内的 MoE 融合大核，把「整机=一台设备」的假设用到极致。
- [2026.10] [BaGuaLu-2: Taming Dynamic Memory Fluctuation for Efficient MoE Model Training over 10,000 GPUs](https://arxiv.org/abs/2610.23064) 万卡级 MoE 训练的显存波动治理，工程价值高于算法新意。
- [2026.11] [OOM: Offload-Optimized Full-Parameter MoE Training via Memory-Execution Co-Design](https://arxiv.org/abs/2611.11364) 单机多卡训全参 MoE，把 GPU 显存当预算、主机内存当仓库。

### 3.3 读法

- 三维并行的收益不是加法：TP 受全互联域限制、PP 有气泡、DP 受通信量限制，任何一篇声称「又快 X%」的论文都要问它把哪一维换掉了。
- 显存优化（重计算/卸载/分片）本质是拿算力或带宽换容量，读的时候把「省下的 GB」换算成「多花的 FLOPs」再进成本模型。
- MoE 训练 2025–2026 的整条增量线都在解决同一件事：专家并行的负载倾斜。它同时是 MFU 杀手和显存杀手。

## 4 推理服务系统

**定义**：把算力卖成 token 的那一层，直接决定 `$/Mtoken` 与毛利。子问题：KV cache 管理、批处理与调度、PD 分离、投机解码、多租户与 SLO、长上下文与代理式负载。

### 4.1 打地基（≤2024）

- [2023.09] [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) vLLM 的起点：把 KV cache 按页管理，显存碎片消失，吞吐直接翻倍——推理系统的分水岭。
- [2023.08] [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369) 分块预填充把 decode 与 prefill 拼批，GPU 空转被吃掉。
- [2024.03] [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310) 把上一条做成均衡调度，吞吐与 TTFT 的取舍第一次被显式参数化。
- [2024.01] [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://arxiv.org/abs/2401.09670) PD 分离的奠基：两阶段的资源特性不同，混跑必然两头不讨好。
- [2023.11] [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677) 与 DistServe 同期同结论，工程视角更偏「机器代际混用」。
- [2023.12] [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) RadixAttention 前缀复用 + 结构化输出加速，agent/多轮负载的底座。
- [2024.03] [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention](https://arxiv.org/abs/2403.19708) 多轮对话的 KV 复用，把「重复读历史」的钱省下来。
- [2024.04] [LoongServe: Efficiently Serving Long-Context Large Language Models with Elastic Sequence Parallelism](https://arxiv.org/abs/2404.09526) 长上下文的弹性序列并行，KV 随请求动态伸缩。
- [2024.05] [vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention](https://arxiv.org/abs/2405.04437) 反过来质疑分页：用 OS 虚拟内存把连续 KV 管起来，工程简洁性路线。
- [2024.06] [Llumnix: Dynamic Scheduling for Large Language Model Serving](https://arxiv.org/abs/2406.03243) 跨实例动态迁移请求，解决「负载不均导致尾部延迟」。
- [2024.06] [MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool](https://arxiv.org/abs/2406.17565) KV 作为可池化资源在实例间共享，机架级 KV 池的先声。
- [2024.06] [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) 「以 KV cache 为中心」设计整个集群，预填充/解码/缓存三层分离——国内大规模落地的代表作。
- [2023.05] [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference](https://arxiv.org/abs/2305.09781) 树形投机推理，把多候选验证做成一次前向。
- [2024.01] [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) 加解码头代替草稿模型，投机解码的工程化路线（无额外模型）。
- [2024.01] [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) 在特征层做草稿，接受率显著高于 token 层——投机解码的性能拐点。
- [2023.10] [Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547) 多租户 LoRA 的批处理内核，SGMV 让「一个基座服务上千客户」成立。
- [2023.02] [AlpaServe: Statistical Multiplexing with Model Parallelism for Deep Learning Serving](https://arxiv.org/abs/2302.11665) 用模型并行做统计复用，把「多副本的排队论优势」和「并行的大模型能力」合起来。

### 4.2 增量（2025–2026）

- [2025.03] [SPIN: Accelerating Large Language Model Inference with Heterogeneous Speculative Models](https://arxiv.org/abs/2503.15921) 异构草稿模型混用，按请求难度选投机策略。
- [2025.04] [semi-PD: Towards Efficient LLM Serving via Phase-Wise Disaggregated Computation and Unified Storage](https://arxiv.org/abs/2504.19867) 「算分离、存储统一」——纯 PD 分离的 KV 搬运成本在这里被质疑。
- [2025.05] [Arrow: Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture](https://arxiv.org/abs/2505.11916) PD 分离架构下的自适应调度，解决阶段间算力配比失配。
- [2025.06] [SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding](https://arxiv.org/abs/2506.11309) 异步投机在单请求低延迟场景的扩展性，延迟敏感型服务的标配方向。
- [2025.12] [Trinity: Disaggregating Vector Search from Prefill-Decode Disaggregation](https://arxiv.org/abs/2512.02281) 把检索也拆出去，RAG 负载下 PD 分离不够用的证据。
- [2025.12] [TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack-Scale](https://arxiv.org/abs/2512.18194) CXL 共享内存做机架级 KV 池，PagedAttention 之后的存储形态分水岭。
- [2026.02] [LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructures](https://arxiv.org/abs/2602.23036) 异构 + 分离式服务的统一仿真器——买卡前先把 serving 账跑一遍的工具。
- [2026.05] [KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving](https://arxiv.org/abs/2605.13734) 按服务质量要求压 KV 再搬运，把网络带宽换成可接受的精度损失。
- [2026.06] [Tropical: Enhancing SLO Attainment in Disaggregated LLM Serving via SLO-Aware Multiplexing](https://arxiv.org/abs/2606.16264) 多路复用同时守 TTFT 与 TPOT 两个 SLO，是「goodput」而不是「throughput」的视角。
- [2026.07] [Learning Agent Execution for KV-Cache Management in Agentic Serving](https://arxiv.org/abs/2608.14624) agent 负载的 KV 复用模式与人类对话不同，按执行轨迹预测复用。
- [2026.11] [KVGuard: A KV Cache Safety Checker for LLM Serving Systems](https://arxiv.org/abs/2611.06138) 分页分配器的正确性检查——KV 管理出错会静默污染输出，这类工具是生产化的前提。
- [2026.11] [AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding](https://arxiv.org/abs/2611.38572) 投机树的形状按服务的批大小与 SLO 自适应。
- [2026.12] [Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving](https://arxiv.org/abs/2612.14893) 把「分离之后的路由」本身做成优化对象——PD 分离成熟期的标志。

### 4.3 读法

- 推理系统的论文收益必须按「goodput（满足 SLO 的 token/秒）」折算，报告 throughput 而不报 SLO 的，不能直接进成本模型。
- 2024 的主线是「省显存换吞吐」，2025–2026 的主线是「省搬运算力换集群规模」：KV 已经比权重更贵。
- 投机解码是唯一能同时降延迟和降单位成本的推理优化，但它的收益依赖接受率；读的时候先看接受率与草稿开销的比。

## 5 高效计算算法

**定义**：不换硬件、只改算法与数值表示，把每 token 的 FLOPs 与字节数降下来。子问题：量化（权重/激活/KV）、剪枝与稀疏、注意力近似（线性/稀疏/SSM）、结构性改造（GQA/MLA）。

### 5.1 打地基（≤2024）

- [2022.05] [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) 把 attention 从「算力受限」改成「IO 受限」并优化之——之后所有长上下文训练/推理的地基。
- [2023.07] [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) 并行划分与工作分配的改良版，实际 MFU 提升的主要来源。
- [2023.10] [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) 序列维环形切分，上下文长度的系统级扩展路线。
- [2022.11] [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) 异常值维度的发现与混合精度分解，量化能用的第一块理论拼图。
- [2022.11] [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) 把激活的难度迁移到权重，W8A8 的工程标准做法。
- [2022.10] [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) 二阶信息逐层量化，4 位权重 PTQ 的基准方法。
- [2023.06] [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) 只保护 1% 显著通道，端侧 4 位的实用路线。
- [2023.05] [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) 4 位基座 + LoRA 微调，把「后训练也要卡」的成本压到消费级。
- [2023.01] [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774) 一次性剪枝到 50% 稀疏，稀疏这条线的可用性证明。
- [2023.05] [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) 分组查询注意力，KV 头数直接砍到 1/N——KV 成本的结构性解法。
- [2024.05] [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) MLA 低秩 KV 压缩的一手披露，把 KV cache 压到每 token 几十字节的量级。
- [2023.12] [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) 线性时间序列建模，长上下文推理成本的结构性替代路线（代价是训练并行性）。
- [2024.01] [FP6-LLM: Efficiently Serving Large Language Models Through FP6-Centric Algorithm-System Co-Design](https://arxiv.org/abs/2401.14112) 6 位这个「非标准档位」的算法-系统协同，说明精度档位是可以自定义的。
- [2024.01] [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079) KV 量化的开山之作之一，逐通道/逐层敏感度差异的量化方案。
- [2024.02] [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) Key 按通道、Value 按 token 的非对称 2 位量化，无需微调。
- [2024.11] [MiniKV: Pushing the Limits of LLM Inference via 2-Bit Layer-Discriminative KV Cache](https://arxiv.org/abs/2411.18077) 按层区分精度的 2 位 KV，接近「KV 压到极限」的边界实验。

### 5.2 增量（2025–2026）

- [2025.01] [Optimizing Large Language Model Training Using FP4 Quantization](https://arxiv.org/abs/2501.17116) FP4 训练的第一批系统性尝试（含梯度量化），误差来源被逐项定位。
- [2025.05] [Quartet: Native FP4 Training Can Be Optimal for Large Language Models](https://arxiv.org/abs/2505.14669) 论断很硬：原生 FP4 训练可以做到「最优」而不只是「可接受」。
- [2025.05] [FP4 All the Way: Fully Quantized Training of LLMs](https://arxiv.org/abs/2505.19115) 权重/激活/梯度全 4 位，把「全量化训练」从不可能推到可复现。
- [2026.03] [Practical FP4 Training for Large-Scale MoE Models on Hopper GPUs](https://arxiv.org/abs/2603.02731) 在 Hopper（非原生 FP4）上把 FP4 MoE 训练跑通，工程价值大于纸面收益。
- [2026.04] [HiFloat4 Format for Language Model Pre-training on Ascend NPUs](https://arxiv.org/abs/2604.08826) 昇腾上的 4 位格式与预训练实证——国产算力的低精度路线开始有独立格式。
- [2026.05] [Pretraining large language models with MXFP4 on Native FP4 Hardware](https://arxiv.org/abs/2605.09825) 原生 FP4 硬件上用 MXFP4 全流程预训练，并回答「为什么以前会发散」。
- [2026.07] [Stable FP4 Training via Transposition-Invariant Block Quantization](https://arxiv.org/abs/2607.24953) 转置不变的分块量化——FP4 稳定性的具体病根与修法。
- [2026.07] [The risk of KV cache compression](https://arxiv.org/abs/2607.01520) 反方证据：KV 压缩在长链推理上会系统性伤准确率，别把压缩率当免费午餐。
- [2026.10] [TRACE: Rollout-Guided Quantization-Aware Training for FP4 Reinforcement Learning of MoE Language Models](https://arxiv.org/abs/2610.07767) FP4 打进 RL rollout——后训练阶段（占算力 20–40%）的低精度化。
- [2026.11] [FP4Quant: Efficient 4-Bit Communication Compression for Model-Parallel LLM Training](https://arxiv.org/abs/2611.04323) FP4 压通信量，把方向 2 与方向 5 接起来：通信瓶颈也能用精度解。
- [2026.11] [BitDecoding-FP4: Native FP4 KV Cache Decoding via Algorithm-System Co-Design](https://arxiv.org/abs/2611.09825) KV 直接以 FP4 存储并在 FP4 Tensor Core 上做 attention，省两次转换。
- [2026.04] [SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving](https://arxiv.org/abs/2604.19157) 4 位 KV 在小批量（延迟敏感）与大批量（吞吐优先）两种工况下都成立的条件。

### 5.3 读法

- 量化论文的收益要分三档看：显存（容量）、带宽（decode 速度）、算力（prefill/训练速度）。同一篇可能只赚其中一档，报告常常混着说。
- 2026 年这条线的重心已经从「推理量化」移到「训练量化」，因为推理侧能挤的已经被挤得差不多，而 RL 后训练把算力占比抬上来了。
- 算法层的节省（GQA/MLA/线性注意力）是**结构性**的，比量化更彻底；代价通常是效果或训练并行性，读的时候看它牺牲的是哪一头。

## 6 编译内核与算子

**定义**：把算法翻译成机器码的那一层，决定「同一张卡能发挥出几成」。子问题：编译器与 IR、算子融合与自动调优、attention/GEMM 内核、动态形状、LLM 驱动的内核生成。

### 6.1 打地基（≤2024）

- [2018.02] [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://arxiv.org/abs/1802.04799) 计算图 + 调度分离的编译器范式，之后所有 DL 编译器的祖先。
- [2020.02] [MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054) 多层 IR 基础设施，硬件碎片化时代的公共底座。
- [2020.06] [Ansor: Generating High-Performance Tensor Programs for Deep Learning](https://arxiv.org/abs/2006.06762) 自动调优的搜索空间构造法，把「手写 kernel 的人」变成「写搜索策略的人」。
- [2020.08] [A Learned Performance Model for Tensor Processing Units](https://arxiv.org/abs/2008.01040) 用学习到的代价模型指导编译决策，避免逐点实测的开销。
- [2021.08] [DNNFusion: Accelerating Deep Neural Networks Execution with Advanced Operator Fusion](https://arxiv.org/abs/2108.13342) 算子融合的形式化分类，内存流量降下来等于免费加速。
- [2022.10] [TPU-MLIR: A Compiler For TPU Using MLIR](https://arxiv.org/abs/2210.15016) 专用加速器的编译栈实例，说明「新卡能不能用」很大程度是编译器问题。
- [2024.06] [Optimal Kernel Orchestration for Tensor Programs with Korch](https://arxiv.org/abs/2406.09465) 内核编排（而非单内核优化）才是端到端收益的来源。
- [2024.07] [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) 异步流水 + 低精度的内核工程教科书，Hopper 上 attention 的性能上限。

### 6.2 增量（2025–2026）

- [2025.11] [QiMeng-Kernel: Macro-Thinking Micro-Coding Paradigm for LLM-Based High-Performance GPU Kernel Generation](https://arxiv.org/abs/2511.20100) 「宏观规划 + 微观编码」两段式，把 LLM 写 kernel 的失败模式拆开治。
- [2025.11] [PRAGMA: A Profiling-Reasoned Multi-Agent Framework for Automatic Kernel Optimization](https://arxiv.org/abs/2511.06345) 以 profile 为依据的多 agent 调优，替代「凭经验改」。
- [2026.01] [Towards Automated Kernel Generation in the Era of LLMs](https://arxiv.org/abs/2601.15727) 这条线的综述：任务形态、评测、失败原因。
- [2026.01] [FlashInfer-Bench: Building the Virtuous Cycle for AI-driven LLM Systems](https://arxiv.org/abs/2601.00227) 把「生成的内核」接回真实推理栈的闭环与基准。
- [2026.01] [AscendCraft: Automatic Ascend NPU Kernel Generation via DSL-Guided Transcompilation](https://arxiv.org/abs/2601.22760) 昇腾内核自动生成——国产卡的软件生态缺口正在被这条线补。
- [2026.01] [FlipFlop: A Static Analysis-based Energy Optimization Framework for GPU Kernels](https://arxiv.org/abs/2601.13345) 内核级能耗静态优化，把「省电」从硬件层拉到代码层。
- [2026.03] [KernelFoundry: Hardware-aware evolutionary GPU kernel optimization](https://arxiv.org/abs/2603.12440) 硬件感知的进化式内核优化，替代纯 LLM 生成的不稳定性。
- [2026.06] [EGG: An Expert-Guided Agent Framework for Kernel Generation](https://arxiv.org/abs/2606.26758) 专家经验注入 agent，减少无效搜索。
- [2026.06] [MusaCoder: Native GPU Kernel Generation with Full-Stack Training on Moore Threads GPU](https://arxiv.org/abs/2606.04847) 摩尔线程上的原生内核生成，国产 GPU 的软件栈进展。
- [2026.07] [Harness Engineering for LLM-Driven GPU Kernel Generation](https://arxiv.org/abs/2607.17979) 关键结论：收益主要来自约束/验证/评测的外壳工程，而不是模型本身。
- [2026.08] [RealisticTritonBench: A Benchmark for Triton-Kernel Generation in Real-World AI Frameworks](https://arxiv.org/abs/2608.12004) 把评测从玩具题挪到真实框架，修正此前虚高的成功率。
- [2026.08] [CUDA-Harness: Harnessing Agentic CUDA Kernel Generation and Optimization from Natural Language](https://arxiv.org/abs/2609.00058) 端到端 agentic CUDA 生成 + 优化流水。
- [2026.09] [Unleashing the Power of Equality Saturation for Tensor Program Superoptimization](https://arxiv.org/abs/2609.12330) 等式饱和搜索把高层代数与低层执行策略联合优化。
- [2026.12] [AscendLLM: Agentic Post-Training for Ascend Kernel Generation and Optimization](https://arxiv.org/abs/2612.09625) 针对昇腾的 agent 后训练，说明「新硬件 + 旧模型」的适配可以后训练解决。

### 6.3 读法

- 这一层的数字最容易被高估：论文里的加速比常相对未调优基线，真实收益要看它在完整推理栈里的端到端占比。
- LLM 写 kernel 这条线 2026 年的共识正在成型——瓶颈是「验证与评测外壳」，不是生成能力（见 Harness Engineering 的结论）。
- 国产卡能不能用，短期看集合通信（方向 2），中期看内核生成的成熟度（本节）——两者比峰值算力更决定实际可用性。

## 7 算力分配理论

**定义**：算力该花在哪、花多少——需求侧的唯一入口。子问题：预训练 scaling law、过训练与推理最优、test-time compute、RL 的算力-性能曲线、算力与数据/监督的替代。

### 7.1 打地基（≤2024）

- [2020.01] [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) Kaplan 版幂律：loss 对参数量/数据量/算力都是幂律——「堆算力可预测地有用」的原始命题。
- [2022.03] [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) Chinchilla：给定算力，参数与 token 应同比增长，此前的大模型全部「训练不足」。
- [2023.04] [Cerebras-GPT: Open Compute-Optimal Language Models Trained on the Cerebras Wafer-Scale Cluster](https://arxiv.org/abs/2304.03208) Chinchilla 配方在非 GPU 体系上的公开验证，配额内的算力-效果对照表。
- [2023.12] [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) 把推理成本算进最优解：部署量大时应「过训练」——训练账与推理账的第一条桥。
- [2024.03] [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) 过训练不会崩、下游任务也能外推——「故意过训练」获得理论许可。
- [2024.05] [Observational Scaling Laws and the Predictability of Language Model Performance](https://arxiv.org/abs/2405.10938) 只用已发布模型的表现反推 scaling 面，不需要自己训一堆小模型。
- [2024.07] [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) 重复采样把推理算力换成覆盖率，且斜率在对数坐标下长期不饱和——test-time 路线的奠基。
- [2024.08] [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) 给定算力预算，怎么在「更大模型」与「更多思考」之间分配，第一次给出可操作的最优策略。
- [2024.08] [Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving](https://arxiv.org/abs/2408.00724) 推理侧的算力-效果实证，含采样/验证/搜索三种花法的对照。
- [2024.10] [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840) 怎么估 scaling law 才不骗自己：数据泄漏、拟合区间、外推风险。
- [2024.10] [A Simple Model of Inference Scaling Laws](https://arxiv.org/abs/2410.16377) 用简单解析模型解释推理侧为什么会出现收益递减。
- [2024.11] [Scaling Laws for Precision](https://arxiv.org/abs/2411.04330) 精度也是可缩放的维度：低精度的损失可按「有效参数量」折算——量化与 scaling 的接口。

### 7.2 增量（2025–2026）

- [2025.01] [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) 1k 样本 + 预算强制就能复现「想更久更好」，说明 test-time scaling 的门槛比想象低。
- [2025.01] [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) RL 直接买推理能力的公开配方，后训练算力占比从此进入主流预算讨论。
- [2025.05] [Scaling over Scaling: Exploring Test-Time Scaling Plateau in Large Reasoning Models](https://arxiv.org/abs/2505.20522) 反方证据：推理长度继续加，收益进入平台期。
- [2025.06] [Scaling Test-time Compute for LLM Agents](https://arxiv.org/abs/2506.12928) 把 test-time scaling 搬到 agent 场景，结论比单轮推理更复杂（工具与环境反馈改变斜率）。
- [2025.09] [Test-Time Scaling in Reasoning Models Is Not Effective for Knowledge-Intensive Tasks Yet](https://arxiv.org/abs/2509.06861) 边界条件：知识密集型任务上「多想想」无效——算力替代不了知识。
- [2025.09] [Reinforcement Learning on Pre-Training Data](https://arxiv.org/abs/2509.19249) 预训练数据直接做 RL，数据与算力的替代关系被改写。
- [2025.10] [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786) RL 的可预测 scaling 方法学，补上「后训练怎么算预算」这一块空白。
- [2026.02] [Evaluating Test-Time Scaling of General LLM Agents](https://arxiv.org/abs/2602.18998) agent 的 test-time scaling 系统评测，含「加算力反而变差」的工况。
- [2026.03] [IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](https://arxiv.org/abs/2603.12151) 等算力约束下「采样多少、训多少」的处方，可直接改成预算参数。
- [2026.04] [Compute Aligned Training: Optimizing for Test Time Inference](https://arxiv.org/abs/2604.24957) 训练目标对齐推理时算力（让模型「值得被多想」），SFT/RL 的改造方向。
- [2026.05] [Quantifying Empirical Compute-Supervision Tradeoffs in RLVR](https://arxiv.org/abs/2605.25252) 验证器不完美时，算力与监督质量的兑换率——回答「加卡还是加标注」。

### 7.3 读法

- 这一节是**预算问题的唯一理论入口**：§1–§6 决定一度电多少钱，本节决定要买多少度电。
- 2024 的「test-time scaling 免费午餐」在 2025 被证明有条件（任务类型 + 验证器质量），做预算时按「有条件外推」处理，不要线性放大。
- 三个对预算最直接可用的结论：过训练在部署量大时是理性选择；精度可按有效参数折算；RL 后训练算力占比已进入两位数百分比。

## 8 经济调度与能耗

**定义**：把算力当生产要素——买来的卡有多少时间在干活、每度电换多少 token。子问题：集群利用率与 trace、调度（gang/拓扑感知/抢占/多租户）、能耗与功率、碳与地理、TCO 与折旧。

### 8.1 打地基（≤2024）

- [2021.10] [Synergy: Resource Sensitive DNN Scheduling in Multi-Tenant Clusters](https://arxiv.org/abs/2110.06073) 按资源敏感度做多租户调度，混部效率的上限讨论。
- [2024.01] [GPU Cluster Scheduling for Network-Sensitive Deep Learning](https://arxiv.org/abs/2401.16492) 把网络当一等资源调度，通信敏感的作业不再被随机放置毁掉。
- [2024.03] [Characterization of Large Language Model Development in the Datacenter](https://arxiv.org/abs/2403.07648) 生产集群 trace 的实证：失败率、利用率、作业形态——算「真实 MFU」最该引的一手。
- [2024.03] [Arena: Efficiently Training Large Models via Dynamic Scheduling and Adaptive Parallelism Co-Design](https://arxiv.org/abs/2403.16125) 调度与并行策略联合设计，作业进队就能拿到合适的并行度。
- [2024.03] [Optimal Resource Efficiency with Fairness in Heterogeneous GPU Clusters](https://arxiv.org/abs/2403.18545) 异构集群里效率与公平的权衡，混编卡队的现实约束。
- [2024.05] [ENOVA: Autoscaling towards Cost-effective and Stable Serverless LLM Serving](https://arxiv.org/abs/2407.09486) serverless 形态的自动扩缩，按成本而非按负载扩。
- [2024.06] [Parm: Efficient Training of Large Sparsely-Activated Models with Dedicated Schedules](https://arxiv.org/abs/2407.00599) 稀疏激活模型的专用调度，MoE 的「空转专家」问题在调度层解决。
- [2024.08] [Efficient LLM Scheduling by Learning to Rank](https://arxiv.org/abs/2408.15792) 用学习排序预测输出长度，短作业优先带来的吞吐增益。
- [2024.10] [Revisiting Service Level Objectives and System Level Metrics in Large Language Model Serving](https://arxiv.org/abs/2410.14257) 把 SLO 的定义本身拆开重审——指标选错，优化就选错。
- [2024.11] [APEX: An Extensible and Dynamism-Aware Simulator for Automated Parallel Execution in LLM Serving](https://arxiv.org/abs/2411.17651) 服务侧的并行执行仿真器，配置空间可以在离线跑。
- [2024.12] [EaCO: Resource Sharing Dynamics and Its Impact on Energy Efficiency for DNN Training](https://arxiv.org/abs/2412.08294) 共享 GPU 的能量效率动态，混部并不总是省电的实证。
- [2024.12] [Frenzy: A Memory-Aware Serverless LLM Training System for Heterogeneous GPU Clusters](https://arxiv.org/abs/2412.14479) 异构卡 + serverless 训练，把闲置算力变成可售商品。

### 8.2 增量（2025–2026）

- [2025.04] [Apt-Serve: Adaptive Request Scheduling on Hybrid Cache for Scalable LLM Inference Serving](https://arxiv.org/abs/2504.07494) 混合缓存上的自适应调度，规模化服务的排队问题。
- [2025.04] [DynaServe: Unified and Elastic Execution for Dynamic Disaggregated LLM Serving](https://arxiv.org/abs/2504.09285) 分离式服务的弹性执行，PD 配比随流量分布动态调整。
- [2025.08] [Optimal Scheduling Algorithms for LLM Inference: Theory and Practice](https://arxiv.org/abs/2508.01002) 把调度做成有理论保证的算法，而不是启发式——本节最值得先读的一篇。
- [2025.09] [Benchmarking Energy Efficiency of Large Language Models Using vLLM](https://arxiv.org/abs/2509.08867) 推理能效的公开基准方法，含「每 token 焦耳」的可复现口径。
- [2025.09] [VoltanaLLM: Energy-Efficient and SLO-Aware Disaggregated LLM Serving via Adaptive Frequency Control](https://arxiv.org/abs/2509.04827) 用 DVFS 在 SLO 内换能效，电价敏感场景的直接收益。
- [2025.10] [FairBatching: Fairness-Aware Batch Formation for LLM Inference](https://arxiv.org/abs/2510.14392) 批组成与公平性（首 token 延迟）的显式权衡。
- [2025.11] [FREESH: Fair, Resource- and Energy-Efficient Scheduling for LLM Serving on Heterogeneous GPUs](https://arxiv.org/abs/2511.00807) 异构卡队上的公平 + 能效联合调度。
- [2026.05] [The Illusion of Power Capping in LLM Decode: A Phase-Aware Energy Characterisation](https://arxiv.org/abs/2605.11999) 功率封顶在 decode 上「看起来有效其实没省」——能效数字最容易踩的坑。
- [2026.05] [PALS: Power-Aware LLM Serving for Mixture-of-Experts Models](https://arxiv.org/abs/2605.21427) MoE 服务的功率感知调度，专家激活的功率波动被显式管理。
- [2026.09] [Beyond Energy: When Sustainability Dimensions Reshape LLM Serving Decisions](https://arxiv.org/abs/2609.35569) 水、碳、生物多样性一起进决策——数据中心选址与采购的新约束。
- [2026.09] [Characterizing High Bandwidth Flash for LLM Serving](https://arxiv.org/abs/2609.39131) HBF 的实测特性曲线，判断「容量换带宽」这条路值不值的依据。
- [2026.10] [Dissecting the Carbon-SLO Tension in Geo-Distributed LLM Serving](https://arxiv.org/abs/2610.14571) 碳与延迟在全球调度里直接冲突，碳感知调度的真实代价被量化。

### 8.3 读法

- 算账时最容易被忽略的三项：利用率（买的卡不一定在干活）、功率封顶的真实效果、冷却与地理约束。本节就是这三项的文献来源。
- 「能效」和「成本」不等价：DVFS 省电但可能降吞吐，最终看每 token 的「钱」而不是每 token 的「焦耳」。
- 调度论文的收益高度依赖负载分布，读的时候先看它假设的请求长度分布，再看结论。

## 附录 A 未入正文：有分量但无 arXiv 版本

按 arXiv 收录意味着这类系统论文被系统性漏掉，以下靠会议版本（不入表、不算进 203 篇）：

| 工作 | 会议/年份 | 为什么重要 |
|:--|:--|:--|
| Orca | OSDI 2022 | 连续批处理（continuous batching）的原始出处，vLLM 之前的推理系统范式 |
| Pollux | OSDI 2021 | 弹性训练 + goodput 优化的调度框架，「该给作业多少卡」的经典问法 |
| Gavel | OSDI 2021 | 异构集群的调度策略生成（heterogeneity-aware），份额与效率的政策层 |
| Tiresias | NSDI 2020 | GPU 集群管理器的早期代表作，gang 调度与放置 |
| Alibaba HPN | SIGCOMM 2024 | 面向 LLM 训练的自研数据中心网络（双上联），国内超大规模网络一手 |
| Triton | MAPL 2019 | Triton 语言与编译器的原始论文，方向 6 的工程底座（文档比论文更常被引用） |

## 附录 B 口径冲突与待核

| # | 冲突点 | 两种说法 | 处理 |
|:--|:--|:--|:--|
| B1 | FP4 训练的可行性 | Quartet（2505.14669）：原生 FP4 可最优；Practical FP4 MoE（2603.02731）：Hopper 上需大量改造且收益有限 | 并存：前者是原生硬件假设，后者是存量硬件现实；进成本模型时按硬件代际分档 |
| B2 | test-time scaling 是否继续有效 | 2408.03314 / 2407.21787 乐观；2505.20522 / 2509.06861 报平台期与任务边界 | 并存：按任务类型与验证器质量分情况，不做单一结论 |
| B3 | KV 压缩的代价 | 多数论文报吞吐与显存收益；2607.01520 报长链推理准确率系统性下降 | 并存：收益按「吞吐」轴记，风险按「任务正确率」轴记，不可抵消 |
| B4 | MFU 的定义 | 各论文的 MFU 基准不同（是否含通信/重计算/数据加载，TPU 与 GPU 口径不同） | 只做同论文内的比较；跨论文换算必须先归一到「6ND + 本卡峰值」口径（做法见 Training-Cost §1.4） |
| B5 | 内核生成的成功率 | 早期 benchmark 报高成功率；RealisticTritonBench（2608.12004）在真实框架下显著下修 | 采信后者：以真实框架与端到端可用性为判据 |

## 附录 C 收录判据与检索式

**收录判据**（进不了成本公式的不收，除非是方法学源头）：

1. 能改 §0.2 表里的任一变量（峰值、每 token FLOPs、MFU、带宽/容量、利用率/电价）；
2. 或者定义了后来被普遍引用的口径/术语（如 FP8 格式定义、Chinchilla 配方、PagedAttention）；
3. 或者给出可复现的实测边界（能效基准、trace 实证、负结果）。

**检索式**（arXiv API，`submittedDate` 分窗，`sortBy=relevance`，每式取 16 条后人工筛）：

| 方向 | 经典窗（2020-01 ~ 2024-12） | 增量窗（2025-01 ~ 2026-12） |
|:--|:--|:--|
| §1 | `abs:"AI accelerator"`；`abs:"FP8" OR abs:"microscaling"` | `abs:"LLM inference hardware"`；`abs:"processing-in-memory" AND abs:"LLM"` |
| §2 | `abs:"collective communication" AND abs:"GPU"`；`abs:"datacenter network" AND abs:"deep learning"` | `abs:"LLM training" AND abs:"network topology"`；`abs:"optical circuit switch"` |
| §3 | `abs:"pipeline parallelism"`；`abs:"activation recomputation"` | `abs:"MoE" AND abs:"training system"`；`abs:"fault tolerance" AND abs:"large-scale model training"` |
| §4 | `abs:"KV cache" AND abs:"serving"`；`abs:"continuous batching"` | `abs:"disaggregated" AND abs:"LLM serving"`；`abs:"speculative decoding"` |
| §5 | `abs:"quantization" AND abs:"large language model"`；`abs:"sparse attention" OR abs:"linear attention"` | `abs:"FP4" AND abs:"training"`；`abs:"KV cache compression"` |
| §6 | `abs:"Triton" OR abs:"TVM" OR abs:"MLIR"`；`abs:"operator fusion" OR abs:"kernel auto-tuning"` | `abs:"kernel generation" AND abs:"LLM"`；`abs:"attention kernel"` |
| §7 | `abs:"scaling laws" AND abs:"language model"`；`abs:"compute-optimal"` | `abs:"test-time compute" OR abs:"test-time scaling"`；`abs:"RL" AND abs:"scaling" AND abs:"compute"` |
| §8 | `abs:"GPU cluster" AND abs:"scheduling"` | `abs:"LLM inference" AND abs:"scheduling" AND abs:"SLO"`；`abs:"energy" AND abs:"LLM serving"` |

**复跑方法**：

1. 上面每式加 `AND submittedDate:[窗]`，取 16 条 relevance 结果；
2. 关键工作另按标题精确检索补齐（`all:"IO-Awareness"` 这类短语比 `ti:` 前缀可靠）；
3. **每条入表前三核对**：abs 页的 `citation_title`、`citation_date`、摘要首句——凭记忆写 ID 会串（历史上曾把 2501.09747 误记为 AgiBot World）；
4. 脚本落位：一次性抓取脚本在 `.hermes/oneoff-scripts/`，稳定复用后收到 LLM-Note 仓库 `src/papers/`。
