
## 本目录文档

- [AI-Data-Landscape.md](AI-Data-Landscape.md) 数据全景（2026-12）：模型吃什么数据、数据从哪来、六种生产方式、单位经济学、五波数据潮
- [Data-Companies.md](Data-Companies.md) 数据生产公司图谱（2026-12）：七层分层、国外/国内主表、五种计价方式、尽调清单
- [Embodied-Data.md](Embodied-Data.md) 具身数据（2026-12）：真机 / 仿真 / 世界模型三条供给线、数据金字塔、产能与成本结构

## 收录口径

- 更新截至 **2026-12-13**。`[YYYY.MM]` 是首次公开月份：经典论文保留下来定义问题，2025.07—2026 的新条目则优先收「新的数据来源、生产/筛选机制、验证方式」，不是只把当月论文堆进来。
- 本页以 arXiv 预印本和技术报告为主，`2026` 不代表已经完成同行评审。工业报告的数字按原文记录；**总 token 数、分阶段预算、领域配比是三件事**，没有披露的配比不从图片或总量猜测。

## 理论：数据墙与信息论

- [2026.01] [From Entropy to Epiplexity: Rethinking Information for Computationally Bounded Intelligence](https://arxiv.org/abs/2601.03220) 把「信息量」换成「对有限算力主体可提取的结构」（epiplexity），为「什么数据值得学」提供理论刻度。
- [2022.12] [Will we run out of data? Limits of LLM scaling based on human-generated data](https://arxiv.org/abs/2211.04325) Epoch AI：按当时趋势，训练集规模将在 2026–2032 年间追平公开人类文本存量；过训练会更早。三个出路：合成数据、跨域迁移、数据效率。
- [2023.05] [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) 数据受限时的定量结论：重复数据最多约 4 个 epoch 的收益接近全新数据，超过后迅速衰减；算力与数据的替换不是线性的。

## 语料工程（预训练）

### 开源语料与筛选基准

- [2026.12] [Generative Curation Yields Bigger and Better Data for Pretraining LLMs](https://arxiv.org/abs/2612.02061) 用 LLM + 自然语言 curation spec 替代「HTML 抽文本 + 分类器过滤」：同一 Common Crawl 池上，所得 token 是 DCLM 的 13.5 倍、Nemotron-CC 的 1.3 倍；再蒸馏成便宜的分级筛选器解决网页级成本。
- [2024.06] [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) 96 个 Common Crawl 快照洗出 15T tokens，并把去重与过滤的每一处设计做了 ablation——「怎么洗网页」的说明书。
- [2024.06] [DataComp-LM (DCLM): In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) 240T token 池 + 53 个下游 eval 的受控实验台；结论直接：模型打分过滤优于规则过滤。
- [2024.01] [Dolma: an Open Corpus of Three Trillion Tokens](https://arxiv.org/abs/2402.00159) 3T token 开源语料（网页/论文/代码/书/社交/百科），把「配比」也一起开源。
- [2023.04] [DataComp: In search of the next generation of multimodal datasets](https://arxiv.org/abs/2304.14108) 把「数据集设计」本身做成竞赛：固定训练与评测，只比筛选策略。

### 去重与配比

- [2026.11] [DAiSy: Online Data Selection by Adaptive Utility Estimation for LLM Pretraining](https://arxiv.org/abs/2611.32294) 冻结文档 embedding，用随主模型更新的轻量线性模型估计梯度效用；目标是把「给候选文档打分也要做一次主模型前后向」的成本降下来。
- [2021.07] [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) 重复样本既浪费算力又助长逐字记忆；去重同时提升效果与训练效率——语料工程的第一性操作。
- [2023.05] [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429) 用小模型 + group DRO 学各域的权重，再迁移到大模型，省掉「拍脑袋定配比」。

### 工业级配方

- [2025.10] [A Survey on LLM Mid-Training](https://arxiv.org/abs/2510.23081) 把 mid-training 定义为预训练和后训练之间的独立阶段，按数学、代码、推理、长上下文等目标组织数据，而不是统称为「继续预训练」。
- [2024.07] [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) 15T+ token 预训练的数据配比、清洗与退火流程写得最细的一份工业文档。

### 中文团队的公开数据工程

这几份报告公开了数据规模、来源和处理管线，但数据章节**均未给出全语料按语言 / 领域的精确百分比**。这里把「实际披露」和「未披露」并列，避免把 token 总量误写成配比。

- [2026.07] [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653) 文本仍按 Web Text / Code / Mathematics / Knowledge 四域组织；视觉增加 caption、图文交织、OCR、感知、视频、视觉代码。预训练上下文 8K→64K，cooldown 再到 256K→1M；报告未披露总训练 token 和四域比例。
- [2026.06] [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) Flash / Pro 分别训练 32T / 33T tokens；网页过滤批量自动生成与模板内容，数学和代码仍是核心，mid-training 加入 agentic 数据；长文档重点收科学论文与技术报告，多语料扩到长尾文化知识，未披露各域比例。
- [2026.02] [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) Base model 全阶段合计 28.5T tokens；初始 27T 语料更早强调代码和推理，长上下文三个阶段分别为 32K / 1T、128K / 500B、200K / 50B，并上调长文档和合成 agent 轨迹。软件工程数据把 repo 文件、commit diff、issue、PR 与相关源码连成统一样本。
- [2025.07] [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) 15.5T tokens，四个文本域与 K3 同源；关键增量不是简单重复原语料，而是用改写管线提高高质量数据的 token utility，同时检查事实保真与多样性。
- [2025.05] [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) 总量 36T tokens、119 种语言和方言；第一阶段超过 30T，第二阶段加 STEM / 代码，第三阶段加长度数据。Qwen2.5-VL 抽 PDF 文本再经模型精炼，数学 / 代码模型合成教科书、问答、指令、代码片段；30T+ token 做多维标注，用小代理模型做 **instance-level** 配比消融。上述第二、三阶段预算及各域比例未披露。

## SFT 数据选择

- [2026.12] [TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning](https://arxiv.org/abs/2612.11042) 比较「候选样例是否作为 demonstration」前后，目标答案的 teacher-forced 似然变化，用纯前向的 token 级信号估计微调价值；粒度从整条 QA 下沉到回答 token。
- [2025.04] [Meta-rater: A Multi-dimensional Data Selection Method for Pre-training Language Models](https://arxiv.org/abs/2504.14194) 四维质量评估（PRRC）; Meta-rater 方法训练多个代理小模型从多个维度打分，最后选出综合质量更高的数据。
- [2024.02] [Clustering and Ranking: Diversity-preserved Instruction Selection through Expert-aligned Quality Estimation](https://arxiv.org/abs/2402.18191) 用rm对qa对打分然后排序。pca降维，kmeans聚类。
- [2023.12] [What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning](https://arxiv.org/abs/2312.15685) deita。complexity, quality, and diversity。用gpt来给指令和QA对打复杂度和质量分，用emb_sim来评估相似度。
    - [论文解读：如何自动选择SFT数据](https://zhuanlan.zhihu.com/p/690779419)
    - [LLM模型之高质量数据选择和微调方法](https://zhuanlan.zhihu.com/p/703612817)
- [2023.08] [InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models](https://arxiv.org/abs/2308.07074) instag
- [2023.07] [AlpaGasus: Training A Better Alpaca with Fewer Data](https://arxiv.org/abs/2307.08701) 用 GPT-4 给样本打质量分，9k 数据训出的模型优于 52k——「少而好」比「多而杂」强的早期证据。
- [2024.02] [A Survey on Data Selection for Language Models](https://arxiv.org/abs/2402.16827) 把数据选择拆成「来源 / 筛选 / 配比」三段的系统综述，适合当索引读。

## 合成数据

- [2026.10] [Invent a Dataset: Measuring Dataset Generation Abilities with Zero Seed Data](https://arxiv.org/abs/2610.01674) 只给数据集描述、没有种子样本，直接生成后训练数据；覆盖 8 类任务、规模到 2 万条，重点检验规模增大后质量与多样性是否同步保持。
- [2026.10] [Imagine to Act: High-Fidelity Data Synthesis via Image Editing World Model for Scalable GUI Agent Training](https://arxiv.org/abs/2610.05861) 不靠重搭 GUI 模拟器，而把界面状态转移建模为图像编辑：VLM 写结构化 delta-text，图像编辑模型生成下一帧截图，补足 DOM / 文本轨迹丢失的图标和布局。
- [2022.12] [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560) 175 条种子指令自举出 5 万+ 指令数据——合成数据这条线的起点。
- [2023.06] [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) phi-1：用「教科书质量」的合成数据 + 精选网页，1.3B 模型在代码任务上超过大模型——质量比规模重要的标志性结果。
- [2023.05] [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) 递归用自生成数据训练会丢失分布尾部（model collapse 的 arXiv 版，Nature 2024 版的先声）。
- [2024.12] [AgentTrek: Agent Trajectory Synthesis via Guiding Replay with Web Tutorials](https://arxiv.org/abs/2412.09605) 抓网页教程 → 结构化任务 → VLM 回放，把「合成」用到 GUI 轨迹上，绕开昂贵的人工标注。
- [2025.01] [Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/abs/2501.03575) NVIDIA 把视频筛选、世界基础模型、后训练、视频 tokenizer 做成平台——合成物理数据的工业化路线。
- [2025.05] [DreamGen: Unlocking Generalization in Robot Learning through Video World Models](https://arxiv.org/abs/2505.12705) 视频世界模型生成「神经轨迹」，再用 latent action / 逆动力学还原伪动作，让 humanoid 泛化到未见行为。

## 行为数据：agent / computer-use / 办公

### 新进展：从「录轨迹」转向「生成可验证任务」

- [2026.12] [WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents](https://arxiv.org/abs/2612.02298) 先在 517 站点的 typed information-flow graph 上锁定跨站路径、交付物与轨迹检查条件，再生成自然语言目标；得到 3,549 个任务，并抽 100 个 live-web 任务做人工审核，按交付物 / 过程 / 答案三层判分。
- [2026.12] [OfficeRL: Training Office-Editing Agents via Verified Task Synthesis](https://arxiv.org/abs/2612.13448) 把 Word / Excel / PowerPoint 编辑效果编码成 **675 条可执行 OOXML 规则**，任务生成和奖励验证落在保存后的文件上；办公数据从「截图 + 点击」推进到可检查的最终工件。
- [2026.12] [WebLinker: State-Transition Graph Guided Trajectory Synthesis for Autonomous Web Agents](https://arxiv.org/abs/2612.13085) 先探索网站构建状态转移图，再试错补图、按图采样长轨迹；指令由真实观察到的交互反向生成，针对任务幻觉与卡死轨迹两类合成噪声。
- [2026.11] [MobileWeave: Program-First Synthesis of Dependency-Linked Tasks for Training Mobile GUI Agents](https://arxiv.org/abs/2611.23860) 先生成可执行程序而非自由文本任务，用类型化 capability graph 显式串起跨 App 的值 / 对象依赖，再执行验证；专门训练「子任务都会、但串不起来」的组合能力。
- [2026.08] [MidTool: Mid-training Data Synthesis for Agentic Tool Use](https://arxiv.org/abs/2608.20314) 以网页、PDF、代码为底，叠加真实 API、MCP 技能和文档工作流合成监督；训练识别工具能力、从上下文填参、组合调用及信息不全时恢复，而不只教固定函数模板。

### 环境与执行基础设施

- [2026.09] [DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale](https://arxiv.org/abs/2609.22978) 统一 SDK 下提供函数调用、容器、microVM、完整 VM 四类沙箱，用分层版本化环境承载突发创建、长交互状态与异构隔离；这是「环境即数据」能否工业化的执行底座。
- [2026.09] [Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms](https://arxiv.org/abs/2609.27321) 逆转「先造环境、后补规则」：先采样并求解数学机制，再把同一个机制渲染成有状态工具和轨迹评分器，生成 3,300 个环境，单个成本为数美分。

### 真实任务集与交互环境

- [2024.12] [SWE-Gym: A Scalable Environment for Training Software Engineering Agents and Verifiers](https://arxiv.org/abs/2412.21139) 2,438 个真实 Python 任务，每个含可执行环境与单测；resolve rate 提升 19 个百分点——「环境即数据」的样板。
- [2024.04] [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) 369 个跨 OS 真实任务，执行级判分；开源后成为 computer-use 的事实标准之一。
- [2023.07] [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) 812 个任务、4 个域的真实站点（电商/论坛/协作开发/内容管理），带工具与知识库。
- [2023.06] [Mind2Web: Towards a Generalist Agent for the Web](https://arxiv.org/abs/2306.06070) 2,000+ 任务、137 网站、31 域的真实网页操作数据集，跨站泛化的第一条基线。
- [2024.05] [AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents](https://arxiv.org/abs/2405.14573) 116 个程序化任务、20 个真实 App，任务可参数化动态生成——顺便解决评测泄漏。
- [2024.12] [TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks](https://arxiv.org/abs/2412.14161) 175 个真实工作任务（含跨应用协作），把 agent 评测推进到「有后果的工作」。
- [2024.07] [OfficeBench: Benchmarking Language Agents across Multiple Applications for Office Automation](https://arxiv.org/abs/2407.19056) 多应用联动的办公自动化基准，GPT-4o 最高通过率 47%——办公场景的真实难度刻度。

## 具身数据

- [2026.10] [CuraEval: Evaluating Demonstration Curation on Mixed-Skill Robot Data](https://arxiv.org/abs/2610.38221) 给示范筛选补上「同数量随机子集」和「全量训练」基线；案例中 PSD 分数主要由时长与位置量决定，与 episode 长度排序的相关系数达 0.999——复杂质量分未必比简单基线多提供信息。
- [2026.09] [The Robot Data Factory](https://arxiv.org/abs/2609.16705) 把生产单位从静态数据集改为「robot experience」：保留观察 / 动作 / 本体 / 上下文 / 结果的闭环，以任务、技能课程、同步多模态传感和外部真值持续生成、验证、评测与复用。
- [2025.03] [AgiBot World Colosseo: A Large-scale Manipulation Platform for Scalable and Intelligent Embodied Systems](https://arxiv.org/abs/2503.06669) 100 万+ 轨迹、217 任务、5 类场景，标准化采集 + 人在环质检；预训练策略比 OXE 平均高 30%。
- [2024.03] [DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](https://arxiv.org/abs/2403.12945) 76k 轨迹 / 350 小时 / 564 场景 / 84 任务，50 名采集员跨三大洲 12 个月——「一条轨迹 ≈ 16 秒有效交互」的产能刻度。
- [2023.10] [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864) 22 种机器人、21 家机构、527 技能、160,266 任务；价值在格式标准化与跨本体迁移，而不在规模。

## 评测数据

- [2026.10] [EvoProbe: Evaluation-Driven Benchmark Evolution for LLM Agents](https://arxiv.org/abs/2610.19433) 用「任务生成 → 可验证子任务评分 + 轨迹诊断 → 失败模式反馈 → 再生成」闭环更新 benchmark，让评测本身持续产生针对瓶颈的新数据。
- [2026.10] [BenchChecker: Assessing the Credibility of Bug-Fixing Benchmarks for LLMs](https://arxiv.org/abs/2610.19447) 对程序修复 benchmark 做污染取证：先探仓库是否进入模型训练，再结合公开仓库历史与测试验证 patch 是否持续存在；把「修复率高」与「见过答案」分开审。
- [2025.04] [PaperBench: Evaluating AI's Ability to Replicate AI Research](https://arxiv.org/abs/2504.01848) 20 篇 ICML 2024 论文、8,316 个可评分子任务，rubric 与原作者共同开发——「专家出题」的成本样板。
- [2024.10] [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095) 75 个 Kaggle 竞赛，答案由「跑出来的结果」定义，验证成本可摊薄。

## 版权、授权与溯源

- [2026.01] [Tracing the Data Trail: A Survey of Data Provenance, Transparency and Traceability in LLMs](https://arxiv.org/abs/2601.14311) 近十年 95 篇文献，梳理来源、透明度、可追溯性三条主轴，以及偏差 / 不确定性、隐私和工具；同时讨论透明化与保密之间的取舍。
- [2023.10] [The Data Provenance Initiative: A Large Scale Audit of Dataset Licensing & Attribution in AI](https://arxiv.org/abs/2310.16787) 大规模审计文本数据集的许可与归属链，揭示「开放语料」的授权混乱——数据合规这条线的必读。

## 主动学习

- [2024.05] [ActiveLLM: Large Language Model-based Active Learning for Textual Few-Shot Scenarios](https://arxiv.org/abs/2405.10808)
- [ALiPy: Active Learning in Python](https://github.com/NUAA-AL/ALiPy)
    - [https://parnec.nuaa.edu.cn/huangsj/alipy/](https://parnec.nuaa.edu.cn/huangsj/alipy/)
- [baifanxxx/awesome-active-learning](https://github.com/baifanxxx/awesome-active-learning)
- [modAL-python/modAL](https://github.com/modAL-python/modAL)
