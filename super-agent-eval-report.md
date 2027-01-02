# Super Agent / 多智能体编排：方案与评估调研（2026-12-30）

## 一、现成方案
**框架层**
- **LangGraph**：图+状态编排，主 agent 按显式边分派，checkpoint 可恢复、可观测性最好（LangSmith）；短板是样板多、学习曲线陡（新团队约 10–14 人日）。https://blog.codercops.com/blog/ai-agent-frameworks-langgraph-crewai-autogen-2026
- **CrewAI**：角色/任务，hierarchical 由 manager 分派；上手最快（2–3 天）。短板：委托链约 40 次生产运行后漂移、无内建 checkpoint、token 比 LangGraph 高约 30–40%。https://n4n.ai/blog/crewai-vs-autogen-langgraph-which-scales-to-production 、https://dev.to/aibughhunter/langgraph-vs-crewai-vs-autogen-a-brutally-honest-comparison-after-6-months-2el1
- **AutoGen/AG2**：GroupChat 对话式互派；短板：无终止上限的循环烧 token（单任务约 22.7 次 LLM 调用 vs LangGraph 4.2 次），微软主线已转向 Agent Framework。https://medium.com/towards-artificial-intelligence/langgraph-vs-crewai-vs-autogen-which-ai-agent-framework-should-your-enterprise-use-in-2026-3a9ebb407b09
- **OpenAI Agents SDK**：轻量编排，handoff（移交控制权）与 agents-as-tools 两种模式，官方建议"能单 agent 就单 agent"。https://openai.github.io/openai-agents-python/handoffs 、https://developers.openai.com/api/docs/guides/agents/orchestration
- **MetaGPT**：SOP 角色流水线（PM→架构→工程）；短板：近乎停更（最后 release 2025-03）、150+ open PR、JSON 解析崩溃与高 token。https://github.com/FoundationAgents/MetaGPT/issues/1769 、https://www.reviewramble.com/github-repos/metagpt
- **Claude Agent SDK / Claude Code subagents**：主 agent 经 Agent 工具 spawn 子 agent（markdown 定义、限深度/并发/预算），子 agent 偏"只读回答"不写主代码。https://docs.claude.com/en/agent-sdk/subagents 、https://platform.claude.com/docs/en/agent-sdk/overview

**产品层**
- **Claude Code**：终端单 agent+按需 subagent；**Cursor**：编辑器内单 agent、repo 上下文；实测在真实代码库上二者优于 Manus。https://futureagi.com/blog/manus-ai-comparison-2026
- **Manus**：中心 executor+沙箱子 agent、CodeAct（代码即动作），GAIA L1 86.5%（自报）；短板：依赖单一底层模型、长任务上下文丢失。https://helicone.ai/blog/manus-benchmark-operator-comparison
- **Devin（Cognition）**：单线程主体+类工具型子 agent（Deepwiki 取上下文）+ 独立 clean-context review agent。https://cognition.com/blog/multi-agents-working
- **OpenClaw / Hermes 类个人助理 bot**：本地 Gateway 做 router，多 agent 路由=按 channel/workspace 隔离会话，模型与 harness 可插拔。https://github.com/openclaw/openclaw 、https://hermes-agent.nousresearch.com/docs

## 二、评估方法
**基准**
- GAIA（ICLR 2024）：466 道真实助手题、唯一答案自动判分；人类 92% vs GPT-4+插件 15%。https://arxiv.org/abs/2311.12983
- SWE-bench：2294 个真实 GitHub issue，指标=过测试的 resolved 率（衍生 Verified 子集）。https://arxiv.org/abs/2310.06770
- METR time horizon：能以 50% 成功率完成的"人类时长"任务长度，约每 7 个月翻倍；80% 口径约为其 1/5。https://arxiv.org/pdf/2503.14499v1 、https://metr.org/blog/2025-07-14-how-does-time-horizon-vary-across-domains
- MultiAgentBench（ACL 2025，MARBLE）：里程碑 KPI+协作分（通信/规划）+星/链/树/图拓扑对比。https://arxiv.org/abs/2503.01935

**工程维度**：①任务完成率/产出质量（LLM-as-judge：事实性、来源、工具使用）②延迟与吞吐 ③token 成本（多 agent ≈ chat 的 15×，普通 agent 4×）④错误放大率（独立拓扑 17.2× vs 中心化 4.4×）⑤可观测性（trace/checkpoint/分节点 token）⑥人审介入次数 ⑦可靠性=成功率随时长衰减。来源：https://anthropic.com/engineering/multi-agent-research-system 、https://arxiv.org/pdf/2512.08296v2

## 三、单 agent+好工具 vs 多 agent 的取舍证据
- **反方**：Cognition《Don't Build Multi-Agents》——子 agent 拿不到全量 trace，决策碎片化；写操作必须单线程。https://cognition.ai/blog/dont-build-multi-agents
- Gao et al. 2025（15 任务/9 框架）：模型越强 MAS 优势越小（MetaGPT-HumanEval 提升 10.7%→3.0%），简单任务 MAS 反因 overthinking 更差；MAS 输入 token 为单 agent 的 4–220×；其 cascade 路由（简单走单 agent、难的升级多 agent）+1.1–12% 准确率且降本至 88%。https://arxiv.org/abs/2505.18286
- 《Towards a Science of Scaling Agent Systems》（180 组配置）：单 agent 基线超约 45% 后协调收益转负（β=-0.404）；工具密集任务吃多 agent 开销；顺序推理任务所有多 agent 变体降 39–70%；可并行任务中心化协调 +80.8%。https://arxiv.org/pdf/2512.08296v2
- 《Stop Overvaluing Multi-Agent Debate》：36 组配置中多数多 agent 辩论不敌 CoT/self-consistency。https://arxiv.org/abs/2502.08788
- **正方**：Anthropic 内部 eval 中 Opus4 主+Sonnet4 子比单 Opus4 高 90.2%（广度优先检索），代价是 15× token，BrowseComp 方差 80% 由 token 用量解释——需任务价值覆盖成本。https://anthropic.com/engineering/multi-agent-research-system
- Cognition 2026 复盘：真正可用的是"写单线程+额外 agent 只贡献智能"（clean-context reviewer、smart friend），并行 writer swarm 大多不 work。https://cognition.com/blog/multi-agents-working

**给第 4 问的评估框架**：按五维打分——①任务可否并行只读 ②单 agent 基线成功率（>45% 别加 agent）③token/延迟预算 ④写操作错误可否回溯 ⑤可观测与人审成本；默认单 agent+好工具，触顶再上"读并行、写单线程"。
