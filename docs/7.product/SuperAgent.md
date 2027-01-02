# Super Agent（编排者）

单 agent ＝ 一个 LLM ＋ 一个窗口 ＋ 全套工具。super agent / 多智能体编排要解决的不是"更聪明"，是单 agent 的硬约束；核心问题是：什么时候值得拆，拆了怎么不散。

## 单 agent 的六类硬约束

1. **上下文有限且会腐烂**：token 越多召回越差（context rot），无关中间产物污染窗口后推理变差。[context rot](https://research.trychroma.com/context-rot)、[Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
2. **专业能力不可兼得**：工具超 ~20 个选择准确率下降，跨域工具互相干扰、领域提示互相稀释。[Anthropic: when and how to use multi-agent](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)
3. **并行度不足**：串行探索盖不住大搜索空间。Anthropic 内部 eval 多 agent research 比单 agent 高 90.2%，代价 15× token，BrowseComp 表现 80% 方差由 token 用量解释。[multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
4. **错误复利**：agent 有状态，一步跑偏后续全偏；MAS 另有 14 类失败模式（MAST）。[Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)
5. **权限边界**：写操作集中在一个 agent 难审计，工程共识是写单线程、其余只读或只出判断。[Cognition: multi-agents working](https://cognition.com/blog/multi-agents-working)
6. **成本**：多 agent 通常多花 3–10× token（研究场景约 15×），只适合高价值任务。

## 架构模式（机制 / 适用 / 典型失败）

| 模式 | 机制 | 适用 | 典型失败 |
| --- | --- | --- | --- |
| Orchestrator-Worker | 中心动拆任务、派 worker、汇总 | 子任务随输入变化 | 中心成信息瓶颈，"传话游戏" |
| Hierarchical | 多层经理分派＋验收，可嵌套 | 大范围长周期 | 层间延迟与 token 放大，经理缺底层上下文 |
| Handoff（Swarm 风格） | 工具返回另一 agent 移交控制权 | 大量独立能力塞不进一个提示词 | 上下文/身份漂移、误转 |
| Swarm 去中心化 | worker 常驻、自主认领、彼此直连 | 独立可长时并行 | 写冲突、完成难检测；Cognition 判基本是干扰项 |
| Blackboard | 读写同一块黑板，靠终止条件收敛 | 成果需实时互享 | 状态污染、终止条件难定 |
| Pipeline/Flow | 代码路径写死编排 LLM | 步骤固定、要可预测可审计 | 开放问题应对不了，过度建设 |
| Reflection | 失败写成文字反思存记忆再重试 | 判分标准明确、可重试 | 验证标准空洞→橡皮图章，循环不收敛 |

来源：[Anthropic: building effective agents](https://www.anthropic.com/engineering/building-effective-agents)、[multi-agent coordination patterns](https://claude.com/blog/multi-agent-coordination-patterns)、[OpenAI Swarm](https://github.com/openai/swarm)、[Agents SDK handoffs](https://openai.github.io/openai-agents-python/handoffs/)、[Reflexion](https://arxiv.org/abs/2303.11366)、[blackboard 论文](https://arxiv.org/abs/2510.01285)。

## 现成方案

**框架层**

- [LangGraph](https://github.com/langchain-ai/langgraph)：图＋状态编排，checkpoint 可恢复、可观测最好（LangSmith）；样板多、学习曲线陡
- [CrewAI](https://github.com/crewAIInc/crewAI)：角色/任务，hierarchical 由 manager 分派；上手最快，但委托链会漂移、无内建 checkpoint
- [AutoGen / AG2](https://github.com/microsoft/autogen)：GroupChat 对话式互派；无终止上限时循环烧 token，微软主线已转向 Agent Framework
- [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/handoffs/)：handoff 与 agents-as-tools 两种编排，官方建议"能单 agent 就单 agent"
- [MetaGPT](https://github.com/FoundationAgents/MetaGPT)：SOP 角色流水线（PM→架构→工程）；近乎停更
- [Claude Agent SDK](https://docs.claude.com/en/agent-sdk/subagents)：spawn 子 agent（markdown 定义、限深度/并发/预算），子 agent 偏只读回答

**产品层**（闭源，作对照）

- Claude Code：单 agent ＋ 按需 subagent；Cursor：编辑器内单 agent
- Manus：中心 executor ＋ 沙箱子 agent，CodeAct；依赖单一底层模型、长任务丢上下文
- Devin：单线程主体 ＋ 工具型子 agent ＋ 独立 clean-context reviewer——目前最被认可的形态

**协议层**：[MCP](https://modelcontextprotocol.io/)（工具接入）、ACP（agent 间互操作，[openclaw acp](https://docs.openclaw.ai/cli/acp) 即其桥接实现）、[Agent Protocol](https://www.deeplens.ai/en/docs/protocol/agentprotocol/)（接口标准化）。

## 开源项目（star/活跃度 2026-12-30 GitHub API 实测）

**编排框架**

| 项目 | 分派模式 | star/活跃 | 短板 |
| --- | --- | --- | --- |
| [LangGraph](https://github.com/langchain-ai/langgraph) | 开发者写状态图，条件边+`Send` 扇出 | 47k，日更 | 学习曲线陡，LangSmith 收费 |
| [CrewAI](https://github.com/crewAIInc/crewAI) | hierarchical：manager→worker | 63k，日更 | 5+ agent 日志交织，通信 O(n²) |
| [AutoGen](https://github.com/microsoft/autogen) | GroupChatManager 轮转 | 62k，已归档（2026-11） | 并入 Microsoft Agent Framework |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | handoff 移交控制权 | 32k，日更 | 深绑 OpenAI，灵活性弱于图编排 |
| [Mastra](https://github.com/mastra-ai/mastra) | TS 图工作流，durable 挂起/恢复 | 31k，日更 | 生态较浅 |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) / [Langroid](https://github.com/langroid/langroid) / [Google ADK](https://github.com/google/adk-python) | 单 agent 循环 / 学术向 / Gemini 官方 | 22k/4k/23k，日更 | 多 agent 原语弱或厂商绑定 |

**多 agent 协作/研究**：[OpenHands](https://github.com/OpenHands/OpenHands)（97k，开发 agent 非编排）、[ChatDev](https://github.com/OpenBMB/ChatDev)（35k，场景固定）、[CAMEL](https://github.com/camel-ai/camel)（18k，偏研究）、[AgentScope](https://github.com/agentscope-ai/agentscope)（38k）、[Letta](https://github.com/letta-ai/letta)（26k，卖点是记忆非分派）。停更/半停更：[MetaGPT](https://github.com/FoundationAgents/MetaGPT)（72k，末次 push 2026-01）、[SuperAGI](https://github.com/TransformerOptimus/SuperAGI)（2025-01 停）、[AgentVerse](https://github.com/OpenBMB/AgentVerse)（2024-09 停）。

**路由型个人助理**（orchestrator-subagent 同类）：

- [OpenClaw](https://github.com/openclaw/openclaw) 397k★ 日更——把"拆解→分派 worker→验收回传"做成默认工作流的开源项目
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) 279k★ 日更——协调者+子 agent/技能/定时任务路由
- [Open Interpreter](https://github.com/OpenInterpreter/openinterpreter)（69k）、[SWE-agent](https://github.com/SWE-agent/SWE-agent)（21k）：单 agent 执行，不解决分派

**协议层**：[A2A](https://github.com/a2aproject/A2A)（27k★，Linux Foundation，agent 间任务委派与发现，事实收敛点）、[MCP](https://github.com/modelcontextprotocol/modelcontextprotocol)（10k，只管工具接入不管分派）、ACP（IBM，[已归档并入 A2A](https://github.com/i-am-bee/acp)）、[Agent Protocol](https://github.com/agi-inc/agent-protocol)（停更，[langchain 版](https://github.com/langchain-ai/agent-protocol)活跃）。

**真正解决 router 分发且 2026 活跃的 5 个**：OpenClaw、Hermes Agent、LangGraph、CrewAI、A2A。

## DeepSeek：模型 + 运行时双轨

- [deepseek-harness](https://github.com/deepseek-ai/deepseek-harness) 304k★（2026-08 创建，MIT，日更）：官方 agent 运行时，"一切皆插件"（Cordis 架构，论文见仓库），自带子 agent 收件箱与 coordinator relay——DeepSeek 的编排底座
- [dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) 26k★（2026-10，MIT，研究原型）：对应长文《Exploring Super-agent Design》——**Router 层（长期会话，只分派不执行、可无 Bash、可用小模型）→ 隔离 Worker session（强模型），Worker 不直接对人说话**；另有事件驱动两级过滤、计算-状态-环境分离、Watchdog。README 声明非官方产品。Router/Worker 双层的参考实现
- 模型层：R1 原生 function calling 弱，V3.2 起补齐（τ²-Bench 80.3、SWE-bench Verified 73.1 官方口径）；BFCL 约 61% 非第一梯队——所以编排逻辑（路由/分派/状态）交给 harness 与插件，模型只管规划与工具调用
- 社区编排长在 harness 插件上：[NanmiCoder/dsh-agent-teams](https://github.com/NanmiCoder/dsh-agent-teams)（3.5k★，captain 先出任务依赖图→人工批准→并行派发）

## 评估方法

**基准**：[GAIA](https://arxiv.org/abs/2311.12983)（真实助手题，唯一答案自动判分）、[SWE-bench](https://arxiv.org/abs/2310.06770)（resolved 率）、[METR time horizon](https://arxiv.org/pdf/2503.14499v1)（50% 成功率的任务时长，约 7 个月翻倍）、[MultiAgentBench](https://arxiv.org/abs/2503.01935)（星/链/树/图拓扑对比）。

**工程六维**：完成率 / 延迟 / token 成本 / 错误放大率（实测独立拓扑 17.2× vs 中心化 4.4×）/ 可观测性 / 人审介入次数。

## 单 agent vs 多 agent：取舍证据

- **反方**：[Cognition: Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents)——子 agent 拿不到全量 trace、决策碎片化，写操作必须单线程
- [Gao et al. 2025](https://arxiv.org/abs/2505.18286)（15 任务/9 框架）：模型越强 MAS 优势越小（MetaGPT-HumanEval 提升 10.7%→3.0%），简单任务 MAS 反因 overthinking 更差；token 为单 agent 的 4–220×；cascade 路由（简单走单 agent、难的升级多 agent）+1.1–12% 准确率且降本至 88%
- [Towards a Science of Scaling Agent Systems](https://arxiv.org/pdf/2512.08296v2)（180 组配置）：单 agent 基线超 ~45% 后协调收益转负；顺序推理任务所有多 agent 变体降 39–70%；可并行任务中心化协调 +80.8%
- [Stop Overvaluing Multi-Agent Debate](https://arxiv.org/abs/2502.08788)：36 组配置中多数多 agent 辩论不敌 CoT / self-consistency
- **正方**：[Anthropic multi-agent research](https://www.anthropic.com/engineering/multi-agent-research-system) 广度优先检索 +90.2%（15× token，需任务价值覆盖成本）

**选型判据**：三条触发条件（上下文污染、可并行、专精工具会冲突）都不满足就别上多 agent；起步 orchestrator-subagent，按瓶颈演化；**读并行、写单线程**；简单事走单 agent，难的才升级（cascade）。
