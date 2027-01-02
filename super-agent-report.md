# Super Agent（超级智能体/编排者）调研：要解决的问题与主流架构模式

## 一、要解决什么问题

单 agent＝一个 LLM＋一个窗口＋全套工具，六类硬约束：

1. **上下文有限且会腐烂**：token 越多召回越差（context rot），无关中间产物污染上下文后推理变差。[1][2]
2. **专业能力不可兼得**：工具超 20 个选择准确率下降、跨域工具互相干扰，领域提示互相稀释。[3]
3. **并行度不足**：串行探索盖不住大搜索空间；多 agent Research 内部评测比单 agent 高 90.2%，BrowseComp 表现 80% 的方差由 token 用量解释。[4]
4. **可靠性/容错**：agent 有状态、错误复利式放大，一步跑偏后续全偏，非确定性难调试；MAS 另有 14 类失败模式（MAST）。[4][5]
5. **工具与权限边界**：工具与写权限集中在一个 agent 难审计；工程共识是写操作单线程，其余只读或只出判断。[6]
6. **成本**：多 agent 通常多花 3–10× token，研究场景约 15×，只适合高价值任务。[3]

动机不是更聪明，而是上下文隔离、并行扩展 token 算力、能力与权限最小化、可替换的分工；反例：有团队花数月搭复杂多 agent，最后单 agent 改提示即可。[3]

## 二、架构模式分类（机制／场景／失败模式）

1. **Orchestrator-Worker 主从分发**：中心 LLM 运行时动态拆任务、派 worker、汇总，子任务不预定义。[7] 场景：子任务随输入变化（改多文件、多源检索）。失败：中心成信息瓶颈，子 agent 消息须绕道中心，多轮后被"传话游戏"压扁；委派描述不清致重复或遗漏。[4][8]
2. **Hierarchical 多层经理**：manager 分派＋验收，可嵌套 supervisor→team→worker。[9] 场景：大范围长周期、按团队分层。失败：经理过度指定却缺底层上下文；子 agent 默认不回传跨 agent 消息；层间延迟与 token 放大。[6]
3. **Handoff/Delegation（OpenAI Swarm 风格）**：agent 用工具返回另一 agent 移交控制权，无中心调度，保留历史只换 system prompt。[10][11] 场景：大量独立能力塞不进一个提示词（客服分域）。失败：交接后上下文/身份漂移、handoff 描述不清致误转；须先定谁拥有最终回答（handoff 与 agents-as-tools 之别）。[12]
4. **Swarm/去中心化（agent teams、peer 协商）**：worker 常驻、自主认领任务、彼此直连。[8] 场景：互相独立、可长时并行的子任务。失败：写动作冲突、完成检测困难、隐式决策碎片化；Cognition 判定任意网状 swarm 基本是干扰项。[6]
5. **Blackboard/共享状态**：无中心协调，agent 读写同一块黑板，靠终止条件收敛；源出 1985 Hayes-Roth 架构。[13][14] 场景：成果需实时互享、要消除单点故障。失败：状态污染与知识漂移、无路由致重复劳动、终止条件难定。[14]
6. **Pipeline/Flow 工作流**：预定义代码路径编排 LLM：chaining、routing、parallelization、evaluator-optimizer。[7] 场景：步骤固定、要可预测可审计（护栏与主回答分离、简单题路由小模型）。失败：路径写死难应对开放问题；把 workflow 当 agent 过度建设，官方建议先用最简方案。[7]
7. **Self-evolving/Reflection 自反思**：Reflexion 把失败信号写成文字反思存入记忆再重试（HumanEval 91% vs GPT-4 80%）。[15] 变体：generator-verifier 循环、agent 自改提示词与工具描述（使后续任务耗时降 40%）。[8][4] 场景：判分标准明确、可重试。失败：验证标准空洞致橡皮图章、生成与验证同样难时漏检、循环不收敛需设最大迭代。[8]

## 三、选型基线

三条判据（上下文污染、可并行、专精工具会冲突）之外先别上多 agent；起步选 orchestrator-subagent，按瓶颈演化。[8][16]

## 参考来源（URL）

[1] anthropic.com/engineering/effective-context-engineering-for-ai-agents
[2] research.trychroma.com/context-rot
[3] claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them
[4] anthropic.com/engineering/multi-agent-research-system
[5] arxiv.org/abs/2503.13657（Why Do Multi-Agent LLM Systems Fail?／MAST）
[6] cognition.ai/blog/multi-agents-working
[7] anthropic.com/engineering/building-effective-agents
[8] claude.com/blog/multi-agent-coordination-patterns
[9] docs.crewai.com/en/learn/hierarchical-process
[10] github.com/openai/swarm
[11] openai.github.io/openai-agents-python/handoffs/
[12] developers.openai.com/api/docs/guides/agents/orchestration
[13] arxiv.org/abs/2507.01701（bMAS：LLM 多智能体黑板架构）
[14] arxiv.org/abs/2510.01285（LLM-Based Multi-Agent Blackboard System）
[15] arxiv.org/abs/2303.11366（Reflexion）
[16] cognition.ai/blog/dont-build-multi-agents
