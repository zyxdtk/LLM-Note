# Agent

> 架构层面的梳理（单 agent 的局限、7 种编排模式、方案与评估、单/多 agent 取舍证据）见 [SuperAgent](SuperAgent.md)。

## 相关工作

- [2026.01] [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868) Agent 在命令行环境的 benchmark
- [2026.02] [SWE-Universe: Scale Real-World Verifiable Environments to Millions](https://arxiv.org/abs/2602.02361) 大规模真实世界可验证的软件开发环境
- [2026.02] [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) 从 Vibe Coding 到智能体工程
- [2026.01] [When Single-Agent with Skills Replace Multi-Agent Systems and When They Fail](https://arxiv.org/pdf/2601.04748)
- [2025.11] [Evo-Memory: Benchmarking LLM Agent Test-time Learning with Self-Evolving Memory]https://arxiv.org/abs/2511.20857)
- [2025.09] [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547)
- [2025.09] [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) anthropic，
- [2025.08] [A SURVEY OF SELF-EVOLVING AGENTS: ON PATH TOARTIFICIAL SUPER INTELLIGENCE](https://arxiv.org/pdf/2507.21046)
- [2025.05] [Leveraging Dual Process Theory in Language Agent Framework for Real-time Simultaneous Human-AI Collaboration](https://arxiv.org/pdf/2502.11882)  system1和system2
- [2025.03] [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)
    - [为什么多 Agent 系统总是失败？](https://zhuanlan.zhihu.com/p/1900953262250780260)
- [2024.10] [AutoGLM: Autonomous Foundation Agents for GUIs](https://arxiv.org/pdf/2411.00820) 三个insight，中间接口设计、自进化的课程RL、策略分布漂移
    - [AutoGLM](https://xiao9905.github.io/AutoGLM/) 演示视频
- [2024.03] [深度长文』吴恩达：AI Agent 4种最常见的设计模式](https://blog.csdn.net/weixin_40774379/article/details/139133605) reflection、tool use、planning、multi-agent collaboration
- [2024.02] [Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models](https://arxiv.org/abs/2402.14207) 跟deepresearch有点像了
    - [stanford-oval/storm](https://github.com/stanford-oval/storm)
- [2024.01] [Agent AI: Surveying the Horizons of Multimodal Interaction](https://arxiv.org/abs/2401.03568)
    - [《Agent AI：多模态交互前沿调查》-- 李飞飞团队](https://zhuanlan.zhihu.com/p/12759357195)
- [2023.12] [An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511)
    - [SqueezeAILab/LLMCompiler](https://github.com/SqueezeAILab/LLMCompiler)
- [2023.03] [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
    - [noahshinn/reflexion](https://github.com/noahshinn/reflexion)
- [2022.10] [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)  ReAct，Google，query、think、action、result。
    - [Agent的九种设计模式(图解+代码)](https://zhuanlan.zhihu.com/p/692971105)
    - [ysymyth/ReAct](https://github.com/ysymyth/ReAct)

## 个性化

- [2025.04] [ADAPT: Actively Discovering and Adapting to Preferences for any Task](https://arxiv.org/abs/2504.04040)

## 记忆

- [2025.12] [Nested Learning: The Illusion of Deep Learning Architecture](https://arxiv.org/pdf/2512.24695)

## 开源项目

- [mem0ai/mem0](https://github.com/mem0ai/mem0) agent的记忆层
- [Perplexica](https://github.com/ItzCrazyKns/Perplexica) ai搜索引擎
- [bytedance/deer-flow](https://github.com/bytedance/deer-flow)

## 博弈游戏 Agent

- [2024.01] [PokerLLM: Large Language Models Are Effective Decision-Makers for Poker](https://arxiv.org/abs/2401.06781) - 大模型作为扑克博弈决策者
  - [pokerllm/pokerbench](https://github.com/pokerllm/pokerbench) - PokerLLM 评测基准框架
  - [PokerLLM paper @ UT Austin](https://repositories.lib.utexas.edu/items/c5522380-e675-42fe-b327-3f36d960dbea)
- 德州扑克相关项目
  - [jfamestad/TexasHoldemAgents](https://github.com/jfamestad/TexasHoldemAgents) - 多种德州扑克 AI Agent 实现
  - [bupticybee/AlphaNLHoldem](https://github.com/bupticybee/AlphaNLHoldem) - 德州扑克无限制 Hold'em Alpha 算法
- 卡牌游戏强化学习
  - [datamllab/rlcard-tutorial](https://github.com/datamllab/rlcard-tutorial) - RLCard 强化学习教程
  - [datamllab/rlcard-showdown](https://github.com/datamllab/rlcard-showdown) - RLCard 卡牌游戏对战平台
  - [datamllab/awesome-game-ai](https://github.com/datamllab/awesome-game-ai) - Game AI 资源精选合集


