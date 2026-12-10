# <img src="https://github.com/gnosia93/tamed-ai-agent/blob/main/images/det-ai.png" width="2.5%"> tamed-ai-agent

> **Status:** `W.I.P`

**`tamed-ai-agent`** is an **automated CI/CD regression testing system for non-deterministic AI agents**, offering an end-to-end reference to bring predictability to autonomous, tool-using agents.

When **prompts, foundation models, or MCP tools change**, agents can experience silent regressions where reasoning paths or tool calls break. To **tame** this, the pipeline decouples the reasoning engine from dynamic tools (**MCP**) and verifies multi-step logic via a **Dual-Track Evaluation Pipeline** (OpenTelemetry + LLM-as-a-Judge) in **GitHub Actions**.

<p align="center">
<img src="https://github.com/gnosia93/tamed-ai-agent/blob/main/images/reliable-layered-defence-model.jpg" width="80%">
</p>

## AI Agent Evaluation Architecture ## 

![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/eval-driven-agent-architecture.jpg)

### _Basic_ ###

* [C1. LangGraph 에이전트 만들기](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c1-building-langgraph-agent.md)

* [C2. Promptfoo & OpenTelemetry 기반 에이전트 궤적(Trace) 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c2-agent-tragectory-eval-promptfoo-otel.md)

* [C3. DeepEval 기반 에이전트 궤적(Trace) 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c3-agent-trajectory-eval-deepeval.md)

* [C4. CI/CD 평가 파이프라인 구축](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c4-cicd-eval-pipeline.md)


### _Advanced_ ###

* [C5. 비결정성 제어(Pass@k) 및 비용·레이턴시 검증](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c5-handling-non-determinism-and-cost-latency.md)

* [C6. 멀티턴 대화 및 메모리 상태 유지 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c6-evaluating-multi-turn-conversations-and-memory-state-persistence.md)

* [C7. 가드레일 검증 및 보안 레드티밍 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c7-evaluating-guardrail-eval-and-security-red-teaming.md)

* [C8. RAG 도구 및 검색·생성 분리 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c8-evaluating-rag-tools-and-decoupled-retrieval-generation.md)

* [C9. 동적 MCP 로딩(Dynamic MCP Discovery) 및 에이전트 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/dynamic-mcp-agent-eval-guide.md)

* [C10. 가드레일 및 오동작 원천 차단 설계](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c10-prevention-by-design-guide.md)

* [C11. 프로덕션 OTEL 트레이싱 & 샘플링 / 데이터 플라이휠](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c11-otel-tracing-sample-scoring-datawheel.md)

* [C12. 멀티 에이전트(Supervisor) 위임 궤적 평가](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c12-multi-agent-supervisor-eval.md)


### _Appendix_ ###

* [A1. 프레임워크 없는 Converse API 에이전트 테스트](https://github.com/gnosia93/tamed-ai-agent/blob/main/topics/c13-framework-free-converse-agent-testing.md)






