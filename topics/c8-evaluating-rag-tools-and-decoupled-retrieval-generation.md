
에이전트가 지식 베이스(Vector DB, 사내 규정, 상품 매뉴얼 등)를 검색하는 RAG 도구를 사용할 때 최종 답변이 틀렸다면, **① 검색기(Retriever)가 엉뚱한 문서를 가져온 것인지** 아니면 **② 생성기(Generator/LLM)가 올바른 문서를 보고도 환각(Hallucination)을 일으킨 것인지** 원인을 분리해서 진단해야 합니다.

Promptfoo는 RAGAS(RAG Assessment)에서 유래한 컨텍스트 기반 지표를 내장하고 있어, **검색 품질(Retrieval)**과 **생성 품질(Generation)**을 각각 독립적으로 채점할 수 있습니다.


### 1. 검색(Retrieval) vs 생성(Generation) 분리 평가 지표 ###

Promptfoo에서는 질문(`query`), 검색된 문서 조각(`context`), 기준 정답, 그리고 에이전트의 최종 응답(`output`)을 교차 검증하는 4가지 핵심 assertion을 제공합니다. 이 assertion들은 모두 LLM Judge(채점 모델)를 사용합니다.

#### ① 검색기(Retriever) 평가 지표 ####
* **`context-recall` (문맥 재현율):** 정답을 도출하는 데 꼭 필요한 핵심 정보가 검색된 문서(`context`) 안에 누락 없이 포함되어 있는지 평가합니다. *(점수가 낮다면 청킹 크기, 임베딩 모델, Top-K 설정을 개선해야 합니다.)*
* **`context-relevance` (문맥 관련성):** 검색된 문서가 질문과 얼마나 관련 있는지, 불필요한 노이즈 문서가 섞여 있지 않은지 평가합니다. *(Promptfoo에는 RAGAS의 `context-precision`(랭킹 정밀도) 지표가 없습니다. 순위 품질까지 보려면 DeepEval의 `ContextualPrecisionMetric`을 사용합니다.)*

#### ② 생성기(Generator) 평가 지표 ####
* **`context-faithfulness` (충실도 / 환각 방지):** 에이전트의 최종 답변이 검색된 문서(`context`)에 근거한 사실만으로 작성되었는지 검증합니다. 문서에 없는 내용을 LLM이 지어내면(Hallucination) 감점됩니다.
* **`answer-relevance` (답변 관련성):** 생성된 답변이 사용자의 원래 질문 의도에 동문서답하지 않고 정확히 부합하는지 평가합니다.


### 2. `promptfooconfig.yaml` RAG 분리 평가 구성 예시 ###

Promptfoo의 RAG 지표를 사용하려면, `provider.py`가 에이전트 실행 중 검색 도구가 반환한 **문서 청크(Context)**를 함께 반환하도록 구성합니다. 그리고 각 assertion에서 `contextTransform`으로 그 값을 꺼내 채점 근거로 지정합니다. 최종 답변만 채점해야 하는 assertion을 위해 `options.transform`으로 답변 필드를 분리합니다.

```yaml
# promptfooconfig.yaml
providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-RAG-Agent"

# 모델 채점에 사용할 Judge 지정 (미지정 시 Promptfoo 기본값인 OpenAI 모델을 사용)
# answer-relevance는 임베딩 유사도도 계산하므로 임베딩 모델도 함께 지정
defaultTest:
  options:
    provider:
      text: "bedrock:global.anthropic.claude-sonnet-5-5"
      embedding: "bedrock:embeddings:amazon.titan-embed-text-v2:0"

tests:
  - description: "사내 식비 지원 규정 RAG 검색 정확도 및 환각 방지 검증"
    vars:
      query: "야근 식대 지원 한도는 얼마이고, 주말 특근 시에도 동일하게 적용되나요?"
      # 검색 재현율(context-recall) 계산을 위한 기준 정답(Ground Truth)
      expected_answer: "평일 야근 식대는 1인당 최대 15,000원까지 지원되며, 주말 및 공휴일 특근 시에는 20,000원까지 상향 지원됩니다."
    options:
      transform: "output.answer"   # 일반 assertion은 최종 답변만 채점
    assert:
      # --- [1단계: 검색(Retrieval) 품질 평가] ---
      # 1. 검색된 문서에 정답을 맞추기 위한 근거(평일 1.5만, 주말 2만)가 모두 들어있는가?
      - type: context-recall
        contextTransform: "output.context"   # provider가 반환한 검색 청크를 채점 근거로 사용
        threshold: 0.8
        value: "{{expected_answer}}"

      # 2. 검색된 문서가 질문과 관련 있고 노이즈가 적은가?
      - type: context-relevance
        contextTransform: "output.context"
        threshold: 0.7

      # --- [2단계: 생성(Generation) 품질 평가] ---
      # 3. 검색된 문서 내용만 바탕으로 답변했는가? (환각 여부 체크)
      - type: context-faithfulness
        contextTransform: "output.context"
        threshold: 0.9

      # 4. 질문 의도에 맞게 명확히 답변했는가?
      - type: answer-relevance
        threshold: 0.8
```

### 3. 검색 컨텍스트(`context`) 추출을 위한 `provider.py` 연동 예시 ###
 
RAG 에이전트의 경우, 도구(Tool) 실행 결과로 반환된 검색 청크(Retrieved Chunks)를 추출합니다. 이를 **`output` 객체 안에 답변과 함께** 담아 반환해야 위 설정의 `contextTransform: "output.context"`로 꺼낼 수 있습니다. 응답 최상위의 `context` 필드는 Promptfoo가 채점에 사용하지 않습니다.

```python
# provider.py (RAG 검색 문서 추출 및 반환 예시)
def call_api(prompt, options, context):
    query = context.get("vars", {}).get("query", prompt)
    
    # 에이전트 실행 (내부적으로 search_policy_docs 도구 호출)
    result = agent_graph.invoke({"messages": [("user", query)]})
    final_output = result["messages"][-1].content

    # 에이전트 메시지 히스토리(ToolMessage) 또는 OTLP Span에서 검색된 문서 청크 추출
    retrieved_chunks = []
    for msg in result["messages"]:
        if msg.type == "tool" and msg.name == "search_policy_docs":
            retrieved_chunks.append(msg.content)

    # Promptfoo에 최종 응답과 검색된 컨텍스트를 output 객체 안에서 분리하여 전달
    return {
        "output": {
            "answer": final_output,                              # options.transform: output.answer
            "context": "\n---\n".join(retrieved_chunks) or "검색 결과 없음",  # contextTransform: output.context (빈 문자열이면 오류)
        },
    }
```


### 4. 트러블슈팅 진단 매트릭스 ###

평가 실행 후 대시보드 점수를 보고 어느 파이프라인을 수정할지 다음과 같이 즉시 판단할 수 있습니다.

| `context-recall` (검색) | `context-faithfulness` (생성) | 원인 진단 및 개선 방향 |
| :--- | :--- | :--- |
| **낮음 (Fail)** | **높음 (Pass)** | **검색기(Retriever) 문제:** 문서를 못 찾았으나 LLM이 모른다고 정직하게 답함.<br>👉 *해결: 청킹 전략 수정, 하이브리드 검색(BM25+Vector) 도입, Top-K 상향* |
| **높음 (Pass)** | **낮음 (Fail)** | **생성기(LLM) 환각 문제:** 정답 문서를 잘 찾아줬는데 LLM이 내용을 왜곡하거나 지어냄.<br>👉 *해결: 시스템 프롬프트에 엄격한 근거 기반 답변 지침 추가, 인용(Citation) 강제, 출력 후 근거 검증(C10 패턴 4) 추가 (최신 Claude 모델은 temperature 조정 불가)* |
| **낮음 (Fail)** | **낮음 (Fail)** | **총체적 난국:** 엉뚱한 문서를 찾아오고, LLM마저 없는 사실을 지어냄.<br>👉 *해결: 데이터 파이프라인(문서 전처리)부터 프롬프트까지 순차 점검* |
