에이전트 프롬프트나 도구 코드가 수정되어 Pull Request(PR)가 열릴 때마다 **1) 빠른 Deterministic 검증 → 2) DeepEval 메트릭 검증 → 3) Promptfoo OTEL 궤적 검증** 순서로 자동 실행되는 파이프라인입니다.

이 저장소는 두 개의 워크플로우로 나뉩니다.

| 워크플로우 | 실행 시점 | AWS 필요 | 검증 내용 |
| :--- | :--- | :--- | :--- |
| `offline-tests.yml` | 모든 push / PR | 아니오 | 도구·그래프 로직(가짜 LLM), 채점 스크립트(합성 Span), 평가 설정(Judge 초기화, Promptfoo 설정), 문서-코드 일치 |
| `agent-eval.yml` | `agent/`, `evals/` 변경 PR | 예 | 실제 Bedrock 에이전트 실행 + Promptfoo / DeepEval 평가 (아래) |

오프라인 테스트는 "평가 하네스 자체가 망가졌는지"를 비용 없이 먼저 잡아냅니다. 예를 들어 Judge 모델을 지정하지 않아 OpenAI 키를 요구하는 경우나 채점 스크립트의 Span 필드명이 틀린 경우가 여기에 해당합니다. `agent-eval.yml`은 AWS 자격 증명을 Secrets에 등록한 뒤 저장소 변수 `ENABLE_LIVE_EVAL=true`로 켜야 실행됩니다.

### `.github/workflows/agent-eval.yml`
```yaml
name: AI Agent Evaluation Pipeline (Promptfoo + DeepEval)

on:
  pull_request:
    branches: [ main ]
    paths:
      - 'agent/**'
      - 'evals/**'
      - 'requirements.txt'
  workflow_dispatch:

permissions:
  contents: read
  pull-requests: write

jobs:
  evaluate-agent:
    name: Run Deterministic & LLM Agent Evals
    runs-on: ubuntu-latest
    # 실제 Bedrock을 호출하므로 AWS 자격 증명(Secrets)을 등록한 뒤
    # 저장소 변수 ENABLE_LIVE_EVAL=true 로 활성화합니다 (Settings > Secrets and variables > Actions > Variables).
    if: vars.ENABLE_LIVE_EVAL == 'true'

    steps:
      - name: 1. Checkout Repository
        uses: actions/checkout@v4

      - name: 2. Set up Python 3.12
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'
          cache: 'pip'

      - name: 3. Set up Node.js 20 (for Promptfoo)
        uses: actions/setup-node@v4
        with:
          node-version: '20'

      - name: 4. Install Dependencies
        run: |
          pip install -r requirements.txt
          npm install -g promptfoo@0.127.0

      - name: 5. Configure AWS Credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1

      - name: 6. Run Deterministic Tests First (Fast Fail)
        env:
          PYTHONPATH: .
        run: |
          pytest evals/deepeval/test_agent_eval.py -k "deterministic" -v

      - name: 7. Run Full DeepEval Suite (Trajectory + Bedrock Judge)
        env:
          PYTHONPATH: .
        run: |
          deepeval test run evals/deepeval/test_agent_eval.py

      - name: 8. Run Promptfoo OTEL Trajectory & Rubric Eval
        env:
          PYTHONPATH: .
        run: |
          promptfoo eval -c evals/promptfoo/promptfooconfig.yaml -o promptfoo-results.json --no-cache

      - name: 9. Upload Evaluation Artifacts
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: agent-eval-reports
          path: |
            promptfoo-results.json
            .deepeval/
```

> [!NOTE]
> * **품질 게이트:** 6~8단계는 테스트가 하나라도 실패하면 0이 아닌 종료 코드로 끝나 워크플로우가 실패합니다. `pytest`/`deepeval`은 실패 시 1, `promptfoo eval`은 실패 시 100을 반환합니다. 9단계는 실패한 경우에도 결과를 보존하려고 `if: always()`로 실행합니다.
> * **중복 실행:** 7단계 `deepeval test run`은 6단계의 결정론적 테스트까지 다시 실행합니다. 비용을 줄이려면 7단계에서 Judge 테스트만 실행하도록 `pytest evals/deepeval/test_agent_eval.py -k "llm_judge"`로 바꿀 수 있습니다.
> * **보안:** 장기 Access Key 대신 GitHub OIDC + `role-to-assume` 방식의 IAM Role 사용을 권장합니다. 이때 `permissions`에 `id-token: write`를 추가합니다.
