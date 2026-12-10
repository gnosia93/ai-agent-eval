import pytest
from deepeval.models import AmazonBedrockModel

@pytest.fixture(scope="session")
def bedrock_judge():
    """DeepEval 메트릭 채점에 사용할 AWS Bedrock Judge 모델 초기화"""
    return AmazonBedrockModel(
        model="global.anthropic.claude-sonnet-5-5",
        region="us-east-1",
        # DeepEval 내장 단가표에 없는 신규 모델은 토큰 단가(USD/token)를 직접 지정해야 합니다.
        # Bedrock Claude Sonnet 5.5 On-Demand 요금 (global. 프로파일, us-east-1): 입력 $2 / 출력 $10 per 1M tokens
        # (us. 등 리전 프로파일은 10% 할증: $2.20 / $11.00)
        cost_per_input_token=2 / 1_000_000,
        cost_per_output_token=10 / 1_000_000,
        # temperature를 지정하지 않습니다 (Claude Sonnet 5.5는 샘플링 파라미터 지정 시 400 오류).
    )
