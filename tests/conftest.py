import os

# 오프라인 테스트: OTEL Span 내보내기 비활성화 (로컬 OTLP 수신기 없음), DeepEval 텔레메트리 끄기
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
