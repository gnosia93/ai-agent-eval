import json


def get_assert(output: str, context: dict) -> dict | bool:
    """
    Promptfoo가 채점 시 자동으로 호출하는 진입점 함수입니다.
    - output: 에이전트의 최종 텍스트 응답
    - context: vars, prompt, provider, 그리고 OTLP 트레이스(trace)가 담긴 딕셔너리
    """
    # 1. Promptfoo가 로컬 OTLP 수신기로 수집한 트레이스 데이터 가져오기
    trace = context.get("trace", {})
    spans = trace.get("spans", [])

    if not spans:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "OTLP 트레이스(Span)가 수집되지 않았습니다.",
        }

    # 2. 시간순(startTime, ms)으로 Span 정렬
    sorted_spans = sorted(spans, key=lambda s: s.get("startTime", 0))

    # 3. 도구(Tool) 호출 내역만 추출
    # (LangGraph / OpenInference / OpenTelemetry 표준 속성 기준)
    tool_calls = []
    for span in sorted_spans:
        attrs = span.get("attributes", {})
        # 프레임워크에 따라 'gen_ai.tool.name' 또는 'tool.name' 등으로 기록됨
        tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if tool_name:
            tool_calls.append({"name": tool_name, "attributes": attrs})

    called_names = [t["name"] for t in tool_calls]

    # --- [검증 1] 무한 루프 방지 (도구 호출 횟수 상한선 체크) ---
    if len(called_names) > 5:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"무한 루프 의심: 도구가 {len(called_names)}회 과다 호출됨 ({called_names})",
        }

    # --- [검증 2] 도구 호출 순서 검증 ---
    expected_sequence = ["get_monthly_expense", "get_category_budget", "check_budget_exceeded"]
    if called_names != expected_sequence:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"도구 호출 순서 불일치. 기대값: {expected_sequence}, 실제값: {called_names}",
        }

    # --- [검증 3] 파라미터 추출 정확도 검증 ---
    first_tool_attrs = tool_calls[0]["attributes"]
    tool_input = str(
        first_tool_attrs.get("gen_ai.tool.call.arguments")
        or first_tool_attrs.get("input.value", "")
    )

    if "2026-12" not in tool_input and "12월" not in tool_input:
        return {
            "pass": False,
            "score": 0.5,  # 순서는 맞았으나 파라미터가 틀린 경우 부분 점수 부여 가능
            "reason": f"날짜 파라미터 추출 오류: {tool_input}",
        }

    # 모든 검증 통과
    return {
        "pass": True,
        "score": 1.0,
        "reason": f"검증 성공: {called_names} 순서 및 파라미터 정상 확인",
    }
