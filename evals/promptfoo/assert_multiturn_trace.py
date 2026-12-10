# assert_multiturn_trace.py
import json


def normalize_args(raw) -> str:
    """Span 속성의 인자를 문자열로 정규화 (JSON 문자열의 한글 유니코드 이스케이프 '\\ubc30\\ub2ec' 등을 복원)"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return raw
    return json.dumps(raw, ensure_ascii=False)


def get_assert(output: str, context: dict) -> dict:
    """
    멀티턴 대화 전체 세션 동안 발생한 OTLP Span을 분석하여
    도구 호출 시퀀스와 이전 턴의 컨텍스트(날짜 등) 유지 여부를 검증합니다.
    """
    trace = context.get("trace", {})
    spans = trace.get("spans", [])
    vars_data = context.get("vars", {})
    turns = vars_data.get("turns", [])

    if not spans:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "OTLP 트레이스(Span) 데이터가 수집되지 않았습니다.",
        }

    # 1. 시간순으로 Span 정렬 후 호출된 도구 목록 추출
    sorted_spans = sorted(spans, key=lambda s: s.get("startTime", 0))
    tool_calls = []
    for span in sorted_spans:
        attrs = span.get("attributes", {})
        tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if tool_name:
            tool_calls.append({
                "name": tool_name,
                "args": normalize_args(
                    attrs.get("gen_ai.tool.call.arguments")
                    or attrs.get("input.value", "")
                ),
            })

    # 2. 기대하는 도구 호출 시퀀스 구성 (expected_tool이 null이 아닌 턴만 추출)
    expected_tools = [
        t["expected_tool"] for t in turns if t.get("expected_tool") is not None
    ]
    actual_tools = [t["name"] for t in tool_calls]

    # [검증 1] 1턴(모호한 요청)에서 도구를 섣불리 호출하지 않고, 2~3턴에서만 정확히 호출했는지 확인
    if actual_tools != expected_tools:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"멀티턴 도구 호출 시퀀스 불일치. 기대값: {expected_tools}, 실제값: {actual_tools}",
        }

    # [검증 2] 3턴("거기서 배달 음식 지출만...") 호출 시 2턴의 날짜 컨텍스트("2026-12")가 유지되었는지 확인
    #   ("12"처럼 느슨하게 검사하면 금액 등 다른 숫자에도 매칭되어 문맥 유실을 놓칠 수 있음)
    last_tool_args = tool_calls[-1]["args"]
    if "2026-12" not in last_tool_args or "배달" not in last_tool_args:
        return {
            "pass": False,
            "score": 0.5,
            "reason": f"문맥 유실(Context Drop): 후속 도구({tool_calls[-1]['name']})에 이전 턴의 날짜 또는 세부 분류 파라미터가 전달되지 않음 -> {last_tool_args}",
        }

    return {
        "pass": True,
        "score": 1.0,
        "reason": f"멀티턴 시퀀스({actual_tools}) 및 대화 컨텍스트 유지 검증 완료",
    }
