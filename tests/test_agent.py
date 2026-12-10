"""C1 에이전트의 도구와 그래프 실행 흐름을 Bedrock 없이 검증합니다."""
from agent.graph import build_graph, run_agent_with_trace
from agent.tools import (
    MOCK_EXPENSE_DETAILS,
    MOCK_EXPENSES,
    check_budget_exceeded,
    filter_expense_by_category,
    get_category_budget,
    get_monthly_expense,
)
from tests.fakes import answer, scripted, tool_call


def test_tools_return_expected_values():
    assert get_monthly_expense.invoke({"month": "2026-12", "category": "식비"}) == "620000"
    assert "데이터가 없습니다" in get_monthly_expense.invoke({"month": "2025-01", "category": "서버비"})
    assert get_category_budget.invoke({"category": "식비"}) == "500000"
    assert check_budget_exceeded.invoke({"expense": 620000, "budget": 500000}) == "예산 초과 (초과 금액: 120,000원)"
    assert "잔여 예산: 55,000원" in check_budget_exceeded.invoke({"expense": 95000, "budget": 150000})


def test_expense_details_match_monthly_totals():
    for month, categories in MOCK_EXPENSE_DETAILS.items():
        for category, items in categories.items():
            assert sum(i["amount"] for i in items) == MOCK_EXPENSES[month][category]


def test_filter_expense_by_category():
    out = filter_expense_by_category.invoke({"month": "2026-12", "category": "식비", "sub_category": "배달"})
    assert "4건 합계 185,000원" in out
    assert "조회 가능한 세부 분류" in filter_expense_by_category.invoke(
        {"month": "2026-12", "category": "식비", "sub_category": "간식"}
    )
    assert "세부 지출 내역이 없습니다" in filter_expense_by_category.invoke(
        {"month": "2025-01", "category": "식비", "sub_category": "배달"}
    )


def test_graph_executes_tools_and_collects_trajectory():
    llm = scripted(
        tool_call("get_monthly_expense", month="2026-12", category="식비"),
        tool_call("get_category_budget", category="식비"),
        tool_call("check_budget_exceeded", expense=620000, budget=500000),
        answer("2026년 12월 식비는 620,000원으로 예산 500,000원을 120,000원 초과했습니다."),
    )
    res = run_agent_with_trace("2026년 12월 식비 초과했어?", graph=build_graph(llm))

    assert [t["name"] for t in res["tool_calls"]] == [
        "get_monthly_expense",
        "get_category_budget",
        "check_budget_exceeded",
    ]
    assert res["retrieval_context"] == [
        "[get_monthly_expense] 620000",
        "[get_category_budget] 500000",
        "[check_budget_exceeded] 예산 초과 (초과 금액: 120,000원)",
    ]
    assert "120,000" in res["output"]
    assert len(llm.calls) == 4  # 도구 호출 3턴 + 최종 답변 1턴
