"""C12 멀티 에이전트의 위임·도구 격리·루프 방지 로직을 Bedrock 없이 검증합니다."""
from agent.multi_agent import MAX_DELEGATIONS, build_multi_agent_graph, run_multi_agent_with_trace
from tests.fakes import answer, scripted, tool_call


def test_supervisor_delegates_to_both_agents_and_records_trajectory():
    supervisor = scripted(
        tool_call("ask_finance_agent", task="2026-12 식비 지출과 예산을 비교해 초과 여부를 알려줘"),
        tool_call("ask_policy_agent", task="식비 증빙 규정을 알려줘"),
        answer("12월 식비는 120,000원 초과했고, 식비는 1인당 1회 3만원 한도입니다."),
    )
    finance = scripted(
        tool_call("get_monthly_expense", month="2026-12", category="식비"),
        tool_call("get_category_budget", category="식비"),
        tool_call("check_budget_exceeded", expense=620000, budget=500000),
        answer("620,000원 지출, 예산 500,000원, 120,000원 초과"),
    )
    policy = scripted(tool_call("get_expense_guideline", category="식비"), answer("1인당 1회 최대 3만원 한도"))

    res = run_multi_agent_with_trace("12월 식비 초과 여부와 증빙 규정 알려줘",
                                     graph=build_multi_agent_graph(supervisor, finance, policy))

    assert res["delegations"] == ["ask_finance_agent", "ask_policy_agent"]
    finance_run, policy_run = res["agent_runs"]
    assert [t["name"] for t in finance_run["tool_calls"]] == [
        "get_monthly_expense", "get_category_budget", "check_budget_exceeded"]
    assert "2026-12" in finance_run["task"]                      # 위임 시 조건이 전달되었는가
    assert policy_run["tool_calls"] == [{"name": "get_expense_guideline", "args": {"category": "식비"}}]
    assert res["retrieval_context"][0].startswith("[ask_finance_agent] 620,000원")
    # Supervisor는 각 위임 결과(ToolMessage)를 보고 다음 결정을 내림
    assert "120,000원 초과" in str(supervisor.calls[1])


def test_specialists_are_tool_isolated():
    # 규정 에이전트가 재무 도구를 호출하려 하면 ToolNode가 '없는 도구' 오류로 응답하고 실제 실행되지 않음
    supervisor = scripted(tool_call("ask_policy_agent", task="식비 규정"), answer("완료"))
    policy = scripted(tool_call("get_monthly_expense", month="2026-12", category="식비"), answer("조회할 수 없습니다"))
    res = run_multi_agent_with_trace("식비 규정", graph=build_multi_agent_graph(supervisor, scripted(), policy))
    run = res["agent_runs"][0]
    assert run["tool_calls"][0]["name"] == "get_monthly_expense"   # 시도는 기록되지만
    assert "620000" not in run["output"]                            # 데이터는 반환되지 않음
    tool_reply = policy.calls[1][-1]
    assert "not a valid tool" in tool_reply.content


def test_delegation_loop_is_capped():
    # Supervisor가 같은 에이전트를 계속 호출해도 MAX_DELEGATIONS에서 강제 종료
    loops = [tool_call("ask_finance_agent", task="2026-12 식비") for _ in range(MAX_DELEGATIONS)]
    supervisor = scripted(*loops, answer("지금까지 결과로 답변합니다."))
    finance = scripted(*[answer("620,000원") for _ in range(MAX_DELEGATIONS)])
    res = run_multi_agent_with_trace("식비", graph=build_multi_agent_graph(supervisor, finance, scripted()))
    assert len(res["delegations"]) == MAX_DELEGATIONS
    assert res["output"] == "지금까지 결과로 답변합니다."
    assert "상한" in supervisor.calls[-1][-1].content
