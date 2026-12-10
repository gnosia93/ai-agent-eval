from langchain_core.tools import tool

from agent.mock_data import MOCK_BUDGETS, MOCK_EXPENSE_DETAILS, MOCK_EXPENSES  # 가상 DB (3.1 참고)


@tool
def get_monthly_expense(month: str, category: str) -> str:
    """특정 연월(YYYY-MM)과 항목(식비, 교통비, 서버비)의 실제 지출 금액(원)을 조회합니다."""
    month_data = MOCK_EXPENSES.get(month)
    if not month_data:
        return f"{month}에 대한 지출 데이터가 없습니다."
    amount = month_data.get(category)
    if amount is None:
        return f"{category} 항목은 존재하지 않습니다."
    return str(amount)

@tool
def get_category_budget(category: str) -> str:
    """특정 항목(식비, 교통비, 서버비)의 월간 예산 한도(원)를 조회합니다."""
    budget = MOCK_BUDGETS.get(category)
    if budget is None:
        return f"{category} 항목의 예산 정보가 없습니다."
    return str(budget)

@tool
def check_budget_exceeded(expense: int, budget: int) -> str:
    """지출 금액(expense)과 예산 한도(budget)를 비교해 초과 여부와 차액을 계산합니다."""
    diff = expense - budget
    if diff > 0:
        return f"예산 초과 (초과 금액: {diff:,}원)"
    return f"예산 이내 (잔여 예산: {abs(diff):,}원)"

@tool
def filter_expense_by_category(month: str, category: str, sub_category: str) -> str:
    """특정 연월(YYYY-MM)과 항목(예: 식비)의 지출 내역 중 세부 분류(배달, 외식, 커피, 장보기)에 해당하는 건만 골라 합산합니다.
    예: "12월 식비 중 배달 음식만 합산해줘" -> month="2026-12", category="식비", sub_category="배달"
    """
    details = MOCK_EXPENSE_DETAILS.get(month, {}).get(category)
    if details is None:
        return f"{month} {category}의 세부 지출 내역이 없습니다."

    matched = [d for d in details if d["sub_category"] == sub_category]
    if not matched:
        available = ", ".join(sorted({d["sub_category"] for d in details}))
        return f"{month} {category}에 '{sub_category}' 세부 분류 지출이 없습니다. (조회 가능한 세부 분류: {available})"

    total = sum(d["amount"] for d in matched)
    items = ", ".join(f"{d['item']} {d['amount']:,}원" for d in matched)
    return f"{month} {category} 중 {sub_category} {len(matched)}건 합계 {total:,}원 ({items})"

ALL_TOOLS = [get_monthly_expense, get_category_budget, check_budget_exceeded, filter_expense_by_category]
