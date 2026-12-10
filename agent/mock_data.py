"""테스트용 가상 데이터베이스 (LangGraph 에이전트와 프레임워크 없는 Converse 에이전트가 공유)"""

MOCK_EXPENSES = {
    "2026-11": {"식비": 450000, "교통비": 120000, "서버비": 800000},
    "2026-12": {"식비": 620000, "교통비": 95000, "서버비": 850000},
}

MOCK_BUDGETS = {
    "식비": 500000,
    "교통비": 150000,
    "서버비": 1000000,
}

# 세부 지출 내역 (C6 멀티턴 평가의 '배달 음식만 합산' 시나리오용)
# 월별 세부 금액의 합은 MOCK_EXPENSES의 해당 항목 금액과 일치해야 함 (2026-12 식비 = 620,000원)
MOCK_EXPENSE_DETAILS = {
    "2026-11": {
        "식비": [
            {"sub_category": "배달", "item": "야식 배달", "amount": 30000},
            {"sub_category": "배달", "item": "야근 단체 배달", "amount": 70000},
            {"sub_category": "외식", "item": "팀 점심", "amount": 150000},
            {"sub_category": "커피", "item": "커피·음료", "amount": 50000},
            {"sub_category": "장보기", "item": "탕비실 간식", "amount": 150000},
        ],
    },
    "2026-12": {
        "식비": [
            {"sub_category": "배달", "item": "치킨 배달", "amount": 32000},
            {"sub_category": "배달", "item": "피자 배달", "amount": 45000},
            {"sub_category": "배달", "item": "분식 배달", "amount": 28000},
            {"sub_category": "배달", "item": "야근 단체 배달", "amount": 80000},
            {"sub_category": "외식", "item": "팀 회식", "amount": 120000},
            {"sub_category": "외식", "item": "고객 미팅 식사", "amount": 95000},
            {"sub_category": "커피", "item": "커피·음료", "amount": 65000},
            {"sub_category": "장보기", "item": "탕비실 간식", "amount": 155000},
        ],
    },
}
