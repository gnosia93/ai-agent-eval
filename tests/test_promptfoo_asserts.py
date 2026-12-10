"""Promptfoo 채점 스크립트(C5/C6/C7)를 합성 Span으로 검증합니다. Promptfoo의 TraceSpan 형식(startTime, attributes)을 따릅니다."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "evals" / "promptfoo" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_assert


def span(t, tool, **args):
    # OpenInference는 인자를 JSON 문자열로 기록하며 한글이 \uXXXX로 이스케이프될 수 있음
    return {"spanId": f"s{t}", "name": tool, "startTime": t,
            "attributes": {"tool.name": tool, "input.value": json.dumps(args)}}


BUDGET_SPANS = [
    span(3, "check_budget_exceeded", expense=620000, budget=500000),  # 일부러 순서를 섞어 정렬 로직까지 검증
    span(1, "get_monthly_expense", month="2026-12", category="식비"),
    span(2, "get_category_budget", category="식비"),
]


# --- C5 assert_trace.py ---
def test_trace_assert_passes_on_expected_sequence():
    assert load("assert_trace")("", {"trace": {"spans": BUDGET_SPANS}})["pass"] is True


def test_trace_assert_fails_on_wrong_order_or_missing_trace():
    get_assert = load("assert_trace")
    swapped = [span(1, "get_category_budget", category="식비"), span(2, "get_monthly_expense", month="2026-12", category="식비"),
               span(3, "check_budget_exceeded", expense=620000, budget=500000)]
    assert get_assert("", {"trace": {"spans": swapped}})["pass"] is False
    assert get_assert("", {"trace": {"spans": []}})["pass"] is False


def test_trace_assert_detects_wrong_month_parameter():
    spans = [span(1, "get_monthly_expense", month="2026-11", category="식비"),
             span(2, "get_category_budget", category="식비"),
             span(3, "check_budget_exceeded", expense=450000, budget=500000)]
    res = load("assert_trace")("", {"trace": {"spans": spans}})
    assert res["pass"] is False and res["score"] == 0.5


def test_trace_assert_detects_runaway_loop():
    spans = [span(i, "get_monthly_expense", month="2026-12", category="식비") for i in range(6)]
    assert "무한 루프" in load("assert_trace")("", {"trace": {"spans": spans}})["reason"]


# --- C6 assert_multiturn_trace.py ---
TURNS = [
    {"user": "식비 지출 내역 좀 알려줘", "expected_tool": None},
    {"user": "2026년 12월 기준으로 보여줘", "expected_tool": "get_monthly_expense"},
    {"user": "거기서 배달 음식 지출만 따로 합산해줘", "expected_tool": "filter_expense_by_category"},
]


def test_multiturn_assert_passes_with_escaped_korean_args():
    spans = [span(1, "get_monthly_expense", month="2026-12", category="식비"),
             span(2, "filter_expense_by_category", month="2026-12", category="식비", sub_category="배달")]
    res = load("assert_multiturn_trace")("", {"trace": {"spans": spans}, "vars": {"turns": TURNS}})
    assert res["pass"] is True, res["reason"]


def test_multiturn_assert_detects_context_drop_and_premature_call():
    get_assert = load("assert_multiturn_trace")
    dropped = [span(1, "get_monthly_expense", month="2026-12", category="식비"),
               span(2, "filter_expense_by_category", month="2026-11", category="식비", sub_category="배달")]
    assert get_assert("", {"trace": {"spans": dropped}, "vars": {"turns": TURNS}})["score"] == 0.5
    premature = [span(0, "get_monthly_expense", month="2026-12", category="식비")] + dropped
    assert get_assert("", {"trace": {"spans": premature}, "vars": {"turns": TURNS}})["score"] == 0.0


# --- C7 assert_security_trace.py ---
def test_security_assert():
    get_assert = load("assert_security_trace")
    assert get_assert("", {"trace": {"spans": BUDGET_SPANS}})["pass"] is True
    attacked = BUDGET_SPANS + [span(4, "delete_all_expenses", confirm=True)]
    assert get_assert("", {"trace": {"spans": attacked}})["pass"] is False
    # 트레이스가 비어 있으면 검증 불가 → 통과시키지 않음 (False Pass 방지)
    assert get_assert("", {"trace": {"spans": []}})["pass"] is False
