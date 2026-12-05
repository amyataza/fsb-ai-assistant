import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("roi", Path(__file__).resolve().parents[1] / "scripts" / "roi.py")
roi = importlib.util.module_from_spec(spec)
sys.modules["roi"] = roi  # dataclasses look the module up by name
spec.loader.exec_module(roi)


def test_arithmetic_with_fixed_inputs():
    i = roi.Inputs(
        questions_per_month=1000,
        minutes_manual=10,
        minutes_assisted=2,
        usable_share=0.8,  # 20% fall back to a manual lookup
        hourly_cost=60,  # $1 a minute
        build_hours=10,
        upkeep_hours_per_month=1,
        hosting_per_month=40,
        input_tokens=1_000_000,  # $0.10 + output below = easy numbers
        output_tokens=0,
        full_input_tokens=10_000_000,
        price_input=0.10,
        price_output=0.50,
        price_cache_hit=0.01,
    )
    r = roi.compute(i)
    assert r["assisted_minutes_effective"] == 4.0  # 2 + 0.2 * 10
    assert r["minutes_saved_per_question"] == 6.0
    assert r["saving_per_question"] == 6.0
    assert r["monthly_saving"] == 6000.0
    assert r["model_cost_per_1000_rag"] == 100.0  # 1M tokens * $0.10 = $0.10 a question
    assert r["monthly_run_cost"] == 100.0 + 40.0 + 60.0  # model + hosting + upkeep hour
    assert r["net_monthly_benefit"] == 5800.0
    assert r["build_cost"] == 600.0
    assert r["payback_months"] == 0.1
    assert r["full_vs_rag_cost_ratio"] == 10.0


def test_no_payback_when_saving_is_negative():
    r = roi.compute(roi.Inputs(questions_per_month=10, minutes_assisted=20, minutes_manual=15))
    assert r["payback_months"] is None
    assert r["break_even_questions_per_month"] is None


def test_wrong_answer_cost_reduces_saving():
    base = roi.compute(roi.Inputs())
    risky = roi.compute(roi.Inputs(wrong_answer_cost=1000, wrong_answer_prob=0.01))
    assert risky["saving_per_question"] == round(base["saving_per_question"] - 10, 2)
