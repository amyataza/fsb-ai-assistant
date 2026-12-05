"""Back-of-envelope ROI for a document-question assistant like this one.

Every default below is a HYPOTHETICAL input chosen to make the example readable,
except the two token counts and the usable-answer share, which come from this
project's own evaluation (eval/results/). Replace the hypothetical ones with
numbers measured in your own organisation before trusting any output.

    python scripts/roi.py                         # the worked example in the README
    python scripts/roi.py --questions 500         # fewer questions a month
    python scripts/roi.py --json                  # machine-readable

Model prices are US dollars per million tokens, checked against Anthropic's
published pricing page on 5 December 2026 (Claude Haiku 5.5, prompts up to
100k tokens). Prices change: check before you rely on them.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

# --- Measured in this project (eval/results/, 50 questions, single run) ---------
RAG_INPUT_TOKENS = 1_366  # average input tokens per question, hybrid top 5
FULL_INPUT_TOKENS = 46_161  # average input tokens per question, whole report
OUTPUT_TOKENS = 61  # about 43 words per answer at roughly 1.4 tokens a word
USABLE_SHARE = 0.925  # 37 of 40 in-scope answers graded correct (an upper bound)

# --- Published prices, USD per million tokens, Claude Haiku 5.5, 5 Dec 2026 -----
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50
PRICE_CACHE_HIT = 0.01


@dataclass
class Inputs:
    questions_per_month: float = 400  # hypothetical
    minutes_manual: float = 15.0  # hypothetical: find, read, confirm in the source
    minutes_assisted: float = 4.0  # hypothetical: ask, read, open the cited page
    usable_share: float = USABLE_SHARE  # share of answers that need no fallback search
    hourly_cost: float = 50.0  # hypothetical loaded cost of an hour, USD
    wrong_answer_cost: float = 0.0  # cost of one wrong answer that gets acted on
    wrong_answer_prob: float = 0.0  # chance an assisted answer is wrong AND unnoticed
    build_hours: float = 80.0  # hypothetical one-off build and evaluation effort
    upkeep_hours_per_month: float = 6.0  # hypothetical: refresh documents, re-run eval
    hosting_per_month: float = 25.0  # hypothetical, USD
    input_tokens: float = RAG_INPUT_TOKENS
    full_input_tokens: float = FULL_INPUT_TOKENS
    output_tokens: float = OUTPUT_TOKENS
    price_input: float = PRICE_INPUT
    price_output: float = PRICE_OUTPUT
    price_cache_hit: float = PRICE_CACHE_HIT


def model_cost_per_question(input_tokens: float, output_tokens: float, price_in: float, price_out: float) -> float:
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def compute(i: Inputs) -> dict:
    hour = i.hourly_cost / 60.0  # cost of a minute

    # Time per question when assisted: the assisted path, plus a manual fallback
    # whenever the answer was not usable.
    minutes_assisted_eff = i.minutes_assisted + (1 - i.usable_share) * i.minutes_manual
    saved_minutes = i.minutes_manual - minutes_assisted_eff
    saving_per_question = saved_minutes * hour - i.wrong_answer_prob * i.wrong_answer_cost

    rag_model = model_cost_per_question(i.input_tokens, i.output_tokens, i.price_input, i.price_output)
    full_model = model_cost_per_question(i.full_input_tokens, i.output_tokens, i.price_input, i.price_output)
    full_cached = model_cost_per_question(i.full_input_tokens, i.output_tokens, i.price_cache_hit, i.price_output)

    monthly_saving = i.questions_per_month * saving_per_question
    monthly_run = i.questions_per_month * rag_model + i.hosting_per_month + i.upkeep_hours_per_month * i.hourly_cost
    net_monthly = monthly_saving - monthly_run
    build_cost = i.build_hours * i.hourly_cost
    payback = build_cost / net_monthly if net_monthly > 0 else None

    fixed = i.hosting_per_month + i.upkeep_hours_per_month * i.hourly_cost
    margin = saving_per_question - rag_model
    break_even = fixed / margin if margin > 0 else None

    return {
        "assisted_minutes_effective": round(minutes_assisted_eff, 2),
        "minutes_saved_per_question": round(saved_minutes, 2),
        "saving_per_question": round(saving_per_question, 2),
        "monthly_saving": round(monthly_saving, 2),
        "monthly_run_cost": round(monthly_run, 2),
        "net_monthly_benefit": round(net_monthly, 2),
        "build_cost": round(build_cost, 2),
        "payback_months": None if payback is None else round(payback, 1),
        "break_even_questions_per_month": None if break_even is None else round(break_even),
        "model_cost_per_1000_rag": round(rag_model * 1000, 2),
        "model_cost_per_1000_full_report": round(full_model * 1000, 2),
        "model_cost_per_1000_full_report_cached": round(full_cached * 1000, 2),
        "full_vs_rag_cost_ratio": round(full_model / rag_model, 1),
    }


def render(i: Inputs, r: dict) -> str:
    def money(x: float) -> str:
        return f"-${-x:,.2f}" if x < 0 else f"${x:,.2f}"

    payback = "never at these inputs" if r["payback_months"] is None else f"{r['payback_months']} months"
    be = "not reachable at these inputs" if r["break_even_questions_per_month"] is None else f"{r['break_even_questions_per_month']:,}"
    return "\n".join(
        [
            "Inputs (hypothetical unless marked measured)",
            f"  questions per month                {i.questions_per_month:,.0f}",
            f"  minutes per manual lookup          {i.minutes_manual:g}",
            f"  minutes per assisted lookup        {i.minutes_assisted:g}",
            f"  usable answers (measured, upper)   {i.usable_share:.1%}",
            f"  loaded cost per hour               {money(i.hourly_cost)}",
            f"  build / upkeep / hosting           {i.build_hours:g} h / {i.upkeep_hours_per_month:g} h a month / {money(i.hosting_per_month)} a month",
            f"  input tokens, RAG (measured)       {i.input_tokens:,.0f}",
            f"  input tokens, full report (meas.)  {i.full_input_tokens:,.0f}",
            "",
            "Results",
            f"  minutes saved per question         {r['minutes_saved_per_question']}",
            f"  labour saving per month            {money(r['monthly_saving'])}",
            f"  running cost per month             {money(r['monthly_run_cost'])}  (model + hosting + upkeep)",
            f"  net benefit per month              {money(r['net_monthly_benefit'])}",
            f"  one-off build cost                 {money(r['build_cost'])}",
            f"  payback                            {payback}",
            f"  break-even questions per month     {be}",
            "",
            "Model cost per 1,000 questions (Claude Haiku 5.5 list prices)",
            f"  RAG, top 5 passages                {money(r['model_cost_per_1000_rag'])}",
            f"  whole report, no caching           {money(r['model_cost_per_1000_full_report'])}  ({r['full_vs_rag_cost_ratio']}x RAG)",
            f"  whole report, cached prompt        {money(r['model_cost_per_1000_full_report_cached'])}",
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Inputs()
    flags = {
        "questions": "questions_per_month",
        "minutes-manual": "minutes_manual",
        "minutes-assisted": "minutes_assisted",
        "usable": "usable_share",
        "hourly": "hourly_cost",
        "wrong-cost": "wrong_answer_cost",
        "wrong-prob": "wrong_answer_prob",
        "build-hours": "build_hours",
        "upkeep-hours": "upkeep_hours_per_month",
        "hosting": "hosting_per_month",
        "input-tokens": "input_tokens",
        "full-input-tokens": "full_input_tokens",
        "output-tokens": "output_tokens",
        "price-in": "price_input",
        "price-out": "price_output",
        "price-cache-hit": "price_cache_hit",
    }
    for flag, field in flags.items():
        p.add_argument(f"--{flag}", dest=field, type=float, default=getattr(d, field), help=f"default {getattr(d, field):g}")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = vars(p.parse_args())
    as_json = args.pop("json")
    inputs = Inputs(**args)
    result = compute(inputs)
    print(json.dumps({"inputs": asdict(inputs), "results": result}, indent=2) if as_json else render(inputs, result))


if __name__ == "__main__":
    main()
