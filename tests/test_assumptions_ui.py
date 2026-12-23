"""Regression tests for default cost scopes and assumption messages."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from marginpilot.finance import (
    accounting_assumption_codes,
    accounting_assumptions,
    calculate_store_profitability,
    validate_order_data,
)


def sample():
    return pd.DataFrame([
        dict(order_id="A", product_name="One", quantity=1, unit_price=100,
             gross_sales=100, discount_amount=0, cogs_total=40,
             shipping_cost=10, ad_cost=3, status="Completed"),
        dict(order_id="A", product_name="Two", quantity=1, unit_price=50,
             gross_sales=50, discount_amount=0, cogs_total=20,
             shipping_cost=10, ad_cost=2, status="Completed"),
    ])


def test_missing_scope_columns_disclosed():
    data = validate_order_data(sample())
    assert "multi_line_cost_scope_defaulted" in accounting_assumption_codes(data)
    fields = data.attrs["defaulted_multi_line_cost_scope_fields"]
    assert "shipping_cost" in fields
    assert "ad_cost" in fields
    messages = accounting_assumptions(data)
    assert any("shipping_cost" in msg and "ad_cost" in msg for msg in messages)


def test_blank_scope_cells_disclosed():
    raw = sample()
    raw["shipping_cost_scope"] = ["order", None]
    raw["ad_cost_scope"] = ["line", "line"]
    data = validate_order_data(raw)
    fields = data.attrs["defaulted_multi_line_cost_scope_fields"]
    assert "shipping_cost" in fields
    assert "ad_cost" not in fields
    assert "multi_line_cost_scope_defaulted" in accounting_assumption_codes(data)
    assert set(data["shipping_cost_scope"]) == {"order"}
    assert calculate_store_profitability(data)["unallocated_order_fees"] == 10


def test_explicit_scopes_do_not_trigger_default_warning():
    raw = sample()
    for field in ("shipping_cost", "ad_cost", "return_shipping_cost",
                  "return_related_expenses", "operating_expenses"):
        raw[field + "_scope"] = "line"
    data = validate_order_data(raw)
    assert "multi_line_cost_scope_defaulted" not in accounting_assumption_codes(data)


def test_single_line_defaults_do_not_trigger_multi_line_warning():
    raw = sample().iloc[:1].copy()
    data = validate_order_data(raw)
    assert "multi_line_cost_scope_defaulted" not in accounting_assumption_codes(data)


def test_legacy_order_id_disclosed():
    raw = sample().drop(columns=["order_id"])
    data = validate_order_data(raw)
    assert "order_id_generated" in accounting_assumption_codes(data)


def test_ui_translations_cover_assumption_codes():
    # Parse the literal dictionary without importing Streamlit or running the app.
    tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"))
    translations = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TRANSLATIONS" for t in node.targets)
    )
    required = {
        "order_id_generated", "multi_line_cost_scope_defaulted",
        "returned_refund_assumed_full_net_sales", "returned_refund_assumed_zero",
        "missing_recoverable_cogs_assumed_zero", "return_shipping_costs_unprovided",
        "return_related_expenses_unprovided", "other_operating_expenses_unprovided",
    }
    for lang in ("ar", "en"):
        messages = translations[lang]["accounting_assumption_messages"]
        assert required <= messages.keys()
        assert all(messages[key] for key in required)
        assert translations[lang]["unknown_accounting_assumption"]
