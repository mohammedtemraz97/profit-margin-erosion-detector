import numpy as np
import pandas as pd
import pytest

from marginpilot import finance as f

COMPLETED = "مكتمل"
RETURNED = "مرتجع"


def row(**overrides):
    base = dict(
        order_id="O1", product_name="P", quantity=1, unit_price=100.0, gross_sales=100.0,
        discount_amount=0.0, cogs_total=40.0, shipping_cost=5.0, ad_cost=2.0, status=COMPLETED,
    )
    base.update(overrides)
    return base


def frame(*rows):
    return pd.DataFrame(list(rows))


def product_profit(df, name="P"):
    result = f.calculate_product_profitability(df)
    return float(result.loc[result["product_name"].eq(name), "net_profit"].iloc[0])


def code_of(fn, *args, **kwargs):
    with pytest.raises(f.FinanceValidationError) as info:
        fn(*args, **kwargs)
    return info.value.code


# ---------- refunds ----------

def test_returned_row_without_refund_is_fully_refunded_at_net_sales():
    df = frame(row(status=RETURNED, discount_amount=10.0))
    # net sales 90 fully refunded -> revenue 0; costs: non-recoverable COGS 40 + shipping 5 + ad 2
    assert product_profit(df) == pytest.approx(-47.0)


def test_returned_row_partial_refund_reduces_revenue_only_by_refund():
    df = frame(row(status=RETURNED, refund_amount=30.0))
    # revenue 100-30=70; costs 40+5+2 -> profit 23
    assert product_profit(df) == pytest.approx(23.0)


def test_completed_row_partial_refund_is_supported_and_keeps_cogs():
    df = frame(row(status=COMPLETED, refund_amount=25.0))
    # revenue 75; COGS 40 stays expensed (completed sale); shipping 5, ad 2 -> profit 28
    assert product_profit(df) == pytest.approx(28.0)


def test_completed_row_without_refund_amount_assumes_no_refund():
    df = frame(row(status=COMPLETED))
    result = f.calculate_product_profitability(df)
    assert float(result["refunded_revenue"].iloc[0]) == 0.0
    assert product_profit(df) == pytest.approx(53.0)


def test_refund_above_net_sales_is_rejected():
    df = frame(row(status=COMPLETED, discount_amount=10.0, refund_amount=91.0))
    assert code_of(f.validate_order_data, df) == "refund_exceeds_net"


def test_refund_equal_to_net_sales_is_accepted():
    # gross 100, discount 10, refund 90 = net sales: revenue 0; costs 40 + 5 + 2 -> profit -47
    df = frame(row(status=COMPLETED, discount_amount=10.0, refund_amount=90.0))
    assert product_profit(df) == pytest.approx(-47.0)


def test_policy_error_rejects_returned_row_without_refund():
    policy = f.AccountingPolicy(missing_return_refund="error")
    df = frame(row(status=RETURNED))
    with pytest.raises(f.FinanceValidationError) as info:
        f.calculate_order_profitability(df, policy)
    assert info.value.code == "missing_refund_amount"


# ---------- text validation ----------

@pytest.mark.parametrize("field,value", [
    ("product_name", ""), ("product_name", "   "), ("product_name", "\t"),
    ("status", ""), ("status", "  "),
    ("order_id", ""), ("order_id", "  "),
])
def test_blank_identifier_or_label_is_rejected(field, value):
    df = frame(row(**{field: value}))
    assert code_of(f.validate_order_data, df) == "missing_values"


def test_missing_text_value_is_rejected():
    df = frame(row(product_name=None))
    assert code_of(f.validate_order_data, df) == "missing_values"


def test_product_names_differing_only_by_outer_spaces_are_one_product():
    df = frame(row(product_name="Tee"), row(order_id="O2", product_name="Tee "))
    result = f.calculate_product_profitability(df)
    assert len(result) == 1


def test_status_with_outer_spaces_is_normalized():
    df = frame(row(status=f" {COMPLETED} "))
    assert f.validate_order_data(df)["status"].iloc[0] == COMPLETED


def test_unknown_status_is_rejected():
    assert code_of(f.validate_order_data, frame(row(status="Shipped"))) == "unknown_status"


# ---------- numeric safety ----------

@pytest.mark.parametrize("field,value", [
    ("gross_sales", -1.0), ("quantity", -2), ("ad_cost", float("inf")),
    ("cogs_total", float("nan")),
])
def test_negative_or_non_finite_required_values_are_rejected(field, value):
    assert code_of(f.validate_order_data, frame(row(**{field: value}))) in {"invalid_financial", "invalid_numeric"}


def test_recoverable_cogs_only_applies_to_returns():
    assert code_of(f.validate_order_data, frame(row(status=COMPLETED, recoverable_cogs=10.0))) == "invalid_recoverable_cogs"


def test_recoverable_cogs_cannot_exceed_cogs():
    df = frame(row(status=RETURNED, refund_amount=50.0, recoverable_cogs=41.0))
    assert code_of(f.validate_order_data, df) == "invalid_recoverable_cogs"


def test_recoverable_cogs_recovers_on_returned_row():
    df = frame(row(status=RETURNED, refund_amount=0.0, recoverable_cogs=40.0, shipping_cost=0.0, ad_cost=0.0))
    # revenue 100 (no refund) -> profit 100 - 0 expensed COGS
    assert product_profit(df) == pytest.approx(100.0)


# ---------- shipping and order-level fees ----------

def test_shipping_refund_on_completed_row_is_rejected():
    df = frame(row(status=COMPLETED, shipping_refund_amount=1.0))
    assert code_of(f.validate_order_data, df) == "invalid_financial"


def test_shipping_refund_above_original_cost_is_rejected():
    df = frame(row(status=RETURNED, shipping_refund_amount=6.0))
    assert code_of(f.validate_order_data, df) == "shipping_refund_exceeds_cost"


def test_order_level_shipping_is_charged_once_per_order_not_per_line():
    df = frame(
        row(order_id="O1", product_name="A", shipping_cost=10.0, shipping_cost_scope="order", gross_sales=50.0, cogs_total=20.0, ad_cost=0.0, ad_cost_scope="line"),
        row(order_id="O1", product_name="B", shipping_cost=10.0, shipping_cost_scope="order", gross_sales=50.0, cogs_total=20.0, ad_cost=0.0, ad_cost_scope="line"),
    )
    store = f.calculate_store_profitability(df)
    assert store["unallocated_order_fees"] == pytest.approx(10.0)
    products = f.calculate_product_profitability(df)
    # Products carry no shipping: each keeps revenue 50 - COGS 20 = 30.
    assert products["net_profit"].sum() == pytest.approx(60.0)


def test_order_fees_are_not_allocated_to_products():
    df = frame(row(order_id="O1", product_name="A", shipping_cost=7.0, shipping_cost_scope="order", ad_cost=0.0, ad_cost_scope="line"))
    assert product_profit(df, "A") == pytest.approx(100.0 - 40.0)


def test_order_level_return_cost_requires_a_returned_line():
    df = frame(row(return_shipping_cost=3.0, return_shipping_cost_scope="order"))
    assert code_of(f.validate_order_data, df) == "order_return_cost_without_return"


# ---------- reconciliation and no double counting ----------

def multi_line_dataset():
    return frame(
        row(order_id="O1", product_name="A", gross_sales=100.0, discount_amount=10.0, cogs_total=40.0, shipping_cost=8.0, shipping_cost_scope="order", ad_cost=4.0, ad_cost_scope="line", status=COMPLETED),
        row(order_id="O1", product_name="B", gross_sales=50.0, discount_amount=0.0, cogs_total=20.0, shipping_cost=8.0, shipping_cost_scope="order", ad_cost=3.0, ad_cost_scope="line", status=COMPLETED),
        row(order_id="O2", product_name="A", gross_sales=80.0, discount_amount=0.0, cogs_total=30.0, shipping_cost=6.0, shipping_cost_scope="order", ad_cost=2.0, ad_cost_scope="line", status=RETURNED, refund_amount=40.0, recoverable_cogs=10.0, return_shipping_cost=4.0, return_shipping_cost_scope="order", return_related_expenses=1.0, return_related_expenses_scope="order"),
        row(order_id="O3", product_name="C", gross_sales=60.0, discount_amount=6.0, cogs_total=25.0, shipping_cost=5.0, shipping_cost_scope="line", ad_cost=1.0, ad_cost_scope="line", status=COMPLETED, refund_amount=10.0),
    )


def test_store_profit_equals_product_sum_minus_unallocated_fees():
    df = multi_line_dataset()
    store = f.calculate_store_profitability(df)
    products = f.calculate_product_profitability(df)
    assert store["net_profit"] == pytest.approx(products["net_profit"].sum() - store["unallocated_order_fees"])


def test_unallocated_fees_match_each_order_level_cost_once():
    df = multi_line_dataset()
    store = f.calculate_store_profitability(df)
    # O1 shipping 8 (once), O2 shipping 6 + return shipping 4 + return related 1 (once each)
    assert store["unallocated_order_fees"] == pytest.approx(8.0 + 6.0 + 4.0 + 1.0)


def test_calculation_is_idempotent_on_validated_output():
    df = multi_line_dataset()
    first = f.calculate_store_profitability(df)
    validated_once = f.validate_order_data(df)
    second = f.calculate_store_profitability(f.validate_order_data(validated_once))
    assert second["net_profit"] == pytest.approx(first["net_profit"])
    assert second["unallocated_order_fees"] == pytest.approx(first["unallocated_order_fees"])


def test_legacy_file_without_order_id_treats_each_row_as_an_order():
    df = pd.DataFrame([row(), row(product_name="P2")]).drop(columns=["order_id"])
    validated = f.validate_order_data(df)
    assert list(validated["order_id"]) == ["ROW-1", "ROW-2"]
    assert "order_id_generated" in f.accounting_assumption_codes(df)


# ---------- simulator ----------

def test_simulator_with_no_changes_reproduces_actual_results():
    df = multi_line_dataset()
    sim = f.simulate_pricing_impact(df, "A", price_change_pct=0, return_reduction_pct=0, price_elasticity=-1.2, lang="en")
    assert sim["projected"]["profit"] == pytest.approx(sim["actual"]["profit"])
    assert sim["projected"]["revenue"] == pytest.approx(sim["actual"]["revenue"])


def test_simulator_keeps_partial_refund_rules_under_price_and_cap_changes():
    df = multi_line_dataset()
    sim = f.simulate_pricing_impact(
        df, "All", price_change_pct=10, new_max_discount_pct=5, return_reduction_pct=5,
        price_elasticity=-1.0, all_products_label="All", lang="en",
    )
    assert np.isfinite(sim["projected"]["profit"]) and np.isfinite(sim["projected"]["revenue"])


def test_simulator_rejects_unknown_product():
    assert code_of(f.simulate_pricing_impact, multi_line_dataset(), "Nope", lang="en") == "missing_product"


def test_simulator_rejects_out_of_range_inputs():
    df = multi_line_dataset()
    assert code_of(f.simulate_pricing_impact, df, "A", price_change_pct=-100) == "invalid_financial"
    assert code_of(f.simulate_pricing_impact, df, "A", return_reduction_pct=150) == "invalid_financial"


def cross_product_return_dataset():
    # Order O1: product A completed, product B returned; the order-level return
    # shipping cost sits on the returned line, which belongs to product B.
    # Order-level return costs must carry the same scope and value on every line of the order.
    return frame(
        row(order_id="O1", product_name="A", gross_sales=100.0, cogs_total=40.0,
            shipping_cost=0.0, ad_cost=0.0, status=COMPLETED,
            return_shipping_cost=6.0, return_shipping_cost_scope="order",
            return_related_expenses=0.0, return_related_expenses_scope="order"),
        row(order_id="O1", product_name="B", gross_sales=50.0, cogs_total=20.0,
            shipping_cost=0.0, ad_cost=0.0, status=RETURNED, refund_amount=50.0,
            return_shipping_cost=6.0, return_shipping_cost_scope="order",
            return_related_expenses=0.0, return_related_expenses_scope="order"),
    )


def test_product_simulation_does_not_reject_valid_cross_product_return_cost():
    df = cross_product_return_dataset()
    # The full dataset is valid; a product-only slice must not be re-validated and rejected.
    sim = f.simulate_pricing_impact(df, "A", price_change_pct=0, return_reduction_pct=0, price_elasticity=-1.2, lang="en")
    assert sim["actual"]["profit"] == pytest.approx(product_profit(df, "A"))


@pytest.mark.parametrize("product", ["A", "B"])
def test_product_simulator_actuals_match_product_table(product):
    df = cross_product_return_dataset()
    sim = f.simulate_pricing_impact(df, product, price_change_pct=0, return_reduction_pct=0, price_elasticity=-1.2, lang="en")
    assert sim["actual"]["profit"] == pytest.approx(product_profit(df, product))
    assert sim["actual"]["revenue"] == pytest.approx(
        float(f.calculate_product_profitability(df).set_index("product_name").loc[product, "net_revenue"])
    )
