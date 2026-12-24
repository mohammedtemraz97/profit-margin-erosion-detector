from pathlib import Path

import pandas as pd
import pytest

from marginpilot.finance import (
    AccountingPolicy,
    FinanceValidationError,
    accounting_assumption_codes,
    calculate_product_profitability,
    calculate_store_profitability,
    simulate_pricing_impact,
    validate_order_data,
)

LINE_ONLY = AccountingPolicy(
    multi_line_cost_scopes=(("shipping_cost", "line"), ("ad_cost", "line"))
)
SAMPLE = Path(__file__).resolve().parents[1] / "store_orders.csv"


def line(order_id, product, *, status="Completed", gross=100, discount=0,
         cogs=40, shipping=0, ad=0, **extra):
    return {
        "order_id": order_id,
        "product_name": product,
        "quantity": 1,
        "unit_price": gross,
        "gross_sales": gross,
        "discount_amount": discount,
        "cogs_total": cogs,
        "shipping_cost": shipping,
        "ad_cost": ad,
        "status": status,
        **extra,
    }


def frame(*rows):
    return validate_order_data(pd.DataFrame(rows))


def products_by_name(data, policy=None):
    kwargs = {} if policy is None else {"policy": policy}
    return calculate_product_profitability(data, **kwargs).set_index("product_name")


def test_repeated_order_id_is_allowed_and_order_shipping_counted_once():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products.loc["Widget", "net_profit"] == 57
    assert products.loc["Gadget", "net_profit"] == 28
    assert store["unallocated_order_fees"] == 10
    assert store["net_profit"] == 75
    assert store["operating_expenses"] == 15
    assert store["order_count"] == 1
    assert store["total_orders"] == 1
    assert store["total_line_items"] == 2


def test_order_fees_are_not_allocated_to_products():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    products = products_by_name(data)

    assert products.loc["Widget", "original_shipping_expenses"] == 0
    assert products.loc["Gadget", "original_shipping_expenses"] == 0


def test_explicit_line_scope_charges_shipping_to_each_product():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3, shipping_cost_scope="line"),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2, shipping_cost_scope="line"),
    ])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products.loc["Widget", "net_profit"] == 47
    assert products.loc["Gadget", "net_profit"] == 18
    assert store["unallocated_order_fees"] == 0
    assert store["net_profit"] == 65


def test_policy_can_change_multi_line_defaults():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    store = calculate_store_profitability(data, policy=LINE_ONLY)

    assert store["unallocated_order_fees"] == 0
    assert store["net_profit"] == 65


def test_order_scope_requires_one_value_per_order():
    with pytest.raises(FinanceValidationError) as error:
        frame(
            line("A", "Widget", shipping=10, shipping_cost_scope="order"),
            line("A", "Gadget", shipping=12, shipping_cost_scope="order"),
        )
    assert error.value.code == "order_cost_inconsistent"


def test_scope_must_be_uniform_within_an_order():
    with pytest.raises(FinanceValidationError) as error:
        frame(
            line("A", "Widget", ad=3, ad_cost_scope="order"),
            line("A", "Gadget", ad=2),
        )
    assert error.value.code == "mixed_cost_scope"


def test_invalid_scope_value_is_rejected():
    with pytest.raises(FinanceValidationError) as error:
        frame(line("A", "Widget", shipping=5, shipping_cost_scope="bundle"))
    assert error.value.code == "invalid_cost_scope"


def test_legacy_single_line_order_keeps_cost_on_its_product():
    data = pd.DataFrame([line("S", "Widget", gross=100, cogs=40, shipping=5, ad=3)])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products.loc["Widget", "net_profit"] == 52
    assert store["unallocated_order_fees"] == 0
    assert "multi_line_cost_scope_defaulted" not in accounting_assumption_codes(
        validate_order_data(data)
    )


def test_partial_return_has_independent_line_status_and_no_automatic_shipping_refund():
    data = pd.DataFrame([
        line("B", "Widget", status="Completed", gross=100, cogs=40),
        line("B", "Gadget", status="Returned", gross=60, cogs=30),
    ])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products.loc["Widget", "net_profit"] == 60
    assert products.loc["Gadget", "net_profit"] == -30
    assert store["refunded_revenue"] == 60
    assert store["shipping_refunds"] == 0
    assert store["net_profit"] == 30


def test_order_shipping_is_not_refunded_automatically_on_partial_return():
    data = pd.DataFrame([
        line("B", "Widget", status="Completed", gross=100, cogs=40, shipping=12),
        line("B", "Gadget", status="Returned", gross=60, cogs=30, shipping=12),
    ])
    store = calculate_store_profitability(data)

    assert store["unallocated_order_fees"] == 12
    assert store["shipping_refunds"] == 0
    assert store["net_profit"] == 18


def test_explicit_line_shipping_refund_reduces_expense_on_returned_line_only():
    data = pd.DataFrame([
        line("C", "Widget", status="Returned", gross=100, cogs=40, shipping=10,
             shipping_cost_scope="line", shipping_refund_amount=4),
        line("C", "Gadget", status="Completed", gross=50, cogs=20, shipping=0,
             shipping_cost_scope="line"),
    ])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products.loc["Widget", "net_profit"] == -46
    assert products.loc["Gadget", "net_profit"] == 30
    assert store["shipping_refunds"] == 4
    assert store["unallocated_order_fees"] == 0
    assert store["net_profit"] == -16


def test_shipping_refund_on_completed_line_is_rejected():
    with pytest.raises(FinanceValidationError) as error:
        frame(line("X", "Widget", shipping=5, shipping_refund_amount=2))
    assert error.value.code == "invalid_financial"


def test_line_shipping_refund_cannot_exceed_original_shipping():
    with pytest.raises(FinanceValidationError) as error:
        frame(line("X", "Widget", status="Returned", shipping=5,
                   shipping_cost_scope="line", shipping_refund_amount=6))
    assert error.value.code == "shipping_refund_exceeds_cost"


def test_order_shipping_refunds_sum_across_returned_lines_and_reduce_unallocated_fee():
    data = pd.DataFrame([
        line("D", "Widget", status="Returned", gross=100, cogs=0, shipping=10,
             shipping_refund_amount=3),
        line("D", "Gadget", status="Returned", gross=100, cogs=0, shipping=10,
             shipping_refund_amount=2),
    ])
    store = calculate_store_profitability(data)

    assert store["shipping_refunds"] == 5
    assert store["unallocated_order_fees"] == 5
    assert store["net_revenue"] == 0
    assert store["net_profit"] == -5


def test_order_shipping_refunds_cannot_exceed_order_shipping():
    with pytest.raises(FinanceValidationError) as error:
        frame(
            line("D", "Widget", status="Returned", shipping=10, shipping_refund_amount=6),
            line("D", "Gadget", status="Returned", shipping=10, shipping_refund_amount=5),
        )
    assert error.value.code == "shipping_refund_exceeds_cost"


def test_order_level_return_cost_requires_a_returned_line_in_the_order():
    with pytest.raises(FinanceValidationError) as error:
        frame(line("E", "Widget", return_shipping_cost=5, return_shipping_cost_scope="order"))
    assert error.value.code == "order_return_cost_without_return"


def test_refunds_and_shipping_refunds_are_not_double_counted():
    data = pd.DataFrame([
        line("D", "Widget", status="Returned", gross=100, cogs=0, shipping=10,
             shipping_refund_amount=3),
    ])
    store = calculate_store_profitability(data)

    assert store["refunded_revenue"] == 100
    assert store["net_revenue"] == 0
    assert store["shipping_refunds"] == 3
    assert store["unallocated_order_fees"] == 0
    assert store["net_profit"] == -7


def test_store_profit_reconciles_with_products_minus_unallocated_fees():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
        line("B", "Widget", status="Completed", gross=100, cogs=40, shipping=12),
        line("B", "Gadget", status="Returned", gross=60, cogs=30, shipping=12),
        line("C", "Widget", status="Returned", gross=100, cogs=40, shipping=10,
             shipping_cost_scope="line", shipping_refund_amount=4),
        line("C", "Gadget", status="Completed", gross=50, cogs=20, shipping=0,
             shipping_cost_scope="line"),
        line("D", "Widget", status="Returned", gross=100, cogs=0, shipping=10,
             shipping_refund_amount=3),
        line("D", "Gadget", status="Returned", gross=100, cogs=0, shipping=10,
             shipping_refund_amount=2),
    ])
    products = products_by_name(data)
    store = calculate_store_profitability(data)

    assert products["net_profit"].sum() - store["unallocated_order_fees"] == pytest.approx(
        store["net_profit"]
    )
    assert store["unallocated_order_fees"] == pytest.approx(10 + 12 + 5)


def test_combined_store_profit_is_additive_across_independent_orders():
    parts = [
        [line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
         line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2)],
        [line("B", "Widget", status="Completed", gross=100, cogs=40, shipping=12),
         line("B", "Gadget", status="Returned", gross=60, cogs=30, shipping=12)],
        [line("D", "Widget", status="Returned", gross=100, cogs=0, shipping=10,
              shipping_refund_amount=3),
         line("D", "Gadget", status="Returned", gross=100, cogs=0, shipping=10,
              shipping_refund_amount=2)],
    ]
    combined = calculate_store_profitability(
        pd.DataFrame([row for part in parts for row in part])
    )
    separate = sum(
        calculate_store_profitability(pd.DataFrame(part))["net_profit"] for part in parts
    )

    assert combined["net_profit"] == pytest.approx(separate)
    assert combined["order_count"] == 3


def test_simulator_all_products_includes_unallocated_fees_and_product_view_excludes_them():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    overall = simulate_pricing_impact(data, "الكل")
    widget = simulate_pricing_impact(data, "Widget")

    assert overall["actual"]["unallocated_order_fees"] == 10
    assert overall["actual"]["profit"] == 75
    assert widget["actual"]["profit"] == 57
    assert widget["actual"]["unallocated_order_fees"] == 0


def test_simulator_neutral_scenario_reconciles_for_multi_line_orders():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    result = simulate_pricing_impact(data, "الكل")

    assert result["projected"]["profit"] == pytest.approx(result["actual"]["profit"])


def test_simulator_scales_order_fees_with_demand_for_all_products_view():
    data = pd.DataFrame([
        line("A", "Widget", gross=100, cogs=40, shipping=10, ad=3),
        line("A", "Gadget", gross=50, cogs=20, shipping=10, ad=2),
    ])
    result = simulate_pricing_impact(data, "الكل", price_change_pct=10)

    assert result["demand_multiplier"] == pytest.approx(0.88)
    assert result["projected"]["unallocated_order_fees"] == pytest.approx(10 * 0.88)


def test_multi_line_default_is_disclosed_when_scope_columns_are_absent():
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3),
        line("A", "Gadget", shipping=10, ad=2),
    ])
    codes = accounting_assumption_codes(validate_order_data(data))
    assert "multi_line_cost_scope_defaulted" in codes

    explicit = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3),
        line("A", "Gadget", shipping=10, ad=2),
    ])
    scopes = {
        "shipping_cost_scope": "order",
        "ad_cost_scope": "line",
        "return_shipping_cost_scope": "line",
        "return_related_expenses_scope": "line",
        "operating_expenses_scope": "line",
    }
    for column, scope in scopes.items():
        explicit[column] = scope

    validated_explicit = validate_order_data(explicit)
    assert "multi_line_cost_scope_defaulted" not in accounting_assumption_codes(
        validated_explicit
    )


def test_sample_dataset_totals_are_unchanged():
    data = validate_order_data(pd.read_csv(SAMPLE, encoding="utf-8-sig"))
    store = calculate_store_profitability(data)

    assert store["net_revenue"] == pytest.approx(207733.21, abs=0.01)
    assert store["net_profit"] == pytest.approx(-18926.32, abs=0.01)
    assert store["unallocated_order_fees"] == 0


def test_each_cost_field_gets_its_own_default_scope():
    # shipping defaults to order, ad defaults to line, for the same multi-line order
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3),
        line("A", "Gadget", shipping=10, ad=2),
    ])
    rows = validate_order_data(data)

    assert set(rows["shipping_cost_scope"]) == {"order"}
    assert set(rows["ad_cost_scope"]) == {"line"}


def test_explicit_scope_takes_priority_over_policy_default():
    # policy default for shipping on multi-line orders is order; explicit line wins
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3, shipping_cost_scope="line"),
        line("A", "Gadget", shipping=10, ad=2, shipping_cost_scope="line"),
    ])
    rows = validate_order_data(data)
    store = calculate_store_profitability(data)

    assert set(rows["shipping_cost_scope"]) == {"line"}
    assert store["unallocated_order_fees"] == 0


def test_explicit_order_scope_on_single_line_overrides_line_default():
    data = pd.DataFrame([line("S", "Widget", shipping=8, shipping_cost_scope="order")])
    store = calculate_store_profitability(data)
    products = products_by_name(data)

    assert store["unallocated_order_fees"] == 8
    assert products.loc["Widget", "net_profit"] == 60  # order fee not allocated
    assert store["net_profit"] == 52


def test_scope_values_are_normalized_for_case_and_whitespace():
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3, shipping_cost_scope=" ORDER "),
        line("A", "Gadget", shipping=10, ad=2, shipping_cost_scope="order"),
    ])
    rows = validate_order_data(data)

    assert set(rows["shipping_cost_scope"]) == {"order"}


def test_blank_scope_cells_fall_back_to_default_for_multi_line_orders():
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3, shipping_cost_scope=None, ad_cost_scope=""),
        line("A", "Gadget", shipping=10, ad=2, shipping_cost_scope=None, ad_cost_scope=""),
    ])
    rows = validate_order_data(data)
    store = calculate_store_profitability(data)

    assert set(rows["shipping_cost_scope"]) == {"order"}
    assert set(rows["ad_cost_scope"]) == {"line"}
    assert store["unallocated_order_fees"] == 10


def test_missing_scope_columns_use_defaults_without_error():
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3),
        line("A", "Gadget", shipping=10, ad=2),
    ])
    assert "shipping_cost_scope" not in data.columns

    rows = validate_order_data(data)
    assert set(rows["return_shipping_cost_scope"]) == {"line"}
    assert set(rows["operating_expenses_scope"]) == {"line"}
    assert calculate_store_profitability(data)["unallocated_order_fees"] == 10


def test_policy_default_applies_only_where_scope_is_blank():
    data = pd.DataFrame([
        line("A", "Widget", shipping=10, ad=3, shipping_cost_scope="line"),
        line("A", "Gadget", shipping=10, ad=2, shipping_cost_scope="line"),
        line("B", "Widget", shipping=7, ad=1),
        line("B", "Gadget", shipping=7, ad=1),
    ])
    rows = validate_order_data(data).set_index(["order_id", "product_name"])

    assert set(rows.loc["A", "shipping_cost_scope"]) == {"line"}
    assert set(rows.loc["B", "shipping_cost_scope"]) == {"order"}


def test_total_orders_counts_unique_order_ids_and_line_items_counts_lines():
    data = pd.DataFrame([
        line("A", "Widget"),
        line("A", "Gadget"),
        line("S", "Widget"),
    ])
    store = calculate_store_profitability(data)

    assert store["total_orders"] == 2
    assert store["total_line_items"] == 3
    assert store["order_count"] == 2


def test_fully_returned_order_is_counted_as_returned_order():
    data = frame(
        line("F", "Widget", status="Returned"),
        line("F", "Gadget", status="Returned"),
    )
    store = calculate_store_profitability(data)

    assert store["returned_orders"] == 1
    assert store["partially_returned_orders"] == 0
    assert store["order_return_rate"] == pytest.approx(100)
    assert store["line_return_rate"] == pytest.approx(100)


def test_partially_returned_order_is_separated_from_order_return_rate():
    data = frame(
        line("P", "Widget", status="Completed"),
        line("P", "Gadget", status="Returned"),
        line("Q", "Widget", status="Completed"),
    )
    store = calculate_store_profitability(data)

    assert store["total_orders"] == 2
    assert store["returned_orders"] == 0
    assert store["partially_returned_orders"] == 1
    assert store["order_return_rate"] == pytest.approx(0)
    assert store["partial_return_order_rate"] == pytest.approx(50)
    assert store["total_line_items"] == 3
    assert store["line_return_rate"] == pytest.approx(100 / 3)


def test_partial_return_keeps_per_line_refund_and_cogs_treatment():
    data = frame(
        line("P", "Widget", status="Completed", gross=100, cogs=40),
        line("P", "Gadget", status="Returned", gross=60, cogs=30),
    )
    store = calculate_store_profitability(data)

    assert store["refunded_revenue"] == 60
    assert store["cogs_expense"] == 70
    assert store["net_profit"] == 30


def test_legacy_data_without_order_id_treats_each_row_as_an_order():
    raw = pd.DataFrame([
        {k: v for k, v in line("x", "Widget", status="Returned").items() if k != "order_id"},
        {k: v for k, v in line("y", "Gadget").items() if k != "order_id"},
    ])
    validated = validate_order_data(raw)
    store = calculate_store_profitability(raw)

    assert "order_id_generated" in accounting_assumption_codes(validated)
    assert store["total_orders"] == 2
    assert store["total_line_items"] == 2
    assert store["return_rate"] == pytest.approx(50)
    assert store["order_return_rate"] == pytest.approx(50)


def test_sample_dataset_order_and_line_counts():
    data = validate_order_data(pd.read_csv(SAMPLE, encoding="utf-8-sig"))
    store = calculate_store_profitability(data)

    assert store["total_orders"] == 800
    assert store["total_line_items"] == 800
    assert store["return_rate"] == pytest.approx(143 / 800 * 100)
    assert store["order_return_rate"] == pytest.approx(143 / 800 * 100)


def _refund_scenario(with_refund_column):
    rows = [
        line("R1", "Widget", status="Completed", gross=100, cogs=40),
        line("R2", "Gadget", status="Returned", gross=100, cogs=30),
    ]
    if with_refund_column:
        rows[1]["refund_amount"] = None  # blank cell on the returned line
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "policy_name, with_refund_column, expected_revenue, expected_profit",
    [
        ("zero", False, 200, 130),
        ("zero", True, 200, 130),
        ("full_net_sales", False, 100, 30),
        ("full_net_sales", True, 100, 30),
    ],
)
def test_neutral_simulation_matches_actual_under_each_refund_policy(
    policy_name, with_refund_column, expected_revenue, expected_profit
):
    data = _refund_scenario(with_refund_column)
    policy = AccountingPolicy(missing_return_refund=policy_name)

    actual = calculate_store_profitability(data, policy=policy)
    simulation = simulate_pricing_impact(data, "الكل", policy=policy)

    assert actual["net_profit"] == pytest.approx(expected_profit)
    assert actual["net_revenue"] == pytest.approx(expected_revenue)
    assert simulation["actual"]["profit"] == pytest.approx(expected_profit)
    assert simulation["projected"]["profit"] == pytest.approx(actual["net_profit"])
    assert simulation["projected"]["revenue"] == pytest.approx(actual["net_revenue"])


@pytest.mark.parametrize("with_refund_column", [False, True])
def test_error_policy_rejects_missing_refund_in_actual_and_simulation(with_refund_column):
    data = _refund_scenario(with_refund_column)
    policy = AccountingPolicy(missing_return_refund="error")

    with pytest.raises(FinanceValidationError) as actual_error:
        calculate_store_profitability(data, policy=policy)
    assert actual_error.value.code == "missing_refund_amount"

    with pytest.raises(FinanceValidationError) as simulation_error:
        simulate_pricing_impact(data, "الكل", policy=policy)
    assert simulation_error.value.code == "missing_refund_amount"


def test_default_policy_still_assumes_full_net_sales_refund_in_simulation():
    data = _refund_scenario(with_refund_column=False)
    simulation = simulate_pricing_impact(data, "الكل")

    assert simulation["actual"]["profit"] == pytest.approx(30)
    assert simulation["projected"]["profit"] == pytest.approx(30)
