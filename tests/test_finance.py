import pandas as pd
import pytest

from marginpilot.finance import (
    AccountingPolicy,
    accounting_assumptions,
    analyze_product_profitability,
    calculate_order_profitability,
    calculate_product_profitability,
    calculate_store_profitability,
    simulate_pricing_impact,
    validate_order_data,
)


def order(
    order_id="1",
    product_name="Widget",
    *,
    status="Completed",
    gross_sales=100,
    discount_amount=0,
    cogs_total=40,
    shipping_cost=5,
    ad_cost=3,
    **optional,
):
    return {
        "order_id": order_id,
        "product_name": product_name,
        "quantity": 1,
        "unit_price": gross_sales,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "cogs_total": cogs_total,
        "shipping_cost": shipping_cost,
        "ad_cost": ad_cost,
        "status": status,
        **optional,
    }


def frame(*rows):
    return validate_order_data(pd.DataFrame(rows))


def test_completed_order_calculates_revenue_cogs_and_operating_costs():
    result = calculate_store_profitability(
        frame(order(gross_sales=120, discount_amount=20, cogs_total=40))
    )

    assert result["gross_revenue"] == 120
    assert result["net_revenue"] == 100
    assert result["cogs_expense"] == 40
    assert result["original_shipping_expenses"] == 5
    assert result["advertising_expenses"] == 3
    assert result["operating_expenses"] == 8
    assert result["net_profit"] == 52
    assert result["profit_margin"] == 52


def test_return_defaults_to_full_refund_and_nonrecoverable_cogs_expense():
    result = calculate_store_profitability(
        frame(
            order(
                status="Returned",
                gross_sales=100,
                discount_amount=10,
                cogs_total=60,
                shipping_cost=5,
                ad_cost=4,
            )
        )
    )

    assert result["refunded_revenue"] == 90
    assert result["net_revenue"] == 0
    assert result["non_recoverable_cogs"] == 60
    assert result["cogs_expense"] == 60
    assert result["operating_expenses"] == 9
    assert result["net_profit"] == -69


@pytest.mark.parametrize(
    ("recovery", "expected_cogs_expense"),
    [(0, 60), (20, 40), (60, 0)],
    ids=("zero-recovery", "partial-recovery", "full-recovery"),
)
def test_returned_inventory_recovery_is_expensed_once(recovery, expected_cogs_expense):
    result = calculate_store_profitability(
        frame(
            order(
                status="Returned",
                cogs_total=60,
                recoverable_cogs=recovery,
            )
        )
    )

    assert result["recoverable_cogs"] == recovery
    assert result["non_recoverable_cogs"] == 60 - recovery
    assert result["cogs_expense"] == expected_cogs_expense


def test_missing_inventory_recovery_defaults_to_zero_and_is_disclosed():
    data = frame(order(status="Returned", cogs_total=60))
    summary = calculate_store_profitability(data)

    assert data.loc[0, "recoverable_cogs"] == 0
    assert summary["cogs_expense"] == 60
    assert any(
        "treated as zero" in note for note in accounting_assumptions(data)
    )


def test_refund_and_inventory_recovery_are_separate_and_not_double_counted():
    result = calculate_store_profitability(
        frame(
            order(
                status="Returned",
                gross_sales=100,
                discount_amount=10,
                cogs_total=60,
                recoverable_cogs=20,
                shipping_cost=5,
                ad_cost=4,
                refund_amount=90,
                return_shipping_cost=2,
                return_related_expenses=10,
            )
        )
    )

    assert result["refunded_revenue"] == 90
    assert result["net_revenue"] == 0
    assert result["cogs_expense"] == 40
    assert result["return_shipping_expenses"] == 2
    assert result["return_related_expenses"] == 10
    assert result["total_costs"] == 61
    assert result["net_profit"] == -61


def test_explicit_partial_refund_overrides_default_full_refund_assumption():
    result = calculate_store_profitability(
        frame(
            order(
                status="Returned",
                gross_sales=100,
                discount_amount=20,
                refund_amount=30,
                cogs_total=40,
                recoverable_cogs=10,
                shipping_cost=0,
                ad_cost=0,
            )
        )
    )

    assert result["refunded_revenue"] == 30
    assert result["net_revenue"] == 50
    assert result["cogs_expense"] == 30
    assert result["net_profit"] == 20


def test_explicit_zero_refund_overrides_default_full_refund_assumption():
    result = calculate_store_profitability(
        frame(
            order(
                status="Returned",
                gross_sales=100,
                refund_amount=0,
                cogs_total=40,
                shipping_cost=0,
                ad_cost=0,
            )
        )
    )

    assert result["refunded_revenue"] == 0
    assert result["net_revenue"] == 100
    assert result["net_profit"] == 60


def test_accounting_policy_can_override_missing_refund_fallback():
    result = calculate_store_profitability(
        frame(order(status="Returned", gross_sales=100)),
        policy=AccountingPolicy(missing_return_refund="zero"),
    )

    assert result["refunded_revenue"] == 0
    assert result["net_revenue"] == 100


def test_store_margin_is_weighted_by_revenue_not_product_average():
    data = frame(
        order(
            order_id="1",
            product_name="Small, high margin",
            gross_sales=100,
            cogs_total=50,
            shipping_cost=0,
            ad_cost=0,
        ),
        order(
            order_id="2",
            product_name="Large, low margin",
            gross_sales=900,
            cogs_total=810,
            shipping_cost=0,
            ad_cost=0,
        ),
    )

    products = calculate_product_profitability(data)
    store = calculate_store_profitability(data)

    assert products["profit_margin"].mean() == pytest.approx(30)
    assert store["net_profit"] == 140
    assert store["net_revenue"] == 1000
    assert store["profit_margin"] == pytest.approx(14)


def test_zero_revenue_is_safe_and_negative_profit_is_preserved():
    result = calculate_store_profitability(
        frame(order(status="Returned", gross_sales=100, cogs_total=40))
    )

    assert result["net_revenue"] == 0
    assert result["profit_margin"] == 0
    assert result["net_profit"] == -48


def test_product_summary_keeps_dashboard_fields_and_unrounded_store_totals():
    data = frame(
        order(
            order_id="1",
            gross_sales=100,
            cogs_total=40,
            shipping_cost=5,
            ad_cost=3,
        )
    )
    result = analyze_product_profitability(data)

    assert result.loc[1, "gross_sales"] == 100
    assert result.loc[1, "net_margin"] == 52
    assert result.loc[1, "operating_expenses"] == 8


def test_reusing_calculated_rows_does_not_double_count_operating_expenses():
    data = frame(
        order(
            gross_sales=100,
            cogs_total=20,
            shipping_cost=5,
            ad_cost=3,
            operating_expenses=7,
        )
    )

    calculated_rows = calculate_order_profitability(data)
    first = calculate_store_profitability(data)
    reused = calculate_store_profitability(calculated_rows)

    assert calculated_rows.loc[0, "operating_expenses"] == 7
    assert calculated_rows.loc[0, "total_operating_expenses"] == 15
    assert first["operating_expenses"] == 15
    assert first["total_costs"] == 35
    assert first["net_profit"] == 65
    assert reused["operating_expenses"] == first["operating_expenses"]
    assert reused["total_costs"] == first["total_costs"]
    assert reused["net_profit"] == first["net_profit"]


@pytest.mark.parametrize(
    "changes",
    [
        {"price_change_pct": 0, "new_max_discount_pct": None},
        {"price_change_pct": 10, "new_max_discount_pct": None},
        {"price_change_pct": -10, "new_max_discount_pct": None},
        {"price_change_pct": 0, "new_max_discount_pct": 10},
    ],
    ids=("no-change", "price-increase", "price-decrease", "discount-cap"),
)
def test_simulator_reports_actual_and_projected_scenarios(changes):
    data = frame(
        order(
            order_id="1",
            gross_sales=100,
            discount_amount=20,
            cogs_total=40,
            shipping_cost=5,
            ad_cost=3,
        ),
        order(
            order_id="2",
            status="Returned",
            gross_sales=80,
            discount_amount=0,
            cogs_total=30,
            shipping_cost=4,
            ad_cost=2,
            recoverable_cogs=10,
            return_shipping_cost=2,
        ),
    )

    result = simulate_pricing_impact(data, "Widget", **changes)

    assert result["actual"]["profit"] == calculate_store_profitability(
        data
    )["net_profit"]
    if changes["price_change_pct"] == 0 and changes["new_max_discount_pct"] is None:
        assert result["projected"]["profit"] == pytest.approx(
            result["actual"]["profit"]
        )
        assert result["projected"]["revenue"] == pytest.approx(
            result["actual"]["revenue"]
        )
    if changes["price_change_pct"] > 0:
        assert result["projected"]["revenue"] < result["actual"]["revenue"]
    if changes["price_change_pct"] < 0:
        assert result["projected"]["revenue"] > result["actual"]["revenue"]
    if changes["new_max_discount_pct"] == 10:
        assert result["projected"]["revenue"] > result["actual"]["revenue"]


def test_simulator_default_is_neutral_and_reconciles_with_actual_baseline():
    data = frame(
        order(
            gross_sales=100,
            discount_amount=20,
            cogs_total=40,
            shipping_cost=5,
            ad_cost=3,
        )
    )

    result = simulate_pricing_impact(data, "Widget")
    baseline = calculate_store_profitability(data)

    assert result["projected"]["profit"] == pytest.approx(baseline["net_profit"])
    assert result["projected"]["revenue"] == pytest.approx(baseline["net_revenue"])
    assert result["projected"]["margin"] == pytest.approx(baseline["profit_margin"])


def test_simulator_return_reduction_reweights_costs_and_returns():
    data = frame(
        order(order_id="1", gross_sales=100),
        order(
            order_id="2",
            status="Returned",
            gross_sales=100,
            cogs_total=40,
            recoverable_cogs=0,
            shipping_cost=5,
            ad_cost=3,
        ),
    )

    result = simulate_pricing_impact(
        data,
        "Widget",
        return_reduction_pct=10,
        new_max_discount_pct=None,
    )

    assert result["projected"]["return_rate"] == pytest.approx(40)
    assert result["projected"]["profit"] != result["actual"]["profit"]


def test_simulator_cannot_invent_completed_cohort_for_all_returned_data():
    data = frame(order(status="Returned"))

    with pytest.raises(ValueError, match="simulator_missing_completed_examples"):
        simulate_pricing_impact(
            data,
            "Widget",
            return_reduction_pct=10,
            new_max_discount_pct=None,
        )


def test_scenario_accounts_for_shipping_and_advertising_expenses():
    data = frame(
        order(
            gross_sales=100,
            cogs_total=0,
            shipping_cost=10,
            ad_cost=7,
        )
    )
    result = simulate_pricing_impact(
        data, "Widget", new_max_discount_pct=None
    )

    assert result["actual"]["profit"] == 83
    assert result["projected"]["profit"] == pytest.approx(83)
