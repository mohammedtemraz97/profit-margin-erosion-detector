import pandas as pd
import pytest

from marginpilot.finance import (
    FinanceValidationError,
    accounting_assumptions,
    accounting_assumption_codes,
    calculate_store_profitability,
    validate_order_data,
)


@pytest.fixture
def base_row():
    return {
        "order_id": "ORD-1",
        "product_name": "Widget",
        "quantity": 1,
        "unit_price": 100,
        "gross_sales": 100,
        "discount_amount": 10,
        "cogs_total": 40,
        "shipping_cost": 5,
        "ad_cost": 3,
        "status": "Returned",
    }


def test_legacy_schema_remains_valid_and_defaults_recovery_to_zero(base_row):
    result = validate_order_data(pd.DataFrame([base_row]))

    assert result.loc[0, "status"] == "مرتجع"
    assert result.loc[0, "recoverable_cogs"] == 0
    assert result.attrs["provided_columns"] == set(base_row)


@pytest.mark.parametrize("recoverable_cogs", [0, 20, 40])
def test_valid_recoverable_cogs_range(base_row, recoverable_cogs):
    base_row["recoverable_cogs"] = recoverable_cogs

    result = validate_order_data(pd.DataFrame([base_row]))

    assert result.loc[0, "recoverable_cogs"] == recoverable_cogs


def test_blank_recovery_defaults_to_zero_and_is_flagged(base_row):
    base_row["recoverable_cogs"] = None

    result = validate_order_data(pd.DataFrame([base_row]))

    assert result.loc[0, "recoverable_cogs"] == 0
    assert any(
        "treated as zero" in note for note in accounting_assumptions(result)
    )


@pytest.mark.parametrize("recoverable_cogs", [-1, 41])
def test_rejects_recovery_outside_zero_to_total_cogs(base_row, recoverable_cogs):
    base_row["recoverable_cogs"] = recoverable_cogs

    with pytest.raises(FinanceValidationError) as error:
        validate_order_data(pd.DataFrame([base_row]))

    assert error.value.code == "invalid_recoverable_cogs"


def test_rejects_recovery_on_completed_order(base_row):
    base_row.update(status="Completed", recoverable_cogs=1)

    with pytest.raises(FinanceValidationError) as error:
        validate_order_data(pd.DataFrame([base_row]))

    assert error.value.code == "invalid_recoverable_cogs"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gross_sales", -1),
        ("discount_amount", 101),
        ("cogs_total", float("inf")),
        ("refund_amount", 91),
        ("return_shipping_cost", -1),
        ("return_related_expenses", "not a number"),
    ],
)
def test_rejects_invalid_financial_values(base_row, field, value):
    base_row[field] = value

    with pytest.raises(FinanceValidationError):
        validate_order_data(pd.DataFrame([base_row]))


def test_rejects_missing_required_columns(base_row):
    del base_row["ad_cost"]

    with pytest.raises(FinanceValidationError) as error:
        validate_order_data(pd.DataFrame([base_row]))

    assert error.value.code == "missing_columns"


def test_rejects_invalid_status(base_row):
    base_row["status"] = "Pending"

    with pytest.raises(FinanceValidationError) as error:
        validate_order_data(pd.DataFrame([base_row]))

    assert error.value.code == "unknown_status"


def test_rejects_return_costs_on_completed_order(base_row):
    base_row.update(status="Completed", return_shipping_cost=5)

    with pytest.raises(FinanceValidationError) as error:
        validate_order_data(pd.DataFrame([base_row]))

    assert error.value.code == "invalid_financial"


@pytest.mark.parametrize("blank", [None, ""])
def test_blank_optional_expenses_become_zero_and_remain_disclosed(base_row, blank):
    base_row.update(
        return_shipping_cost=blank,
        return_related_expenses=float("nan"),
        operating_expenses=blank,
    )
    result = validate_order_data(pd.DataFrame([base_row]))
    totals = calculate_store_profitability(result)

    assert result.loc[0, "return_shipping_cost"] == 0
    assert result.loc[0, "return_related_expenses"] == 0
    assert result.loc[0, "operating_expenses"] == 0
    assert totals["total_costs"] == 48
    assert totals["net_profit"] == -48
    assert pd.notna(totals["total_costs"])
    assert pd.notna(totals["net_profit"])
    warnings = " ".join(accounting_assumptions(result))
    assumption_codes = accounting_assumption_codes(result)
    assert "return shipping costs" in warnings
    assert "other return-related expenses" in warnings
    assert "other operating expenses" in warnings
    assert set(assumption_codes) == {
        "returned_refund_assumed_full_net_sales",
        "missing_recoverable_cogs_assumed_zero",
        "return_shipping_costs_unprovided",
        "return_related_expenses_unprovided",
        "other_operating_expenses_unprovided",
    }


def test_mixed_optional_expense_values_keep_amounts_and_zero_only_blanks(base_row):
    rows = [
        {
            **base_row,
            "order_id": "RETURN-1",
            "return_shipping_cost": 6,
            "return_related_expenses": 4,
            "operating_expenses": 10,
        },
        {
            **base_row,
            "order_id": "RETURN-2",
            "return_shipping_cost": None,
            "return_related_expenses": "",
            "operating_expenses": float("nan"),
        },
    ]
    result = validate_order_data(pd.DataFrame(rows))
    totals = calculate_store_profitability(result)

    assert result["return_shipping_cost"].tolist() == [6, 0]
    assert result["return_related_expenses"].tolist() == [4, 0]
    assert result["operating_expenses"].tolist() == [10, 0]
    assert totals["operating_expenses"] == 36
    assert totals["total_costs"] == 116
    assert totals["net_profit"] == -116
    assert all(
        pd.notna(totals[key]) for key in ("operating_expenses", "total_costs", "net_profit")
    )
    warnings = " ".join(accounting_assumptions(result))
    assert "return shipping costs" in warnings
    assert "other return-related expenses" in warnings
    assert "other operating expenses" in warnings


def test_absent_optional_expense_columns_remain_absent_and_are_excluded(base_row):
    result = validate_order_data(pd.DataFrame([base_row]))
    totals = calculate_store_profitability(result)

    assert "return_shipping_cost" not in result
    assert "return_related_expenses" not in result
    assert "operating_expenses" not in result
    assert totals["operating_expenses"] == 8
    warnings = " ".join(accounting_assumptions(result))
    assert "return shipping costs" in warnings
    assert "other return-related expenses" in warnings
    assert "other operating expenses" in warnings
