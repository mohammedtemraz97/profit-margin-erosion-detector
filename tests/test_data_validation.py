import pandas as pd
import pytest

from marginpilot.finance import (
    FinanceValidationError,
    accounting_assumptions,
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
