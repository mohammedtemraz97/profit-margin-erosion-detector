"""Validated financial calculations shared by the dashboard and tests.

Amounts are in the input file's currency and are calculated per input row
(typically an order line). Refunds reduce revenue; they are never also charged
as an expense. Returned COGS is charged once, net of explicitly recoverable
inventory. Optional expense columns default to zero and are reported as
assumptions when absent.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
    "order_id",
    "product_name",
    "quantity",
    "unit_price",
    "gross_sales",
    "discount_amount",
    "cogs_total",
    "shipping_cost",
    "ad_cost",
    "status",
)
NUMERIC_COLUMNS = (
    "quantity",
    "unit_price",
    "gross_sales",
    "discount_amount",
    "cogs_total",
    "shipping_cost",
    "ad_cost",
)
OPTIONAL_NUMERIC_COLUMNS = (
    "refund_amount",
    "recoverable_cogs",
    "return_shipping_cost",
    "return_related_expenses",
    "operating_expenses",
)
COMPLETED_STATUS = "مكتمل"
RETURNED_STATUS = "مرتجع"


class FinanceValidationError(ValueError):
    """A validation error carrying a translation key and optional values."""

    def __init__(self, code, values=None):
        self.code = code
        self.values = values or {}
        super().__init__(code)


@dataclass(frozen=True)
class AccountingPolicy:
    """Configurable fallbacks for accounting fields absent from legacy files.

    The default assumes a returned order's merchandise was fully refunded
    unless an explicit refund is supplied. Unknown inventory recovery defaults
    to zero recoverable COGS (the remainder is expensed). Other optional costs
    are excluded when absent and surfaced by ``accounting_assumptions``.
    """

    missing_return_refund: Literal["full_net_sales", "zero", "error"] = (
        "full_net_sales"
    )


DEFAULT_ACCOUNTING_POLICY = AccountingPolicy()


def validate_order_data(df):
    """Normalize statuses and validate required and optional financial inputs."""
    if not isinstance(df, pd.DataFrame):
        raise FinanceValidationError("invalid_file")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df]
    if missing_columns:
        raise FinanceValidationError(
            "missing_columns", {"columns": ", ".join(missing_columns)}
        )
    if df.empty:
        raise FinanceValidationError("empty_file")

    provided_columns = df.attrs.get("provided_columns", set(df.columns))
    missing_optional_values = set(
        df.attrs.get("missing_optional_values", set())
    )
    validated = df.copy()
    validated.attrs["provided_columns"] = set(provided_columns)
    validated.attrs["missing_optional_values"] = missing_optional_values
    if validated[["order_id", "product_name", "status"]].isna().any().any():
        raise FinanceValidationError("missing_values")

    numeric_columns = list(NUMERIC_COLUMNS) + [
        column for column in OPTIONAL_NUMERIC_COLUMNS if column in validated
    ]
    for column in numeric_columns:
        original = validated[column]
        numeric = pd.to_numeric(original, errors="coerce")
        if column in OPTIONAL_NUMERIC_COLUMNS:
            if original.isna().any() or original.astype(str).str.strip().eq("").any():
                missing_optional_values.add(column)
            nonempty = original.notna() & original.astype(str).str.strip().ne("")
            if (nonempty & numeric.isna()).any():
                raise FinanceValidationError(
                    "invalid_numeric", {"field": column}
                )
        validated[column] = numeric
    if "recoverable_cogs" in validated:
        invalid_recovery = (
            validated["recoverable_cogs"].notna()
            & validated["recoverable_cogs"].lt(0)
        )
        if invalid_recovery.any():
            raise FinanceValidationError(
                "invalid_recoverable_cogs", {"field": "recoverable_cogs"}
            )
    required_numeric = validated[list(NUMERIC_COLUMNS)]
    if required_numeric.isna().any().any() or not np.isfinite(
        required_numeric.to_numpy(dtype=float)
    ).all():
        raise FinanceValidationError("invalid_numeric")

    status_map = {
        "مكتمل": COMPLETED_STATUS,
        "مرتجع": RETURNED_STATUS,
        "Completed": COMPLETED_STATUS,
        "Returned": RETURNED_STATUS,
    }
    validated["status"] = validated["status"].replace(status_map)
    unexpected_statuses = set(validated["status"].unique()) - {
        COMPLETED_STATUS,
        RETURNED_STATUS,
    }
    if unexpected_statuses:
        raise FinanceValidationError(
            "unknown_status",
            {
                "statuses": ", ".join(
                    sorted(map(str, unexpected_statuses))
                )
            },
        )

    for column in numeric_columns:
        values = validated[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise FinanceValidationError("invalid_financial")
        if (values < 0).any():
            raise FinanceValidationError(
                "invalid_financial", {"field": column}
            )

    if (validated["discount_amount"] > validated["gross_sales"]).any():
        raise FinanceValidationError(
            "invalid_financial", {"field": "discount_amount"}
        )

    net_sales = validated["gross_sales"] - validated["discount_amount"]
    if "refund_amount" in validated:
        invalid_refunds = (
            validated["refund_amount"].notna()
            & (validated["refund_amount"] > net_sales)
        )
        if invalid_refunds.any():
            raise FinanceValidationError(
                "invalid_financial", {"field": "refund_amount"}
            )

    if "recoverable_cogs" in validated:
        validated["recoverable_cogs"] = validated["recoverable_cogs"].fillna(0)
    else:
        validated["recoverable_cogs"] = 0.0
    for column in (
        "return_shipping_cost",
        "return_related_expenses",
        "operating_expenses",
    ):
        if column in validated:
            validated[column] = validated[column].fillna(0.0)
    invalid_recovery = (
        (validated["recoverable_cogs"] > validated["cogs_total"])
        | (
            validated["recoverable_cogs"].gt(0)
            & validated["status"].ne(RETURNED_STATUS)
        )
    )
    if invalid_recovery.any():
        raise FinanceValidationError(
            "invalid_recoverable_cogs", {"field": "recoverable_cogs"}
        )
    for column in ("return_shipping_cost", "return_related_expenses"):
        if column in validated and (
            validated[column].fillna(0).gt(0)
            & validated["status"].ne(RETURNED_STATUS)
        ).any():
            raise FinanceValidationError(
                "invalid_financial", {"field": column}
            )

    validated.attrs["missing_optional_values"] = missing_optional_values
    return validated


def accounting_assumption_codes(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Return codes for the assumptions actually applied to this data."""
    assumptions = []
    returned = df["status"].eq(RETURNED_STATUS)
    provided_columns = df.attrs.get("provided_columns", set(df.columns))
    missing_optional_values = df.attrs.get("missing_optional_values", set())
    if returned.any() and (
        "refund_amount" not in provided_columns
        or "refund_amount" in missing_optional_values
        or df.loc[returned, "refund_amount"].isna().any()
    ):
        if policy.missing_return_refund == "full_net_sales":
            assumptions.append("returned_refund_assumed_full_net_sales")
        elif policy.missing_return_refund == "zero":
            assumptions.append("returned_refund_assumed_zero")
    if returned.any() and (
        "recoverable_cogs" not in provided_columns
        or "recoverable_cogs" in missing_optional_values
        or df.loc[returned, "recoverable_cogs"].isna().any()
    ):
        assumptions.append("missing_recoverable_cogs_assumed_zero")
    for column, code in (
        ("return_shipping_cost", "return_shipping_costs_unprovided"),
        ("return_related_expenses", "return_related_expenses_unprovided"),
    ):
        if returned.any() and (
            column not in provided_columns
            or column in missing_optional_values
            or df.loc[returned, column].isna().any()
        ):
            assumptions.append(code)
    if (
        "operating_expenses" not in provided_columns
        or "operating_expenses" in missing_optional_values
        or df["operating_expenses"].isna().any()
    ):
        assumptions.append("other_operating_expenses_unprovided")
    return assumptions


def accounting_assumptions(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Return English disclosures for assumptions applied to this data."""
    messages = {
        "returned_refund_assumed_full_net_sales": (
            "Returned rows without refund_amount are assumed fully refunded "
            "at gross_sales less discount_amount."
        ),
        "returned_refund_assumed_zero": (
            "Returned rows without refund_amount are assumed to have no "
            "merchandise refund."
        ),
        "missing_recoverable_cogs_assumed_zero": (
            "Missing recoverable_cogs is treated as zero; returned COGS is "
            "therefore expensed as non-recoverable."
        ),
        "return_shipping_costs_unprovided": (
            "Unprovided return shipping costs are excluded; they are not estimated."
        ),
        "return_related_expenses_unprovided": (
            "Unprovided other return-related expenses are excluded; they are "
            "not estimated."
        ),
        "other_operating_expenses_unprovided": (
            "Unprovided other operating expenses are excluded; they are not "
            "estimated."
        ),
    }
    return [
        messages[code] for code in accounting_assumption_codes(df, policy)
    ]


def _effective_refunds(df, policy):
    net_sales = df["gross_sales"] - df["discount_amount"]
    if "refund_amount" in df:
        refunds = df["refund_amount"].copy()
    else:
        refunds = pd.Series(np.nan, index=df.index, dtype=float)

    missing_refund = refunds.isna()
    returned = df["status"].eq(RETURNED_STATUS)
    if (missing_refund & returned).any():
        if policy.missing_return_refund == "error":
            raise FinanceValidationError(
                "missing_refund_amount", {"field": "refund_amount"}
            )
        if policy.missing_return_refund == "full_net_sales":
            refunds.loc[missing_refund & returned] = net_sales.loc[
                missing_refund & returned
            ]
        elif policy.missing_return_refund == "zero":
            refunds.loc[missing_refund & returned] = 0.0
        else:
            raise ValueError(
                f"Unsupported missing_return_refund policy: "
                f"{policy.missing_return_refund}"
            )
    refunds = refunds.fillna(0.0)
    return refunds


def _prepare_financial_rows(df, policy):
    rows = validate_order_data(df)
    rows["_refunds"] = _effective_refunds(rows, policy)
    rows["_weight"] = (
        pd.to_numeric(rows.get("_scenario_weight", 1.0), errors="coerce")
        if "_scenario_weight" in rows
        else 1.0
    )
    if isinstance(rows["_weight"], pd.Series):
        if (
            rows["_weight"].isna().any()
            or not np.isfinite(rows["_weight"].to_numpy(dtype=float)).all()
            or rows["_weight"].lt(0).any()
        ):
            raise FinanceValidationError("invalid_financial", {"field": "weight"})
    return rows


def calculate_order_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Add financial line-item calculations without aggregating orders."""
    rows = _prepare_financial_rows(df, policy)
    completed = rows["status"].eq(COMPLETED_STATUS)
    returned = rows["status"].eq(RETURNED_STATUS)
    rows["gross_revenue"] = rows["gross_sales"]
    rows["refunded_revenue"] = rows["_refunds"]
    rows["net_revenue"] = (
        rows["gross_sales"] - rows["discount_amount"] - rows["_refunds"]
    )
    rows["recoverable_cogs"] = rows["recoverable_cogs"].where(returned, 0.0)
    rows["non_recoverable_cogs"] = (
        rows["cogs_total"] - rows["recoverable_cogs"]
    ).where(returned, 0.0)
    rows["cogs_expense"] = rows["cogs_total"].where(
        completed, rows["non_recoverable_cogs"]
    )
    rows["original_shipping_expenses"] = rows["shipping_cost"]
    rows["advertising_expenses"] = rows["ad_cost"]
    rows["return_shipping_expenses"] = rows.get(
        "return_shipping_cost", pd.Series(0.0, index=rows.index)
    ).where(returned, 0.0)
    rows["return_related_expenses"] = rows.get(
        "return_related_expenses", pd.Series(0.0, index=rows.index)
    ).where(returned, 0.0)
    rows["other_operating_expenses"] = rows.get(
        "operating_expenses", pd.Series(0.0, index=rows.index)
    )
    rows["total_operating_expenses"] = (
        rows["original_shipping_expenses"]
        + rows["advertising_expenses"]
        + rows["return_shipping_expenses"]
        + rows["return_related_expenses"]
        + rows["other_operating_expenses"]
    )
    rows["total_costs"] = (
        rows["cogs_expense"] + rows["total_operating_expenses"]
    )
    rows["net_profit"] = rows["net_revenue"] - rows["total_costs"]
    rows["profit_margin"] = np.where(
        rows["net_revenue"] > 0,
        rows["net_profit"] / rows["net_revenue"] * 100,
        0.0,
    )
    rows["net_margin"] = rows["profit_margin"]
    return rows


def _financial_totals(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Compute a single portfolio's unrounded accounting totals."""
    rows = calculate_order_profitability(df, policy)
    weight = rows["_weight"]
    completed = rows["status"].eq(COMPLETED_STATUS)
    returned = rows["status"].eq(RETURNED_STATUS)

    def weighted_sum(column, mask=None):
        amounts = (
            rows[column]
            if column in rows
            else pd.Series(0.0, index=rows.index)
        )
        if mask is not None:
            amounts = amounts.where(mask, 0.0)
        return float((amounts * weight).sum())

    gross_revenue = weighted_sum("gross_revenue")
    discounts = weighted_sum("discount_amount")
    refunded_revenue = weighted_sum("refunded_revenue")
    net_revenue = weighted_sum("net_revenue")
    cogs_expense = weighted_sum("cogs_expense")
    recoverable_cogs = weighted_sum("recoverable_cogs", returned)
    non_recoverable_cogs = weighted_sum("non_recoverable_cogs", returned)
    original_shipping = weighted_sum("original_shipping_expenses")
    advertising = weighted_sum("advertising_expenses")
    return_shipping = weighted_sum("return_shipping_expenses", returned)
    return_related = weighted_sum("return_related_expenses", returned)
    other_operating = weighted_sum("other_operating_expenses")
    operating_expenses = weighted_sum("total_operating_expenses")
    total_costs = weighted_sum("total_costs")
    net_profit = weighted_sum("net_profit")
    total_orders = float(weight.sum())
    return_rate = (
        float((weight.where(returned, 0).sum() / total_orders * 100))
        if total_orders
        else 0.0
    )
    completed_quantity = float(
        (rows["quantity"].where(completed, 0) * weight).sum()
    )
    margin = net_profit / net_revenue * 100 if net_revenue > 0 else 0.0
    avg_effective_price = (
        net_revenue / completed_quantity if completed_quantity > 0 else 0.0
    )
    return {
        "total_orders": total_orders,
        "gross_revenue": gross_revenue,
        "gross_sales": gross_revenue,
        "discount_amount": discounts,
        "refunded_revenue": refunded_revenue,
        "net_revenue": net_revenue,
        "cogs_expense": cogs_expense,
        "recoverable_cogs": recoverable_cogs,
        "non_recoverable_cogs": non_recoverable_cogs,
        "original_shipping_expenses": original_shipping,
        "shipping_cost": original_shipping,
        "advertising_expenses": advertising,
        "ad_cost": advertising,
        "return_shipping_expenses": return_shipping,
        "return_related_expenses": return_related,
        "other_operating_expenses": other_operating,
        "operating_expenses": operating_expenses,
        "total_costs": total_costs,
        "net_profit": net_profit,
        "profit_margin": margin,
        "net_margin": margin,
        "return_rate": return_rate,
        "avg_effective_price": avg_effective_price,
    }


def calculate_store_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Return store totals; store margin is total profit divided by revenue."""
    return _financial_totals(df, policy)


def calculate_product_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Return unrounded financial totals grouped by product."""
    rows = _prepare_financial_rows(df, policy)
    products = []
    for product_name, product_rows in rows.groupby("product_name", sort=False):
        products.append(
            {
                "product_name": product_name,
                **_financial_totals(product_rows, policy),
            }
        )
    result = pd.DataFrame(products)
    if result.empty:
        return result
    return result.sort_values("net_profit", ascending=True).reset_index(drop=True)


def analyze_product_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Compatibility wrapper for the dashboard's established table fields."""
    result = calculate_product_profitability(df, policy).copy()
    if result.empty:
        return result
    result = result.round(2)
    result.index = range(1, len(result) + 1)
    return result


def simulate_pricing_impact(
    df,
    product_name,
    price_change_pct=0.0,
    new_max_discount_pct=None,
    return_reduction_pct=0.0,
    price_elasticity=-1.2,
    all_products_label="الكل",
    lang="ar",
    policy=DEFAULT_ACCOUNTING_POLICY,
):
    """Project a pricing scenario through the same accounting engine as actuals.

    The simulator reweights observed completed and returned rows to represent
    expected demand and return rates. A lower return rate cannot be projected
    when the input has no completed examples from which to estimate costs.
    """
    rows = validate_order_data(df)
    selected = (
        rows.copy()
        if product_name in {"الكل", all_products_label, "All"}
        else rows.loc[rows["product_name"].eq(product_name)].copy()
    )
    if selected.empty:
        raise FinanceValidationError(
            "missing_product", {"product": product_name}
        )
    if not np.isfinite(price_change_pct) or price_change_pct <= -100:
        raise FinanceValidationError("invalid_financial", {"field": "price_change_pct"})
    if new_max_discount_pct is not None and (
        not np.isfinite(new_max_discount_pct)
        or not 0 <= new_max_discount_pct <= 100
    ):
        raise FinanceValidationError(
            "invalid_financial", {"field": "new_max_discount_pct"}
        )
    if (
        not np.isfinite(return_reduction_pct)
        or not 0 <= return_reduction_pct <= 100
        or not np.isfinite(price_elasticity)
    ):
        raise FinanceValidationError("invalid_financial", {"field": "scenario"})

    actual = calculate_store_profitability(selected, policy)
    completed = selected["status"].eq(COMPLETED_STATUS)
    returned = selected["status"].eq(RETURNED_STATUS)
    return_rate = float(returned.mean()) if len(selected) else 0.0
    projected_return_rate = max(
        0.0, return_rate - return_reduction_pct / 100
    )
    price_factor = 1 + price_change_pct / 100
    demand_multiplier = max(
        0.1, 1 + price_elasticity * price_change_pct / 100
    )
    projected = selected.copy()

    original_net_sales = selected["gross_sales"] - selected["discount_amount"]
    if "refund_amount" in selected:
        original_refunds = _effective_refunds(selected, policy)
        refund_rate = original_refunds.div(original_net_sales.where(original_net_sales.ne(0))).fillna(0)
    else:
        refund_rate = pd.Series(
            np.where(returned, 1.0, 0.0), index=selected.index
        )

    projected["gross_sales"] = selected["gross_sales"] * price_factor
    original_discount_rate = selected["discount_amount"].div(
        selected["gross_sales"].where(selected["gross_sales"].ne(0))
    ).fillna(0)
    if new_max_discount_pct is not None:
        original_discount_rate = original_discount_rate.clip(
            upper=new_max_discount_pct / 100
        )
    projected["discount_amount"] = (
        projected["gross_sales"] * original_discount_rate
    )
    projected_net_sales = (
        projected["gross_sales"] - projected["discount_amount"]
    )
    projected["refund_amount"] = projected_net_sales * refund_rate

    original_return_rate = return_rate
    if original_return_rate == 1 and projected_return_rate < 1:
        raise FinanceValidationError(
            "simulator_missing_completed_examples"
        )
    if original_return_rate > 0:
        returned_weight = projected_return_rate / original_return_rate
    else:
        returned_weight = 0.0
    if original_return_rate < 1:
        completed_weight = (
            (1 - projected_return_rate) / (1 - original_return_rate)
        )
    else:
        completed_weight = 0.0
    projected["_scenario_weight"] = np.where(
        returned,
        returned_weight * demand_multiplier,
        completed_weight * demand_multiplier,
    )
    projected_totals = calculate_store_profitability(projected, policy)
    actual_result = {
        "revenue": actual["net_revenue"],
        "profit": actual["net_profit"],
        "margin": actual["profit_margin"],
        "return_rate": actual["return_rate"],
        "total_costs": actual["total_costs"],
    }
    projected_result = {
        "revenue": projected_totals["net_revenue"],
        "profit": projected_totals["net_profit"],
        "margin": projected_totals["profit_margin"],
        "return_rate": projected_totals["return_rate"],
        "total_costs": projected_totals["total_costs"],
    }
    return {
        "product_name": product_name,
        "demand_multiplier": demand_multiplier,
        "actual": actual_result,
        "projected": projected_result,
        "current": {
            "current_revenue": actual_result["revenue"],
            "current_profit": actual_result["profit"],
            "current_margin": actual_result["margin"],
            "current_return_rate": actual_result["return_rate"],
        },
        "simulated": {
            "sim_revenue": projected_result["revenue"],
            "sim_profit": projected_result["profit"],
            "sim_margin": projected_result["margin"],
            "sim_return_rate": projected_result["return_rate"],
            "sim_cogs": projected_totals["cogs_expense"],
            "sim_shipping_and_ads": (
                projected_totals["original_shipping_expenses"]
                + projected_totals["advertising_expenses"]
            ),
        },
        "profit_diff": projected_result["profit"] - actual_result["profit"],
    }
