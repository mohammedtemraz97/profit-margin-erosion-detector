"""Validated financial calculations shared by the dashboard and tests.

Input rows are order lines. An ``order_id`` may repeat when an order has several
lines. Each scoped cost field is charged either:

- ``line``: to that line, and therefore to its product; or
- ``order``: once per order, and not allocated to any product.

Store profit equals the sum of product profits minus net unallocated order fees.
Amounts are in the input file's currency.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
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
    "shipping_refund_amount",
)
SCOPED_COST_FIELDS = (
    "shipping_cost",
    "ad_cost",
    "return_shipping_cost",
    "return_related_expenses",
    "operating_expenses",
)
COST_SCOPES = ("line", "order")
COMPLETED_STATUS = "مكتمل"
RETURNED_STATUS = "مرتجع"
ALL_PRODUCTS_LABELS = ("الكل", "All")


class FinanceValidationError(ValueError):
    """A validation error carrying a translation key and optional values."""

    def __init__(self, code, values=None):
        self.code = code
        self.values = values or {}
        super().__init__(code)


@dataclass(frozen=True)
class AccountingPolicy:
    """Configurable accounting defaults.

    ``missing_return_refund`` controls returned rows without ``refund_amount``.
    ``multi_line_cost_scopes`` gives the default scope per cost field for orders
    with more than one line. Single-line orders always default to ``line``.
    Shipping refunds are never assumed; they must be supplied explicitly.
    """

    missing_return_refund: Literal["full_net_sales", "zero", "error"] = (
        "full_net_sales"
    )
    multi_line_cost_scopes: tuple = (
        ("shipping_cost", "order"),
        ("ad_cost", "line"),
    )

    def multi_line_scope(self, field):
        return dict(self.multi_line_cost_scopes).get(field, "line")


DEFAULT_ACCOUNTING_POLICY = AccountingPolicy()
_ZERO_ORDER_FEES = {
    "order_shipping_expenses": 0.0,
    "order_shipping_refunds": 0.0,
    "order_advertising_expenses": 0.0,
    "order_return_shipping_expenses": 0.0,
    "order_return_related_expenses": 0.0,
    "order_operating_expenses": 0.0,
    "net": 0.0,
}


def validate_order_data(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Normalize statuses, resolve cost scopes, and validate financial inputs."""
    if not isinstance(df, pd.DataFrame):
        raise FinanceValidationError("invalid_file")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df]
    if missing_columns:
        raise FinanceValidationError(
            "missing_columns", {"columns": ", ".join(missing_columns)}
        )
    if df.empty:
        raise FinanceValidationError("empty_file")

    provided_columns = set(df.attrs.get("provided_columns", set(df.columns)))
    missing_optional_values = set(df.attrs.get("missing_optional_values", set()))
    validated = df.copy()
    validated.attrs["provided_columns"] = provided_columns
    if "order_id" not in validated.columns:
        # Legacy single-line files: every row is its own order.
        validated["order_id"] = [f"ROW-{i}" for i in range(1, len(validated) + 1)]
    text_frame = validated[["order_id", "product_name", "status"]]
    if text_frame.isna().any().any() or text_frame.astype(str).apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise FinanceValidationError("missing_values")
    # Whitespace around identifiers and labels must not split products or statuses.
    validated["order_id"] = validated["order_id"].astype(str).str.strip()
    validated["product_name"] = validated["product_name"].astype(str).str.strip()

    numeric_columns = list(NUMERIC_COLUMNS) + [
        column for column in OPTIONAL_NUMERIC_COLUMNS if column in validated
    ]
    for column in numeric_columns:
        original = validated[column]
        numeric = pd.to_numeric(original, errors="coerce")
        if column in OPTIONAL_NUMERIC_COLUMNS:
            blank = original.isna() | original.astype(str).str.strip().eq("")
            if blank.any():
                missing_optional_values.add(column)
            if ((~blank) & numeric.isna()).any():
                raise FinanceValidationError("invalid_numeric", {"field": column})
        validated[column] = numeric
    required_numeric = validated[list(NUMERIC_COLUMNS)]
    if required_numeric.isna().any().any() or not np.isfinite(
        required_numeric.to_numpy(dtype=float)
    ).all():
        raise FinanceValidationError("invalid_numeric")

    if "recoverable_cogs" in validated and validated["recoverable_cogs"].lt(0).any():
        raise FinanceValidationError(
            "invalid_recoverable_cogs", {"field": "recoverable_cogs"}
        )

    status_map = {
        "مكتمل": COMPLETED_STATUS,
        "مرتجع": RETURNED_STATUS,
        "Completed": COMPLETED_STATUS,
        "Returned": RETURNED_STATUS,
    }
    validated["status"] = validated["status"].astype(str).str.strip().replace(status_map)
    unexpected_statuses = set(validated["status"].unique()) - {
        COMPLETED_STATUS,
        RETURNED_STATUS,
    }
    if unexpected_statuses:
        raise FinanceValidationError(
            "unknown_status",
            {"statuses": ", ".join(sorted(map(str, unexpected_statuses)))},
        )

    for column in numeric_columns:
        values = validated[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise FinanceValidationError("invalid_financial", {"field": column})
        if (values < 0).any():
            raise FinanceValidationError("invalid_financial", {"field": column})

    if (validated["discount_amount"] > validated["gross_sales"]).any():
        raise FinanceValidationError(
            "invalid_financial", {"field": "discount_amount"}
        )
    net_sales = validated["gross_sales"] - validated["discount_amount"]
    if "refund_amount" in validated:
        if (validated["refund_amount"].notna() & (validated["refund_amount"] > net_sales)).any():
            raise FinanceValidationError("refund_exceeds_net", {"field": "refund_amount"})

    if "recoverable_cogs" in validated:
        validated["recoverable_cogs"] = validated["recoverable_cogs"].fillna(0)
    else:
        validated["recoverable_cogs"] = 0.0
    returned = validated["status"].eq(RETURNED_STATUS)
    invalid_recovery = (validated["recoverable_cogs"] > validated["cogs_total"]) | (
        validated["recoverable_cogs"].gt(0) & ~returned
    )
    if invalid_recovery.any():
        raise FinanceValidationError(
            "invalid_recoverable_cogs", {"field": "recoverable_cogs"}
        )

    _resolve_cost_scopes(validated, policy)
    _validate_order_scope_values(validated)
    _validate_return_costs(validated)
    _validate_shipping_refunds(validated)

    for column in (
        "return_shipping_cost",
        "return_related_expenses",
        "operating_expenses",
        "shipping_refund_amount",
    ):
        if column in validated:
            validated[column] = validated[column].fillna(0.0)

    validated.attrs["missing_optional_values"] = missing_optional_values
    return validated


def _resolve_cost_scopes(validated, policy):
    """Resolve scopes and record every field whose scope required a default.

    Blank or absent scope values use the policy default. The audit metadata
    distinguishes defaults applied to multi-line orders from single-line rows.
    """
    order_ids = validated["order_id"]
    multi_line = order_ids.groupby(order_ids).transform("size").gt(1)

    # Preserve metadata if this function is called again on an already-resolved
    # dataframe, while recording any additional defaults found in this pass.
    defaulted_fields = set(
        validated.attrs.get("defaulted_cost_scope_fields", ())
    )
    defaulted_multi_line_fields = set(
        validated.attrs.get("defaulted_multi_line_cost_scope_fields", ())
    )

    for field in SCOPED_COST_FIELDS:
        column = f"{field}_scope"
        if column in validated:
            raw = validated[column]
            text = raw.where(raw.notna(), "").astype(str).str.strip().str.lower()
            blank = text.eq("")
            if (~blank & ~text.isin(COST_SCOPES)).any():
                raise FinanceValidationError("invalid_cost_scope", {"field": field})
            explicit = text.where(~blank)
        else:
            blank = pd.Series(True, index=validated.index)
            explicit = pd.Series(np.nan, index=validated.index, dtype=object)

        if blank.any():
            defaulted_fields.add(field)
            if (blank & multi_line).any():
                defaulted_multi_line_fields.add(field)

        default = pd.Series(
            np.where(multi_line, policy.multi_line_scope(field), "line"),
            index=validated.index,
            dtype=object,
        )
        resolved = explicit.astype(object).fillna(default)
        if resolved.groupby(order_ids).nunique().gt(1).any():
            raise FinanceValidationError("mixed_cost_scope", {"field": field})
        validated[column] = resolved

    validated.attrs["defaulted_cost_scope_fields"] = tuple(
        field for field in SCOPED_COST_FIELDS if field in defaulted_fields
    )
    validated.attrs["defaulted_multi_line_cost_scope_fields"] = tuple(
        field for field in SCOPED_COST_FIELDS if field in defaulted_multi_line_fields
    )


def _validate_order_scope_values(validated):
    """Order-scope costs must have one value per order (they are charged once)."""
    order_ids = validated["order_id"]
    for field in SCOPED_COST_FIELDS:
        if field not in validated:
            continue
        values = validated[field].where(validated[f"{field}_scope"].eq("order")).dropna()
        if values.empty:
            continue
        distinct = values.groupby(order_ids.loc[values.index]).nunique()
        if distinct.gt(1).any():
            raise FinanceValidationError("order_cost_inconsistent", {"field": field})


def _validate_return_costs(validated):
    returned = validated["status"].eq(RETURNED_STATUS)
    order_ids = validated["order_id"]
    order_has_return = returned.groupby(order_ids).any()
    for field in ("return_shipping_cost", "return_related_expenses"):
        if field not in validated:
            continue
        values = validated[field].fillna(0.0)
        scope = validated[f"{field}_scope"]
        if (values.gt(0) & scope.eq("line") & ~returned).any():
            raise FinanceValidationError("invalid_financial", {"field": field})
        order_values = values.where(scope.eq("order"), 0.0).groupby(order_ids).max()
        unsupported = order_values.gt(0) & ~order_has_return.reindex(
            order_values.index, fill_value=False
        )
        if unsupported.any():
            raise FinanceValidationError(
                "order_return_cost_without_return", {"field": field}
            )


def _validate_shipping_refunds(validated):
    """Shipping refunds are explicit, apply only to returned lines, and cannot
    exceed the original shipping cost (per line, or per order when order-scoped)."""
    if "shipping_refund_amount" not in validated:
        return
    refund = validated["shipping_refund_amount"].fillna(0.0)
    returned = validated["status"].eq(RETURNED_STATUS)
    if (refund.gt(0) & ~returned).any():
        raise FinanceValidationError(
            "invalid_financial", {"field": "shipping_refund_amount"}
        )
    scope = validated["shipping_cost_scope"]
    order_ids = validated["order_id"]
    if (scope.eq("line") & refund.gt(validated["shipping_cost"])).any():
        raise FinanceValidationError(
            "shipping_refund_exceeds_cost", {"field": "shipping_refund_amount"}
        )
    order_refund = refund.where(scope.eq("order"), 0.0).groupby(order_ids).sum()
    order_cost = (
        validated["shipping_cost"].where(scope.eq("order"), 0.0).groupby(order_ids).max()
    )
    if order_refund.gt(order_cost.reindex(order_refund.index, fill_value=0.0)).any():
        raise FinanceValidationError(
            "shipping_refund_exceeds_cost", {"field": "shipping_refund_amount"}
        )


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
    if "order_id" not in provided_columns:
        assumptions.append("order_id_generated")

    defaulted_multi_line_fields = tuple(
        df.attrs.get("defaulted_multi_line_cost_scope_fields", ())
    )
    if defaulted_multi_line_fields:
        assumptions.append("multi_line_cost_scope_defaulted")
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
        "order_id_generated": (
            "order_id is absent; each row is treated as its own order "
            "(legacy single-line data)."
        ),
        "multi_line_cost_scope_defaulted": (
            "Default scopes were applied to these cost fields in multi-line "
            "orders: {fields}. Review the affected fields before relying on "
            "the results."
        ),
    }
    result = []
    for code in accounting_assumption_codes(df, policy):
        message = messages[code]
        if code == "multi_line_cost_scope_defaulted":
            fields = ", ".join(
                df.attrs.get("defaulted_multi_line_cost_scope_fields", ())
            )
            message = message.format(fields=fields)
        result.append(message)
    return result


def _col(rows, name):
    if name in rows:
        return pd.to_numeric(rows[name], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=rows.index)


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
    return refunds.fillna(0.0)


def _prepare_financial_rows(df, policy, prevalidated=False):
    # A product-level slice of validated data can hold a return cost whose returned
    # line belongs to another product, so re-validating the slice would reject valid data.
    rows = df.copy() if prevalidated else validate_order_data(df, policy)
    rows["_refunds"] = _effective_refunds(rows, policy)
    if "_scenario_weight" in rows:
        weight = pd.to_numeric(rows["_scenario_weight"], errors="coerce")
        if (
            weight.isna().any()
            or not np.isfinite(weight.to_numpy(dtype=float)).all()
            or weight.lt(0).any()
        ):
            raise FinanceValidationError("invalid_financial", {"field": "weight"})
    else:
        weight = pd.Series(1.0, index=rows.index)
    rows["_weight"] = weight
    return rows


def calculate_order_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY, prevalidated=False):
    """Add line-level financial calculations without aggregating orders.

    Order-scope costs and refunds are not placed on lines; they are handled by
    ``_order_fee_breakdown``. Raw input columns are never overwritten, so the
    output can be validated and reused again without double counting.
    """
    rows = _prepare_financial_rows(df, policy, prevalidated)
    completed = rows["status"].eq(COMPLETED_STATUS)
    returned = rows["status"].eq(RETURNED_STATUS)

    def line(field):
        return rows[f"{field}_scope"].eq("line")

    rows["gross_revenue"] = rows["gross_sales"]
    rows["refunded_revenue"] = rows["_refunds"]
    rows["net_revenue"] = (
        rows["gross_sales"] - rows["discount_amount"] - rows["_refunds"]
    )
    rows["recoverable_cogs_row"] = _col(rows, "recoverable_cogs").where(returned, 0.0)
    rows["non_recoverable_cogs_row"] = (
        rows["cogs_total"] - rows["recoverable_cogs_row"]
    ).where(returned, 0.0)
    rows["cogs_expense"] = rows["cogs_total"].where(
        completed, rows["non_recoverable_cogs_row"]
    )
    rows["shipping_expense_row"] = _col(rows, "shipping_cost").where(
        line("shipping_cost"), 0.0
    )
    rows["shipping_refund_row"] = _col(rows, "shipping_refund_amount").where(
        line("shipping_cost") & returned, 0.0
    )
    rows["ad_expense_row"] = _col(rows, "ad_cost").where(line("ad_cost"), 0.0)
    rows["return_shipping_row"] = _col(rows, "return_shipping_cost").where(
        line("return_shipping_cost") & returned, 0.0
    )
    rows["return_related_row"] = _col(rows, "return_related_expenses").where(
        line("return_related_expenses") & returned, 0.0
    )
    rows["other_operating_row"] = _col(rows, "operating_expenses").where(
        line("operating_expenses"), 0.0
    )
    rows["total_operating_expenses"] = (
        rows["shipping_expense_row"]
        - rows["shipping_refund_row"]
        + rows["ad_expense_row"]
        + rows["return_shipping_row"]
        + rows["return_related_row"]
        + rows["other_operating_row"]
    )
    rows["total_costs"] = rows["cogs_expense"] + rows["total_operating_expenses"]
    rows["net_profit"] = rows["net_revenue"] - rows["total_costs"]
    rows["profit_margin"] = np.where(
        rows["net_revenue"] > 0,
        rows["net_profit"] / rows["net_revenue"] * 100,
        0.0,
    )
    rows["net_margin"] = rows["profit_margin"]
    return rows


def _order_fee_breakdown(rows):
    """Order-level fees, each counted once per order and never allocated to products."""
    order_ids = rows["order_id"]

    def order_amount(field):
        values = _col(rows, field).where(rows[f"{field}_scope"].eq("order"), 0.0)
        return values.groupby(order_ids).max()

    shipping = order_amount("shipping_cost")
    ad = order_amount("ad_cost")
    return_shipping = order_amount("return_shipping_cost")
    return_related = order_amount("return_related_expenses")
    operating = order_amount("operating_expenses")
    refunds = (
        _col(rows, "shipping_refund_amount")
        .where(rows["shipping_cost_scope"].eq("order"), 0.0)
        .groupby(order_ids)
        .sum()
        .reindex(shipping.index, fill_value=0.0)
    )
    net = shipping - refunds + ad + return_shipping + return_related + operating
    return {
        "order_shipping_expenses": float(shipping.sum()),
        "order_shipping_refunds": float(refunds.sum()),
        "order_advertising_expenses": float(ad.sum()),
        "order_return_shipping_expenses": float(return_shipping.sum()),
        "order_return_related_expenses": float(return_related.sum()),
        "order_operating_expenses": float(operating.sum()),
        "net": float(net.sum()),
    }


def _order_return_metrics(rows):
    """Count orders by return outcome (unweighted).

    A fully returned order has every line returned. A partially returned order
    has some, but not all, lines returned; each returned line keeps its own
    refund, COGS and shipping-refund treatment.
    """
    returned = rows["status"].eq(RETURNED_STATUS)
    grouped = returned.groupby(rows["order_id"])
    all_returned = grouped.all()
    any_returned = grouped.any()
    total = int(len(all_returned))
    full = int(all_returned.sum())
    partial = int((any_returned & ~all_returned).sum())
    return {
        "total_orders": total,
        "returned_orders": full,
        "partially_returned_orders": partial,
        "order_return_rate": full / total * 100 if total else 0.0,
        "partial_return_order_rate": partial / total * 100 if total else 0.0,
    }


def _financial_totals(rows, order_fees=None, order_weight=0.0):
    """Compute unrounded totals for a set of line rows.

    ``order_fees`` (store level only) adds order-level fees scaled by
    ``order_weight``. Product totals never include order-level fees.
    """
    weight = rows["_weight"]
    completed = rows["status"].eq(COMPLETED_STATUS)
    returned = rows["status"].eq(RETURNED_STATUS)

    def weighted(column, mask=None):
        amounts = _col(rows, column)
        if mask is not None:
            amounts = amounts.where(mask, 0.0)
        return float((amounts * weight).sum())

    fees = order_fees or _ZERO_ORDER_FEES
    ow = float(order_weight)
    gross_revenue = weighted("gross_revenue")
    discounts = weighted("discount_amount")
    refunded_revenue = weighted("refunded_revenue")
    net_revenue = weighted("net_revenue")
    cogs_expense = weighted("cogs_expense")
    recoverable_cogs = weighted("recoverable_cogs_row")
    non_recoverable_cogs = weighted("non_recoverable_cogs_row")
    shipping_gross = weighted("shipping_expense_row") + fees["order_shipping_expenses"] * ow
    shipping_refunds = weighted("shipping_refund_row") + fees["order_shipping_refunds"] * ow
    advertising = weighted("ad_expense_row") + fees["order_advertising_expenses"] * ow
    return_shipping = weighted("return_shipping_row") + fees["order_return_shipping_expenses"] * ow
    return_related = weighted("return_related_row") + fees["order_return_related_expenses"] * ow
    other_operating = weighted("other_operating_row") + fees["order_operating_expenses"] * ow
    operating = (
        shipping_gross - shipping_refunds + advertising + return_shipping
        + return_related + other_operating
    )
    total_costs = cogs_expense + operating
    net_profit = net_revenue - total_costs
    total_line_items = float(weight.sum())
    return_rate = (
        float(weight.where(returned, 0).sum() / total_line_items * 100)
        if total_line_items
        else 0.0
    )
    order_metrics = _order_return_metrics(rows)
    completed_quantity = float((rows["quantity"].where(completed, 0) * weight).sum())
    margin = net_profit / net_revenue * 100 if net_revenue > 0 else 0.0
    avg_effective_price = (
        net_revenue / completed_quantity if completed_quantity > 0 else 0.0
    )
    return {
        "total_line_items": total_line_items,
        **order_metrics,
        "order_count": order_metrics["total_orders"],
        "gross_revenue": gross_revenue,
        "gross_sales": gross_revenue,
        "discount_amount": discounts,
        "refunded_revenue": refunded_revenue,
        "net_revenue": net_revenue,
        "cogs_expense": cogs_expense,
        "recoverable_cogs": recoverable_cogs,
        "non_recoverable_cogs": non_recoverable_cogs,
        "original_shipping_expenses": shipping_gross,
        "shipping_cost": shipping_gross,
        "shipping_refunds": shipping_refunds,
        "advertising_expenses": advertising,
        "ad_cost": advertising,
        "return_shipping_expenses": return_shipping,
        "return_related_expenses": return_related,
        "other_operating_expenses": other_operating,
        "operating_expenses": operating,
        "total_costs": total_costs,
        "net_profit": net_profit,
        "profit_margin": margin,
        "net_margin": margin,
        "return_rate": return_rate,
        "line_return_rate": return_rate,
        "avg_effective_price": avg_effective_price,
        "unallocated_order_fees": fees["net"] * ow,
    }


def calculate_store_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY, order_weight=1.0, prevalidated=False):
    """Store totals: product profits minus net unallocated order fees."""
    rows = calculate_order_profitability(df, policy, prevalidated)
    return _financial_totals(rows, _order_fee_breakdown(rows), order_weight)


def calculate_product_profitability(df, policy=DEFAULT_ACCOUNTING_POLICY):
    """Unrounded totals grouped by product; each product carries only its own lines."""
    rows = calculate_order_profitability(df, policy)
    products = []
    for product_name, product_rows in rows.groupby("product_name", sort=False):
        products.append(
            {
                "product_name": product_name,
                **_financial_totals(product_rows),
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


def _scope_totals(df, policy, include_order_fees, order_weight=1.0, prevalidated=True):
    if include_order_fees:
        return calculate_store_profitability(df, policy, order_weight=order_weight, prevalidated=prevalidated)
    return _financial_totals(calculate_order_profitability(df, policy, prevalidated))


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

    Line rows are reweighted to represent expected demand and return rates.
    Order-level fees are not reweighted by return rate; for the all-products
    view they scale with the demand multiplier (an explicit assumption).
    """
    rows = validate_order_data(df, policy)
    include_order_fees = product_name in ALL_PRODUCTS_LABELS + (all_products_label,)
    selected = (
        rows.copy()
        if include_order_fees
        else rows.loc[rows["product_name"].eq(product_name)].copy()
    )
    if selected.empty:
        raise FinanceValidationError("missing_product", {"product": product_name})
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

    actual = _scope_totals(selected, policy, include_order_fees, 1.0)
    completed = selected["status"].eq(COMPLETED_STATUS)
    returned = selected["status"].eq(RETURNED_STATUS)
    return_rate = float(returned.mean()) if len(selected) else 0.0
    projected_return_rate = max(0.0, return_rate - return_reduction_pct / 100)
    price_factor = 1 + price_change_pct / 100
    demand_multiplier = max(0.1, 1 + price_elasticity * price_change_pct / 100)
    projected = selected.copy()

    original_net_sales = selected["gross_sales"] - selected["discount_amount"]
    # Same refund rules as the actual baseline, for every missing_return_refund policy.
    original_refunds = _effective_refunds(selected, policy)
    refund_rate = original_refunds.div(
        original_net_sales.where(original_net_sales.ne(0))
    ).fillna(0)

    projected["gross_sales"] = selected["gross_sales"] * price_factor
    original_discount_rate = selected["discount_amount"].div(
        selected["gross_sales"].where(selected["gross_sales"].ne(0))
    ).fillna(0)
    if new_max_discount_pct is not None:
        original_discount_rate = original_discount_rate.clip(
            upper=new_max_discount_pct / 100
        )
    projected["discount_amount"] = projected["gross_sales"] * original_discount_rate
    projected_net_sales = projected["gross_sales"] - projected["discount_amount"]
    projected["refund_amount"] = projected_net_sales * refund_rate

    if return_rate == 1 and projected_return_rate < 1:
        raise FinanceValidationError("simulator_missing_completed_examples")
    returned_weight = projected_return_rate / return_rate if return_rate > 0 else 0.0
    completed_weight = (
        (1 - projected_return_rate) / (1 - return_rate) if return_rate < 1 else 0.0
    )
    projected["_scenario_weight"] = np.where(
        returned,
        returned_weight * demand_multiplier,
        completed_weight * demand_multiplier,
    )
    projected_totals = _scope_totals(
        projected, policy, include_order_fees, demand_multiplier
    )
    actual_result = {
        "revenue": actual["net_revenue"],
        "profit": actual["net_profit"],
        "margin": actual["profit_margin"],
        "return_rate": actual["return_rate"],
        "total_costs": actual["total_costs"],
        "unallocated_order_fees": actual["unallocated_order_fees"],
    }
    projected_result = {
        "revenue": projected_totals["net_revenue"],
        "profit": projected_totals["net_profit"],
        "margin": projected_totals["profit_margin"],
        "return_rate": projected_totals["return_rate"],
        "total_costs": projected_totals["total_costs"],
        "unallocated_order_fees": projected_totals["unallocated_order_fees"],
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
