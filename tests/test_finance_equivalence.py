"""Differential check: the revised finance engine must produce the same accounting
results as the originally uploaded engine on valid data."""

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

from marginpilot import finance as new

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("finance_orig", ROOT / "baseline" / "finance_orig.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

COMPLETED, RETURNED = "مكتمل", "مرتجع"


def generate(seed, n_orders=160):
    rng = np.random.default_rng(seed)
    products = [f"P{i}" for i in range(7)]
    rows = []
    for o in range(n_orders):
        order_id = f"O{o}"
        n_lines = int(rng.integers(1, 4))
        returned_order = rng.random() < 0.25
        ship_scope = "order" if rng.random() < 0.7 else "line"
        ad_scope = "line" if rng.random() < 0.8 else "order"
        ship_order = round(float(rng.uniform(0, 30)), 2)
        ad_order = round(float(rng.uniform(0, 10)), 2)
        ret_ship_order = round(float(rng.uniform(0, 12)), 2)
        ret_rel_order = round(float(rng.uniform(0, 4)), 2)
        for line in range(n_lines):
            is_returned = returned_order and (line == 0 or rng.random() < 0.5)
            quantity = int(rng.integers(1, 5))
            unit = round(float(rng.uniform(10, 300)), 2)
            gross = round(quantity * unit, 2)
            disc = round(gross * float(rng.choice([0, 0.05, 0.1, 0.2])), 2)
            net = gross - disc
            cogs = round(gross * float(rng.uniform(0.2, 0.7)), 2)
            row = dict(
                order_id=order_id, product_name=str(rng.choice(products)), quantity=quantity,
                unit_price=unit, gross_sales=gross, discount_amount=disc, cogs_total=cogs,
                shipping_cost=ship_order if ship_scope == "order" else round(float(rng.uniform(0, 20)), 2),
                ad_cost=ad_order if ad_scope == "order" else round(float(rng.uniform(0, 8)), 2),
                shipping_cost_scope=ship_scope, ad_cost_scope=ad_scope,
                status=RETURNED if is_returned else COMPLETED,
            )
            if line > 0:
                # Order-scope values must agree across the order's lines.
                if ship_scope == "order":
                    row["shipping_cost"] = ship_order
                if ad_scope == "order":
                    row["ad_cost"] = ad_order
            if is_returned:
                if rng.random() < 0.8:
                    row["refund_amount"] = round(float(rng.uniform(0, net)), 2)
                if rng.random() < 0.5:
                    row["recoverable_cogs"] = round(cogs * float(rng.uniform(0, 1)), 2)
            if returned_order:
                # Return-cost scopes must agree across every line of a returned order.
                row["return_shipping_cost_scope"] = "order"
                row["return_shipping_cost"] = ret_ship_order
                row["return_related_expenses_scope"] = "order"
                row["return_related_expenses"] = ret_rel_order
            rows.append(row)
    df = pd.DataFrame(rows)
    # Order-scope return costs must be consistent per order: fill blanks from the order value.
    for col in ("return_shipping_cost", "return_related_expenses"):
        if col in df:
            df[col] = df.groupby("order_id")[col].transform("max")
    return df


def compare_frames(a, b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_like=True, rtol=1e-9, atol=1e-6)


def compare_dicts(a, b):
    assert set(a) == set(b)
    for key in a:
        if isinstance(a[key], dict):
            compare_dicts(a[key], b[key])
        elif isinstance(a[key], (int, float, np.floating, np.integer)):
            assert float(a[key]) == pytest.approx(float(b[key]), rel=1e-9, abs=1e-6), key
        else:
            assert a[key] == b[key], key


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_product_and_store_results_match_original_engine(seed):
    data = generate(seed)
    compare_frames(new.analyze_product_profitability(data), old.analyze_product_profitability(data))
    compare_dicts(new.calculate_store_profitability(data), old.calculate_store_profitability(data))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_assumption_codes_match_original_engine(seed):
    data = generate(seed)
    assert new.accounting_assumption_codes(new.validate_order_data(data)) == old.accounting_assumption_codes(old.validate_order_data(data))


@pytest.mark.parametrize("seed,product,price,cap,reduction,elasticity", [
    (1, "P0", 0, None, 0, -1.2),
    (2, "P3", 12, 8, 10, -1.5),
    (3, "All", -15, None, 5, -0.8),
    (4, "All", 25, 15, 20, -2.0),
    (5, "P5", -5, 3, 0, -1.0),
])
def test_simulator_matches_original_engine(seed, product, price, cap, reduction, elasticity):
    data = generate(seed)
    kwargs = dict(price_change_pct=price, new_max_discount_pct=cap, return_reduction_pct=reduction,
                  price_elasticity=elasticity, all_products_label="All", lang="en")
    a = new.simulate_pricing_impact(data, product, **kwargs)
    assert np.isfinite(a["projected"]["profit"])
    try:
        b = old.simulate_pricing_impact(data, product, **kwargs)
    except old.FinanceValidationError as exc:
        # Known defect in the original engine: product slices were re-validated and
        # rejected valid cross-product return costs. The revised engine must not reject them.
        assert exc.code == "order_return_cost_without_return"
        return
    compare_dicts(a["actual"], b["actual"])
    compare_dicts(a["projected"], b["projected"])
    assert a["profit_diff"] == pytest.approx(b["profit_diff"], rel=1e-9, abs=1e-6)
