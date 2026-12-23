"""Regression tests for the dashboard's multi-line cost-scope warning.

Run from the repository root: python -m pytest tests/test_app_assumptions.py -q
Requires pytest and the application's dependencies.
"""
from pathlib import Path
import shutil

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("language", ["ar", "en"])
def test_defaulted_scope_warning_names_only_defaulted_fields(tmp_path, language):
    # Use a temporary app copy and CSV; never overwrite the real sample data.
    shutil.copy2(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "store_orders.csv").write_text(
        "order_id,product_name,quantity,unit_price,gross_sales,discount_amount,"
        "cogs_total,shipping_cost,ad_cost,status,ad_cost_scope,"
        "return_shipping_cost_scope,return_related_expenses_scope,operating_expenses_scope\n"
        "O1,Product A,1,100,100,0,40,10,2,Completed,line,line,line,line\n"
        "O1,Product B,1,80,80,0,30,10,3,Completed,line,line,line,line\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=30)
    app.session_state["language"] = language
    app.run()
    assert not app.exception, [item.message for item in app.exception]
    warnings = "\n".join(item.value for item in app.warning)
    assert "shipping_cost" in warnings
    assert "ad_cost" not in warnings
    assert "return_shipping_cost" not in warnings
    assert "return_related_expenses" not in warnings
    assert "operating_expenses" not in warnings
