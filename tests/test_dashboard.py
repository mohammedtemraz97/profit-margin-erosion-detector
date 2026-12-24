"""Dashboard smoke tests. Run from the repository root with python -m pytest."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_loads_sample_and_currency_is_label_only():
    sample = pd.read_csv(ROOT / 'store_orders.csv')
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
    assert not app.exception
    app.radio(key='language').set_value('en').run()
    assert not app.exception
    expected = sample['order_id'].nunique() if 'order_id' in sample else len(sample)
    assert any(f'Orders: {expected:,} · Rows: {len(sample):,}' in c.value for c in app.caption)
    before = app.metric[0].value
    assert before.endswith(' SAR')
    app.selectbox(key='data_currency').set_value('USD').run()
    assert not app.exception
    assert app.metric[0].value == before[:-4] + ' USD'
