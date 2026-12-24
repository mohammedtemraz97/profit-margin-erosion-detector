import hashlib
import io
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from marginpilot.gemini import (
    GeminiServiceError, get_ai_pricing_advice, resolve_api_key, validate_api_key,
)
from marginpilot.finance import (
    DEFAULT_ACCOUNTING_POLICY, FinanceValidationError, REQUIRED_COLUMNS,
    accounting_assumption_codes, analyze_product_profitability,
    calculate_store_profitability, simulate_pricing_impact,
    validate_order_data as validate_financial_order_data,
)

# Each pair is (Arabic, English). Currency selection changes labels only.
TEXT = {
    'title': ('كاشف تآكل الهوامش', 'Profit & Margin Erosion Detector'),
    'subtitle': ('محاكي مرونة الأسعار', 'Pricing Elasticity Simulator'),
    'language': ('اللغة / Language', 'Language / اللغة'),
    'sidebar': ('إعدادات البيانات', 'Data settings'),
    'upload': ('ارفع ملف الطلبات', 'Upload orders file'),
    'upload_help': ('ارفع CSV أو Excel بعملة واحدة. اختيار العملة لا يحول القيم.', 'Upload a CSV or Excel file in one currency. Currency selection does not convert values.'),
    'currency': ('عملة البيانات', 'Data currency'),
    'currency_help': ('اختر عملة الملف؛ لا يتم تحويل العملات أو دعم خلطها.', 'Choose the file currency; no conversion or mixed currencies are supported.'),
    'template': ('تحميل قالب الطلبات CSV', 'Download CSV template'),
    'api_key': ('مفتاح Gemini API', 'Gemini API key'),
    'add_api_key': ('إضافة المفتاح واستخدامه', 'Add and activate API key'),
    'clear_api_key': ('إلغاء المفتاح المحفوظ', 'Clear saved API key'),
    'key_active': ('المفتاح مفعّل. الوقت المتبقي: {time_left}.', 'API key active. Time remaining: {time_left}.'),
    'key_expired': ('انتهت صلاحية المفتاح بعد ساعتين. أضفه مجدداً.', 'The API key expired after two hours. Add it again.'),
    'key_not_added': ('لم تتم إضافة مفتاح جلسة. يمكن استخدام GEMINI_API_KEY إذا كان مضبوطاً.', 'No session key added. GEMINI_API_KEY will be used if configured.'),
    'key_added': ('تم تفعيل المفتاح لمدة ساعتين لهذه الجلسة.', 'The API key is active for two hours in this session.'),
    'key_empty': ('أدخل المفتاح أولاً.', 'Enter the API key first.'),
    'key_checking': ('جارٍ التحقق من المفتاح...', 'Checking the API key...'),
    'key_verified': ('تم التحقق من المفتاح بنجاح وتفعيله لمدة ساعتين لهذه الجلسة.', 'The API key was verified and is active for two hours in this session.'),
    'key_cleared': ('تم إلغاء المفتاح المحفوظ من الجلسة.', 'The saved session key has been cleared.'),
    'source': ('مصدر البيانات: {source} · عدد الطلبات: {count:,} · عدد الصفوف: {rows:,}', 'Data source: {source} · Orders: {count:,} · Rows: {rows:,}'),
    'unsupported_format': ('صيغة الملف غير مدعومة.', 'Unsupported file format.'),
    'invalid_file': ('تعذر قراءة جدول الطلبات.', 'Could not read the order table.'),
    'missing_columns': ('الأعمدة المطلوبة غير موجودة: {columns}', 'Missing required columns: {columns}'),
    'empty_file': ('الملف لا يحتوي على طلبات.', 'The file contains no orders.'),
    'missing_values': ('توجد قيم فارغة في معرف الطلب أو المنتج أو الحالة.', 'Order ID, product name, and status cannot be empty.'),
    'invalid_numeric': ('توجد قيم رقمية فارغة أو غير صالحة.', 'Order data contains empty or invalid numeric values.'),
    'invalid_financial': ('قيمة مالية غير صالحة في الحقل: {field}.', 'Invalid financial value in field: {field}.'),
    'invalid_recoverable_cogs': ('COGS القابل للاسترداد يجب أن يكون بين صفر وتكلفة البضاعة للمرتجع فقط.', 'Recoverable COGS must be between zero and total COGS and applies only to returns.'),
    'missing_refund_amount': ('يلزم مبلغ استرداد وفق سياسة المحاسبة.', 'A refund amount is required under the current policy.'),
    'invalid_cost_scope': ('نطاق التكلفة غير صالح: {field}. القيم line أو order.', 'Invalid cost scope: {field}. Use line or order.'),
    'mixed_cost_scope': ('نطاق التكلفة {field} يجب أن يتطابق لجميع بنود الطلب.', 'The {field} scope must be consistent within an order.'),
    'order_cost_inconsistent': ('قيمة {field} مختلفة بين بنود الطلب نفسه.', 'Order-level {field} differs across lines of the same order.'),
    'shipping_refund_exceeds_cost': ('استرداد الشحن يتجاوز مصروف الشحن الأصلي.', 'Shipping refund exceeds original shipping cost.'),
    'order_return_cost_without_return': ('تكلفة {field} على مستوى الطلب تتطلب بنداً مرتجعاً.', 'Order-level {field} requires a returned line.'),
    'unknown_status': ('حالات الطلب غير معروفة: {statuses}', 'Unrecognized order statuses: {statuses}'),
    'no_default_data': ('لم يُعثر على store_orders.csv بجانب app.py.', 'store_orders.csv was not found beside app.py.'),
    'load_error': ('تعذر تحميل بيانات الطلبات', 'Could not load order data'),
    'kpi_revenue': ('إجمالي صافي الإيرادات', 'Total net revenue'),
    'kpi_profit': ('إجمالي صافي الربح', 'Total net profit'),
    'kpi_margin': ('هامش ربح المتجر', 'Store profit margin'),
    'kpi_drains': ('مستنزفات السيولة', 'Cash drains'),
    'matrix': ('مصفوفة الربحية', 'Profitability Matrix'),
    'simulator': ('محاكي التسعير', 'Pricing Simulator'),
    'advisor': ('مستشار Gemini', 'Gemini Advisor'),
    'stars': ('نجوم الربح', 'Profit Stars'), 'drains': ('مستنزفات السيولة', 'Cash Drains'),
    'opportunities': ('فرص غير مستغلة', 'Untapped Opportunities'), 'clearance': ('منتجات للتصفية', 'Clearance Candidates'),
    'chart': ('مصفوفة ربحية المنتجات', 'Product Profitability Matrix'),
    'revenue': ('صافي الإيرادات', 'Net revenue'), 'profit': ('صافي الربح', 'Net profit'),
    'margin': ('هامش الربح الصافي (%)', 'Net margin (%)'), 'orders': ('إجمالي الطلبات', 'Total orders'),
    'returns': ('نسبة المرتجعات (%)', 'Return rate (%)'), 'product': ('المنتج', 'Product'),
    'category': ('الفئة', 'Category'), 'avg_revenue': ('متوسط الإيرادات', 'Average revenue'),
    'avg_margin': ('متوسط هامش الربح', 'Average margin'), 'break_even': ('هامش التعادل', 'Break-even margin'),
    'all': ('الكل', 'All'), 'filter': ('فلترة حسب الفئة', 'Filter by category'),
    'assumptions': ('الافتراضات المحاسبية المطبقة:', 'Accounting assumptions applied:'),
    'order_id_generated': ('لم يتضمن الملف order_id؛ كل صف طلب مستقل.', 'No order_id supplied; each row is treated as a separate order.'),
    'multi_line_cost_scope_defaulted': ('استُخدمت نطاقات افتراضية لبعض تكاليف الطلبات متعددة البنود؛ راجع الحقول المتأثرة.', 'Default scopes were applied to some multi-line costs; review the affected fields.'),
    'returned_refund_assumed_full_net_sales': ('المرتجعات بلا مبلغ استرداد عوملت كاسترداد كامل لصافي البيع.', 'Missing return refunds are assumed to equal full net sales.'),
    'returned_refund_assumed_zero': ('المرتجعات بلا مبلغ استرداد عوملت دون استرداد.', 'Missing return refunds are assumed to be zero.'),
    'missing_recoverable_cogs_assumed_zero': ('COGS القابل للاسترداد غير المقدم عومل كصفر.', 'Missing recoverable COGS is treated as zero.'),
    'return_shipping_costs_unprovided': ('تكاليف شحن المرتجعات غير المقدمة مستبعدة.', 'Unprovided return shipping costs are excluded.'),
    'return_related_expenses_unprovided': ('المصروفات الأخرى للمرتجعات غير المقدمة مستبعدة.', 'Unprovided other return expenses are excluded.'),
    'other_operating_expenses_unprovided': ('المصروفات التشغيلية الأخرى غير المقدمة مستبعدة.', 'Unprovided other operating expenses are excluded.'),
    'unknown_assumption': ('تم تطبيق افتراض إضافي؛ راجع سياسة المحاسبة.', 'An additional assumption was applied; review the accounting policy.'),
    'fees': ('رسوم الطلبات غير الموزعة: {value:,.2f} {currency}. تُحسب ضمن ربح المتجر لا المنتجات.', 'Unallocated order fees: {value:,.2f} {currency}. Included in store profit, not product profit.'),
    'sim_product': ('المنتج المراد محاكاته', 'Product to simulate'),
    'price': ('نسبة تغيير السعر', 'Price change'), 'cap': ('تطبيق سقف للخصم', 'Apply a discount cap'),
    'discount': ('سقف الخصم الأقصى', 'Maximum discount'), 'reduction': ('تقليص معدل المرتجعات', 'Return-rate reduction'),
    'elasticity': ('معامل مرونة الطلب', 'Price elasticity'), 'actual': ('النتائج الفعلية', 'Actual results'),
    'projected': ('النتائج المتوقعة', 'Projected results'),
    'current': ('الإيرادات {revenue:,.2f} {currency} · الربح {profit:,.2f} {currency} · الهامش {margin:.2f}%', 'Revenue {revenue:,.2f} {currency} · Profit {profit:,.2f} {currency} · Margin {margin:.2f}%'),
    'sim_revenue': ('صافي الإيرادات المتوقع', 'Projected net revenue'), 'sim_profit': ('صافي الربح المتوقع', 'Projected net profit'),
    'sim_margin': ('هامش الربح المتوقع', 'Projected net margin'), 'points': ('{value:+.2f} نقطة مئوية', '{value:+.2f} percentage points'),
    'expected_returns': ('نسبة المرتجعات المتوقعة: {rate:.2f}%', 'Projected return rate: {rate:.2f}%'),
    'simulator_missing_completed_examples': ('لا يمكن تقدير خفض المرتجعات دون طلبات مكتملة للمقارنة.', 'Cannot project return-rate reduction without completed orders.'),
    'advisor_description': ('يحلل المستشار أسوأ خمسة منتجات ويقترح خطة إنقاذ وحزم بيع.', 'The advisor reviews the five least profitable products and suggests recovery plans and bundles.'),
    'privacy_notice': ('عند الموافقة ستُرسل بيانات المنتجات ومؤشرات الربحية والتكاليف اللازمة إلى Google Gemini. لا ترسل بيانات شخصية أو معلومات سرية غير ضرورية.', 'With consent, product and financial indicators needed for advice are sent to Google Gemini. Do not send unnecessary personal or confidential data.'),
    'consent': ('أوافق على إرسال بيانات التحليل إلى Google Gemini.', 'I consent to sending analysis data to Google Gemini.'),
    'consent_required': ('يجب الموافقة قبل استخدام المستشار.', 'Consent is required before using the advisor.'),
    'button': ('تحليل أسوأ 5 منتجات', 'Analyze the 5 least profitable products'),
    'spinner': ('جارٍ إعداد التوصيات...', 'Preparing recommendations...'),
    'ai_error_auth': ('مفتاح Gemini غير صالح أو لا يملك صلاحية الوصول.', 'The Gemini key is invalid or lacks access.'),
    'ai_error_rate_limit': ('تم تجاوز حد الطلبات. حاول لاحقاً.', 'Request limit reached. Try again later.'),
    'ai_error_timeout': ('انتهت مهلة الاتصال. حاول مجدداً.', 'Request timed out. Try again.'),
    'ai_error_connection': ('تعذر الاتصال بخدمة Gemini.', 'Could not connect to Gemini.'),
    'ai_error_service': ('خدمة Gemini تواجه مشكلة مؤقتة.', 'Gemini is temporarily unavailable.'),
    'ai_error_empty_response': ('لم تُرجع Gemini نصاً للتوصية.', 'Gemini returned no recommendation text.'),
    'ai_error_no_api_key': ('أدخل مفتاح Gemini API أو اضبط GEMINI_API_KEY.', 'Enter a Gemini API key or set GEMINI_API_KEY.'),
    'ai_error_unexpected': ('حدث خطأ غير متوقع أثناء إعداد التوصيات.', 'An unexpected error occurred preparing recommendations.'),
    'ai_error_bad_request': ('طلب غير صالح أُرسل إلى Gemini. تحقق من المفتاح وحاول مجدداً.', 'The request to Gemini was rejected. Check the key and try again.'),
    'ai_error_model_unavailable': ('نموذج Gemini غير متاح حالياً.', 'The Gemini model is currently unavailable.'),
    'missing_product': ('المنتج المحدد غير موجود في البيانات: {product}', 'The selected product is not in the data: {product}'),
    'refund_exceeds_net': ('مبلغ الاسترداد يتجاوز صافي قيمة البيع.', 'The refund amount exceeds net sales.'),
}
HEADERS = {
    'product_name': 'product', 'total_orders': 'orders', 'gross_sales': ('إجمالي المبيعات', 'Gross sales'),
    'discount_amount': ('الخصومات', 'Discounts'), 'refunded_revenue': ('الإيرادات المستردة', 'Refunded revenue'),
    'net_revenue': 'revenue', 'return_rate': 'returns', 'cogs_expense': ('مصروف تكلفة البضاعة', 'COGS expense'),
    'recoverable_cogs': ('COGS قابل للاسترداد', 'Recoverable COGS'), 'non_recoverable_cogs': ('COGS غير قابل للاسترداد', 'Non-recoverable COGS'),
    'original_shipping_expenses': ('تكاليف الشحن الأصلي', 'Original shipping expenses'), 'advertising_expenses': ('تكاليف الإعلان', 'Advertising expenses'),
    'return_shipping_expenses': ('تكاليف شحن المرتجعات', 'Return shipping expenses'), 'return_related_expenses': ('مصروفات أخرى للمرتجعات', 'Other return expenses'),
    'operating_expenses': ('المصروفات التشغيلية', 'Operating expenses'), 'total_costs': ('إجمالي التكاليف', 'Total costs'),
    'net_profit': 'profit', 'net_margin': 'margin', 'avg_effective_price': ('متوسط سعر البيع الفعلي', 'Average effective price'),
    'category': 'category', 'display_label': ('اسم المنتج للعرض', 'Display label'),
}
COLORS = {'stars': '#2E8B57', 'drains': '#D62728', 'opportunities': '#1F77B4', 'clearance': '#7F7F7F'}


SESSION_KEY_TTL_SECONDS = 2 * 60 * 60


def tr(key, lang='ar'):
    return TEXT.get(key, TEXT['unknown_assumption'])[0 if lang == 'ar' else 1]


def _forget_manual_key():
    """Remove any manually activated key and its expiry time from this session."""
    st.session_state.pop('gemini_active_api_key', None)
    st.session_state.pop('gemini_key_expires_at', None)


def activate_gemini_key(raw_key):
    """Verify a user-entered key with Gemini, then keep it for two hours.

    Returns the outcome: 'active', 'empty', or 'invalid'. A key is stored only after
    verification succeeds, and any earlier manual key is removed first.
    """
    _forget_manual_key()
    st.session_state['gemini_key_check_error'] = None
    entered_key = (raw_key or '').strip()

    if not entered_key:
        st.session_state['gemini_key_status'] = 'empty'
        return 'empty'

    # From here on the user has chosen a manual key, so the environment key is not used automatically.
    st.session_state['gemini_manual_key_used'] = True

    try:
        validate_api_key(entered_key)
    except GeminiServiceError as exc:
        st.session_state['gemini_key_status'] = 'invalid'
        st.session_state['gemini_key_check_error'] = exc.code
        return 'invalid'
    except Exception:
        st.session_state['gemini_key_status'] = 'invalid'
        st.session_state['gemini_key_check_error'] = 'unexpected'
        return 'invalid'

    st.session_state['gemini_active_api_key'] = entered_key
    st.session_state['gemini_key_expires_at'] = time.time() + SESSION_KEY_TTL_SECONDS
    st.session_state['gemini_key_status'] = 'active'
    return 'active'


def clear_gemini_key():
    """Remove the manual key, its expiry time, and any unsubmitted text from this session."""
    _forget_manual_key()
    st.session_state['gemini_key_input'] = ''
    st.session_state['gemini_key_check_error'] = None
    st.session_state['gemini_key_status'] = 'cleared'


def get_active_gemini_key():
    """Return a valid manual session key, or the environment key if no manual key was ever submitted."""
    status = st.session_state.get('gemini_key_status')
    expires_at = st.session_state.get('gemini_key_expires_at')

    if status == 'active' and expires_at is not None:
        if time.time() >= expires_at:
            _forget_manual_key()
            st.session_state['gemini_key_status'] = 'expired'
            return None
        return st.session_state.get('gemini_active_api_key')

    # Once a manual key was submitted in this session, never fall back to GEMINI_API_KEY
    # automatically. Re-activation is required.
    if st.session_state.get('gemini_manual_key_used') or status in ('expired', 'cleared'):
        return None

    # Preserve support for deployments configured with GEMINI_API_KEY.
    return resolve_api_key(None)


def load_default_data(file_path, file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8-sig')


def load_uploaded_data(file_bytes, file_extension):
    if file_extension == 'csv':
        return pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8-sig')
    if file_extension in {'xlsx', 'xls'}:
        return pd.read_excel(io.BytesIO(file_bytes))
    raise ValueError('unsupported_format')


def validate_order_data(df, lang='ar'):
    try:
        return validate_financial_order_data(df)
    except FinanceValidationError as exc:
        message = tr(exc.code, lang) if exc.code in TEXT else str(exc)
        if exc.values:
            try:
                message = message.format(**exc.values)
            except KeyError:
                message = str(exc)
        raise ValueError(message) from exc


def classify_and_plot_matrix(df_summary, lang='ar', currency='SAR'):
    df = df_summary.copy()
    rev_threshold = df['net_revenue'].mean()
    margin_threshold = df['net_margin'].mean()
    high_revenue = df['net_revenue'] >= rev_threshold
    high_margin = df['net_margin'] >= margin_threshold
    labels = {key: tr(key, lang) for key in COLORS}
    df['category'] = np.select(
        [high_revenue & high_margin, high_revenue & ~high_margin, ~high_revenue & high_margin, ~high_revenue & ~high_margin],
        [labels['stars'], labels['drains'], labels['opportunities'], labels['clearance']], default='')
    extreme = df['net_profit'].nlargest(2).index.union(df['net_profit'].nsmallest(2).index)
    df['display_label'] = df['product_name'].where(df.index.isin(extreme), '')
    fig = px.scatter(df, x='net_revenue', y='net_margin', size='total_orders', color='category', text='display_label',
        hover_name='product_name', color_discrete_map={labels[k]: v for k, v in COLORS.items()},
        hover_data={'net_profit': ':.2f', 'return_rate': ':.2f', 'total_orders': True, 'display_label': False},
        labels={'net_revenue': f"{tr('revenue', lang)} ({currency})", 'net_margin': tr('margin', lang),
                'total_orders': tr('orders', lang), 'category': tr('category', lang), 'product_name': tr('product', lang),
                'net_profit': f"{tr('profit', lang)} ({currency})", 'return_rate': tr('returns', lang)},
        title=tr('chart', lang), height=600, size_max=55)
    fig.update_traces(textposition='top center', textfont=dict(size=11))
    fig.add_vline(x=rev_threshold, line_dash='dash', line_color='#555555', annotation_text=tr('avg_revenue', lang))
    fig.add_hline(y=margin_threshold, line_dash='dash', line_color='#555555', annotation_text=tr('avg_margin', lang))
    if (df['net_margin'] < 0).any():
        fig.add_hline(y=0, line_dash='dot', line_color='#222222', annotation_text=tr('break_even', lang))
    for col, update in [('net_revenue', fig.update_xaxes), ('net_margin', fig.update_yaxes)]:
        lo, hi = df[col].min(), df[col].max()
        pad = (hi - lo) * 0.15 or max(abs(lo), 1) * 0.15
        update(range=[lo - pad, hi + pad])
    fig.update_layout(template='plotly_white', font={'family': 'Arial', 'size': 13},
        legend_title_text=tr('category', lang), legend={'orientation': 'h', 'y': 1.12}, margin={'t': 120})
    return df, fig


initial_lang = st.session_state.get('language', 'ar')
st.set_page_config(page_title=tr('title', initial_lang), page_icon='📊', layout='wide')
with st.sidebar:
    lang = st.radio(tr('language', initial_lang), ['ar', 'en'], format_func=lambda x: 'العربية' if x == 'ar' else 'English', horizontal=True, key='language')
t = lambda key: tr(key, lang)
direction = 'rtl' if lang == 'ar' else 'ltr'
alignment = 'right' if lang == 'ar' else 'left'
st.markdown(f'''<style>
.stApp, [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stDataFrame"], [data-testid="stMetric"] {{ direction: {direction}; text-align: {alignment}; }}
[data-testid="stMetricValue"] {{ direction: ltr; text-align: {alignment}; font-size: clamp(0.95rem, 1.4vw, 1.35rem); }}
[data-testid="stTextInput"] input {{ direction: {direction}; text-align: {alignment}; }}
[data-testid="stPlotlyChart"], .js-plotly-plot {{ direction: ltr; text-align: left; }}
</style>''', unsafe_allow_html=True)
with st.sidebar:
    st.header(t('sidebar'))
    currency = st.selectbox(t('currency'), ['SAR', 'USD', 'AED', 'KWD', 'QAR', 'BHD', 'OMR', 'JOD', 'EGP', 'ILS', 'EUR', 'GBP'], help=t('currency_help'), key='data_currency')
    uploaded_file = st.file_uploader(t('upload'), type=['csv', 'xlsx', 'xls'], help=t('upload_help'))
    uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    default_file = Path(__file__).resolve().with_name('store_orders.csv')
    if uploaded_file is not None:
        signature = (uploaded_file.name, hashlib.sha256(uploaded_bytes).hexdigest(), currency)
    else:
        default_bytes = default_file.read_bytes() if default_file.exists() else None
        signature = ('default', hashlib.sha256(default_bytes).hexdigest() if default_bytes is not None else 'missing', currency)
    if st.session_state.get('gemini_file_signature') != signature:
        st.session_state['gemini_privacy_consent'] = False
        st.session_state['gemini_file_signature'] = signature
    optional_columns = ('refund_amount', 'recoverable_cogs', 'return_shipping_cost', 'return_related_expenses', 'operating_expenses',
        'shipping_refund_amount', 'shipping_cost_scope', 'ad_cost_scope', 'return_shipping_cost_scope', 'return_related_expenses_scope', 'operating_expenses_scope')
    template = pd.DataFrame(columns=('order_id', *REQUIRED_COLUMNS, *optional_columns)).to_csv(index=False).encode('utf-8-sig')
    st.download_button(t('template'), data=template, file_name='store_orders_template.csv', mime='text/csv')

    if st.session_state.pop('gemini_key_clear_pending', False):
        st.session_state['gemini_key_input'] = ''
    st.text_input(t('api_key'), type='password', key='gemini_key_input', help=t('api_key'))
    key_col1, key_col2 = st.columns(2)
    with key_col1:
        add_clicked = st.button(t('add_api_key'), width='stretch')
    with key_col2:
        st.button(t('clear_api_key'), on_click=clear_gemini_key, width='stretch')

    if add_clicked:
        with st.spinner(t('key_checking')):
            outcome = activate_gemini_key(st.session_state.get('gemini_key_input', ''))
        # The typed key is cleared after every verification attempt, whether it succeeded or failed.
        st.session_state['gemini_key_clear_pending'] = True
        if outcome == 'active':
            st.session_state['gemini_key_flash'] = 'verified'
        st.rerun()

    flash = st.session_state.pop('gemini_key_flash', None)
    key_status = st.session_state.get('gemini_key_status', 'not_added')
    if key_status == 'active':
        expires_at = st.session_state.get('gemini_key_expires_at')
        if expires_at is not None:
            remaining_seconds = max(0, int(math.ceil(expires_at - time.time())))
            if remaining_seconds <= 0:
                get_active_gemini_key()
                key_status = st.session_state.get('gemini_key_status', 'expired')
            else:
                hours, remainder = divmod(remaining_seconds, 3600)
                minutes = math.ceil(remainder / 60)
                if minutes == 60:
                    hours += 1
                    minutes = 0
                time_left = f'{hours} ساعة و{minutes} دقيقة' if lang == 'ar' else f'{hours}h {minutes}m'
                st.success(t('key_verified') if flash == 'verified' else t('key_active').format(time_left=time_left))
    if key_status == 'expired':
        st.warning(t('key_expired'))
    elif key_status == 'invalid':
        error_code = st.session_state.get('gemini_key_check_error') or 'unexpected'
        error_key = f'ai_error_{error_code}'
        st.error(t(error_key) if error_key in TEXT else t('ai_error_unexpected'))
    elif key_status == 'not_added':
        st.caption(t('key_not_added'))
    elif key_status == 'cleared':
        st.caption(t('key_cleared'))
    elif key_status == 'empty':
        st.warning(t('key_empty'))

st.title(t('title'))
st.subheader(t('subtitle'))
try:
    if uploaded_file is not None:
        orders = load_uploaded_data(uploaded_bytes, Path(uploaded_file.name).suffix.lower().lstrip('.'))
        source = uploaded_file.name
    else:
        if default_bytes is None:
            st.error(t('no_default_data'))
            st.stop()
        orders = load_default_data(str(default_file), default_bytes)
        source = default_file.name
    orders = validate_order_data(orders, lang)
except (OSError, ValueError, ImportError, zipfile.BadZipFile, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
    st.error(f"{t('load_error')}: {exc}")
    st.stop()
except Exception:
    # Unexpected parser failures get a fixed message, so raw internals are never shown.
    st.error(f"{t('load_error')}: {t('invalid_file')}")
    st.stop()

df_summary = analyze_product_profitability(orders)
df_classified, fig = classify_and_plot_matrix(df_summary, lang, currency)
st.caption(t('source').format(source=source, count=orders['order_id'].nunique(), rows=len(orders)))
assumption_codes = accounting_assumption_codes(orders, DEFAULT_ACCOUNTING_POLICY)
if assumption_codes:
    lines = []
    for code in assumption_codes:
        message = t(code)
        if code == 'multi_line_cost_scope_defaulted':
            fields = ', '.join(f'`{field}`' for field in orders.attrs.get('defaulted_multi_line_cost_scope_fields', ()))
            if fields:
                message += f' ({fields})'
        lines.append(f'- {message}')
    st.warning(t('assumptions') + '\n\n' + '\n'.join(lines))
store_summary = calculate_store_profitability(orders)
cols = st.columns(4)
cols[0].metric(t('kpi_revenue'), f"{store_summary['net_revenue']:,.2f} {currency}")
cols[1].metric(t('kpi_profit'), f"{store_summary['net_profit']:,.2f} {currency}")
cols[2].metric(t('kpi_margin'), f"{store_summary['profit_margin']:.2f}%")
cols[3].metric(t('kpi_drains'), int(df_classified['category'].eq(t('drains')).sum()))
if store_summary['unallocated_order_fees'] != 0:
    st.caption(t('fees').format(value=store_summary['unallocated_order_fees'], currency=currency))
matrix_tab, simulator_tab, advisor_tab = st.tabs([t('matrix'), t('simulator'), t('advisor')])
with matrix_tab:
    st.plotly_chart(fig, width='stretch')
    selected_category = st.selectbox(t('filter'), [t('all')] + sorted(df_classified['category'].unique().tolist()))
    visible = df_classified if selected_category == t('all') else df_classified.loc[df_classified['category'] == selected_category]
    columns = [c for c in HEADERS if c in visible.columns]
    names = {c: t(v) if isinstance(v, str) else v[0 if lang == 'ar' else 1] for c, v in HEADERS.items()}
    table = visible[columns].rename(columns=names)
    formats = {names[c]: '{:,.2f}' for c in columns if pd.api.types.is_numeric_dtype(visible[c])}
    formats[names['total_orders']] = '{:,.0f}'
    st.dataframe(table.style.format(formats), width='stretch', hide_index=True)
with simulator_tab:
    products = [t('all')] + df_summary['product_name'].tolist()
    selected_product = st.selectbox(t('sim_product'), products, index=1)
    price_change = st.slider(t('price'), -20, 30, 0, 1, format='%d%%')
    cap = st.checkbox(t('cap'), value=False)
    discount = st.slider(t('discount'), 0, 35, 10, 1, format='%d%%', disabled=not cap)
    reduction = st.slider(t('reduction'), 0, 25, 0, 1, format='%d%%')
    elasticity = st.slider(t('elasticity'), -2.5, -0.5, -1.2, 0.1, format='%.1f')
    try:
        simulation = simulate_pricing_impact(orders, selected_product, price_change_pct=price_change,
            new_max_discount_pct=discount if cap else None, return_reduction_pct=reduction,
            price_elasticity=elasticity, all_products_label=t('all'), lang=lang)
    except FinanceValidationError as exc:
        message = t(exc.code) if exc.code in TEXT else str(exc)
        if exc.values:
            message = message.format(**exc.values)
        st.warning(message)
    else:
        actual, projected = simulation['actual'], simulation['projected']
        st.caption(t('actual'))
        st.caption(t('current').format(**{k: actual[k] for k in ('revenue', 'profit', 'margin')}, currency=currency))
        st.caption(t('projected'))
        cols = st.columns(3)
        cols[0].metric(t('sim_revenue'), f"{projected['revenue']:,.2f} {currency}", delta=f"{projected['revenue'] - actual['revenue']:+,.2f} {currency}")
        cols[1].metric(t('sim_profit'), f"{projected['profit']:,.2f} {currency}", delta=f"{simulation['profit_diff']:+,.2f} {currency}")
        cols[2].metric(t('sim_margin'), f"{projected['margin']:.2f}%", delta=t('points').format(value=projected['margin'] - actual['margin']))
        st.caption(t('expected_returns').format(rate=projected['return_rate']))
with advisor_tab:
    st.markdown(t('advisor_description'))
    st.warning(t('privacy_notice'))
    consent = st.checkbox(t('consent'), key='gemini_privacy_consent')
    if st.button(t('button')):
        if not consent:
            st.warning(t('consent_required'))
        else:
            key = get_active_gemini_key()
            if not key:
                if st.session_state.get('gemini_key_status') == 'expired':
                    st.warning(t('key_expired'))
                else:
                    st.warning(t('ai_error_no_api_key'))
            else:
                try:
                    with st.spinner(t('spinner')):
                        advice = get_ai_pricing_advice(
                            df_classified, api_key=key, orders_df=orders, lang=lang,
                            store_context={'unallocated_order_fees': store_summary['unallocated_order_fees'], 'currency': currency},
                        )
                    st.markdown(advice)
                except GeminiServiceError as exc:
                    error_key = f'ai_error_{exc.code}'
                    st.error(t(error_key) if error_key in TEXT else t('ai_error_unexpected'))
                except Exception:
                    st.error(t('ai_error_unexpected'))

# Session keys live only in Streamlit's server-side session state. They are not written
# to project files, caches, or logs. Expiry is enforced on the next app rerun/interaction.
