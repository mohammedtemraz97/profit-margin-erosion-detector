import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError

from marginpilot.finance import (
    DEFAULT_ACCOUNTING_POLICY,
    FinanceValidationError,
    REQUIRED_COLUMNS,
    accounting_assumption_codes,
    analyze_product_profitability,
    calculate_store_profitability,
    simulate_pricing_impact,
    validate_order_data as validate_financial_order_data,
)


TRANSLATIONS = {
    "ar": {
        "page_title": "كاشف تآكل الهوامش",
        "title": "كاشف تآكل الهوامش",
        "subtitle": "محاكي مرونة الأسعار | Profit & Margin Erosion Detector",
        "language": "اللغة / Language",
        "lang_ar": "العربية",
        "lang_en": "English",
        "sidebar_title": "إعدادات البيانات",
        "file_upload": "ارفع ملف الطلبات",
        "file_upload_help": "يجب أن يحتوي الملف على أعمدة الطلبات المطلوبة. الأعمدة المحاسبية الإضافية اختيارية.",
        "download_template": "تحميل قالب الطلبات CSV",
        "api_key": "مفتاح Gemini API",
        "unsupported_format": "صيغة الملف غير مدعومة. ارفع ملف CSV أو Excel.",
        "invalid_file": "تعذر قراءة جدول الطلبات.",
        "missing_columns": "الأعمدة المطلوبة غير موجودة: {columns}",
        "empty_file": "الملف لا يحتوي على طلبات.",
        "missing_values": "توجد قيم فارغة في معرف الطلب أو المنتج أو الحالة.",
        "invalid_numeric": "توجد قيم رقمية فارغة أو غير صالحة في بيانات الطلبات.",
        "invalid_financial": "توجد قيمة مالية غير صالحة في الحقل: {field}.",
        "invalid_recoverable_cogs": "يجب أن تكون قيمة COGS القابلة للاسترداد بين صفر وإجمالي COGS للمرتجع فقط.",
        "missing_refund_amount": "يلزم إدخال مبلغ الاسترداد للمرتجعات وفق سياسة المحاسبة الحالية.",
        "invalid_cost_scope": "قيمة نطاق التكلفة غير صالحة في الحقل: {field}. القيم المسموحة: line أو order.",
        "mixed_cost_scope": "يجب أن يكون نطاق التكلفة {field} متطابقاً لجميع بنود الطلب الواحد.",
        "order_cost_inconsistent": "قيمة التكلفة على مستوى الطلب {field} مختلفة بين بنود الطلب نفسه.",
        "shipping_refund_exceeds_cost": "استرداد الشحن يتجاوز مصروف الشحن الأصلي.",
        "order_return_cost_without_return": "تكلفة {field} على مستوى الطلب تتطلب بنداً مرتجعاً في الطلب نفسه.",
        "unknown_status": "حالات الطلب غير معروفة: {statuses}",
        "no_default_data": "لم يتم رفع ملف، ولم يُعثر على store_orders.csv بجانب app.py.",
        "load_error": "تعذر تحميل بيانات الطلبات",
        "missing_product": "لا توجد طلبات للمنتج: {product}",
        "not_available": "غير متاح",
        "source_caption": "مصدر البيانات: {source} · عدد الطلبات: {count:,}",
        "currency": "ريال",
        "kpi_revenue": "إجمالي صافي الإيرادات",
        "kpi_profit": "إجمالي صافي الربح",
        "kpi_margin": "متوسط هامش الربح",
        "kpi_drains": "مستنزفات السيولة 🩸",
        "tabs": [
            "📊 مصفوفة الربحية وتصنيف المنتجات",
            "🎛️ محاكي التسعير (What-If Simulator)",
            "🤖 مستشار التسعير الذكي (Gemini AI)",
        ],
        "categories": {
            "stars": "نجوم الربح 🌟",
            "drains": "مستنزفات السيولة 🩸",
            "opportunities": "فرص غير مستغلة 💎",
            "clearance": "منتجات للتصفية ⚠️",
        },
        "chart_title": "مصفوفة ربحية المنتجات",
        "chart_revenue": "صافي الإيرادات (ريال)",
        "chart_margin": "هامش الربح الصافي (%)",
        "chart_orders": "إجمالي الطلبات",
        "chart_category": "فئة المنتج",
        "chart_product": "المنتج",
        "chart_profit": "صافي الربح (ريال)",
        "chart_returns": "نسبة المرتجعات (%)",
        "average_revenue": "متوسط الإيرادات",
        "average_margin": "متوسط هامش الربح",
        "break_even": "هامش التعادل (0%)",
        "all": "الكل",
        "filter_category": "فلترة حسب الفئة",
        "table_headers": {
            "product_name": "اسم المنتج",
            "total_orders": "إجمالي الطلبات",
            "gross_sales": "إجمالي المبيعات",
            "gross_revenue": "إجمالي الإيرادات قبل الخصومات والاستردادات",
            "discount_amount": "الخصومات",
            "refunded_revenue": "الإيرادات المستردة",
            "net_revenue": "صافي الإيرادات",
            "return_rate": "نسبة المرتجعات (%)",
            "cogs_expense": "مصروف تكلفة البضاعة (COGS)",
            "recoverable_cogs": "COGS قابل للاسترداد",
            "non_recoverable_cogs": "COGS غير قابل للاسترداد",
            "original_shipping_expenses": "تكاليف الشحن الأصلي",
            "advertising_expenses": "تكاليف الإعلان",
            "return_shipping_expenses": "تكاليف شحن المرتجعات",
            "return_related_expenses": "مصروفات أخرى للمرتجعات",
            "other_operating_expenses": "مصروفات تشغيلية أخرى",
            "operating_expenses": "المصروفات التشغيلية",
            "total_costs": "إجمالي التكاليف",
            "net_profit": "صافي الربح",
            "net_margin": "هامش الربح الصافي (%)",
            "avg_effective_price": "متوسط سعر البيع الفعلي",
            "category": "الفئة",
            "display_label": "اسم المنتج للعرض",
        },
        "accounting_assumptions_title": "تنبيه محاسبي: الافتراضات المطبقة على البيانات:",
        "accounting_assumption_messages": {
        "order_id_generated": (
            "لا يوجد عمود order_id؛ عُومل كل صف كطلب مستقل (بيانات قديمة أحادية البند)."
        ),
        "multi_line_cost_scope_defaulted": (
            "الطلبات متعددة البنود استخدمت نطاقات التكلفة الافتراضية (الشحن على مستوى الطلب، والإعلان على مستوى البند) ما لم تُحدد أعمدة *_scope."
        ),
            "returned_refund_assumed_full_net_sales": (
                "المرتجعات بلا مبلغ استرداد عوملت كاسترداد كامل لصافي قيمة البيع."
            ),
            "returned_refund_assumed_zero": (
                "المرتجعات بلا مبلغ استرداد عوملت دون استرداد لقيمة البضاعة."
            ),
            "missing_recoverable_cogs_assumed_zero": (
                "COGS القابل للاسترداد غير المقدم عومل كصفر، ولذلك عومل COGS "
                "المرتجع كمصروف غير قابل للاسترداد."
            ),
            "return_shipping_costs_unprovided": (
                "تكاليف شحن المرتجعات غير المقدمة مستبعدة ولم تُقدّر."
            ),
            "return_related_expenses_unprovided": (
                "المصروفات الأخرى المتعلقة بالمرتجعات غير المقدمة مستبعدة ولم تُقدّر."
            ),
            "other_operating_expenses_unprovided": (
                "المصروفات التشغيلية الأخرى غير المقدمة مستبعدة ولم تُقدّر."
            ),
        },
        "simulator_missing_completed_examples": (
            "لا يمكن تقدير أثر خفض المرتجعات لأن البيانات لا تتضمن طلبات مكتملة "
            "للمقارنة."
        ),
        "actual_values": "النتائج الفعلية",
        "projected_values": "النتائج المتوقعة",
        "order_summary": "الطلبات: {orders:,} · البنود: {lines:,.0f} · مرتجعات الطلبات (كاملة): {order_rate:.2f}% · مرتجعات البنود: {line_rate:.2f}%",
        "unallocated_fees_note": "رسوم الطلبات غير الموزعة: {value:,.2f} {currency}. تُحسب ضمن ربح المتجر ولا تظهر في أرباح المنتجات.",
        "sim_product": "المنتج المراد محاكاته",
        "slider_price": "نسبة تغيير السعر",
        "apply_discount_cap": "تطبيق سقف أقصى للخصم",
        "slider_discount": "سقف الخصم الأقصى المسموح به",
        "slider_returns": "نسبة تقليص المرتجعات",
        "slider_elasticity": "معامل مرونة الطلب",
        "current_values": (
            "القيم الحالية: الإيرادات {revenue:,.2f} {currency} · "
            "الربح {profit:,.2f} {currency} · الهامش {margin:.2f}%"
        ),
        "sim_revenue": "صافي الإيرادات المتوقع",
        "sim_profit": "صافي الربح المتوقع",
        "sim_margin": "هامش الربح المتوقع",
        "delta_currency": "{value:+,.2f} {currency}",
        "delta_points": "{value:+.2f} نقطة مئوية",
        "expected_returns": "نسبة المرتجعات المتوقعة: {rate:.2f}%",
        "advisor_description": (
            "يحلل المستشار أسوأ خمسة منتجات، ويقترح خطة إنقاذ وحزم بيع "
            "بالاستناد إلى بيانات الطلبات."
        ),
        "advisor_button": "تحليل أسوأ 5 منتجات واقتراح خطة إنقاذ وحزم بيع",
        "no_api_key": (
            "أدخل مفتاح Gemini API في الشريط الجانبي أو اضبط "
            "متغير البيئة GEMINI_API_KEY."
        ),
        "no_api_key_result": (
            "⚠️ لم يتم العثور على مفتاح Gemini API. "
            "أدخله في الشريط الجانبي أو اضبط GEMINI_API_KEY."
        ),
        "ai_spinner": "جارٍ تحليل المنتجات وإعداد التوصيات...",
        "empty_ai_response": "لم يُرجع Gemini نصاً للتوصية.",
        "ai_error": "تعذر الحصول على توصية من Gemini: {error}",
        "completed_status": "مكتمل",
        "returned_status": "مرتجع",
    },
    "en": {
        "page_title": "Profit & Margin Erosion Detector",
        "title": "Profit & Margin Erosion Detector",
        "subtitle": "Pricing Elasticity Simulator",
        "language": "Language / اللغة",
        "lang_ar": "العربية",
        "lang_en": "English",
        "sidebar_title": "Data settings",
        "file_upload": "Upload orders file",
        "file_upload_help": "The file must include required order columns. Additional accounting columns are optional.",
        "download_template": "Download CSV template",
        "api_key": "Gemini API key",
        "unsupported_format": "Unsupported file format. Upload a CSV or Excel file.",
        "invalid_file": "Could not read the order table.",
        "missing_columns": "Missing required columns: {columns}",
        "empty_file": "The file contains no orders.",
        "missing_values": "Order ID, product name, and status cannot be empty.",
        "invalid_numeric": "Order data contains empty or invalid numeric values.",
        "invalid_financial": "Invalid financial value in field: {field}.",
        "invalid_recoverable_cogs": "Recoverable COGS must be between zero and total COGS, and applies only to returned rows.",
        "missing_refund_amount": "A refund amount is required for returned rows under the current accounting policy.",
        "invalid_cost_scope": "Invalid cost scope in field: {field}. Allowed values: line or order.",
        "mixed_cost_scope": "The {field} cost scope must be the same for all lines of an order.",
        "order_cost_inconsistent": "Order-level {field} has different values across lines of the same order.",
        "shipping_refund_exceeds_cost": "A shipping refund cannot exceed the original shipping cost.",
        "order_return_cost_without_return": "Order-level {field} requires a returned line in the same order.",
        "unknown_status": "Unrecognized order statuses: {statuses}",
        "no_default_data": "No file was uploaded and store_orders.csv was not found beside app.py.",
        "load_error": "Could not load order data",
        "missing_product": "No orders found for product: {product}",
        "not_available": "Not available",
        "source_caption": "Data source: {source} · Orders: {count:,}",
        "currency": "SAR",
        "kpi_revenue": "Total net revenue",
        "kpi_profit": "Total net profit",
        "kpi_margin": "Average net margin",
        "kpi_drains": "Cash drains 🩸",
        "tabs": [
            "📊 Profitability Matrix",
            "🎛️ Pricing Simulator (What-If)",
            "🤖 AI Pricing Advisor (Gemini)",
        ],
        "categories": {
            "stars": "Profit Stars 🌟",
            "drains": "Cash Drains 🩸",
            "opportunities": "Untapped Opportunities 💎",
            "clearance": "Clearance Candidates ⚠️",
        },
        "chart_title": "Product Profitability Matrix",
        "chart_revenue": "Net revenue (SAR)",
        "chart_margin": "Net profit margin (%)",
        "chart_orders": "Total orders",
        "chart_category": "Product category",
        "chart_product": "Product",
        "chart_profit": "Net profit (SAR)",
        "chart_returns": "Return rate (%)",
        "average_revenue": "Average revenue",
        "average_margin": "Average net margin",
        "break_even": "Break-even margin (0%)",
        "all": "All",
        "filter_category": "Filter by category",
        "table_headers": {
            "product_name": "Product name",
            "total_orders": "Total orders",
            "gross_sales": "Gross sales",
            "gross_revenue": "Gross revenue before discounts/refunds",
            "discount_amount": "Discounts",
            "refunded_revenue": "Refunded revenue",
            "net_revenue": "Net revenue",
            "return_rate": "Return rate (%)",
            "cogs_expense": "COGS expense",
            "recoverable_cogs": "Recoverable COGS",
            "non_recoverable_cogs": "Non-recoverable COGS",
            "original_shipping_expenses": "Original shipping expenses",
            "advertising_expenses": "Advertising expenses",
            "return_shipping_expenses": "Return shipping expenses",
            "return_related_expenses": "Other return expenses",
            "other_operating_expenses": "Other operating expenses",
            "operating_expenses": "Operating expenses",
            "total_costs": "Total costs",
            "net_profit": "Net profit",
            "net_margin": "Net margin (%)",
            "avg_effective_price": "Average effective price",
            "category": "Category",
            "display_label": "Display label",
        },
        "accounting_assumptions_title": (
            "Accounting assumptions applied to this data:"
        ),
        "accounting_assumption_messages": {
        "order_id_generated": (
            "order_id is absent; each row is treated as its own order (legacy single-line data)."
        ),
        "multi_line_cost_scope_defaulted": (
            "Multi-line orders used default cost scopes (shipping at order level, advertising at line level) unless *_scope columns are provided."
        ),
            "returned_refund_assumed_full_net_sales": (
                "Returned rows without refund_amount are assumed fully "
                "refunded at net sales."
            ),
            "returned_refund_assumed_zero": (
                "Returned rows without refund_amount are assumed to have no "
                "merchandise refund."
            ),
            "missing_recoverable_cogs_assumed_zero": (
                "Missing recoverable_cogs is treated as zero, so returned "
                "COGS is expensed as non-recoverable."
            ),
            "return_shipping_costs_unprovided": (
                "Unprovided return shipping costs are excluded and not estimated."
            ),
            "return_related_expenses_unprovided": (
                "Unprovided other return-related expenses are excluded and "
                "not estimated."
            ),
            "other_operating_expenses_unprovided": (
                "Unprovided other operating expenses are excluded and not "
                "estimated."
            ),
        },
        "simulator_missing_completed_examples": (
            "A return-rate reduction cannot be projected because this data "
            "contains no completed orders for comparison."
        ),
        "actual_values": "Actual results",
        "projected_values": "Projected results",
        "order_summary": "Orders: {orders:,} · Line items: {lines:,.0f} · Fully returned orders: {order_rate:.2f}% · Line return rate: {line_rate:.2f}%",
        "unallocated_fees_note": "Unallocated order fees: {value:,.2f} {currency}. Included in store profit, not in product profit.",
        "sim_product": "Product to simulate",
        "slider_price": "Price change",
        "apply_discount_cap": "Apply a maximum discount cap",
        "slider_discount": "Maximum allowed discount",
        "slider_returns": "Return-rate reduction",
        "slider_elasticity": "Price elasticity",
        "current_values": (
            "Current values: Revenue {revenue:,.2f} {currency} · "
            "Profit {profit:,.2f} {currency} · Margin {margin:.2f}%"
        ),
        "sim_revenue": "Projected net revenue",
        "sim_profit": "Projected net profit",
        "sim_margin": "Projected net margin",
        "delta_currency": "{value:+,.2f} {currency}",
        "delta_points": "{value:+.2f} percentage points",
        "expected_returns": "Projected return rate: {rate:.2f}%",
        "advisor_description": (
            "The advisor reviews the five least profitable products and "
            "suggests a recovery plan and bundles based on order data."
        ),
        "advisor_button": "Analyze the 5 least profitable products and suggest a recovery plan",
        "no_api_key": "Enter a Gemini API key in the sidebar or set GEMINI_API_KEY.",
        "no_api_key_result": (
            "⚠️ Gemini API key not found. Enter it in the sidebar "
            "or set GEMINI_API_KEY."
        ),
        "ai_spinner": "Analyzing products and preparing recommendations...",
        "empty_ai_response": "Gemini returned no recommendation text.",
        "ai_error": "Could not get a recommendation from Gemini: {error}",
        "completed_status": "Completed",
        "returned_status": "Returned",
    },
}

CATEGORY_COLORS = {
    "stars": "#2E8B57",
    "drains": "#D62728",
    "opportunities": "#1F77B4",
    "clearance": "#7F7F7F",
}

initial_lang = st.session_state.get("language", "ar")
st.set_page_config(
    page_title=TRANSLATIONS[initial_lang]["page_title"],
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_default_data(file_path):
    return pd.read_csv(file_path, encoding="utf-8-sig")


@st.cache_data
def load_uploaded_data(file_bytes, file_extension, lang="ar"):
    translations = TRANSLATIONS[lang]
    if file_extension == "csv":
        return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    if file_extension in {"xlsx", "xls"}:
        return pd.read_excel(io.BytesIO(file_bytes))
    raise ValueError(translations["unsupported_format"])


def validate_order_data(df, lang="ar"):
    try:
        return validate_financial_order_data(df)
    except FinanceValidationError as exc:
        translations = TRANSLATIONS[lang]
        message = translations.get(exc.code, str(exc))
        if exc.values:
            try:
                message = message.format(**exc.values)
            except KeyError:
                message = str(exc)
        raise ValueError(message) from exc


def classify_and_plot_matrix(df_summary, lang="ar"):
    translations = TRANSLATIONS[lang]
    category_labels = translations["categories"]
    rev_threshold = df_summary["net_revenue"].mean()
    margin_threshold = df_summary["net_margin"].mean()
    high_revenue = df_summary["net_revenue"] >= rev_threshold
    high_margin = df_summary["net_margin"] >= margin_threshold
    conditions = [
        high_revenue & high_margin,
        high_revenue & ~high_margin,
        ~high_revenue & high_margin,
        ~high_revenue & ~high_margin,
    ]
    categories = [
        category_labels["stars"],
        category_labels["drains"],
        category_labels["opportunities"],
        category_labels["clearance"],
    ]
    category_colors = {
        category_labels[key]: color for key, color in CATEGORY_COLORS.items()
    }

    df_classified = df_summary.copy()
    df_classified["category"] = np.select(conditions, categories, default="")
    extreme_indices = df_classified["net_profit"].nlargest(2).index.union(
        df_classified["net_profit"].nsmallest(2).index
    )
    df_classified["display_label"] = df_classified["product_name"].where(
        df_classified.index.isin(extreme_indices), ""
    )

    fig = px.scatter(
        df_classified,
        x="net_revenue",
        y="net_margin",
        size="total_orders",
        color="category",
        text="display_label",
        hover_name="product_name",
        color_discrete_map=category_colors,
        hover_data={
            "net_profit": ":.2f",
            "return_rate": ":.2f",
            "total_orders": True,
            "display_label": False,
        },
        labels={
            "net_revenue": translations["chart_revenue"],
            "net_margin": translations["chart_margin"],
            "total_orders": translations["chart_orders"],
            "category": translations["chart_category"],
            "product_name": translations["chart_product"],
            "net_profit": translations["chart_profit"],
            "return_rate": translations["chart_returns"],
        },
        title=translations["chart_title"],
        width=950,
        height=600,
        size_max=55,
    )
    fig.update_traces(textposition="top center", textfont=dict(size=11))
    fig.add_vline(
        x=rev_threshold,
        line_dash="dash",
        line_color="#555555",
        annotation_text=translations["average_revenue"],
    )
    fig.add_hline(
        y=margin_threshold,
        line_dash="dash",
        line_color="#555555",
        annotation_text=translations["average_margin"],
    )
    if (df_classified["net_margin"] < 0).any():
        fig.add_hline(
            y=0,
            line_dash="dot",
            line_color="#222222",
            annotation_text=translations["break_even"],
        )

    x_min, x_max = df_classified["net_revenue"].min(), df_classified["net_revenue"].max()
    y_min, y_max = df_classified["net_margin"].min(), df_classified["net_margin"].max()
    x_padding = (x_max - x_min) * 0.15 or max(abs(x_min), 1) * 0.15
    y_padding = (y_max - y_min) * 0.15 or max(abs(y_min), 1) * 0.15
    fig.update_xaxes(range=[x_min - x_padding, x_max + x_padding])
    fig.update_yaxes(range=[y_min - y_padding, y_max + y_padding])
    fig.update_layout(
        template="plotly_white",
        font={"family": "Arial", "size": 13},
        legend_title_text=translations["chart_category"],
        legend={"orientation": "h", "y": 1.12},
        margin={"t": 120},
    )
    return df_classified, fig


def get_ai_pricing_advice(
    df_classified, api_key=None, orders_df=None, lang="ar"
):
    translations = TRANSLATIONS[lang]
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return translations["no_api_key_result"]

    important_columns = [
        "product_name",
        "net_revenue",
        "net_profit",
        "net_margin",
        "return_rate",
        "avg_effective_price",
        "category",
    ]
    worst_products = df_classified.nsmallest(5, "net_profit")[important_columns]
    best_products = df_classified.nlargest(3, "net_profit")[important_columns]

    driver_json = translations["not_available"]
    if orders_df is not None:
        driver_source = orders_df.copy()
        for field in ("shipping_cost", "ad_cost"):
            scope_column = f"{field}_scope"
            if scope_column in driver_source:
                # Order-level fees are not allocated to products.
                driver_source[field] = driver_source[field].where(
                    driver_source[scope_column].eq("line"), 0.0
                )
        cost_drivers = (
            driver_source.loc[
                driver_source["product_name"].isin(worst_products["product_name"])
            ]
            .groupby("product_name", as_index=False)
            .agg(
                total_orders=("order_id", "nunique"),
                total_line_items=("order_id", "count"),
                gross_sales=("gross_sales", "sum"),
                discount_amount=("discount_amount", "sum"),
                shipping_cost=("shipping_cost", "sum"),
                ad_cost=("ad_cost", "sum"),
            )
        )
        safe_gross = cost_drivers["gross_sales"].replace(0, np.nan)
        cost_drivers["discount_pct_of_gross"] = (
            cost_drivers["discount_amount"].div(safe_gross).fillna(0) * 100
        )
        cost_drivers["shipping_and_ads_pct_of_gross"] = (
            (cost_drivers["shipping_cost"] + cost_drivers["ad_cost"])
            .div(safe_gross)
            .fillna(0)
            * 100
        )
        driver_json = cost_drivers.to_json(
            orient="records", force_ascii=False, indent=2
        )

    data_context = f"""
Worst 5 products by net profit:
{worst_products.to_json(orient="records", force_ascii=False, indent=2)}

Discount, shipping, and advertising indicators:
{driver_json}

Best 3 products for potential bundles:
{best_products.to_json(orient="records", force_ascii=False, indent=2)}
"""
    if lang == "en":
        prompt = f"""
Analyze product profitability using the actual data below.
{data_context}
For each of the five least profitable products:
1. Diagnose the root cause using the figures: excessive discounts, returns,
   or advertising and shipping costs. Do not claim causes unsupported by data.
2. Give a specific numeric pricing recommendation: a suggested price increase
   or maximum discount cap, with a brief justification.
3. Suggest a bundle pairing the struggling product with one of the top
   three products, explaining how it may increase basket value and help cover
   shipping costs.
Give a clear, separate recommendation for each product and cite the supplied
figures and rates.
"""
        system_instruction = (
            "You are an expert in e-commerce pricing and profitability analysis. "
            "Provide practical, specific, number-driven recommendations in "
            "professional English. Ground your analysis in the supplied data "
            "and do not invent facts."
        )
    else:
        prompt = f"""
حلل ربحية المنتجات التالية اعتماداً على البيانات الفعلية.
{data_context}

لكل منتج من المنتجات الخمسة الأسوأ، قدّم:
1. تشخيصاً للسبب الجذري مستنداً إلى الأرقام: الخصومات، المرتجعات، أو تكلفة الإعلان والشحن. لا تفترض سبباً لا تدعمه البيانات.
2. توصية تسعير محددة رقمياً: نسبة رفع السعر المقترحة أو سقف الخصم الأقصى، مع تبرير موجز.
3. فكرة Bundle تربط المنتج المتعثر بأحد أفضل 3 منتجات، واشرح كيف ترفع قيمة السلة وتساعد في تغطية الشحن.
اكتب توصية مستقلة وواضحة لكل منتج، واذكر الأرقام والنسب كما وردت في البيانات.
"""
        system_instruction = (
            "أنت خبير تسعير وتحليل ربحية المتاجر الإلكترونية. "
            "قدّم توصيات عملية محددة بالأرقام باللغة العربية، "
            "واستند إلى البيانات المقدمة دون اختلاق معلومات."
        )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system_instruction),
    )
    if not response.text:
        raise RuntimeError(translations["empty_ai_response"])
    return response.text


with st.sidebar:
    initial_translations = TRANSLATIONS[initial_lang]
    lang = st.radio(
        initial_translations["language"],
        options=["ar", "en"],
        index=0 if initial_lang == "ar" else 1,
        format_func=lambda value: TRANSLATIONS[value][
            "lang_ar" if value == "ar" else "lang_en"
        ],
        horizontal=True,
        key="language",
    )

translations = TRANSLATIONS[lang]
direction = "rtl" if lang == "ar" else "ltr"
text_alignment = "right" if lang == "ar" else "left"
st.markdown(
    f"""
    <style>
    .stApp,
    [data-testid="stSidebar"],
    [data-testid="stMarkdownContainer"],
    [data-testid="stDataFrame"],
    [data-testid="stMetric"] {{
        direction: {direction};
        text-align: {text_alignment};
    }}
    [data-testid="stMetricValue"] {{
        direction: ltr;
        text-align: {text_alignment};
        font-size: clamp(0.95rem, 1.4vw, 1.35rem);
    }}
    [data-testid="stTextInput"] input {{
        direction: {direction};
        text-align: {text_alignment};
    }}
    [data-testid="stPlotlyChart"],
    .js-plotly-plot {{
        direction: ltr;
        text-align: left;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header(translations["sidebar_title"])
    uploaded_file = st.file_uploader(
        translations["file_upload"],
        type=["csv", "xlsx", "xls"],
        help=translations["file_upload_help"],
    )
    optional_columns = (
        "refund_amount",
        "recoverable_cogs",
        "return_shipping_cost",
        "return_related_expenses",
        "operating_expenses",
        "shipping_refund_amount",
        "shipping_cost_scope",
        "ad_cost_scope",
        "return_shipping_cost_scope",
        "return_related_expenses_scope",
        "operating_expenses_scope",
    )
    template = pd.DataFrame(
        columns=("order_id", *REQUIRED_COLUMNS, *optional_columns)
    ).to_csv(index=False).encode(
        "utf-8-sig"
    )
    st.download_button(
        translations["download_template"],
        data=template,
        file_name="store_orders_template.csv",
        mime="text/csv",
    )
    gemini_api_key = st.text_input(
        translations["api_key"],
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
    )

st.title(translations["title"])
st.subheader(translations["subtitle"])

try:
    if uploaded_file is not None:
        extension = Path(uploaded_file.name).suffix.lower().lstrip(".")
        orders = load_uploaded_data(
            uploaded_file.getvalue(), extension, lang=lang
        )
        data_source = uploaded_file.name
    else:
        default_file = Path(__file__).resolve().with_name("store_orders.csv")
        if not default_file.exists():
            st.error(translations["no_default_data"])
            st.stop()
        orders = load_default_data(str(default_file))
        data_source = default_file.name
    orders = validate_order_data(orders, lang=lang)
except (OSError, ValueError, ImportError, pd.errors.ParserError) as exc:
    st.error(f"{translations['load_error']}: {exc}")
    st.stop()

df_summary = analyze_product_profitability(orders)
df_classified, fig = classify_and_plot_matrix(df_summary, lang=lang)
st.caption(
    translations["source_caption"].format(
        source=data_source, count=len(orders)
    )
)
assumption_codes = accounting_assumption_codes(
    orders, DEFAULT_ACCOUNTING_POLICY
)
if assumption_codes:
    assumption_messages = translations["accounting_assumption_messages"]
    st.warning(
        translations["accounting_assumptions_title"]
        + "\n\n"
        + "\n".join(
            f"- {assumption_messages[code]}" for code in assumption_codes
        )
    )

liquidity_count = int(
    df_classified["category"].eq(translations["categories"]["drains"]).sum()
)
store_summary = calculate_store_profitability(orders)
kpi_columns = st.columns(4)
kpi_columns[0].metric(
    translations["kpi_revenue"],
    f"{store_summary['net_revenue']:,.2f} {translations['currency']}",
)
kpi_columns[1].metric(
    translations["kpi_profit"],
    f"{store_summary['net_profit']:,.2f} {translations['currency']}",
)
kpi_columns[2].metric(
    translations["kpi_margin"],
    f"{store_summary['profit_margin']:.2f}%",
)
kpi_columns[3].metric(translations["kpi_drains"], f"{liquidity_count}")
if store_summary["unallocated_order_fees"] != 0:
    st.caption(
        translations["unallocated_fees_note"].format(
            value=store_summary["unallocated_order_fees"],
            currency=translations["currency"],
        )
    )
st.caption(
    translations["order_summary"].format(
        orders=store_summary["total_orders"],
        lines=store_summary["total_line_items"],
        order_rate=store_summary["order_return_rate"],
        line_rate=store_summary["line_return_rate"],
    )
)

matrix_tab, simulator_tab, advisor_tab = st.tabs(translations["tabs"])

with matrix_tab:
    st.plotly_chart(fig, width="stretch")
    category_options = [translations["all"]] + sorted(
        df_classified["category"].unique().tolist()
    )
    selected_category = st.selectbox(
        translations["filter_category"], category_options
    )
    visible_products = df_classified
    if selected_category != translations["all"]:
        visible_products = df_classified.loc[
            df_classified["category"] == selected_category
        ]
    display_columns = [
        "product_name",
        "total_orders",
        "gross_sales",
        "discount_amount",
        "refunded_revenue",
        "net_revenue",
        "return_rate",
        "cogs_expense",
        "recoverable_cogs",
        "non_recoverable_cogs",
        "original_shipping_expenses",
        "advertising_expenses",
        "return_shipping_expenses",
        "return_related_expenses",
        "operating_expenses",
        "total_costs",
        "net_profit",
        "net_margin",
        "avg_effective_price",
        "category",
        "display_label",
    ]
    display_products = visible_products[display_columns].rename(
        columns=translations["table_headers"]
    )
    number_formats = {
        translations["table_headers"].get(column, column): "{:,.2f}"
        for column in visible_products.select_dtypes(include="number").columns
    }
    if translations["table_headers"]["total_orders"] in number_formats:
        number_formats[translations["table_headers"]["total_orders"]] = "{:,.0f}"
    st.dataframe(
        display_products.style.format(number_formats),
        width="stretch",
        hide_index=False,
    )

with simulator_tab:
    product_options = [translations["all"]] + df_summary["product_name"].tolist()
    worst_product = df_summary.iloc[0]["product_name"]
    default_index = product_options.index(worst_product)
    selected_product = st.selectbox(
        translations["sim_product"],
        product_options,
        index=default_index,
    )
    price_change = st.slider(
        translations["slider_price"],
        min_value=-20,
        max_value=30,
        value=0,
        step=1,
        format="%d%%",
    )
    apply_discount_cap = st.checkbox(
        translations["apply_discount_cap"],
        value=False,
    )
    max_discount = st.slider(
        translations["slider_discount"],
        min_value=0,
        max_value=35,
        value=10,
        step=1,
        format="%d%%",
        disabled=not apply_discount_cap,
    )
    return_reduction = st.slider(
        translations["slider_returns"],
        min_value=0,
        max_value=25,
        value=0,
        step=1,
        format="%d%%",
    )
    price_elasticity = st.slider(
        translations["slider_elasticity"],
        min_value=-2.5,
        max_value=-0.5,
        value=-1.2,
        step=0.1,
        format="%.1f",
    )

    try:
        simulation = simulate_pricing_impact(
            orders,
            selected_product,
            price_change_pct=price_change,
            new_max_discount_pct=(
                max_discount if apply_discount_cap else None
            ),
            return_reduction_pct=return_reduction,
            price_elasticity=price_elasticity,
            all_products_label=translations["all"],
            lang=lang,
        )
    except FinanceValidationError as exc:
        message_key = (
            "simulator_missing_completed_examples"
            if exc.code == "simulator_missing_completed_examples"
            else exc.code
        )
        message = translations.get(message_key, str(exc))
        if exc.values:
            message = message.format(**exc.values)
        st.warning(message)
    else:
        actual = simulation["actual"]
        projected = simulation["projected"]
        st.caption(translations["actual_values"])
        st.caption(
            translations["current_values"].format(
                revenue=actual["revenue"],
                profit=actual["profit"],
                margin=actual["margin"],
                currency=translations["currency"],
            )
        )
        st.caption(translations["projected_values"])
        simulation_columns = st.columns(3)
        simulation_columns[0].metric(
            translations["sim_revenue"],
            f"{projected['revenue']:,.2f} {translations['currency']}",
            delta=translations["delta_currency"].format(
                value=projected["revenue"] - actual["revenue"],
                currency=translations["currency"],
            ),
        )
        simulation_columns[1].metric(
            translations["sim_profit"],
            f"{projected['profit']:,.2f} {translations['currency']}",
            delta=translations["delta_currency"].format(
                value=simulation["profit_diff"],
                currency=translations["currency"],
            ),
        )
        simulation_columns[2].metric(
            translations["sim_margin"],
            f"{projected['margin']:.2f}%",
            delta=translations["delta_points"].format(
                value=projected["margin"] - actual["margin"]
            ),
        )
        st.caption(
            translations["expected_returns"].format(
                rate=projected["return_rate"]
            )
        )

with advisor_tab:
    st.markdown(translations["advisor_description"])
    if st.button(translations["advisor_button"]):
        if not gemini_api_key:
            st.warning(translations["no_api_key"])
        else:
            try:
                with st.spinner(translations["ai_spinner"]):
                    advice = get_ai_pricing_advice(
                        df_classified,
                        api_key=gemini_api_key,
                        orders_df=orders,
                        lang=lang,
                    )
                st.markdown(advice)
            except (APIError, RuntimeError) as exc:
                st.error(
                    translations["ai_error"].format(error=exc)
                )
