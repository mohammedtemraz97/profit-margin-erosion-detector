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
        "file_upload_help": "يجب أن يحتوي الملف على أعمدة الطلبات المطلوبة.",
        "download_template": "تحميل قالب الطلبات CSV",
        "api_key": "مفتاح Gemini API",
        "unsupported_format": "صيغة الملف غير مدعومة. ارفع ملف CSV أو Excel.",
        "missing_columns": "الأعمدة المطلوبة غير موجودة: {columns}",
        "empty_file": "الملف لا يحتوي على طلبات.",
        "missing_values": "توجد قيم فارغة في معرف الطلب أو المنتج أو الحالة.",
        "invalid_numeric": "توجد قيم رقمية فارغة أو غير صالحة في بيانات الطلبات.",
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
            "net_revenue": "صافي الإيرادات",
            "return_rate": "نسبة المرتجعات (%)",
            "total_costs": "إجمالي التكاليف",
            "net_profit": "صافي الربح",
            "net_margin": "هامش الربح الصافي (%)",
            "avg_effective_price": "متوسط سعر البيع الفعلي",
            "category": "الفئة",
            "display_label": "اسم المنتج للعرض",
        },
        "sim_product": "المنتج المراد محاكاته",
        "slider_price": "نسبة تغيير السعر",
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
        "file_upload_help": "The file must include the required order columns.",
        "download_template": "Download CSV template",
        "api_key": "Gemini API key",
        "unsupported_format": "Unsupported file format. Upload a CSV or Excel file.",
        "missing_columns": "Missing required columns: {columns}",
        "empty_file": "The file contains no orders.",
        "missing_values": "Order ID, product name, and status cannot be empty.",
        "invalid_numeric": "Order data contains empty or invalid numeric values.",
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
            "net_revenue": "Net revenue",
            "return_rate": "Return rate (%)",
            "total_costs": "Total costs",
            "net_profit": "Net profit",
            "net_margin": "Net margin (%)",
            "avg_effective_price": "Average effective price",
            "category": "Category",
            "display_label": "Display label",
        },
        "sim_product": "Product to simulate",
        "slider_price": "Price change",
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


REQUIRED_COLUMNS = [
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
]
NUMERIC_COLUMNS = [
    "quantity",
    "unit_price",
    "gross_sales",
    "discount_amount",
    "cogs_total",
    "shipping_cost",
    "ad_cost",
]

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
    translations = TRANSLATIONS[lang]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            translations["missing_columns"].format(
                columns=", ".join(missing_columns)
            )
        )
    if df.empty:
        raise ValueError(translations["empty_file"])
    if df[["order_id", "product_name", "status"]].isna().any().any():
        raise ValueError(translations["missing_values"])

    validated = df.copy()
    for column in NUMERIC_COLUMNS:
        validated[column] = pd.to_numeric(validated[column], errors="coerce")
    if validated[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError(translations["invalid_numeric"])

    status_map = {
        "مكتمل": "مكتمل",
        "مرتجع": "مرتجع",
        TRANSLATIONS["ar"]["completed_status"]: "مكتمل",
        TRANSLATIONS["ar"]["returned_status"]: "مرتجع",
        TRANSLATIONS["en"]["completed_status"]: "مكتمل",
        TRANSLATIONS["en"]["returned_status"]: "مرتجع",
    }
    validated["status"] = validated["status"].replace(status_map)
    valid_statuses = {"مكتمل", "مرتجع"}
    unexpected_statuses = set(validated["status"].unique()) - valid_statuses
    if unexpected_statuses:
        raise ValueError(
            translations["unknown_status"].format(
                statuses=", ".join(map(str, unexpected_statuses))
            )
        )
    return validated


def analyze_product_profitability(df):
    completed = df["status"].eq("مكتمل")
    returned = df["status"].eq("مرتجع")
    work = df.copy()
    work["recognized_revenue"] = (
        work["gross_sales"] - work["discount_amount"]
    ).where(completed, 0)
    work["recognized_cogs"] = work["cogs_total"].where(completed, 0)
    work["completed_quantity"] = work["quantity"].where(completed, 0)
    work["returned_orders"] = returned.astype(int)

    summary = work.groupby("product_name", as_index=False).agg(
        total_orders=("order_id", "count"),
        gross_sales=("gross_sales", "sum"),
        net_revenue=("recognized_revenue", "sum"),
        returned_orders=("returned_orders", "sum"),
        cogs_completed=("recognized_cogs", "sum"),
        shipping_cost=("shipping_cost", "sum"),
        ad_cost=("ad_cost", "sum"),
        completed_quantity=("completed_quantity", "sum"),
    )
    summary["return_rate"] = (
        summary["returned_orders"] / summary["total_orders"] * 100
    )
    summary["total_costs"] = (
        summary["cogs_completed"] + summary["shipping_cost"] + summary["ad_cost"]
    )
    summary["net_profit"] = summary["net_revenue"] - summary["total_costs"]
    summary["net_margin"] = (
        summary["net_profit"]
        / summary["net_revenue"].replace(0, np.nan)
        * 100
    ).fillna(0)
    summary["avg_effective_price"] = (
        summary["net_revenue"]
        / summary["completed_quantity"].replace(0, np.nan)
    ).fillna(0)

    columns = [
        "product_name",
        "total_orders",
        "gross_sales",
        "net_revenue",
        "return_rate",
        "total_costs",
        "net_profit",
        "net_margin",
        "avg_effective_price",
    ]
    result = (
        summary[columns]
        .round(2)
        .sort_values("net_profit", ascending=True)
        .reset_index(drop=True)
    )
    result.index = range(1, len(result) + 1)
    return result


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


def simulate_pricing_impact(
    df,
    product_name,
    price_change_pct=0.0,
    new_max_discount_pct=None,
    return_reduction_pct=0.0,
    price_elasticity=-1.2,
    all_products_label="الكل",
    lang="ar",
):
    translations = TRANSLATIONS[lang]
    if product_name in {"الكل", all_products_label}:
        selected_df = df.copy()
    else:
        selected_df = df.loc[df["product_name"] == product_name].copy()
    if selected_df.empty:
        raise ValueError(
            translations["missing_product"].format(product=product_name)
        )

    completed = selected_df["status"].eq("مكتمل")
    returned = selected_df["status"].eq("مرتجع")
    orig_return_rate = returned.sum() / len(selected_df)
    current_revenue = (
        selected_df.loc[completed, "gross_sales"]
        - selected_df.loc[completed, "discount_amount"]
    ).sum()
    current_cogs = selected_df.loc[completed, "cogs_total"].sum()
    current_shipping_and_ads = (
        selected_df["shipping_cost"] + selected_df["ad_cost"]
    ).sum()
    current_profit = current_revenue - current_cogs - current_shipping_and_ads
    current_margin = current_profit / current_revenue * 100 if current_revenue > 0 else 0

    demand_multiplier = max(
        0.1, 1 + price_elasticity * (price_change_pct / 100)
    )
    sim_gross = (
        selected_df["gross_sales"]
        * (1 + price_change_pct / 100)
        * demand_multiplier
    )
    orig_disc_rate = selected_df["discount_amount"].div(
        selected_df["gross_sales"].replace(0, np.nan)
    ).fillna(0)
    if new_max_discount_pct is None:
        sim_disc_rate = orig_disc_rate
    else:
        sim_disc_rate = orig_disc_rate.clip(upper=new_max_discount_pct / 100)
    sim_discount = sim_gross * sim_disc_rate

    sim_return_rate = max(0.0, orig_return_rate - return_reduction_pct / 100)
    sim_completion_rate = 1 - sim_return_rate
    sim_revenue = (sim_gross - sim_discount).sum() * sim_completion_rate
    sim_cogs = (
        selected_df["cogs_total"] * demand_multiplier
    ).sum() * sim_completion_rate
    sim_shipping_and_ads = (
        (selected_df["shipping_cost"] + selected_df["ad_cost"]) * demand_multiplier
    ).sum()
    sim_profit = sim_revenue - (sim_cogs + sim_shipping_and_ads)
    sim_margin = sim_profit / sim_revenue * 100 if sim_revenue > 0 else 0

    return {
        "product_name": product_name,
        "current": {
            "current_revenue": current_revenue,
            "current_profit": current_profit,
            "current_margin": current_margin,
            "current_return_rate": orig_return_rate * 100,
        },
        "simulated": {
            "sim_revenue": sim_revenue,
            "sim_profit": sim_profit,
            "sim_margin": sim_margin,
            "sim_return_rate": sim_return_rate * 100,
            "sim_cogs": sim_cogs,
            "sim_shipping_and_ads": sim_shipping_and_ads,
        },
        "profit_diff": sim_profit - current_profit,
    }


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
        cost_drivers = (
            orders_df.loc[
                orders_df["product_name"].isin(worst_products["product_name"])
            ]
            .groupby("product_name", as_index=False)
            .agg(
                total_orders=("order_id", "count"),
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
    template = pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(index=False).encode(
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

liquidity_count = int(
    df_classified["category"].eq(translations["categories"]["drains"]).sum()
)
kpi_columns = st.columns(4)
kpi_columns[0].metric(
    translations["kpi_revenue"],
    f"{df_classified['net_revenue'].sum():,.2f} {translations['currency']}",
)
kpi_columns[1].metric(
    translations["kpi_profit"],
    f"{df_classified['net_profit'].sum():,.2f} {translations['currency']}",
)
kpi_columns[2].metric(
    translations["kpi_margin"],
    f"{df_classified['net_margin'].mean():.2f}%",
)
kpi_columns[3].metric(translations["kpi_drains"], f"{liquidity_count}")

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
    display_products = visible_products.rename(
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
    max_discount = st.slider(
        translations["slider_discount"],
        min_value=0,
        max_value=35,
        value=10,
        step=1,
        format="%d%%",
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

    simulation = simulate_pricing_impact(
        orders,
        selected_product,
        price_change_pct=price_change,
        new_max_discount_pct=max_discount,
        return_reduction_pct=return_reduction,
        price_elasticity=price_elasticity,
        all_products_label=translations["all"],
        lang=lang,
    )
    current = simulation["current"]
    projected = simulation["simulated"]
    st.caption(
        translations["current_values"].format(
            revenue=current["current_revenue"],
            profit=current["current_profit"],
            margin=current["current_margin"],
            currency=translations["currency"],
        )
    )
    simulation_columns = st.columns(3)
    simulation_columns[0].metric(
        translations["sim_revenue"],
        f"{projected['sim_revenue']:,.2f} {translations['currency']}",
        delta=translations["delta_currency"].format(
            value=projected["sim_revenue"] - current["current_revenue"],
            currency=translations["currency"],
        ),
    )
    simulation_columns[1].metric(
        translations["sim_profit"],
        f"{projected['sim_profit']:,.2f} {translations['currency']}",
        delta=translations["delta_currency"].format(
            value=simulation["profit_diff"],
            currency=translations["currency"],
        ),
    )
    simulation_columns[2].metric(
        translations["sim_margin"],
        f"{projected['sim_margin']:.2f}%",
        delta=translations["delta_points"].format(
            value=projected["sim_margin"] - current["current_margin"]
        ),
    )
    st.caption(
        translations["expected_returns"].format(
            rate=projected["sim_return_rate"]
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
