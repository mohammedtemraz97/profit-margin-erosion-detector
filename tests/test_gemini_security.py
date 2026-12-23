from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from marginpilot import gemini


@pytest.fixture
def products():
    return pd.DataFrame(
        [
            {
                "product_name": f"Product {i}",
                "net_revenue": 100.0 + i,
                "net_profit": float(i),
                "net_margin": 10.0,
                "return_rate": 2.0,
                "avg_effective_price": 50.0,
                "category": "test",
            }
            for i in range(1, 7)
        ]
    )


def successful_client(monkeypatch, response_text="Safe recommendation"):
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(
        text=response_text
    )
    monkeypatch.setattr(gemini.genai, "Client", Mock(return_value=client))
    return client


def test_missing_key_does_not_call_google(products, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client_factory = Mock()
    monkeypatch.setattr(gemini.genai, "Client", client_factory)

    with pytest.raises(gemini.GeminiServiceError) as error:
        gemini.get_ai_pricing_advice(products, api_key="  ")

    assert error.value.code == "no_api_key"
    client_factory.assert_not_called()


def test_environment_key_fallback(products, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")
    client = successful_client(monkeypatch)

    result = gemini.get_ai_pricing_advice(products)

    assert result == "Safe recommendation"
    client.assert_called_once()
    assert client.call_args.kwargs["api_key"] == "environment-secret"


def test_explicit_key_takes_precedence(products, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")
    client = successful_client(monkeypatch)

    gemini.get_ai_pricing_advice(products, api_key="  entered-secret  ")

    assert client.call_args.kwargs["api_key"] == "entered-secret"


def test_whitespace_environment_key_is_rejected(products, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    client_factory = Mock()
    monkeypatch.setattr(gemini.genai, "Client", client_factory)

    with pytest.raises(gemini.GeminiServiceError) as error:
        gemini.get_ai_pricing_advice(products)

    assert error.value.code == "no_api_key"
    client_factory.assert_not_called()


def test_successful_response_is_trimmed(products, monkeypatch):
    successful_client(monkeypatch, "  Recommendation  ")

    result = gemini.get_ai_pricing_advice(products, api_key="test-key")

    assert result == "Recommendation"


@pytest.mark.parametrize("response_text", [None, "", "   "])
def test_empty_response_is_rejected(products, monkeypatch, response_text):
    successful_client(monkeypatch, response_text)

    with pytest.raises(gemini.GeminiServiceError) as error:
        gemini.get_ai_pricing_advice(products, api_key="test-key")

    assert error.value.code == "empty_response"


@pytest.mark.parametrize(
    ("exception", "expected_code"),
    [
        (type("FakeTimeoutError", (Exception,), {})("secret timeout"), "timeout"),
        (type("FakeConnectionError", (Exception,), {})("secret network"), "connection"),
        (
            type("FakeAPIError", (Exception,), {"code": 429})("secret rate limit"),
            "rate_limit",
        ),
        (
            type("FakeAPIError", (Exception,), {"code": 403})("secret auth"),
            "auth",
        ),
        (
            type("FakeAPIError", (Exception,), {"code": 503})("secret service"),
            "service",
        ),
        (RuntimeError("private raw SDK detail"), "unexpected"),
    ],
)
def test_sdk_errors_are_mapped_to_safe_codes(
    products, monkeypatch, exception, expected_code
):
    client = Mock()
    client.models.generate_content.side_effect = exception
    monkeypatch.setattr(gemini.genai, "Client", Mock(return_value=client))

    with pytest.raises(gemini.GeminiServiceError) as error:
        gemini.get_ai_pricing_advice(products, api_key="test-key")

    assert error.value.code == expected_code
    assert str(exception) not in str(error.value)
    assert "test-key" not in str(error.value)


def test_timeout_is_configured(products, monkeypatch):
    client = successful_client(monkeypatch)

    gemini.get_ai_pricing_advice(products, api_key="test-key")

    options = client.call_args.kwargs["http_options"]
    assert options.timeout == gemini.REQUEST_TIMEOUT_MS


def test_order_level_shipping_and_ads_are_not_allocated(products, monkeypatch):
    orders = pd.DataFrame(
        [
            {
                "order_id": "ORDER-1",
                "product_name": "Product 1",
                "gross_sales": 100.0,
                "discount_amount": 5.0,
                "shipping_cost": 20.0,
                "shipping_cost_scope": "order",
                "ad_cost": 10.0,
                "ad_cost_scope": "line",
            }
        ]
    )
    client = successful_client(monkeypatch)

    gemini.get_ai_pricing_advice(
        products,
        api_key="test-key",
        orders_df=orders,
        lang="en",
    )

    prompt = client.models.generate_content.call_args.kwargs["contents"]
    assert '"shipping_cost":0.0' in prompt
    assert '"ad_cost":10.0' in prompt
    assert orders.loc[0, "shipping_cost"] == 20.0
