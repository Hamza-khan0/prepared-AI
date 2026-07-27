from __future__ import annotations

import pytest

from backend.costing import (
    CostCalculationError,
    calculate_batch_cost,
    normalize_usage,
)


def test_cost_calculator_uses_provider_usage_and_pkr_rate() -> None:
    summary = calculate_batch_cost(
        [
            {
                "provider_batch_id": "batch-primary",
                "model_id": "gpt-5.6-terra",
                "status": "in_progress",
                "usage": {
                    "input_tokens": 1_000,
                    "input_tokens_details": {
                        "cached_tokens": 200,
                        "cache_write_tokens": 100,
                    },
                    "output_tokens": 100,
                    "total_tokens": 1_100,
                },
            }
        ],
        usd_to_pkr=280,
    )

    assert summary["calculation_status"] == "live"
    assert summary["input_tokens"] == 1_000
    assert summary["cached_input_tokens"] == 200
    assert summary["cache_write_tokens"] == 100
    assert summary["output_tokens"] == 100
    assert summary["total_usd"] == pytest.approx(0.001806, abs=0.000001)
    assert summary["total_pkr"] == 0.51


def test_attempt_usage_is_fallback_not_double_counted() -> None:
    usage = {
        "input_tokens": 1_000,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 100,
        "total_tokens": 1_100,
    }
    summary = calculate_batch_cost(
        [
            {
                "provider_batch_id": "batch-primary",
                "model_id": "gpt-5.6-terra",
                "status": "completed",
                "usage": usage,
            }
        ],
        grading_attempts=[
            {
                "provider_batch_id": "batch-primary",
                "model_id": "gpt-5.6-terra",
                "usage": usage,
            }
        ],
    )

    assert summary["calculation_status"] == "final"
    assert summary["total_tokens"] == 1_100


def test_unknown_model_is_reported_without_inventing_a_price() -> None:
    summary = calculate_batch_cost(
        [
            {
                "model_id": "custom-model",
                "status": "completed",
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 5,
                    "total_tokens": 55,
                },
            }
        ]
    )

    assert summary["total_pkr"] == 0
    assert summary["unpriced_models"] == ["custom-model"]
    assert summary["calculation_status"] == "usage_unavailable"


def test_usage_normalization_fails_closed_on_malformed_counts() -> None:
    usage = normalize_usage(
        {
            "input_tokens": -1,
            "output_tokens": "secret",
            "total_tokens": 20,
            "input_tokens_details": {"cached_tokens": 100},
        }
    )

    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.cached_input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 20


def test_invalid_pricing_override_is_rejected() -> None:
    with pytest.raises(CostCalculationError):
        calculate_batch_cost(
            [],
            pricing_overrides_json='{"gpt-custom":{"input":1}}',
        )
