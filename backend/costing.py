"""Provider-usage based OpenAI Batch cost estimates.

Only aggregate token counts, model identifiers, and prices enter this module.
Student content, prompts, marking schemes, and credentials never do.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any


MILLION = Decimal("1000000")
TERMINAL_PROVIDER_STATUSES = {
    "completed",
    "failed",
    "expired",
    "cancelled",
    "results_imported",
}

# USD per 1M tokens. These are isolated here so a pricing change is one
# configuration update rather than a grading-pipeline change.
DEFAULT_BATCH_PRICING: dict[str, dict[str, Decimal]] = {
    "gpt-5.6-terra": {
        "input": Decimal("1.25"),
        "cached_input": Decimal("0.125"),
        "output": Decimal("7.50"),
    },
    "gpt-5.6-sol": {
        "input": Decimal("2.50"),
        "cached_input": Decimal("0.25"),
        "output": Decimal("15.00"),
    },
}


class CostCalculationError(ValueError):
    """Raised when cost configuration is malformed."""


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    total_tokens: int


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def normalize_usage(value: Any) -> Usage | None:
    """Normalize a Responses or Batch usage object without trusting its shape."""

    if not isinstance(value, Mapping):
        return None
    input_tokens = _nonnegative_int(value.get("input_tokens"))
    output_tokens = _nonnegative_int(value.get("output_tokens"))
    total_tokens = _nonnegative_int(value.get("total_tokens"))
    details = value.get("input_tokens_details")
    if not isinstance(details, Mapping):
        details = {}
    cached = min(
        input_tokens,
        _nonnegative_int(details.get("cached_tokens")),
    )
    cache_write = min(
        input_tokens - cached,
        _nonnegative_int(details.get("cache_write_tokens")),
    )
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    if input_tokens == 0 and output_tokens == 0 and total_tokens == 0:
        return None
    return Usage(
        input_tokens=input_tokens,
        cached_input_tokens=cached,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool):
        raise CostCalculationError(f"{label} must be a positive number.")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CostCalculationError(
            f"{label} must be a positive number."
        ) from exc
    if not result.is_finite() or result <= 0:
        raise CostCalculationError(f"{label} must be a positive number.")
    return result


def pricing_table(overrides_json: str = "") -> dict[str, dict[str, Decimal]]:
    """Return default pricing with optional validated environment overrides."""

    rates = {
        model: dict(model_rates)
        for model, model_rates in DEFAULT_BATCH_PRICING.items()
    }
    if not overrides_json.strip():
        return rates
    try:
        overrides = json.loads(overrides_json)
    except json.JSONDecodeError as exc:
        raise CostCalculationError(
            "AI_EXAMINER_OPENAI_BATCH_PRICING_JSON is invalid JSON."
        ) from exc
    if not isinstance(overrides, dict) or len(overrides) > 20:
        raise CostCalculationError(
            "OpenAI Batch pricing overrides must be a JSON object."
        )
    for model, values in overrides.items():
        if (
            not isinstance(model, str)
            or not model
            or len(model) > 200
            or not isinstance(values, dict)
        ):
            raise CostCalculationError("A model pricing override is invalid.")
        if set(values) != {"input", "cached_input", "output"}:
            raise CostCalculationError(
                "Each pricing override requires input, cached_input, and output."
            )
        rates[model] = {
            key: _decimal(values[key], f"{model}.{key}")
            for key in ("input", "cached_input", "output")
        }
    return rates


def _cost(usage: Usage, rates: Mapping[str, Decimal]) -> Decimal:
    uncached = (
        usage.input_tokens
        - usage.cached_input_tokens
        - usage.cache_write_tokens
    )
    # GPT-5.6 explicit cache writes are billed at 1.25x uncached input.
    return (
        Decimal(uncached) * rates["input"]
        + Decimal(usage.cached_input_tokens) * rates["cached_input"]
        + Decimal(usage.cache_write_tokens)
        * rates["input"]
        * Decimal("1.25")
        + Decimal(usage.output_tokens) * rates["output"]
    ) / MILLION


def calculate_batch_cost(
    provider_runs: Sequence[Mapping[str, Any]],
    *,
    grading_attempts: Sequence[Mapping[str, Any]] = (),
    usd_to_pkr: float | Decimal = Decimal("280.00"),
    pricing_overrides_json: str = "",
) -> dict[str, Any]:
    """Calculate a privacy-safe, polling-friendly API cost estimate.

    Provider Batch aggregate usage is preferred. Per-response attempt usage is
    used only when the corresponding provider aggregate is unavailable.
    """

    exchange_rate = _decimal(usd_to_pkr, "USD to PKR rate")
    rates_by_model = pricing_table(pricing_overrides_json)
    totals: defaultdict[str, int] = defaultdict(int)
    model_totals: dict[str, dict[str, Any]] = {}
    provider_ids_with_usage: set[str] = set()
    unknown_models: set[str] = set()

    def include(model: str, usage: Usage) -> None:
        rates = rates_by_model.get(model)
        if rates is None:
            unknown_models.add(model)
            return
        line = model_totals.setdefault(
            model,
            {
                "model_id": model,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": Decimal("0"),
            },
        )
        for name in (
            "input_tokens",
            "cached_input_tokens",
            "cache_write_tokens",
            "output_tokens",
            "total_tokens",
        ):
            amount = int(getattr(usage, name))
            line[name] += amount
            totals[name] += amount
        line["cost_usd"] += _cost(usage, rates)

    for run in provider_runs:
        usage = normalize_usage(run.get("usage"))
        model = str(run.get("model_id") or "")
        if usage is None or not model:
            continue
        provider_id = run.get("provider_batch_id")
        if isinstance(provider_id, str) and provider_id:
            provider_ids_with_usage.add(provider_id)
        include(model, usage)

    for attempt in grading_attempts:
        provider_id = attempt.get("provider_batch_id")
        if (
            isinstance(provider_id, str)
            and provider_id in provider_ids_with_usage
        ):
            continue
        usage = normalize_usage(attempt.get("usage"))
        model = str(attempt.get("model_id") or "")
        if usage is not None and model:
            include(model, usage)

    total_usd = sum(
        (line["cost_usd"] for line in model_totals.values()),
        Decimal("0"),
    )
    total_pkr = total_usd * exchange_rate
    has_usage = bool(model_totals)
    active = any(
        str(run.get("status") or "").lower()
        not in TERMINAL_PROVIDER_STATUSES
        for run in provider_runs
    )
    if active and has_usage:
        calculation_status = "live"
    elif active:
        calculation_status = "awaiting_provider_usage"
    elif provider_runs:
        calculation_status = "final" if has_usage else "usage_unavailable"
    else:
        calculation_status = "awaiting_submission"

    model_lines = []
    for model in sorted(model_totals):
        line = dict(model_totals[model])
        line_usd = line.pop("cost_usd")
        line["cost_usd"] = float(
            line_usd.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
        )
        line["cost_pkr"] = float(
            (line_usd * exchange_rate).quantize(
                Decimal("0.01"),
                rounding=ROUND_HALF_UP,
            )
        )
        model_lines.append(line)

    return {
        "currency": "PKR",
        "calculation_status": calculation_status,
        "is_estimate": True,
        "usd_to_pkr": float(exchange_rate),
        "total_usd": float(
            total_usd.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
        ),
        "total_pkr": float(
            total_pkr.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ),
        "input_tokens": totals["input_tokens"],
        "cached_input_tokens": totals["cached_input_tokens"],
        "cache_write_tokens": totals["cache_write_tokens"],
        "output_tokens": totals["output_tokens"],
        "total_tokens": totals["total_tokens"],
        "models": model_lines,
        "unpriced_models": sorted(unknown_models),
        "pricing_basis": (
            "OpenAI Batch token usage and 50%-discounted model rates; "
            "configurable"
        ),
    }


__all__ = [
    "CostCalculationError",
    "DEFAULT_BATCH_PRICING",
    "calculate_batch_cost",
    "normalize_usage",
    "pricing_table",
]
