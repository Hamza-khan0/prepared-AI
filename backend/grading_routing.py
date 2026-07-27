"""Deterministic Terra-to-Sol quality routing.

Routing uses only typed, application-controlled signals.  Free-form model
flags are deliberately excluded because they are unbounded model text and
would make routing inconsistent.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


DEFAULT_POLICY_VERSION = "terra-sol-v1"


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    required: bool
    reasons: tuple[str, ...]
    policy_version: str = DEFAULT_POLICY_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": self.required,
            "reasons": list(self.reasons),
            "policy_version": self.policy_version,
        }


def assess_escalation(
    result: Mapping[str, Any],
    *,
    artifacts: Sequence[Mapping[str, Any]] = (),
    medium_confidence_count: int = 3,
    policy_version: str = DEFAULT_POLICY_VERSION,
) -> EscalationDecision:
    """Return a reproducible decision for a validated Terra candidate."""

    if (
        isinstance(medium_confidence_count, bool)
        or not isinstance(medium_confidence_count, int)
        or medium_confidence_count < 1
    ):
        raise ValueError("medium_confidence_count must be a positive integer")
    if not isinstance(policy_version, str) or not policy_version.strip():
        raise ValueError("policy_version is required")

    low_count = 0
    medium_count = 0
    questions = result.get("questions")
    if isinstance(questions, Sequence) and not isinstance(
        questions, (str, bytes, bytearray)
    ):
        for question in questions:
            if not isinstance(question, Mapping):
                continue
            criteria = question.get("criteria_results")
            if not isinstance(criteria, Sequence) or isinstance(
                criteria, (str, bytes, bytearray)
            ):
                continue
            for criterion in criteria:
                if not isinstance(criterion, Mapping):
                    continue
                confidence = criterion.get("confidence")
                if confidence == "low":
                    low_count += 1
                elif confidence == "medium":
                    medium_count += 1

    preprocessing_review = any(
        _artifact_requires_review(artifact) for artifact in artifacts
    )
    reasons: list[str] = []
    if low_count:
        reasons.append("low_criterion_confidence")
    if medium_count >= medium_confidence_count:
        reasons.append("repeated_medium_criterion_confidence")
    if preprocessing_review:
        reasons.append("preprocessing_review_required")
    return EscalationDecision(
        required=bool(reasons),
        reasons=tuple(reasons),
        policy_version=policy_version,
    )


def invalid_primary_decision(
    reason: str = "primary_result_invalid",
    *,
    policy_version: str = DEFAULT_POLICY_VERSION,
) -> EscalationDecision:
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason is required")
    return EscalationDecision(
        required=True,
        reasons=(reason.strip(),),
        policy_version=policy_version,
    )


def _artifact_requires_review(artifact: Mapping[str, Any]) -> bool:
    metadata = artifact.get("metadata")
    if not isinstance(metadata, Mapping):
        raw = artifact.get("metadata_json")
        if isinstance(raw, str):
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError:
                decoded = None
            metadata = decoded if isinstance(decoded, Mapping) else {}
        else:
            metadata = {}
    return metadata.get("review_required") is True


__all__ = [
    "DEFAULT_POLICY_VERSION",
    "EscalationDecision",
    "assess_escalation",
    "invalid_primary_decision",
]
