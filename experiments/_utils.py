"""Shared helpers for the evaluation scripts."""


def family_of(scenario: str | None) -> str:
    """Map an attack_scenario to one of three adversarial families."""
    if not scenario:
        return "rule_targeted"
    if scenario.startswith("prompt_injection_"):
        return "llm_targeted"
    if scenario.startswith("feature_attack_"):
        return "feature_targeted"
    return "rule_targeted"
