YOUNG_OR_UNCERTAIN_CLASSES = {"0-2", "3-9", "10-19", "20-29"}
ADULT_BUCKET_CLASSES = {"30-39", "40-49", "50-59", "60-69", "more than 70"}


def apply_policy(pred_age: str, confidence: float, threshold: float = 0.75) -> str:
    if confidence < threshold:
        return "manual_check_low_confidence"

    if pred_age in YOUNG_OR_UNCERTAIN_CLASSES:
        return "manual_check_young_or_uncertain"

    if pred_age in ADULT_BUCKET_CLASSES:
        return "assistive_adult_bucket"

    return "manual_check_unknown_class"


def is_false_adult_risk(true_age: str, policy_decision: str) -> bool:
    return true_age in YOUNG_OR_UNCERTAIN_CLASSES and policy_decision == "assistive_adult_bucket"
