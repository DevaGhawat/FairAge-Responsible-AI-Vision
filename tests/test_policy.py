from src.evaluation.policy_safety import apply_policy, is_false_adult_risk


def test_low_confidence_goes_to_manual_check():
    decision = apply_policy(pred_age="40-49", confidence=0.30, threshold=0.75)
    assert decision == "manual_check_low_confidence"


def test_young_class_goes_to_manual_check():
    decision = apply_policy(pred_age="10-19", confidence=0.90, threshold=0.75)
    assert decision == "manual_check_young_or_uncertain"


def test_adult_bucket_high_confidence_is_assistive():
    decision = apply_policy(pred_age="40-49", confidence=0.90, threshold=0.75)
    assert decision == "assistive_adult_bucket"


def test_false_adult_risk():
    assert is_false_adult_risk("10-19", "assistive_adult_bucket") is True
    assert is_false_adult_risk("40-49", "assistive_adult_bucket") is False
