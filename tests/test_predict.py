import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import predict, validate_input

valid = {
    "amount": 450, "rating": 2, "delivery_time": 75,
    "payment_method": "UPI", "city_tier": "Metro", "refund_requested": 1
}

def test_valid_input():
    r = predict(valid)
    assert "refund_probability" in r
    assert r["decision"] in ["FLAG", "APPROVE"]
    assert 0 <= r["refund_probability"] <= 1

def test_invalid_amount():
    bad = valid.copy(); bad["amount"] = -10
    with pytest.raises(ValueError):
        validate_input(bad)

def test_invalid_rating():
    bad = valid.copy(); bad["rating"] = 9
    with pytest.raises(ValueError):
        validate_input(bad)

def test_missing_fields():
    bad = valid.copy(); del bad["amount"]
    with pytest.raises(ValueError):
        validate_input(bad)

def test_missing_file():
    from predict import load_model
    with pytest.raises(FileNotFoundError):
        load_model("models/does_not_exist.pkl")