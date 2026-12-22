from fnd.app import create_app
from fnd.config import Settings
from fnd.detector import Detector
from tests.test_platform import FakeModel


def make_client(**overrides):
    settings = Settings(offline=True, enable_web_check=False, rate_limit_per_minute=1, **overrides)
    app = create_app(settings, detector=Detector(settings, transformer=FakeModel()))
    app.config["TESTING"] = True
    return app.test_client()


def test_spoofed_leftmost_forwarded_for_does_not_rotate_bucket():
    client = make_client(trust_proxy=True)
    first = client.post("/api/predict", json={"text": "The city council approved the new budget on Tuesday after a long public debate"}, headers={"X-Forwarded-For": "198.51.100.1, 203.0.113.9"}, environ_base={"REMOTE_ADDR": "10.0.0.1"})
    second = client.post("/api/predict", json={"text": "The city council approved the new budget on Tuesday after a long public debate"}, headers={"X-Forwarded-For": "198.51.100.2, 203.0.113.9"}, environ_base={"REMOTE_ADDR": "10.0.0.1"})
    assert first.status_code == 200
    assert second.status_code == 429


def test_invalid_api_keys_are_rate_limited_by_client_address():
    client = make_client(api_keys=("correct-key",))
    text = {"text": "The city council approved the new budget on Tuesday after a long public debate"}
    first = client.post("/api/predict", json=text, headers={"X-API-Key": "wrong-one"})
    second = client.post("/api/predict", json=text, headers={"X-API-Key": "wrong-two"})
    assert first.status_code == 401
    assert second.status_code == 429
    assert second.headers["Retry-After"]
