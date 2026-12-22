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
