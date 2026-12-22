import pytest

from fnd.scraper import UnsafeURLError, fetch_url_pinned, validate_url


def resolver_for(mapping):
    return lambda host: mapping[host]


def test_cgnat_address_is_rejected():
    with pytest.raises(UnsafeURLError):
        validate_url("http://100.64.0.1/")


def test_redirect_to_private_is_rejected():
    resolver = resolver_for({"example.com": ["93.184.216.34"]})
    def transport(*args):
        return 302, {"location": "http://127.0.0.1/admin"}, b""
    with pytest.raises(UnsafeURLError):
        fetch_url_pinned("https://example.com/", resolver=resolver, transport=transport)


def test_fetch_connects_only_to_validated_ip():
    seen = []
    resolver = resolver_for({"example.com": ["93.184.216.34"]})
    def transport(ip, port, use_tls, host, path, headers, timeout):
        seen.append((ip, host, headers["Host"]))
        return 200, {"content-type": "text/html; charset=utf-8"}, b"<html>ok</html>"
    url, html = fetch_url_pinned("https://example.com/news", resolver=resolver, transport=transport)
    assert url == "https://example.com/news"
    assert "ok" in html
    assert seen == [("93.184.216.34", "example.com", "example.com")]


def test_rebinding_second_answer_private_is_rejected():
    calls = {"n": 0}
    def resolver(host):
        calls["n"] += 1
        return ["93.184.216.34"] if calls["n"] == 1 else ["10.0.0.5"]
    def transport(*args):
        raise AssertionError("must not connect")
    with pytest.raises(UnsafeURLError):
        fetch_url_pinned("https://example.com/", resolver=resolver, transport=transport)
