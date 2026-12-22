import pickle

from fnd.cache import RedisCache


class FakeRedis:
    def __init__(self):
        self.store = {}
    def get(self, key):
        return self.store.get(key)
    def setex(self, key, ttl, value):
        self.store[key] = value


def make_cache():
    cache = RedisCache.__new__(RedisCache)
    cache.ttl = 60
    cache.prefix = "fnd:v2:"
    cache._client = FakeRedis()
    from fnd.cache import TTLCache
    cache._fallback = TTLCache(60)
    return cache


def test_redis_cache_round_trips_json():
    cache = make_cache()
    cache.set("k", {"label": "Real", "confidence": 0.9})
    assert cache.get("k") == {"label": "Real", "confidence": 0.9}
    assert cache._client.store["fnd:v2:k"].startswith("{")


def test_redis_cache_never_unpickles_poisoned_entry():
    cache = make_cache()
    cache._client.store["fnd:v2:k"] = pickle.dumps({"label": "Fake"})
    assert cache.get("k") is None
