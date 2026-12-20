"""Public tests for Module 3 (`cache.py`)."""

from benchpipe.cache import DeterministicLRUCache, canonical_config_key


def test_canonical_key_nested_order_and_type_strictness():
    cfg_a = {"outer": {"b": 2, "a": 1}, "flag": True}
    cfg_b = {"flag": True, "outer": {"a": 1, "b": 2}}
    cfg_int = {"flag": 1, "outer": {"a": 1, "b": 2}}
    cfg_float = {"flag": 1.0, "outer": {"a": 1, "b": 2}}

    assert canonical_config_key(cfg_a) == canonical_config_key(cfg_b)
    assert canonical_config_key(cfg_a) != canonical_config_key(cfg_int)
    assert canonical_config_key(cfg_int) != canonical_config_key(cfg_float)


def test_lru_put_overwrite_refreshes_recency():
    now = [0.0]
    cache = DeterministicLRUCache(max_size=2, ttl_seconds=30.0, clock=lambda: now[0])
    cache.put({"k": "a"}, 1)
    cache.put({"k": "b"}, 2)
    # Updating "a" must refresh its LRU position so "b" is evicted when "c" arrives.
    cache.put({"k": "a"}, 10)
    cache.put({"k": "c"}, 3)

    assert cache.get({"k": "a"}) == 10
    assert cache.get({"k": "b"}) is None
    assert cache.get({"k": "c"}) == 3
