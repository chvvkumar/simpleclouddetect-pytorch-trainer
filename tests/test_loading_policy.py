from cloudtrainer.trainer import resolve_loading


def test_default_is_in_process_with_cache():
    # Default avoids forking workers from the threaded server; cache gives speed.
    nw, cache = resolve_loading({}, n_train_items=1000, total_ram_gb=47)
    assert nw == 0
    assert cache is True


def test_explicit_workers_disable_cache():
    # If a user opts into workers, the per-worker cache would OOM, so disable it.
    nw, cache = resolve_loading({"num_workers": 8}, n_train_items=1000, total_ram_gb=47)
    assert nw == 8
    assert cache is False


def test_cache_capped_relative_to_ram():
    # 39k images ~= 10.7GB fits under 40% of 47GB -> cached.
    _, cache = resolve_loading({}, n_train_items=39_619, total_ram_gb=47)
    assert cache is True
    # ...but not on a small-RAM box (40% of 8GB = 3.2GB) -> disabled.
    _, cache_small = resolve_loading({}, n_train_items=39_619, total_ram_gb=8)
    assert cache_small is False


def test_cache_can_be_forced_off():
    _, cache = resolve_loading({"cache_ram": False}, n_train_items=100, total_ram_gb=47)
    assert cache is False
