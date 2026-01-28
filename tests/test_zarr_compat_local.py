import types

import cellpose.contrib.distributed_segmentation as ds
import numpy as np
import pytest


def test_make_directory_store_prefers_root(monkeypatch):
    class Dummy:
        def __init__(self, path):
            self.path = path

    # Simulate zarr exposing DirectoryStore at module root
    monkeypatch.setattr(ds, "zarr", types.SimpleNamespace(DirectoryStore=Dummy))
    store = ds._make_directory_store("/tmp/foo")
    assert isinstance(store, Dummy)
    assert store.path == "/tmp/foo"


def test_make_directory_store_fallback_to_storage(monkeypatch):
    class Dummy2:
        def __init__(self, path):
            self.path = path

    storage_ns = types.SimpleNamespace(DirectoryStore=Dummy2)
    # Simulate zarr exposing storage.DirectoryStore only
    monkeypatch.setattr(ds, "zarr", types.SimpleNamespace(storage=storage_ns))
    store = ds._make_directory_store("/tmp/bar")
    assert isinstance(store, Dummy2)
    assert store.path == "/tmp/bar"


def test_numpy_array_to_zarr_creates_zarr(tmp_path):
    arr = np.zeros((4, 4), dtype=np.uint8)
    p = str(tmp_path / "t.zarr")
    z = ds.numpy_array_to_zarr(p, arr, (2, 2))
    assert z.shape == arr.shape
    assert z.dtype == arr.dtype
