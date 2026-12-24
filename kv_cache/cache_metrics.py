"""Helpers for cache memory measurement and runtime metadata."""
import importlib.metadata

import torch


def cache_payload_bytes(cache):
    """Count GPU storage reachable from cached keys, values and quantization metadata."""
    seen = {}

    def visit(obj):
        if isinstance(obj, torch.Tensor) and obj.is_cuda:
            storage = obj.untyped_storage()
            if storage.nbytes():
                seen[storage.data_ptr()] = storage.nbytes()
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)

    for layer in cache.layers:
        for attr in ("keys", "values", "_quantized_keys", "_quantized_values"):
            visit(getattr(layer, attr, None))
    return sum(seen.values())


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
