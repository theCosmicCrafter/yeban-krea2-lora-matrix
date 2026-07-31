"""HTTP routes for the Krea2 matrix UI: block coverage + LoRA cache control.

Kept separate from krea2_lora_coverage.py so the pure parsing logic stays
importable and testable without a running ComfyUI server.
"""

import asyncio
import gc
import os

from aiohttp import web
from server import PromptServer

from .krea2_lora_coverage import coverage_for_lora
from .krea2_lora_energy import energy_for_loras
from .krea2_lora_dynamic_group_loader_v3 import KREA2_LAYER_RANGES


def _cache_owners():
    """Live loader instances holding a loaded_loras dict.

    ComfyUI reuses node instances, so those caches keep entire LoRA state_dicts
    alive for the whole process.  With several maxrank256 files that is multiple
    GB of RAM that never comes back on its own.  Discovered through the GC graph
    because the loaders keep no instance registry.
    """
    from .lora_power_normalized_loader import LoraNormalizationMixin

    owners = []
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, LoraNormalizationMixin):
                continue
            cache = getattr(obj, "loaded_loras", None)
        except Exception:  # noqa: BLE001 - a gc walk must never break a request
            continue
        if isinstance(cache, dict):
            owners.append(cache)
    return owners


def lora_cache_stats():
    caches = _cache_owners()
    files, tensors = set(), 0
    for cache in caches:
        for path, entry in cache.items():
            files.add(path)
            try:
                tensors += len(entry[0])
            except Exception:  # noqa: BLE001
                pass
    return {
        "instances": len(caches),
        "files": len(files),
        "tensors": tensors,
        "names": sorted(os.path.basename(path) for path in files),
    }


def clear_lora_cache():
    before = lora_cache_stats()
    for cache in _cache_owners():
        cache.clear()
    gc.collect()
    return {"before": before, "after": lora_cache_stats()}


async def krea2_lora_coverage(request):
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        payload = {}
    names = payload.get("loras")
    names = names if isinstance(names, list) else []
    result = {}
    for name in names[:64]:
        if isinstance(name, str) and name:
            result[name] = coverage_for_lora(name)
    return web.json_response({"coverage": result, "segment_count": len(KREA2_LAYER_RANGES)})


async def krea2_lora_energy(request):
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001
        payload = {}
    names = payload.get("loras")
    names = names if isinstance(names, list) else []
    names = [name for name in names[:64] if isinstance(name, str) and name]
    # Tensor reads and Gram products are CPU-bound. Keep them off the aiohttp
    # event loop and sequential inside the worker to avoid RAM spikes.
    result = await asyncio.to_thread(energy_for_loras, names)
    return web.json_response({"energy": result, "analysis_kind": "structural_delta_energy"})


async def krea2_lora_cache_stats(request):
    return web.json_response(lora_cache_stats())


async def krea2_lora_cache_clear(request):
    return web.json_response(clear_lora_cache())


def register_routes():
    """Register routes when ComfyUI's PromptServer is available.

    Keeping registration explicit lets the package be imported by unit tests
    and metadata tools before a live PromptServer instance exists.
    """
    prompt_server = getattr(PromptServer, "instance", None)
    if prompt_server is None:
        return False
    prompt_server.routes.post("/yeban/krea2_lora_coverage")(krea2_lora_coverage)
    prompt_server.routes.post("/yeban/krea2_lora_energy")(krea2_lora_energy)
    prompt_server.routes.get("/yeban/krea2_lora_cache")(krea2_lora_cache_stats)
    prompt_server.routes.post("/yeban/krea2_lora_cache_clear")(krea2_lora_cache_clear)
    return True


ROUTES_REGISTERED = register_routes()
