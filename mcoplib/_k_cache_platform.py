"""Private xcore dispatch for KV-cache quantization and dequantization.

Keep platform resolution within the operator so its commits are self-contained.
Resolve actual hardware ISA to a compiled platform before selecting a strategy.
"""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Optional

import torch


COMPILED_PLATFORMS = frozenset(("xcore1000", "xcore1008", "xcore1500", "xcore1600"))
C500_STRATEGY = "c500"
XCORE1600_STRATEGY = "xcore1600"

# Confirmed affiliations, independent of optimization policy. Extend only with
# SDK/runtime or authoritative mapping evidence, not minor-version truncation.
_COMPILED_PLATFORM_BY_ISA = {
    "xcore1000": "xcore1000",
    "xcore1002": "xcore1000",  # User-confirmed C550 / C500 affiliation.
    "xcore1008": "xcore1008",
    "xcore1500": "xcore1500",
    "xcore1600": "xcore1600",
}


@dataclass(frozen=True)
class DevicePlatform:
    actual_xcore: str
    compiled_platform: Optional[str]
    optimization_strategy: Optional[str]


def resolve_compiled_platform(actual_xcore: str) -> Optional[str]:
    """Layer 1: resolve confirmed affiliation without altering actual ISA."""
    return _COMPILED_PLATFORM_BY_ISA.get(actual_xcore)


def strategy_for_platform(compiled_platform: Optional[str]) -> Optional[str]:
    """Layer 2: select by compiled platform, never by the hardware version."""
    if compiled_platform == "xcore1600":
        return XCORE1600_STRATEGY
    if compiled_platform in COMPILED_PLATFORMS:
        return C500_STRATEGY
    return None


def _isa_attribute_ids(header: str):
    # Read the installed SDK's enum rather than assuming numeric IDs 6 and 7.
    header = re.sub(r"/\*.*?\*/|//[^\n]*", "", header, flags=re.S)
    match = re.search(r"enum\s+mcExtDeviceAttribute_t\s*\{([^}]+)\}", header)
    if match is None:
        raise ValueError("MACA ISA attribute enum unavailable")
    attributes = {}
    value = -1
    for entry in match.group(1).split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, separator, explicit = entry.partition("=")
        value = int(explicit.strip(), 0) if separator else value + 1
        attributes[name.strip()] = value
    return (attributes["mcExtDeviceAttributeIsaMajorVersion"],
            attributes["mcExtDeviceAttributeIsaMinorVersion"])


@lru_cache(maxsize=None)
def _runtime_isa_query(maca_path: str):
    root = Path(maca_path)
    major_id, minor_id = _isa_attribute_ids(
        (root / "include/mcr/mc_runtime_types.h").read_text())
    library = ctypes.CDLL(str(root / "lib/libmcruntime.so"))
    query = library.mcExtDeviceGetAttribute
    query.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    query.restype = ctypes.c_int
    return query, major_id, minor_id


def _query_runtime_isa(device_index: int) -> str:
    query, major_id, minor_id = _runtime_isa_query(os.environ.get("MACA_PATH", "/opt/maca"))
    major, minor = ctypes.c_int(), ctypes.c_int()
    for attribute, result in ((major_id, major), (minor_id, minor)):
        status = query(ctypes.byref(result), attribute, device_index)
        if status != 0:
            raise RuntimeError(f"MACA ISA query failed for device {device_index}: {status}")
    if not (0 <= major.value <= 99 and 0 <= minor.value <= 99):
        raise ValueError("Invalid MACA ISA version")
    return f"xcore{major.value:02d}{minor.value:02d}"


@lru_cache(maxsize=None)
def _device_platform(device_index: int) -> DevicePlatform:
    # Exceptions are not cached, so a transient query failure can recover.
    actual_xcore = _query_runtime_isa(device_index)
    compiled_platform = resolve_compiled_platform(actual_xcore)
    return DevicePlatform(actual_xcore, compiled_platform,
                          strategy_for_platform(compiled_platform))


def get_device_platform(device=None) -> Optional[DevicePlatform]:
    """Query a logical MACA device lazily; unresolved queries use caller fallback."""
    if not getattr(torch.version, "maca", None):
        return None
    try:
        if device is None:
            device_index = torch.cuda.current_device()
        elif isinstance(device, int):
            device_index = device
        else:
            device = torch.device(device)
            if device.type != "cuda":
                return None
            device_index = device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
        return _device_platform(device_index)
    except (OSError, AttributeError, KeyError, RuntimeError, ValueError):
        return None


def uses_c500_strategy(device=None) -> bool:
    platform = get_device_platform(device)
    return platform is not None and platform.optimization_strategy == C500_STRATEGY


def uses_xcore1600_strategy(device=None) -> bool:
    platform = get_device_platform(device)
    return platform is not None and platform.optimization_strategy == XCORE1600_STRATEGY
