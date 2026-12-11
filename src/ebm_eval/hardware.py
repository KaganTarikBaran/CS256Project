from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .config import (
    HARDWARE_PROFILES,
    PRECISION_TIERS,
    HardwareProfile,
)


@dataclass(frozen=True)
class TierHardwareAlignment:
    tier: str
    quant_tag: str
    bits: int
    memory_gb: float
    device_key: str
    device_name: str
    total_ram_gb: float
    usable_app_ram_gb: float
    fits_device: bool
    headroom_gb: float


def evaluate_hardware_alignment(
    profile_keys: Optional[Sequence[str]] = None,
    measured_memory_gb: Optional[Dict[str, float]] = None,
) -> Dict[str, List[TierHardwareAlignment]]:
    keys = list(profile_keys) if profile_keys else list(HARDWARE_PROFILES.keys())
    measured = measured_memory_gb or {}
    alignment: Dict[str, List[TierHardwareAlignment]] = {}

    for key in keys:
        profile: HardwareProfile = HARDWARE_PROFILES[key]
        entries: List[TierHardwareAlignment] = []
        for tier in PRECISION_TIERS:
            mem_gb = float(measured.get(tier.name, tier.estimated_memory_gb))
            headroom = round(profile.usable_app_ram_gb - mem_gb, 2)
            entries.append(
                TierHardwareAlignment(
                    tier=tier.name,
                    quant_tag=tier.quant_tag,
                    bits=tier.bits,
                    memory_gb=round(mem_gb, 2),
                    device_key=profile.key,
                    device_name=profile.display_name,
                    total_ram_gb=profile.total_ram_gb,
                    usable_app_ram_gb=profile.usable_app_ram_gb,
                    fits_device=mem_gb <= profile.usable_app_ram_gb,
                    headroom_gb=headroom,
                )
            )
        alignment[key] = entries

    return alignment


def highest_feasible_tier(
    profile_key: str,
    measured_memory_gb: Optional[Dict[str, float]] = None,
) -> Optional[TierHardwareAlignment]:
    entries = evaluate_hardware_alignment(
        profile_keys=[profile_key],
        measured_memory_gb=measured_memory_gb,
    )[profile_key]
    for entry in entries:
        if entry.fits_device:
            return entry
    return None
