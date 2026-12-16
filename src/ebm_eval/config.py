from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class PrecisionTier:
    # estimated_memory_gb: weight file size from the Ollama library (larger of Qwen2.5-3B / Llama 3.2 3B)
    name: str
    quant_tag: str
    bits: int
    estimated_memory_gb: float


@dataclass(frozen=True)
class ModelFamily:
    key: str
    display_name: str
    ollama_base: str


@dataclass(frozen=True)
class HardwareProfile:
    key: str
    display_name: str
    total_ram_gb: float
    usable_app_ram_gb: float
    os_overhead_gb: float


PRECISION_TIERS: Tuple[PrecisionTier, ...] = (
    PrecisionTier(name="FP16", quant_tag="fp16", bits=16, estimated_memory_gb=6.4),
    PrecisionTier(name="INT8", quant_tag="q8_0", bits=8, estimated_memory_gb=3.4),
    PrecisionTier(name="INT4", quant_tag="q4_K_M", bits=4, estimated_memory_gb=2.0),
    PrecisionTier(name="INT3", quant_tag="q3_K_S", bits=3, estimated_memory_gb=1.5),
    PrecisionTier(name="INT2", quant_tag="q2_K", bits=2, estimated_memory_gb=1.4),
)

PRECISION_TIER_MAP: Dict[str, PrecisionTier] = {
    tier.name: tier for tier in PRECISION_TIERS
}

TIER_ORDER: Tuple[str, ...] = tuple(tier.name for tier in PRECISION_TIERS)

BASELINE_TIERS: Tuple[str, ...] = ("FP16", "INT4")
CORE_RELIABILITY_TIERS: Tuple[str, ...] = ("FP16", "INT8", "INT4")

MODEL_FAMILIES: Dict[str, ModelFamily] = {
    "qwen2.5-3b": ModelFamily(
        key="qwen2.5-3b",
        display_name="Qwen2.5-3B",
        ollama_base="qwen2.5:3b-instruct",
    ),
    "llama3.2-3b": ModelFamily(
        key="llama3.2-3b",
        display_name="Llama 3.2 3B",
        ollama_base="llama3.2:3b-instruct",
    ),
}

DEFAULT_PROPOSED_USER_SIMULATOR = "llama3.1:8b"
DEFAULT_BASELINE_USER_SIMULATOR = "qwen2.5:3b-instruct-q4_K_M"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LITELLM_PREFIX = "ollama"
DEFAULT_DOMAIN = "retail"
DEFAULT_NUM_TASKS = 15
DEFAULT_MAX_ERRORS = 10
DEFAULT_STANDARD_K = 10
DEFAULT_STRICT_K = 2
DEFAULT_MAX_K = 10

HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "mobile_6gb": HardwareProfile(
        key="mobile_6gb",
        display_name="6 GB Mobile Smartphone",
        total_ram_gb=6.0,
        usable_app_ram_gb=3.5,
        os_overhead_gb=2.5,
    ),
    "mobile_8gb": HardwareProfile(
        key="mobile_8gb",
        display_name="8 GB Mobile Smartphone",
        total_ram_gb=8.0,
        usable_app_ram_gb=5.0,
        os_overhead_gb=3.0,
    ),
    "laptop_16gb": HardwareProfile(
        key="laptop_16gb",
        display_name="16 GB Consumer Laptop",
        total_ram_gb=16.0,
        usable_app_ram_gb=10.0,
        os_overhead_gb=6.0,
    ),
    "workstation_48gb": HardwareProfile(
        key="workstation_48gb",
        display_name="Apple M3 Max (48 GB)",
        total_ram_gb=48.0,
        usable_app_ram_gb=36.0,
        os_overhead_gb=12.0,
    ),
}

RETAIL_TOOL_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "calculate": ("expression",),
    "cancel_pending_order": ("order_id", "reason"),
    "exchange_delivered_order_items": (
        "order_id",
        "item_ids",
        "new_item_ids",
        "payment_method_id",
    ),
    "find_user_id_by_email": ("email",),
    "find_user_id_by_name_zip": ("first_name", "last_name", "zip"),
    "get_order_details": ("order_id",),
    "get_product_details": ("product_id",),
    "get_user_details": ("user_id",),
    "list_all_product_types": (),
    "modify_pending_order_address": (
        "order_id",
        "address1",
        "address2",
        "city",
        "state",
        "country",
        "zip",
    ),
    "modify_pending_order_items": (
        "order_id",
        "item_ids",
        "new_item_ids",
        "payment_method_id",
    ),
    "modify_pending_order_payment": ("order_id", "payment_method_id"),
    "modify_user_address": (
        "user_id",
        "address1",
        "address2",
        "city",
        "state",
        "country",
        "zip",
    ),
    "return_delivered_order_items": ("order_id", "item_ids", "payment_method_id"),
    "think": ("thought",),
    "transfer_to_human_agents": ("summary",),
}

RETAIL_TOOLS = frozenset(RETAIL_TOOL_SCHEMAS.keys())


def resolve_ollama_model_tag(model_key: str, tier_name: str) -> str:
    family = MODEL_FAMILIES[model_key]
    tier = PRECISION_TIER_MAP[tier_name.upper()]
    return f"{family.ollama_base}-{tier.quant_tag}"


def resolve_litellm_model_id(ollama_tag: str, prefix: str = DEFAULT_LITELLM_PREFIX) -> str:
    cleaned = prefix.strip("/")
    if not cleaned:
        return ollama_tag
    if ollama_tag.startswith(f"{cleaned}/"):
        return ollama_tag
    return f"{cleaned}/{ollama_tag}"


def normalize_tier_name(raw_tier: str) -> str:
    upper = raw_tier.strip().upper()
    if upper in PRECISION_TIER_MAP:
        return upper
    lower = raw_tier.strip().lower()
    for tier in PRECISION_TIERS:
        if tier.quant_tag.lower() == lower or lower.endswith(tier.quant_tag.lower()):
            return tier.name
    raise ValueError(f"Unknown precision tier: {raw_tier}")
