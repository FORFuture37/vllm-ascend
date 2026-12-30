# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Admission and wire identity for token-interleaved MLA pages."""

import hashlib
import json
from typing import Any


def supports_pooled_flashmla(config: Any, *, kernel_block_size: int) -> bool:
    """Check the raw-page capabilities of both children without changing their priority."""
    transfer = getattr(config, "kv_transfer_config", None)
    if getattr(transfer, "kv_connector", None) != "MultiConnector":
        return False
    role = getattr(transfer, "kv_role", None)
    if role not in ("kv_producer", "kv_consumer") or getattr(transfer, "kv_connector_module_path", None) is not None:
        return False
    producer = role == "kv_producer"
    extra = transfer.kv_connector_extra_config
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if not isinstance(children, list):
        return False
    options = {}
    for child in children:
        if not isinstance(child, dict):
            return False
        name = child.get("kv_connector")
        params = child.get("kv_connector_extra_config", {})
        if (
            name not in ("MooncakeConnectorV2", "AscendStoreConnector")
            or name in options
            or child.get("kv_role") != role
            or child.get("kv_connector_module_path") is not None
            or not isinstance(params, dict)
        ):
            return False
        options[name] = params
    if len(options) != 2:
        return False
    pd = options["MooncakeConnectorV2"]
    store = options["AscendStoreConnector"]
    return (
        pd.get("use_layerwise") is True
        and pd.get("kv_transform") is None
        and store.get("backend") == "memcache"
        and store.get("use_layerwise", False) is producer
        and store.get("enable_lookup", producer) is producer
        and store.get("save_decode_cache", False) is False
        and "store_tp_size" not in store
        and "layerwise_num_shared_buffers" not in store
        and config.cache_config.block_size > 0
        and config.cache_config.block_size % kernel_block_size == 0
        and getattr(config.cache_config, "cache_dtype", "auto") in ("auto", "bfloat16")
        and not config.additional_config.get("enable_kvpp", False)
    )


def flashmla_layout_id(spec: Any, *, kernel_block_size: int | None = None) -> str | None:
    """Identify the payload, excluding local page padding."""
    if getattr(spec, "mla_cache_layout", None) != "token_interleaved":
        return None
    # Peers can aggregate different numbers of kernel pages into a manager block.
    block_size = kernel_block_size if kernel_block_size is not None else spec.block_size
    return f"mla-v1-{spec.dtype}-{block_size}x{spec.num_kv_heads}x{spec.kv_lora_rank}+{spec.qk_rope_head_dim}"


def flashmla_namespace(cache_config: Any, namespace: str) -> str:
    """Separate mixed layouts even when two pages have identical byte counts."""
    # The scheduler and all PP stages must hash the same unprojected layers.
    groups = getattr(cache_config, "global_kv_cache_groups", ()) or cache_config.kv_cache_groups
    layouts = sorted(
        (index, name, layout)
        for index, group in enumerate(groups)
        for name, spec in getattr(group, "kv_cache_specs", {}).items()
        if (layout := flashmla_layout_id(spec)) is not None
    )
    if not layouts:
        return namespace
    digest = hashlib.sha256(json.dumps(layouts).encode()).hexdigest()[:32]
    return f"{namespace}:mla-{digest}" if namespace else f"mla-{digest}"


def validate_flashmla_binding(spec: Any, caches: Any, num_blocks: int, layer: str) -> None:
    """Allow a padded outer stride but require one dense payload per page."""
    if len(caches) != 1 or len(caches[0].shape) != 4:
        raise ValueError(f"Invalid token-interleaved MLA cache binding for {layer}")
    cache = caches[0]
    pages, tokens, heads, width = cache.shape
    if (
        tokens <= 0
        or pages <= 0
        or spec.block_size % tokens
        or pages != num_blocks * (spec.block_size // tokens)
        or heads != spec.num_kv_heads
        or width != spec.kv_lora_rank + spec.qk_rope_head_dim
        or cache.dtype != spec.dtype
        or not cache[0].is_contiguous()
        or cache.stride(0) < tokens * heads * width
    ):
        raise ValueError(f"Invalid token-interleaved MLA cache binding for {layer}")


def validate_flashmla_peer(local: Any, remote: Any, layer: str) -> None:
    """Compare matched layers before reusing transfer plans or moving bytes."""
    expected = getattr(local, "flashmla_layouts", {}).get(layer)
    actual = getattr(remote, "flashmla_layouts", {}).get(layer)
    if expected != actual:
        raise ValueError(f"Mooncake MLA layout mismatch for {layer}: {expected} vs {actual}")
