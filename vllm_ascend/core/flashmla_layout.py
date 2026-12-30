# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Admission and wire identity for token-interleaved MLA pages."""

import hashlib
import json
from typing import Any


def connector_supports_flashmla(connector: type, config: Any) -> bool:
    """Opt in only when the connector preserves token order and isolates incompatible pages."""
    check = getattr(connector, "supports_flashmla_pages", None)
    return callable(check) and check(config) is True


def supports_pooled_flashmla(config: Any, *, kernel_block_size: int) -> bool:
    """Ask the configured connector without constructing workers or opening a store."""
    transfer = getattr(config, "kv_transfer_config", None)
    if (
        transfer is None
        or config.cache_config.block_size <= 0
        or config.cache_config.block_size % kernel_block_size
        or getattr(config.cache_config, "cache_dtype", "auto") not in ("auto", "bfloat16")
        or (config.additional_config or {}).get("enable_kvpp", False)
    ):
        return False

    return connector_supports_flashmla(_resolve_connector(transfer), config)


def _resolve_connector(transfer: Any) -> type:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    return KVConnectorFactory.get_connector_class(transfer)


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
