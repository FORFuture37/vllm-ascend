# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Admission and wire identity for token-interleaved MLA pages."""

import hashlib
import json
from typing import Any


def supports_pooled_flashmla(config: Any) -> bool:
    """Check the original connector composition before MultiConnector splits it.

    Only replicated draft pages on the validated Push + Memcache topology
    are eligible. Other configurations keep their existing layout policy.
    """
    transfer = getattr(config, "kv_transfer_config", None)
    if getattr(transfer, "kv_connector", None) != "MultiConnector":
        return False
    role = getattr(transfer, "kv_role", None)
    if role not in ("kv_producer", "kv_consumer") or getattr(transfer, "kv_connector_module_path", None) is not None:
        return False
    producer = role == "kv_producer"
    extra = transfer.kv_connector_extra_config
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if not isinstance(children, list) or len(children) != 2:
        return False
    for child, name in zip(children, ("MooncakeConnectorV2", "AscendStoreConnector")):
        if (
            not isinstance(child, dict)
            or child.get("kv_connector") != name
            or child.get("kv_role") != role
            or child.get("kv_connector_module_path") is not None
            or not isinstance(child.get("kv_connector_extra_config", {}), dict)
        ):
            return False
    pd, store = (child.get("kv_connector_extra_config", {}) for child in children)
    parallel = config.parallel_config
    return (
        pd.get("use_layerwise") is True
        and pd.get("kv_transform") is None
        and store.get("backend") == "memcache"
        and store.get("use_layerwise", False) is producer
        and store.get("enable_lookup", producer) is producer
        and store.get("save_decode_cache", False) is False
        and "store_tp_size" not in store
        and "layerwise_num_shared_buffers" not in store
        and parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.tensor_parallel_size == 4
        and parallel.prefill_context_parallel_size == (2 if producer else 1)
        and config.cache_config.block_size == 128
        and getattr(config.cache_config, "cache_dtype", "auto") in ("auto", "bfloat16")
        and not config.additional_config.get("enable_kvpp", False)
    )


def flashmla_layout_id(spec: Any) -> str | None:
    """Identify the payload, excluding local page padding."""
    if getattr(spec, "mla_cache_layout", None) != "token_interleaved":
        return None
    return f"mla-v1-{spec.dtype}-{spec.block_size}x{spec.num_kv_heads}x{spec.kv_lora_rank}+{spec.qk_rope_head_dim}"


def flashmla_namespace(groups: Any, namespace: str) -> str:
    """Separate mixed layouts even when two pages have identical byte counts."""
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
    width = spec.kv_lora_rank + spec.qk_rope_head_dim
    if (
        len(caches) != 1
        or caches[0].dtype != spec.dtype
        or tuple(caches[0].shape) != (num_blocks, spec.block_size, spec.num_kv_heads, width)
        or not caches[0][0].is_contiguous()
        or caches[0].stride(0) < spec.block_size * spec.num_kv_heads * width
    ):
        raise ValueError(f"Invalid token-interleaved MLA cache binding for {layer}")


def validate_flashmla_peer(local: Any, remote: Any, layer: str) -> None:
    """Compare matched layers before reusing transfer plans or moving bytes."""
    expected = getattr(local, "flashmla_layouts", {}).get(layer)
    actual = getattr(remote, "flashmla_layouts", {}).get(layer)
    if expected != actual:
        raise ValueError(f"Mooncake MLA layout mismatch for {layer}: {expected} vs {actual}")
