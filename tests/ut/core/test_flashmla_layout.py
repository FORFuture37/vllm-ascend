# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest

from vllm_ascend.core.flashmla_layout import (
    flashmla_layout_id,
    flashmla_namespace,
    supports_pooled_flashmla,
    validate_flashmla_binding,
    validate_flashmla_peer,
)


def pool_config(producer=True):
    role = "kv_producer" if producer else "kv_consumer"
    children = [
        dict(kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config={"use_layerwise": True}),
        dict(
            kv_connector="AscendStoreConnector",
            kv_role=role,
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": producer},
        ),
    ]
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role=role, kv_connector="MultiConnector", kv_connector_extra_config={"connectors": children}
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=4,
            prefill_context_parallel_size=2 if producer else 1,
        ),
        additional_config={},
        cache_config=SimpleNamespace(block_size=128),
    )


@pytest.mark.parametrize("producer", [True, False])
def test_push_pool_admission(producer):
    config = pool_config(producer)
    assert supports_pooled_flashmla(config, kernel_block_size=128)
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    children.reverse()
    assert supports_pooled_flashmla(config, kernel_block_size=128)
    children.pop()
    assert not supports_pooled_flashmla(config, kernel_block_size=128)


@pytest.mark.parametrize(
    "index, change",
    [
        (0, {"use_layerwise": False}),
        (0, {"kv_transform": "compress"}),
        (1, {"backend": "mooncake"}),
        (1, {"use_layerwise": False}),
        (1, {"layerwise_num_shared_buffers": 2}),
        (1, {"save_decode_cache": True}),
    ],
)
def test_unsupported_child_falls_back(index, change):
    config = pool_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[index]["kv_connector_extra_config"].update(change)
    assert not supports_pooled_flashmla(config, kernel_block_size=128)


@pytest.mark.parametrize("block_size", [128, 256, 384])
def test_admission_needs_no_model_or_parallel_whitelist(block_size):
    config = pool_config()
    del config.parallel_config
    config.cache_config.block_size = block_size
    assert supports_pooled_flashmla(config, kernel_block_size=128)


def test_non_native_or_incompatible_cache_falls_back():
    config = pool_config()
    config.kv_transfer_config.kv_connector_module_path = "custom"
    assert not supports_pooled_flashmla(config, kernel_block_size=128)
    config = pool_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[1] = children[0]
    assert not supports_pooled_flashmla(config, kernel_block_size=128)
    config = pool_config()
    config.cache_config.cache_dtype = "fp8"
    assert not supports_pooled_flashmla(config, kernel_block_size=128)
    config = pool_config()
    config.cache_config.block_size = 64
    assert not supports_pooled_flashmla(config, kernel_block_size=128)


@pytest.fixture
def spec():
    return SimpleNamespace(
        mla_cache_layout="token_interleaved",
        block_size=128,
        num_kv_heads=1,
        dtype="bfloat16",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )


def test_cache_identity_tracks_layer_membership_and_component_split(spec):
    group = SimpleNamespace(kv_cache_specs={"draft": spec, "target": object()})
    cache = SimpleNamespace(kv_cache_groups=[group])
    original = flashmla_namespace(cache, "cp")
    assert original.startswith("cp:mla-")
    group.kv_cache_specs = {"target": object(), "draft": spec}
    assert flashmla_namespace(cache, "cp") == original
    group.kv_cache_specs = {"other": spec}
    assert flashmla_namespace(cache, "cp") != original
    group.kv_cache_specs = {"draft": spec}
    spec.kv_lora_rank, spec.qk_rope_head_dim = 448, 128
    assert flashmla_namespace(cache, "cp") != original
    spec.mla_cache_layout = "component_major"
    assert flashmla_namespace(cache, "cp") == "cp"


def test_pipeline_stages_use_global_layout(spec):
    target = SimpleNamespace(kv_cache_specs={"target": object()})
    draft = SimpleNamespace(kv_cache_specs={"draft": spec})
    cache = SimpleNamespace(kv_cache_groups=[target, draft])
    scheduler = flashmla_namespace(cache, "")
    assert scheduler
    cache.global_kv_cache_groups = cache.kv_cache_groups
    for local in ([target], [draft], []):
        cache.kv_cache_groups = local
        assert flashmla_namespace(cache, "") == scheduler


def test_wire_pages_can_match_across_different_manager_blocks(spec):
    original = flashmla_layout_id(spec, kernel_block_size=128)
    spec.block_size = 256
    assert flashmla_layout_id(spec, kernel_block_size=128) == original
    assert flashmla_layout_id(spec, kernel_block_size=64) != original
    assert flashmla_layout_id(spec) != original


def test_peer_mismatch_is_symmetric_and_layer_local(spec):
    local = SimpleNamespace(flashmla_layouts={"draft": flashmla_layout_id(spec)})
    remote = SimpleNamespace(flashmla_layouts={})
    validate_flashmla_peer(local, remote, "target")
    for src, dst in ((local, remote), (remote, local)):
        with pytest.raises(ValueError, match="draft"):
            validate_flashmla_peer(src, dst, "draft")
    remote.flashmla_layouts.update(local.flashmla_layouts)
    validate_flashmla_peer(local, remote, "draft")
    spec.dtype = "float16"
    remote.flashmla_layouts["draft"] = flashmla_layout_id(spec)
    with pytest.raises(ValueError, match="draft"):
        validate_flashmla_peer(local, remote, "draft")


@pytest.mark.parametrize("padding", [0, 256, -1])
@pytest.mark.parametrize("scale", [1, 2, 3])
def test_page_stride_and_split_views(spec, padding, scale):
    spec.block_size *= scale

    class Page:
        shape = (2 * scale, 128, 1, 576)
        dtype = spec.dtype

        def __getitem__(self, index):
            return SimpleNamespace(is_contiguous=lambda: True)

        def stride(self, dim):
            return 128 * 576 + padding

    if padding >= 0:
        validate_flashmla_binding(spec, [Page()], 2, "draft")
        with pytest.raises(ValueError, match="draft"):
            validate_flashmla_binding(spec, [Page()], 3, "draft")
    else:
        with pytest.raises(ValueError, match="draft"):
            validate_flashmla_binding(spec, [Page()], 2, "draft")
    with pytest.raises(ValueError, match="draft"):
        validate_flashmla_binding(spec, [Page(), Page()], 2, "draft")
