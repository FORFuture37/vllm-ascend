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


class PageConnector:
    @classmethod
    def supports_flashmla_pages(cls, config):
        return config.kv_transfer_config.supported


@pytest.mark.parametrize("block_size", [128, 256, 384])
@pytest.mark.parametrize("supported", [True, False, None, "yes"])
def test_admission_uses_resolved_class(monkeypatch, block_size, supported):
    from vllm_ascend.core import flashmla_layout

    transfer = SimpleNamespace(supported=supported)
    config = SimpleNamespace(
        kv_transfer_config=transfer,
        additional_config={},
        cache_config=SimpleNamespace(block_size=block_size),
    )
    monkeypatch.setattr(flashmla_layout, "_resolve_connector", lambda cfg: PageConnector if cfg is transfer else object)
    assert supports_pooled_flashmla(config, kernel_block_size=128) is (supported is True)
    monkeypatch.setattr(flashmla_layout, "_resolve_connector", lambda cfg: object)
    assert not supports_pooled_flashmla(config, kernel_block_size=128)


@pytest.mark.parametrize(
    "size,dtype,kvpp", [(64, "auto", False), (192, "auto", False), (128, "fp8", False), (128, "auto", True)]
)
def test_incompatible_cache_falls_back_before_resolving_connector(size, dtype, kvpp):
    config = SimpleNamespace(
        kv_transfer_config=object(),
        additional_config={"enable_kvpp": kvpp},
        cache_config=SimpleNamespace(block_size=size, cache_dtype=dtype),
    )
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
