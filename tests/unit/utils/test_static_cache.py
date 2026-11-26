# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.accelerator import get_accelerator
from deepspeed.utils.static_cache import DeepSpeedStaticCache, DeepSpeedStaticLayer, hybrid_gdn_state_shapes


@pytest.mark.parametrize("position, expected", [(None, 0), (0, 0), (3, 3), ([1, 3, -1], 3)])
def test_static_cache_query_offset_precedes_current_write(position, expected):
    config = type("Config", (), {"num_hidden_layers": 2, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config, batch_size=3, max_cache_len=6, device="cpu", dtype=torch.float32)
    if position is not None:
        cache.set_write_position(torch.tensor(position, dtype=torch.long))

    for layer_idx in range(2):
        assert cache.get_query_offset(layer_idx) == expected
        if position is not None:
            assert cache.get_seq_length(layer_idx) == expected + 1
    assert cache.get_query_offset(2) == 0


@pytest.mark.parametrize("position, allowed", [
    (None, [[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]),
    (2, [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]]),
    ([1, 3], [[1, 1, 1, 1, 0, 0]]),
])
def test_static_cache_query_offset_builds_native_causal_mask(position, allowed):
    from transformers import LlamaConfig
    from transformers.cache_utils import Cache

    if not hasattr(Cache, "get_query_offset"):
        pytest.skip("requires Transformers cache query-offset API")

    from transformers.masking_utils import create_causal_mask

    config = LlamaConfig(num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, hidden_size=2)
    config._attn_implementation = "eager"
    cache = DeepSpeedStaticCache(config, batch_size=2, max_cache_len=6, device="cpu", dtype=torch.float32)
    if position is not None:
        cache.set_write_position(torch.tensor(position, dtype=torch.long))

    mask = create_causal_mask(config, torch.zeros((2, len(allowed), 2)), attention_mask=None, past_key_values=cache)

    expected = torch.tensor(allowed, dtype=torch.bool).expand(2, 1, -1, -1)
    assert torch.equal(mask == 0, expected)


def test_static_cache_query_offset_supports_graph_replay():
    accelerator = get_accelerator()
    graph = accelerator.create_graph()
    if graph is None:
        pytest.skip("requires graph capture")

    config = type("Config", (), {"num_hidden_layers": 1})()
    cache = DeepSpeedStaticCache(config, max_cache_len=6)
    positions = torch.tensor([1, 2], device=accelerator.device_name())
    cache.set_write_position(positions)
    with accelerator.capture_to_graph(graph):
        allowed = torch.arange(6, device=positions.device) <= cache.get_query_offset()

    positions.copy_(torch.tensor([3, 4], device=positions.device))
    accelerator.replay_graph(graph)

    assert allowed.tolist() == [True, True, True, True, True, False]


def test_static_layer_supports_per_row_decode_positions():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((2, 1, 1, 2))
    values = torch.zeros_like(keys)
    layer.lazy_initialization(keys, values)
    layer.set_write_position(torch.tensor([1, 3], dtype=torch.long))

    keys[:, :, 0, :] = torch.tensor([[[2.0, 2.0]], [[4.0, 4.0]]])
    values.copy_(keys * 10)
    layer.update(keys, values)

    assert layer.keys[0, 0, 1].tolist() == [2.0, 2.0]
    assert layer.keys[1, 0, 3].tolist() == [4.0, 4.0]
    # transformers >= 5.20 protocol: seq_length counts the slot being
    # written (write_position + 1); position math uses get_query_offset()
    assert torch.equal(layer.get_seq_length(), torch.tensor([2, 4]))


def test_static_layer_per_row_positions_support_graph_replay():
    accelerator = get_accelerator()
    graph = accelerator.create_graph()
    if graph is None:
        pytest.skip("requires graph capture")

    device = accelerator.device_name()
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.ones((2, 1, 1, 2), device=device)
    values = keys * 10
    positions = torch.tensor([0, 1], dtype=torch.long, device=device)
    layer.set_write_position(positions)
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())
    with accelerator.stream(stream):
        layer.update(keys, values)
    accelerator.current_stream().wait_stream(stream)

    with accelerator.capture_to_graph(graph):
        layer.update(keys, values)

    positions.copy_(torch.tensor([2, 3], dtype=torch.long, device=device))
    keys.fill_(2)
    values.fill_(20)
    accelerator.replay_graph(graph)

    assert layer.keys[0, 0, 2].tolist() == [2.0, 2.0]
    assert layer.keys[1, 0, 3].tolist() == [2.0, 2.0]
    assert layer.values[0, 0, 2].tolist() == [20.0, 20.0]
    assert layer.values[1, 0, 3].tolist() == [20.0, 20.0]


@pytest.mark.parametrize("position", [-1, 4])
def test_static_layer_rejects_out_of_bounds_per_row_positions(position):
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((1, 1, 1, 2))
    layer.set_write_position(torch.tensor([position], dtype=torch.long))
    with pytest.raises(ValueError, match="within the cache bounds"):
        layer.update(keys, keys)


def test_static_cache_compact_preserves_rows_and_positions():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=3,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    cache.set_write_position(torch.tensor([1, 2, 3], dtype=torch.long))
    layer = cache.layers[0]
    layer.keys[:, 0, 0, :] = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    layer.values.copy_(layer.keys)

    cache.compact(torch.tensor([2, 0], dtype=torch.long))

    assert layer.keys[:2, 0, 0, 0].tolist() == [30.0, 10.0]
    assert cache.get_seq_length().item() == 4
    assert layer.keys[2].abs().sum().item() == 0


def test_static_cache_compact_identity_keeps_active_rows_and_clears_tail():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=3,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    cache.set_write_position(torch.tensor([1, 2, 3], dtype=torch.long))
    layer = cache.layers[0]
    layer.keys[:, 0, 0, :] = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    layer.values.copy_(layer.keys)

    cache.compact(torch.tensor([0, 1], dtype=torch.long))

    assert layer.keys[:2, 0, 0, 0].tolist() == [10.0, 20.0]
    # cleared rows reset to -1 (the empty-row marker used at cache init)
    assert layer.get_seq_length().tolist() == [2, 3, 0]
    assert layer.keys[2].abs().sum().item() == 0


def test_static_cache_trim_left_shifts_values_and_clears_tail():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 1})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=1,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    layer = cache.layers[0]
    layer.keys[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    layer.values.copy_(layer.keys)

    cache.trim_left(1)

    assert layer.keys[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]
    assert layer.values[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]


def test_static_layer_rejects_mismatched_per_row_positions():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((2, 1, 1, 2))
    layer.lazy_initialization(keys, keys)
    layer.set_write_position(torch.tensor([1], dtype=torch.long))
    with pytest.raises(ValueError, match="cover the active batch size"):
        layer.update(keys, keys)


def test_static_layer_accepts_active_prefix_of_cache_rows():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((3, 1, 1, 2))
    layer.lazy_initialization(keys, keys)
    layer.set_write_position(torch.tensor([1, 2, -1], dtype=torch.long))
    active_keys = torch.ones((2, 1, 1, 2))

    layer.update(active_keys, active_keys)

    assert layer.keys[:2, 0, 1:3].sum().item() == 4


def test_hybrid_cache_exposes_hf_gdn_protocol():
    """HF >= 5.19 GDN forwards fetch state through get_conv_state/
    get_recurrent_state and branch on is_recording_past — the top-level
    cache must delegate these to the bound hybrid slots. A regression here
    crashes every graph-capture rollout that leaves use_segki off."""
    from types import SimpleNamespace

    config = type(
        "Config", (), {
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "hidden_size": 2,
            "layer_types": ["linear_attention", "full_attention"],
        })()
    cache = DeepSpeedStaticCache(config=config, batch_size=1, max_cache_len=4, device="cpu", dtype=torch.float32)
    conv = torch.zeros(1)
    rec = torch.zeros(1, 2)
    slot = SimpleNamespace(conv_states={0: conv},
                           recurrent_states={0: rec},
                           is_recording_past=lambda state_idx=0: False)
    cache.layers[0].bind(slot)

    assert cache.get_conv_state(0) is conv
    assert cache.get_recurrent_state(0) is rec
    assert cache.is_recording_past(0) is False
    # KV layers carry no GDN notion; the behavioral query answers False
    # instead of raising so generic per-layer probing stays safe.
    assert cache.is_recording_past(1) is False


def test_static_cache_memory_skips_layers_without_kv():
    config = type("Config", (), {"num_hidden_layers": 2})()
    cache = DeepSpeedStaticCache(config, max_cache_len=4)
    keys = torch.zeros((2, 3, 1, 5), dtype=torch.float16)
    values = torch.zeros((2, 3, 1, 7), dtype=torch.float16)
    cache.layers[0].lazy_initialization(keys, values, max_batch_size=4)

    # Only layer 0 holds KV: 4 rows x 3 heads x 4 positions x (5 key + 7 value dims) x 2 bytes.
    assert cache.memory_bytes() == 4 * 3 * 4 * (5 + 7) * 2


@pytest.mark.parametrize("per_row_decode", [False, True])
def test_static_layer_accepts_values_in_a_different_dtype_than_keys(per_row_decode):
    # Under autocast, rotary embeddings promote bf16 key projections to fp32 while the value
    # projections stay bf16, so one update carries keys and values of different dtypes (#9102).
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    seq_len = 1 if per_row_decode else 3
    keys = torch.randn((2, 1, seq_len, 2), dtype=torch.float32)
    values = torch.randn((2, 1, seq_len, 2), dtype=torch.bfloat16)
    if per_row_decode:
        layer.lazy_initialization(keys, values)
        layer.set_write_position(torch.tensor([0, 2]))

    cached_keys, cached_values = layer.update(keys, values)

    assert cached_values.dtype == torch.float32
    if per_row_decode:
        written = cached_values[torch.arange(2), :, torch.tensor([0, 2]), :]
        assert torch.equal(written, values[:, :, 0, :].float())
    else:
        assert torch.equal(cached_values[:, :, :seq_len, :], values.float())
        assert torch.equal(cached_keys[:, :, :seq_len, :], keys)


# -- GDN state pool (continuous batching for hybrid models) ---------------


def _hybrid_config():
    return type(
        "Config", (), {
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "hidden_size": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 3,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
        })()


def _fake_hf_gdn_slot(n_rows):
    """A prefill cache's linear-attention slot after one prefill: per-row
    conv/recurrent states plus the HF has_previous_state flag."""
    from types import SimpleNamespace

    conv_shape, rec_shape = hybrid_gdn_state_shapes(_hybrid_config(), n_rows)
    conv = torch.arange(torch.tensor(conv_shape).prod(), dtype=torch.float32).reshape(conv_shape)
    rec = torch.arange(torch.tensor(rec_shape).prod(), dtype=torch.float32).reshape(rec_shape)
    return SimpleNamespace(conv_states={0: conv}, recurrent_states={0: rec}, has_previous_state={0: True})


def _hybrid_cache(batch_size=1, max_cache_len=4):
    cache = DeepSpeedStaticCache(_hybrid_config(),
                                 batch_size=batch_size,
                                 max_cache_len=max_cache_len,
                                 device="cpu",
                                 dtype=torch.float32)
    return cache


def test_gdn_pool_adopts_config_shapes_and_stays_zeroed():
    cache = _hybrid_cache()
    assert cache.has_gdn_layers
    cache.adopt_gdn_pools(4, "cpu", torch.float32)
    cache.adopt_gdn_pools(4, "cpu", torch.float32)  # idempotent
    slot = cache.layers[0]

    conv_shape, rec_shape = hybrid_gdn_state_shapes(_hybrid_config(), 4)
    assert tuple(slot.conv_states[0].shape) == conv_shape
    assert tuple(slot.recurrent_states[0].shape) == rec_shape
    assert slot.conv_states[0].abs().sum().item() == 0
    assert slot.has_previous_state[0] is False
    assert slot.is_initialized is True
    # Pooled state is always the live decode state, so the layer-level flag
    # the fused GDN kernels check must stay off.
    assert slot.record_past is False
    # float32: the two pools' elements.
    assert slot.memory_bytes() == (torch.tensor(conv_shape).prod() + torch.tensor(rec_shape).prod()) * 4
    # The pool starts at the full width; continuous decode narrows it.
    assert slot.active_width() == 4
    assert cache.memory_bytes() >= slot.memory_bytes()


def test_gdn_pool_copies_prefill_state_into_target_row():
    cache = _hybrid_cache()
    hf_slot = _fake_hf_gdn_slot(3)
    cache.adopt_gdn_pools(4, "cpu", torch.float32)
    slot = cache.layers[0]
    slot.copy_state_from(hf_slot, 0, 1)

    assert torch.equal(slot.conv_states[0][1], hf_slot.conv_states[0][0])
    assert torch.equal(slot.recurrent_states[0][1], hf_slot.recurrent_states[0][0])
    assert slot.has_previous_state[0] is True
    # untouched rows stay zero
    assert slot.conv_states[0][0].abs().sum().item() == 0
    assert slot.conv_states[0][2].abs().sum().item() == 0


def test_gdn_pool_returns_none_state_until_a_prefill_lands():
    cache = _hybrid_cache()
    cache.adopt_gdn_pools(2, "cpu", torch.float32)

    assert cache.get_conv_state(0) is None
    assert cache.get_recurrent_state(0) is None
    assert cache.has_previous_state(0) is False

    cache.layers[0].copy_state_from(_fake_hf_gdn_slot(1), 0, 0)
    cache.set_active_width(1)
    assert cache.get_conv_state(0) is not None
    assert cache.get_recurrent_state(0) is not None


def test_gdn_decode_updates_only_active_pool_rows():
    """The model's GDN decode path reads get_conv_state and updates it in
    place (causal_conv1d_update), then writes the recurrent state through
    update_recurrent_state - both must land on the active pool prefix only,
    never on retired or not-yet-prefilled rows."""
    cache = _hybrid_cache()
    hf_slot = _fake_hf_gdn_slot(3)
    cache.adopt_gdn_pools(3, "cpu", torch.float32)
    slot = cache.layers[0]
    for row in range(3):
        slot.copy_state_from(hf_slot, row, row)
    cache.set_active_width(2)

    conv = cache.get_conv_state(0)
    conv.copy_(torch.full_like(conv, 7.0))  # the in-place update decode performs
    assert torch.equal(cache.get_conv_state(0), torch.full_like(conv, 7.0))

    cache.update_recurrent_state(torch.full_like(cache.get_recurrent_state(0), 3.0), layer_idx=0)
    assert torch.equal(cache.get_recurrent_state(0), torch.full_like(cache.get_recurrent_state(0), 3.0))
    # the retired third row must not pick up the active rows' state
    cache.set_active_width(3)
    assert not torch.equal(cache.get_conv_state(0)[2], torch.full_like(cache.get_conv_state(0)[2], 7.0))
    assert not torch.equal(cache.get_recurrent_state(0)[2], torch.full_like(cache.get_recurrent_state(0)[2], 3.0))
    assert cache.is_recording_past(0) is False


def test_gdn_conv_update_follows_hf_protocol():
    """The model's GDN forward hands update_conv_state a window and runs the
    causal conv over the returned tensor: a row with a stored state gets
    state-plus-window back, a fresh row gets the window alone, and the stored
    window is left-padded when the window is shorter than the kernel."""
    cache = _hybrid_cache()
    cache.adopt_gdn_pools(1, "cpu", torch.float32)
    conv_shape, _ = hybrid_gdn_state_shapes(_hybrid_config(), 1)
    conv_dim, kernel = conv_shape[1], conv_shape[2]

    fresh = torch.ones(1, conv_dim, 2, dtype=torch.float32)
    returned = cache.update_conv_state(fresh, layer_idx=0)
    assert torch.equal(returned, fresh)
    # The stored window is left-padded up to the kernel width.
    stored = cache.get_conv_state(0).clone()
    assert torch.equal(stored[..., -2:], fresh)
    assert stored[..., :-2].abs().sum().item() == 0

    window = torch.full((1, conv_dim, 3), 5.0, dtype=torch.float32)
    returned = cache.update_conv_state(window, layer_idx=0)
    assert torch.equal(returned, torch.cat([stored, window], dim=-1))
    assert torch.equal(cache.get_conv_state(0), returned[..., -kernel:])


def test_hybrid_cache_compact_moves_gdn_pool_rows_with_kv_rows():
    cache = _hybrid_cache(batch_size=3)
    cache.set_write_position(torch.tensor([0, 1, 2], dtype=torch.long))
    kv = cache.layers[1]
    kv.lazy_initialization(torch.zeros((3, 1, 1, 2)), torch.zeros((3, 1, 1, 2)))
    kv.keys[:, 0, 0, 0] = torch.tensor([10.0, 20.0, 30.0])
    kv.values.copy_(kv.keys)
    hf_slot = _fake_hf_gdn_slot(3)
    cache.adopt_gdn_pools(3, "cpu", torch.float32)
    slot = cache.layers[0]
    for row in range(3):
        slot.copy_state_from(hf_slot, row, row)

    cache.compact(torch.tensor([2, 0], dtype=torch.long))
    cache.set_active_width(2)

    # KV and GDN rows move identically; the retired tail is cleared.
    assert kv.keys[:2, 0, 0, 0].tolist() == [30.0, 10.0]
    assert torch.equal(slot.conv_states[0][0], hf_slot.conv_states[0][2])
    assert torch.equal(slot.conv_states[0][1], hf_slot.conv_states[0][0])
    assert torch.equal(slot.recurrent_states[0][0], hf_slot.recurrent_states[0][2])
    assert torch.equal(slot.recurrent_states[0][1], hf_slot.recurrent_states[0][0])
    cache.set_active_width(3)
    assert slot.conv_states[0][2].abs().sum().item() == 0
    assert slot.recurrent_states[0][2].abs().sum().item() == 0


def test_hybrid_cache_reset_clears_gdn_pool():
    cache = _hybrid_cache()
    hf_slot = _fake_hf_gdn_slot(2)
    cache.adopt_gdn_pools(2, "cpu", torch.float32)
    slot = cache.layers[0]
    slot.copy_state_from(hf_slot, 0, 0)

    cache.reset()

    assert slot.conv_states[0].abs().sum().item() == 0
    assert slot.recurrent_states[0].abs().sum().item() == 0
    assert slot.has_previous_state[0] is False
    # The pool width is cache geometry, not state: it survives the reset so a
    # captured decode graph keeps serving its width.
    assert slot.active_width() == 2
    assert cache.get_conv_state(0) is None


def test_hybrid_cache_answers_shared_mask_queries_from_attention_layers():
    """Mask builders sample shared spans with the default layer_idx, which on a
    hybrid cache lands on a linear-attention slot. Lengths, shapes and offsets
    must come from the first attention layer (a slot has no positions of its
    own), and a direct slot query must stay callable."""
    cache = _hybrid_cache()
    cache.set_write_position(torch.tensor([2], dtype=torch.long))
    cache.layers[1].lazy_initialization(torch.zeros((1, 1, 1, 2)), torch.zeros((1, 1, 1, 2)))

    assert cache.get_query_offset(0) == cache.get_query_offset(1) == 2
    assert cache.get_max_cache_shape(0) == cache.get_max_cache_shape(1) == 4
    assert cache.get_seq_length(0) == cache.get_seq_length(1) == 3
    assert cache.get_mask_sizes(3, layer_idx=0) == cache.get_mask_sizes(3, layer_idx=1)
    assert cache.layers[0].get_query_offset() == 0


def test_hybrid_cache_trim_left_leaves_gdn_pool_untouched():
    cache = _hybrid_cache()
    kv = cache.layers[1]
    kv.lazy_initialization(torch.zeros((1, 1, 1, 1)), torch.zeros((1, 1, 1, 1)))
    kv.keys[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    kv.values.copy_(kv.keys)
    cache.adopt_gdn_pools(1, "cpu", torch.float32)
    slot = cache.layers[0]
    slot.copy_state_from(_fake_hf_gdn_slot(1), 0, 0)
    conv_before = slot.conv_states[0].clone()
    rec_before = slot.recurrent_states[0].clone()

    cache.trim_left(1)

    # KV shifts; GDN state carries no positions and must stay put.
    assert kv.keys[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]
    assert torch.equal(slot.conv_states[0], conv_before)
    assert torch.equal(slot.recurrent_states[0], rec_before)
