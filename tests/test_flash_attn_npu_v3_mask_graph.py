# Copyright (c) 2026, Minghua Shen.

import pytest
import torch

from flash_attn_npu_3 import (
    fa3_custom_mask,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)


Q_LENGTHS = (3, 5)
KV_LENGTHS = (37, 64)
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 16
MAX_KV = 64


def _make_inputs(dtype, max_kv=MAX_KV, q_lengths=Q_LENGTHS, kv_lengths=KV_LENGTHS):
    assert len(q_lengths) == len(kv_lengths)
    assert max(kv_lengths) <= max_kv
    assert max_kv % BLOCK_SIZE == 0
    generator = torch.Generator().manual_seed(20261210)
    total_q = sum(q_lengths)
    query = torch.randn(total_q, NUM_HEADS, HEAD_SIZE, generator=generator).to(dtype)
    blocks_per_sequence = max_kv // BLOCK_SIZE
    num_blocks = len(q_lengths) * blocks_per_sequence
    cache_shape = (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    key_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    value_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    page_table = torch.arange(num_blocks, dtype=torch.int32).reshape(
        len(q_lengths), blocks_per_sequence
    )
    cu_seqlens_q = torch.tensor([0, *torch.tensor(q_lengths).cumsum(0).tolist()], dtype=torch.int32)
    cu_seqlens_k = torch.tensor(
        [0, *torch.tensor(kv_lengths).cumsum(0).tolist()], dtype=torch.int32
    )
    cache_seqlens = torch.tensor(kv_lengths, dtype=torch.int32)

    key_packed = []
    value_packed = []
    for batch, kv_length in enumerate(kv_lengths):
        block_indices = page_table[batch].long()[:, None] * BLOCK_SIZE
        block_indices = (block_indices + torch.arange(BLOCK_SIZE)[None, :]).flatten()
        flat_key = key_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        flat_value = value_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        key_packed.append(flat_key[block_indices][:kv_length])
        value_packed.append(flat_value[block_indices][:kv_length])

    mask = torch.zeros(total_q, max_kv, dtype=torch.int8)
    for batch, (q_length, kv_length) in enumerate(zip(q_lengths, kv_lengths)):
        q_start = int(cu_seqlens_q[batch])
        for local_row in range(q_length):
            row = q_start + local_row
            blocked = (torch.arange(kv_length) + 3 * row) % 11 == 0
            mask[row, :kv_length] = blocked.to(torch.int8)
            mask[row, kv_length:] = 1
            mask[row, 0] = 0
    # The custom-mask contract defines a fully blocked row as mean(V).
    mask[1, :] = 1
    return {
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "key_packed": torch.cat(key_packed),
        "value_packed": torch.cat(value_packed),
        "page_table": page_table,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "cache_seqlens": cache_seqlens,
        "mask": mask,
    }


def _reference(inputs, mask):
    query = inputs["query"].float()
    output = torch.empty_like(query)
    group_size = NUM_HEADS // NUM_KV_HEADS
    q_lengths = inputs["cu_seqlens_q"].diff().tolist()
    kv_lengths = inputs["cu_seqlens_k"].diff().tolist()
    for batch, (q_length, kv_length) in enumerate(zip(q_lengths, kv_lengths)):
        q_start = int(inputs["cu_seqlens_q"][batch])
        k_start = int(inputs["cu_seqlens_k"][batch])
        query_batch = query[q_start : q_start + q_length]
        key = inputs["key_packed"][k_start : k_start + kv_length].float()
        value = inputs["value_packed"][k_start : k_start + kv_length].float()
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)
        scores = torch.einsum("qhd,lhd->qhl", query_batch, key) * HEAD_SIZE**-0.5
        blocked = mask[q_start : q_start + q_length, :kv_length].bool()
        for row in range(q_length):
            if blocked[row].all():
                output[q_start + row] = value.mean(dim=0).to(query.dtype)
                continue
            row_scores = scores[row].masked_fill(blocked[row][None, :], -torch.inf)
            probabilities = torch.softmax(row_scores, dim=-1)
            output[q_start + row] = torch.einsum("hl,lhd->hd", probabilities, value)
    return output.to(query.dtype)


def _pack_keep(mask):
    """Pack int8 blocked bits into LSB-first uint8 keep bits."""
    keep = mask == 0
    total_q, width = keep.shape
    padded_width = (width + 7) // 8 * 8
    if padded_width != width:
        keep = torch.nn.functional.pad(keep, (0, padded_width - width), value=False)
    bits = keep.reshape(total_q, padded_width // 8, 8)
    packed = torch.zeros(total_q, padded_width // 8, dtype=torch.uint8)
    for bit in range(8):
        packed |= bits[:, :, bit].to(torch.uint8) << bit
    return packed


def _make_metadata(inputs, max_seqlen_q=max(Q_LENGTHS)):
    return get_scheduler_metadata(
        batch_size=inputs["page_table"].shape[0],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=BLOCK_SIZE * inputs["page_table"].shape[1],
        num_heads_q=NUM_HEADS,
        num_heads_kv=NUM_KV_HEADS,
        headdim=HEAD_SIZE,
        cache_seqlens=inputs["cache_seqlens"],
        qkv_dtype=inputs["query"].dtype,
        page_size=BLOCK_SIZE,
        causal=False,
        window_size=(-1, -1),
        cu_seqlens_q=inputs["cu_seqlens_q"],
    )


def _run_paged(
    inputs,
    mask,
    metadata,
    *,
    use_mask=True,
    packed_keep=None,
    max_seqlen_q=max(Q_LENGTHS),
):
    custom_mask = packed_keep if packed_keep is not None else (mask if use_mask else None)

    def call():
        return flash_attn_with_kvcache(
            inputs["query"],
            inputs["key_cache"],
            inputs["value_cache"],
            cache_seqlens=inputs["cache_seqlens"],
            page_table=inputs["page_table"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            max_seqlen_q=max_seqlen_q,
            softmax_scale=HEAD_SIZE**-0.5,
            causal=False,
            scheduler_metadata=metadata,
            return_softmax_lse=True,
        )[0]

    if custom_mask is None:
        return call()
    with fa3_custom_mask(custom_mask):
        return call()


def _assert_close(actual, expected, dtype):
    tolerance = 2e-2 if dtype == torch.float16 else 3e-2
    torch.testing.assert_close(
        actual.float().cpu(), expected.float(), rtol=tolerance, atol=tolerance
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_custom_mask_varlen_paged_and_graph(dtype):
    cpu_inputs = _make_inputs(dtype)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    mask = inputs["mask"].contiguous()
    expected = _reference(cpu_inputs, cpu_inputs["mask"])

    varlen_output = flash_attn_varlen_func(
        inputs["query"],
        inputs["key_packed"],
        inputs["value_packed"],
        inputs["cu_seqlens_q"],
        inputs["cu_seqlens_k"],
        max(Q_LENGTHS),
        MAX_KV,
        softmax_scale=HEAD_SIZE**-0.5,
        causal=False,
        attn_mask=mask,
    )
    _assert_close(varlen_output, expected, dtype)

    metadata = _make_metadata(inputs)
    paged_output = _run_paged(inputs, mask, metadata)
    _assert_close(paged_output, expected, dtype)

    # mask=None keeps the original unmasked entry point functional.
    zero_mask = torch.zeros_like(cpu_inputs["mask"])
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cpu_inputs["cu_seqlens_q"][batch])
        zero_mask[q_start : q_start + q_length, kv_length:] = 1
    unmasked_expected = _reference(cpu_inputs, zero_mask)
    unmasked_output = _run_paged(inputs, mask, metadata, use_mask=False)
    _assert_close(unmasked_output, unmasked_expected, dtype)

    # Nonzero poison values beyond each actual KV length must not affect the result.
    poisoned = cpu_inputs["mask"].clone()
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cpu_inputs["cu_seqlens_q"][batch])
        tail = torch.arange(MAX_KV - kv_length)
        values = torch.where(tail % 2 == 0, -1, 1).to(torch.int8)
        poisoned[q_start : q_start + q_length, kv_length:] = values

    static_mask = mask.clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        graph_output = _run_paged(inputs, static_mask, metadata)
    graph.replay()
    torch.npu.synchronize()
    baseline_replay = graph_output.cpu().clone()
    _assert_close(graph_output, expected, dtype)

    static_mask.copy_(poisoned.npu())
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)

    # Update the captured mask buffer in place, then restore it. No recapture is needed.
    updated = cpu_inputs["mask"].clone()
    updated[0, 0] = 1
    static_mask.copy_(updated.npu())
    graph.replay()
    torch.npu.synchronize()
    _assert_close(graph_output, _reference(cpu_inputs, updated), dtype)
    assert not torch.equal(graph_output.cpu(), baseline_replay)

    static_mask.copy_(mask)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)


def test_custom_mask_validates_dtype_and_causal_exclusion():
    dtype = torch.float16
    cpu_inputs = _make_inputs(dtype)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    args = (
        inputs["query"],
        inputs["key_packed"],
        inputs["value_packed"],
        inputs["cu_seqlens_q"],
        inputs["cu_seqlens_k"],
        max(Q_LENGTHS),
        MAX_KV,
    )
    with pytest.raises(RuntimeError, match="torch.int8"):
        flash_attn_varlen_func(*args, causal=False, attn_mask=inputs["mask"].float())
    with pytest.raises(RuntimeError, match="cannot be combined"):
        flash_attn_varlen_func(*args, causal=True, attn_mask=inputs["mask"])
    with pytest.raises(RuntimeError, match="torch.uint8"):
        flash_attn_varlen_func(*args, causal=False, attn_mask_packed_keep=inputs["mask"])
    with pytest.raises(RuntimeError, match="2-dimensional"):
        flash_attn_varlen_func(
            *args, causal=False, attn_mask_packed_keep=torch.zeros(8, dtype=torch.uint8).npu()
        )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("max_kv", "q_lengths", "kv_lengths"),
    [(64, (3, 5), (37, 64)), (1040, (40, 48), (777, 1040))],
    ids=["wide", "narrow-nonaligned-stride"],
)
def test_custom_mask_packed_keep_equivalence_and_graph(dtype, max_kv, q_lengths, kv_lengths):
    # The short case hits wide staging. The long case has real multi-tile KV,
    # qSBlockSize > 32 for narrow staging, and a non-32B int8/packed row width.
    cpu_inputs = _make_inputs(dtype, max_kv=max_kv, q_lengths=q_lengths, kv_lengths=kv_lengths)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    mask = inputs["mask"].contiguous()
    packed_cpu = _pack_keep(cpu_inputs["mask"])
    packed = packed_cpu.npu().contiguous()
    expected = _reference(cpu_inputs, cpu_inputs["mask"])
    args = (
        inputs["query"],
        inputs["key_packed"],
        inputs["value_packed"],
        inputs["cu_seqlens_q"],
        inputs["cu_seqlens_k"],
        max(q_lengths),
        max_kv,
    )

    # Packed-only and packed+int8 inputs must agree with the original mask.
    # Supplying both keeps the generic per-tile int8 fallback available; the
    # int8-only call independently checks the original non-32B-width path.
    for kwargs in (
        {"attn_mask_packed_keep": packed},
        {"attn_mask": mask, "attn_mask_packed_keep": packed},
        {"attn_mask": mask},
    ):
        output = flash_attn_varlen_func(
            *args, softmax_scale=HEAD_SIZE**-0.5, causal=False, **kwargs
        )
        _assert_close(output, expected, dtype)

    metadata = _make_metadata(inputs, max_seqlen_q=max(q_lengths))
    paged_output = _run_paged(
        inputs,
        None,
        metadata,
        use_mask=False,
        packed_keep=packed,
        max_seqlen_q=max(q_lengths),
    )
    _assert_close(paged_output, expected, dtype)

    static_packed = packed.clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        graph_output = _run_paged(
            inputs,
            None,
            metadata,
            use_mask=False,
            packed_keep=static_packed,
            max_seqlen_q=max(q_lengths),
        )
    graph.replay()
    torch.npu.synchronize()
    baseline_replay = graph_output.cpu().clone()
    _assert_close(graph_output, expected, dtype)

    # Update packed keep bits in place after capture, then restore them.
    updated = cpu_inputs["mask"].clone()
    updated[0, 0] = 1
    static_packed.copy_(_pack_keep(updated).npu())
    graph.replay()
    torch.npu.synchronize()
    _assert_close(graph_output, _reference(cpu_inputs, updated), dtype)
    assert not torch.equal(graph_output.cpu(), baseline_replay)

    static_packed.copy_(packed)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)


def test_custom_mask_none_varlen_backward_regression():
    # Adding the two optional mask inputs must not change autograd's return arity.
    cpu_inputs = _make_inputs(torch.float16)
    query = cpu_inputs["query"].npu().requires_grad_()
    key = cpu_inputs["key_packed"].npu().requires_grad_()
    value = cpu_inputs["value_packed"].npu().requires_grad_()
    output = flash_attn_varlen_func(
        query,
        key,
        value,
        cpu_inputs["cu_seqlens_q"].npu(),
        cpu_inputs["cu_seqlens_k"].npu(),
        max(Q_LENGTHS),
        MAX_KV,
        softmax_scale=HEAD_SIZE**-0.5,
        causal=False,
    )
    output.sum().backward()
    torch.npu.synchronize()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape
        assert torch.isfinite(tensor.grad.float()).all()
