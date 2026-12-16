// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "../prepare.hpp"

namespace fa3_mask {

inline PreparedMask Prepare910(const at::Tensor& q, const std::optional<at::Tensor>& blocked,
                               const std::optional<at::Tensor>& packed, Call call)
{
    TORCH_CHECK(call.layout == 0,
                "attn_mask/attn_mask_packed_keep is only supported with the TND (varlen packed) "
                "layout; got layout code ", call.layout);
    TORCH_CHECK(call.varlenQ, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND) layout");
    // Varlen supplies its own cumulative KV offsets, even when it uses metadata.
    TORCH_CHECK(call.paged || call.varlenKv || !call.explicitMetadata,
                "custom mask does not support scheduler_metadata with a non-paged KV cache");
    TORCH_CHECK(!call.append,
                "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new) in this phase");
    TORCH_CHECK(!call.causal && call.left < 0 && call.right < 0,
                "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                "or window_size");
    return PrepareRows(q, blocked, packed,
                       {32, "attn_mask must be an NPU tensor; no CPU tensors, NumPy arrays, host scalars "
                            "or mask_mod callbacks",
                        "attn_mask_packed_keep must be an NPU tensor; no CPU tensors or NumPy arrays"});
}

} // namespace fa3_mask
