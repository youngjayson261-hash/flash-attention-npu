// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "../prepare.hpp"

namespace fa3_mask {

inline PreparedMask Prepare950(const at::Tensor& q, const std::optional<at::Tensor>& blocked,
                               const std::optional<at::Tensor>& packed, Call call, bool quantized, bool d512)
{
    TORCH_CHECK(call.layout == 0, "attn_mask/attn_mask_packed_keep is only supported with the TND layout; got layout ",
                call.layout);
    TORCH_CHECK(call.varlenQ, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND layout)");
    TORCH_CHECK(call.paged || call.varlenKv || !call.explicitMetadata,
                "custom mask does not support scheduler_metadata with a non-paged KV cache");
    TORCH_CHECK(!call.append, "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new)");
    TORCH_CHECK(!call.causal && call.left < 0 && call.right < 0,
                "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                "or window_size");
    TORCH_CHECK(!quantized, "950 backend custom mask does not support FP8 inputs yet");
    TORCH_CHECK(!d512, "950 backend custom mask does not support head_dim=512 yet");
    return PrepareRows(q, blocked, packed,
                       {128, "attn_mask must be an NPU tensor", "attn_mask_packed_keep must be an NPU tensor"});
}

} // namespace fa3_mask
