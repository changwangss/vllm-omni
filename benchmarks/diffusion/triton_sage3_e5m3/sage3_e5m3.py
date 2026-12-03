"""Experimental Sage3-style attention with unsigned E5M3 scales on SM120."""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def ue5m3_round(scale):
    # UE5M3 reserves 0xff for NaN, with bias 15 and subnormal step 2^-17.
    scale = tl.minimum(scale, 114688.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 127
    quantum = tl.exp2(tl.maximum(exponent - 3, -17).to(tl.float32))
    return libdevice.rint(scale / quantum) * quantum


@tr.jit
def e2m1_round(value):
    magnitude = tl.abs(value)
    # Midpoints go to the even E2M1 encoding.
    rounded = tl.where(magnitude > 0.25, 0.5, 0.0)
    rounded = tl.where(magnitude >= 0.75, 1.0, rounded)
    rounded = tl.where(magnitude > 1.25, 1.5, rounded)
    rounded = tl.where(magnitude >= 1.75, 2.0, rounded)
    rounded = tl.where(magnitude > 2.5, 3.0, rounded)
    rounded = tl.where(magnitude >= 3.5, 4.0, rounded)
    rounded = tl.where(magnitude > 5.0, 6.0, rounded)
    return tl.where(value < 0, -rounded, rounded)


@tr.jit
def qdq_groups(values):
    scale = ue5m3_round(tl.max(tl.abs(values), axis=-1) * (1.0 / 6))
    divisor = tl.where(scale > 0, scale, 1.0)
    return e2m1_round(tl.div_rn(values, tl.expand_dims(divisor, -1))) * tl.expand_dims(scale, -1)


@tr.jit
def _qdq_rows(inputs, outputs, elements: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(inputs + index, index < elements, 0).to(tl.float32)
    result = qdq_groups(values.reshape(BLOCK // 32, 32))
    tl.store(outputs + index, result.reshape(BLOCK), index < elements)


@tr.jit
def _attention(
    Q, K, V, Delta, Out,
    Q_LEN: tl.constexpr, K_LEN: tl.constexpr, Q_PAD: tl.constexpr, K_PAD: tl.constexpr,
    D: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = block * M + tl.arange(0, M)
    cols = tl.arange(0, N)
    dim = tl.arange(0, D)
    q_offset = head * Q_PAD * D + rows[:, None] * D + dim[None, :]
    q = tl.load(Q + q_offset)
    k_ptr = K + head * K_PAD * D + cols[None, :] * D + dim[:, None]
    v_ptr = V + head * K_PAD * D + cols[:, None] + dim[None, :] * K_PAD
    delta_ptr = Delta + (head * (Q_PAD // 128) + block * M // 128) * K_PAD + cols
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denominator = tl.full((M,), 0, tl.float32)
    output = tl.full((M, D), 0, tl.float32)

    # Traverse the same direction as Sage3's online softmax.
    for tile in range(tl.cdiv(K_LEN, N) - 1, -1, -1):
        offset = tile * N
        k = tl.load(k_ptr + offset * D)
        v = tl.load(v_ptr + offset)
        correction = tl.load(delta_ptr + offset).to(tl.float32)
        logits = (tl.dot(q, k) + correction[None, :]) * (D ** -0.5)
        logits = tl.where(cols[None, :] + offset < K_LEN, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 1))
        previous = tl.exp(maximum - new_max)
        probabilities = tl.exp(logits - new_max[:, None])
        denominator = denominator * previous + tl.sum(probabilities, 1)

        # First scale the tile to the UE5M3 range, then quantize groups of 32
        # along the KV axis. Normalize with the unquantized softmax denominator.
        p = probabilities.reshape(M, N // 32, 32)
        p_scale = tl.max(p, axis=2)
        p_multiplier = tl.where(p_scale > 0, 6.0 / p_scale, 0.0)
        rounded_scale = ue5m3_round(p_scale * 114688.0)
        p = e2m1_round(p * p_multiplier[:, :, None]) * (rounded_scale[:, :, None] * (1.0 / (114688.0 * 6.0)))
        output = tl.dot(p.reshape(M, N).to(tl.bfloat16), v, output * previous[:, None])
        maximum = new_max

    out_offset = head * Q_LEN * D + rows[:, None] * D + dim[None, :]
    tl.store(Out + out_offset, output / denominator[:, None], rows[:, None] < Q_LEN)


def quantize_rows(tensor, *, inplace=False):
    if not tensor.is_contiguous() or tensor.shape[-1] % 32:
        raise ValueError("Expected contiguous tensor with a multiple of 32 values in the last dimension")
    result = tensor if inplace else torch.empty_like(tensor)
    _qdq_rows[(tr.cdiv(tensor.numel(), 1024),)](tensor, result, tensor.numel(), 1024, num_warps=4)
    return result


def sageattn3_e5m3(q, k, v, *, is_causal=False):
    """Dense BF16 B,H,S,D input, using E2M1/UE5M3 rounding for Q/K/P/V."""
    if is_causal or q.ndim != 4 or q.shape[-1] not in (64, 128):
        raise ValueError("Expected noncausal rank-4 attention with head dimension 64 or 128")
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected matching Q/K/V batch, head and feature dimensions")
    if not all(t.is_cuda and t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, v)):
        raise ValueError("Expected BF16 CUDA tensors on one device")
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        raise ValueError("Expected nonempty Q/K/V sequences")

    from sageattn3.api import triton_group_mean
    import torch.nn.functional as F

    q_len, k_len, dim = q.shape[-2], k.shape[-2], q.shape[-1]
    q_pad, k_pad = tr.cdiv(q_len, 128) * 128, tr.cdiv(k_len, 128) * 128
    centered_q, mean_q = triton_group_mean(F.pad(q, (0, 0, 0, q_pad - q_len)).contiguous())
    centered_k = F.pad(k - k.mean(dim=-2, keepdim=True), (0, 0, 0, k_pad - k_len)).contiguous()
    value = F.pad(v.transpose(-2, -1), (0, k_pad - k_len)).contiguous()
    delta = (mean_q @ centered_k.transpose(-2, -1)).contiguous()
    result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    # Keep the query tile within a single Sage3 mean group.
    m, warps = (128, 8) if dim == 128 else (64, 4)
    n = 128
    _attention[(tr.cdiv(q_len, m), q.shape[0] * q.shape[1])](
        quantize_rows(centered_q, inplace=True), quantize_rows(centered_k, inplace=True),
        quantize_rows(value, inplace=True), delta, result,
        q_len, k_len, q_pad, k_pad, dim, m, n, num_warps=warps, num_stages=2,
    )
    return result
