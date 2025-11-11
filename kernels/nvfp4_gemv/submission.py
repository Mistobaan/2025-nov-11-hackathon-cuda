import torch
import triton
import triton.language as tl


# --- helpers: FP4(E2M1FN) decode on the device --------------------------------
@triton.jit
def decode_fp4_e2m1fn(nibble_u8):
    # nibble layout: [s e e m] = [bit3 bit2 bit1 bit0]
    s = (nibble_u8 >> 3) & 0x1
    e = (nibble_u8 >> 1) & 0x3
    m = nibble_u8 & 0x1

    sgn = 1.0 - 2.0 * s.to(tl.float32)

    e_f = e.to(tl.float32)
    m_f = m.to(tl.float32)

    # bias = 1; normal exponent scale = 2^(e-1)
    two = tl.full_like(e_f, 2.0)
    exp_scale = tl.where(e_f > 0, tl.pow(two, e_f - 1.0), 0.0)

    # normal: (1 + 0.5*m) * 2^(e-1)
    normal_val = (1.0 + 0.5 * m_f) * exp_scale

    # subnormal (e==0, m==1): 0.5 * 2^(1-bias) with bias=1 -> 0.5
    subnorm_val = tl.where((e == 0) & (m == 1), 0.5, 0.0)

    # zero (e==0, m==0): 0.0
    base = tl.where(e > 0, normal_val, subnorm_val)

    return sgn * base


# --- kernel -------------------------------------------------------------------
@triton.jit
def nvfp4_bs_gemv_kernel(
    A_u8,
    B_u8,
    SFA_f16,
    SFB_f16,
    C_f16,
    M: tl.int32,
    K: tl.int32,
    L: tl.int32,
    # strides, in "K-major" tensors shaped [M, K, L]
    a_s_m: tl.int64,
    a_s_k_bytes: tl.int64,
    a_s_l: tl.int64,
    b_s_k_bytes: tl.int64,
    b_s_l: tl.int64,
    sfa_s_m: tl.int64,
    sfa_s_kgrp: tl.int64,
    sfa_s_l: tl.int64,
    sfb_s_kgrp: tl.int64,
    sfb_s_l: tl.int64,
    c_s_m: tl.int64,
    c_s_l: tl.int64,
    # tile params
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_l = tl.program_id(axis=1)

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    l_idx = pid_l

    # bounds mask for last tile if needed
    m_mask = m_offsets < M

    # accumulators
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # K loop in BLOCK_K, each step processes BLOCK_K elements of A/B
    # We load bytes = BLOCK_K//2 for FP4 packed values
    for k0 in range(0, tl.assume(K, multiple_of=64), BLOCK_K):
        # ---- load A chunk: [BLOCK_M, BLOCK_K] in FP4 packed bytes ----
        # byte index along K: k_byte = (k // 2)
        k_bytes_base = k0 // 2
        kb_off = tl.arange(0, BLOCK_K // 2)

        # Pointers for each row m to its A bytes at (k0..k0+BLOCK_K-1)
        # A_u8 is treated as u8 buffer with a_s_k_bytes stride along the byte-K
        a_ptrs = (
            A_u8
            + m_offsets[:, None] * a_s_m
            + (k_bytes_base + kb_off[None, :]) * a_s_k_bytes
            + l_idx * a_s_l
        )
        a_bytes = tl.load(a_ptrs, mask=m_mask[:, None], other=0).to(tl.uint8)

        # Unpack low/high nibbles into shape [BLOCK_M, BLOCK_K]
        a_low = a_bytes & 0xF
        a_high = a_bytes >> 4
        # interleave low, high along K dimension
        a_unpacked = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.uint8)
        a_unpacked[:, 0::2] = a_low
        a_unpacked[:, 1::2] = a_high

        # ---- load B chunk: [BLOCK_K] broadcast over M ----
        b_ptrs = B_u8 + (k_bytes_base + kb_off) * b_s_k_bytes + l_idx * b_s_l
        b_bytes = tl.load(
            b_ptrs, mask=tl.full([BLOCK_K // 2], True, tl.int1), other=0
        ).to(tl.uint8)
        b_low = b_bytes & 0xF
        b_high = b_bytes >> 4
        b_unpacked = tl.zeros((BLOCK_K,), dtype=tl.uint8)
        b_unpacked[0::2] = b_low
        b_unpacked[1::2] = b_high

        # ---- decode FP4 to float32 ----
        a_fp32 = decode_fp4_e2m1fn(a_unpacked)
        b_fp32 = decode_fp4_e2m1fn(b_unpacked)

        # ---- load scales per 16-wide K-group and apply ----
        # group id for each k in this tile
        k_idx = k0 + tl.arange(0, BLOCK_K)
        kgrp = k_idx // 16  # shape [BLOCK_K]
        # A scales: [M, K//16, L]
        sfa_ptrs = (
            SFA_f16
            + m_offsets[:, None] * sfa_s_m
            + kgrp[None, :] * sfa_s_kgrp
            + l_idx * sfa_s_l
        )
        sfa_vals = tl.load(
            sfa_ptrs, mask=m_mask[:, None], other=tl.zeros([], dtype=tl.float16)
        ).to(tl.float32)
        # B scales: [1, K//16, L]
        sfb_ptrs = SFB_f16 + kgrp * sfb_s_kgrp + l_idx * sfb_s_l
        sfb_vals = tl.load(
            sfb_ptrs,
            mask=tl.full([BLOCK_K], True, tl.int1),
            other=tl.zeros([], dtype=tl.float16),
        ).to(tl.float32)

        # scale and MAC reduction over K
        # a_sc [BLOCK_M, BLOCK_K], b_sc [BLOCK_K]
        a_sc = a_fp32 * sfa_vals
        b_sc = b_fp32 * sfb_vals  # [BLOCK_K]
        # dot: sum_k a_sc[m,k] * b_sc[k]
        acc += tl.sum(a_sc * b_sc[None, :], axis=1)

    # store FP16
    c_ptrs = C_f16 + m_offsets * c_s_m + l_idx * c_s_l
    tl.store(c_ptrs, acc.to(tl.float16), mask=m_mask)


# --- host wrapper matching your template --------------------------------------
from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    """
    Reference implementation of block-scale fp8 gemv
    Args:
        data: Tuple that expands to:
            a: torch.Tensor[float4e2m1fn] of shape [m, k, l],
            b: torch.Tensor[float4e2m1fn] of shape [1, k, l],
            sfa: torch.Tensor[float8_e4m3fnuz] of shape [m, k // 16, l], used by reference implementation
            sfb: torch.Tensor[float8_e4m3fnuz] of shape [1, k // 16, l], used by reference implementation
            sfa_permuted: torch.Tensor[float8_e4m3fnuz] of shape [32, 4, rest_m, 4, rest_k, l],
            sfb_permuted: torch.Tensor[float8_e4m3fnuz] of shape [32, 4, rest_n, 4, rest_k, l],
            c: torch.Tensor[float16] of shape [m, 1, l]
    Returns:
        c written in-place
    """
    a, b, sfa, sfb, sfa_perm, sfb_perm, c = data
    assert (
        a.dim() == 3
        and b.dim() == 3
        and sfa.dim() == 3
        and sfb.dim() == 3
        and c.dim() == 3
    )
    M, K, L = a.shape
    assert b.shape == (1, K, L)
    assert sfa.shape == (M, K // 16, L) and sfb.shape == (1, K // 16, L)
    assert c.shape == (M, 1, L)
    assert (K % 64) == 0 and (K % 16) == 0

    # We operate on packed FP4 as uint8 and convert FP8 scales to FP16 ahead of time for simplicity.
    # Assumes K-major: stride along K == 1 element for a/b; for FP4 we use byte strides explicitly.
    # Views as bytes: each u8 holds 2 FP4 values along K.
    a_u8 = a.view(torch.uint8)
    b_u8 = b.view(torch.uint8)

    # Ensure tensors are on CUDA
    assert a_u8.is_cuda and b_u8.is_cuda and sfa.is_cuda and sfb.is_cuda and c.is_cuda

    # Convert scales to fp16 buffer for kernel
    sfa_f16 = sfa.to(torch.float16)
    sfb_f16 = sfb.to(torch.float16)

    # Strides:
    # For FP4 views, "K as elements" stride 1 -> "byte-K" stride is a.stride(1)/2 in bytes if original was nibble-packed.
    # Safer: compute byte strides directly from storage. Given K-major and packed along K, we demand:
    #   a.stride(1) == 1 in FP4 elements -> in bytes for the u8 view that is 0.5, but PyTorch stores as packed so:
    #   byte advance for +1 byte along K-bytes is contiguous. We pass explicit byte strides:
    # We derive byte strides by measuring the address delta when advancing 1 along the "byte-K" axis.
    # In practice with contiguous K-major packing: a_u8.stride(1) == 1 and b_u8.stride(1) == 1.
    a_s_m_elems, a_s_k_elems, a_s_l_elems = a.stride()
    b_s0, b_s_k_elems, b_s_l_elems = b.stride()
    # Convert element strides to byte strides for the u8 views along the packed-K-bytes axis
    # One byte covers 2 FP4 elements along K. So stepping +1 byte in K-bytes equals +2 FP4 elements in K.
    # Thus: a_s_k_bytes = 1 for u8 view, but we still compute generically:
    a_s_m_bytes = a_s_m_elems // 2  # moving +1 along M in u8 buffer crosses K/2 bytes
    a_s_k_bytes = 1  # along the u8 K-bytes axis
    a_s_l_bytes = a_s_l_elems // 2
    b_s_k_bytes = 1
    b_s_l_bytes = b_s_l_elems // 2

    # Scales strides (in fp16 elements)
    sfa_s_m, sfa_s_kgrp, sfa_s_l = sfa_f16.stride()
    sfb_s_dummy, sfb_s_kgrp, sfb_s_l = sfb_f16.stride()
    c_s_m, c_s_1, c_s_l = c.stride()

    # Tile params
    BLOCK_M = 128  # must divide M
    BLOCK_K = 128  # multiple of 64; must divide K

    assert (M % BLOCK_M) == 0, "M must be divisible by BLOCK_M"
    assert (K % BLOCK_K) == 0, "K must be divisible by BLOCK_K"

    grid = (M // BLOCK_M, L)

    nvfp4_bs_gemv_kernel[grid](
        a_u8,
        b_u8,
        sfa_f16,
        sfb_f16,
        c,
        M,
        K,
        L,
        a_s_m_bytes,
        a_s_k_bytes,
        a_s_l_bytes,
        b_s_k_bytes,
        b_s_l_bytes,
        sfa_s_m,
        sfa_s_kgrp,
        sfa_s_l,
        sfb_s_kgrp,
        sfb_s_l,
        c_s_m,
        c_s_l,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )

    return c
