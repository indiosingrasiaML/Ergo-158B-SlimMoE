/*
 * Native RDNA 3.5 (gfx1151) HIP Kernels for Ergo-158B-SlimMoE-v4 Training & Inference
 *
 * Kernels:
 *   1. moe_csr_dispatch_kernel  : 1-block GPU histogram + prefix-sum + scatter (0 CPU syncs!)
 *   2. build_tile_desc_kernel   : 1-block GPU work-tile descriptor builder (0 CPU syncs!)
 *   3. mxfp4_grouped_fwd_kernel : 1-launch 256-expert OCP MXFP4 Grouped-GEMM (Y = X @ W^T)
 *                                 using wave32 WMMA BF16->FP32 with in-register MXFP4 dequant
 *                                 and optional fused relu^2 epilogue (saves r = relu(pre)).
 *   4. mxfp4_grouped_bwd_kernel : 1-launch 256-expert OCP MXFP4 Grouped-GEMM backward
 *                                 (dX = dY @ W) on the SAME packed OCP MXFP4 buffer (0 extra VRAM),
 *                                 coalesced MXFP4 load + zero-bank-conflict LDS transpose +
 *                                 optional fused d(relu^2) = 2 * r multiplication on dY load.
 */

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f  __attribute__((ext_vector_type(8)));

static constexpr int ERGO_NT         = 256; // 8 wave32s per workgroup
static constexpr int ERGO_BM         = 128; // Output rows (fwd) / output K-cols (bwd) per workgroup
static constexpr int ERGO_BN         = 32;  // Token rows per workgroup
static constexpr int ERGO_BK         = 64;  // Contracting dim per K-step (2 MXFP4 blocks of 32)
static constexpr int ERGO_LDS_STRIDE = ERGO_BK + 8; // 72 BF16 = 144 bytes (16B aligned, bank-conflict free)
static constexpr int ERGO_MAX_E      = 512;

__device__ __forceinline__ uint16_t f2bf_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf2f(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ uint32_t pack2_bf16_exact(float a, float b, uint32_t sign_a, uint32_t sign_b) {
    // a, b are non-negative exact BF16 values (E2M1 * 2^e has <= 1 mantissa bit -> low 16 bits are 0)
    const uint32_t ua = __float_as_uint(a) | sign_a;
    const uint32_t ub = __float_as_uint(b) | sign_b;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

__device__ __forceinline__ float e8m0_half_scale(uint8_t s_u8) {
    // 2^(s_u8 - 128): avoids subnormal FTZ for all s_u8 >= 2
    if (s_u8 > 1u) {
        return __uint_as_float(((uint32_t)(s_u8 - 1u)) << 23);
    }
    return __uint_as_float(((uint32_t)s_u8) << 23) * 0.5f;
}

// Decode 8 OCP MXFP4 nibbles (1 uint32_t = 4 packed bytes) into 4 uint32_t (8 BF16s = 1 uint4)
__device__ __forceinline__ uint4 decode_mxfp4_8_to_bf16(uint32_t q4, float hscale) {
    // 2 * |E2M1| magnitudes: {0, 1, 2, 3, 4, 6, 8, 12}
    constexpr uint32_t M0 = 0x03020100u;
    constexpr uint32_t M1 = 0x0c080604u;

    uint32_t out[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t byte_v = (q4 >> (p * 8)) & 0xFFu;
        const uint32_t n_lo   = byte_v & 0x0Fu;
        const uint32_t n_hi   = byte_v >> 4;
        const float v_lo      = (float)__builtin_amdgcn_perm(M1, M0, n_lo & 7u) * hscale;
        const float v_hi      = (float)__builtin_amdgcn_perm(M1, M0, n_hi & 7u) * hscale;
        out[p] = pack2_bf16_exact(v_lo, v_hi, (n_lo & 8u) << 28, (n_hi & 8u) << 28);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Decode 32 OCP MXFP4 nibbles (1 block = 1 uint4 + 1 uint8 scale) directly into 32 BF16s in LDS
__device__ __forceinline__ void decode_mxfp4_block32_to_lds(
    uint4 pk, uint8_t sc, uint16_t* __restrict__ dst_lds
) {
    const float hscale = e8m0_half_scale(sc);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_lds);
    dst4[0] = decode_mxfp4_8_to_bf16(pk.x, hscale);
    dst4[1] = decode_mxfp4_8_to_bf16(pk.y, hscale);
    dst4[2] = decode_mxfp4_8_to_bf16(pk.z, hscale);
    dst4[3] = decode_mxfp4_8_to_bf16(pk.w, hscale);
}

// Decode 32 OCP MXFP4 nibbles into transposed LDS: As_T[(blk_base + j) * LDS_STRIDE + m_loc]
// Uses bank-offset shift (t + blk4) & 31 so all 4 threads sharing m_loc hit distinct LDS banks (0 conflicts!).
__device__ __forceinline__ void decode_mxfp4_block32_to_lds_T(
    uint4 pk, uint8_t sc, uint16_t* __restrict__ As_T,
    int blk_k_base, int m_loc, int blk4
) {
    const float hscale = e8m0_half_scale(sc);
    uint4 d[4];
    d[0] = decode_mxfp4_8_to_bf16(pk.x, hscale);
    d[1] = decode_mxfp4_8_to_bf16(pk.y, hscale);
    d[2] = decode_mxfp4_8_to_bf16(pk.z, hscale);
    d[3] = decode_mxfp4_8_to_bf16(pk.w, hscale);

    const uint16_t* vals = reinterpret_cast<const uint16_t*>(d);
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        const int j = (t + blk4) & 31;
        As_T[(blk_k_base + j) * ERGO_LDS_STRIDE + m_loc] = vals[j];
    }
}

// ======================================================================================
// KERNEL 1: 1-Block GPU MoE CSR Dispatch + Tile Descriptor Builder (0 CPU syncs!)
// ======================================================================================
__launch_bounds__(1024, 1)
__global__ void moe_csr_dispatch_kernel(
    const int64_t* __restrict__ topk_idx,   // [N * K_top]
    int32_t* __restrict__ expert_bounds,    // [E + 1]
    int64_t* __restrict__ s_tok,            // [N * K_top] (sorted -> token id)
    int64_t* __restrict__ s_e,              // [N * K_top] (sorted -> expert id)
    int64_t* __restrict__ order,            // [N * K_top] (sorted -> flat slot)
    int64_t* __restrict__ inv_order,        // [N * K_top] (flat slot -> sorted)
    uint32_t* __restrict__ tile_desc,       // [max_tiles] packed (jt << 16) | e, padded with UINT32_MAX
    const int n_tokens,
    const int k_top,
    const int n_experts,
    const int max_tiles
) {
    __shared__ int counts[ERGO_MAX_E];
    __shared__ int cursors[ERGO_MAX_E];
    __shared__ int tile_offs[ERGO_MAX_E + 1];

    const int tid = threadIdx.x;
    if (tid < n_experts) {
        counts[tid] = 0;
        cursors[tid] = 0;
    }
    __syncthreads();

    const int n_slots = n_tokens * k_top;
    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        int e = (int)topk_idx[idx];
        if (e < 0) e = 0;
        if (e >= n_experts) e = n_experts - 1;
        atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int total_tok = 0;
        int total_tiles = 0;
        expert_bounds[0] = 0;
        tile_offs[0] = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c = counts[e];
            total_tok += c;
            expert_bounds[e + 1] = total_tok;
            total_tiles += (c + ERGO_BN - 1) / ERGO_BN;
            tile_offs[e + 1] = total_tiles;
        }
    }
    __syncthreads();

    // Scatter CSR index maps (s_tok, s_e, order, inv_order)
    for (int idx = tid; idx < n_slots; idx += blockDim.x) {
        int e = (int)topk_idx[idx];
        if (e < 0) e = 0;
        if (e >= n_experts) e = n_experts - 1;
        const int dst = expert_bounds[e] + atomicAdd(&cursors[e], 1);
        order[dst]     = (int64_t)idx;
        inv_order[idx] = (int64_t)dst;
        s_tok[dst]     = (int64_t)(idx / k_top);
        s_e[dst]       = (int64_t)e;
    }

    // Fill tile_desc[0 .. total_tiles-1] with (jt << 16) | e, and pad [total_tiles .. max_tiles-1] with UINT32_MAX
    if (tid < n_experts) {
        const int t0 = tile_offs[tid];
        const int t1 = tile_offs[tid + 1];
        for (int t = t0; t < t1; ++t) {
            const int jt = t - t0;
            tile_desc[t] = ((uint32_t)jt << 16) | (uint32_t)tid;
        }
    }
    const int total_tiles = tile_offs[n_experts];
    for (int t = total_tiles + tid; t < max_tiles; t += blockDim.x) {
        tile_desc[t] = 0xFFFFFFFFu;
    }
}

// ======================================================================================
// KERNEL 2: 1-Launch 256-Expert OCP MXFP4 Grouped-GEMM Forward (Y = X @ W^T)
//   Optional FUSE_RELU2: writes r = relu(y) to R_out AND h = r^2 to Y_out!
// ======================================================================================
template <bool FUSE_RELU2>
__launch_bounds__(ERGO_NT, 2)
__global__ void mxfp4_grouped_fwd_kernel(
    const uint16_t* __restrict__ X,          // [n_slots, K_in] BF16 (already sorted by expert!)
    const uint8_t*  __restrict__ W_pk,       // [E, M_out, K_in / 2] uint8
    const uint8_t*  __restrict__ W_sc,       // [E, M_out, K_in / 32] uint8
    const int32_t*  __restrict__ bounds,     // [E + 1]
    const uint32_t* __restrict__ tile_desc,  // [max_tiles]
    uint16_t*       __restrict__ Y_out,      // [n_slots, M_out] BF16
    uint16_t*       __restrict__ R_out,      // [n_slots, M_out] BF16 (only used if FUSE_RELU2)
    const int M_out,
    const int K_in
) {
    const uint32_t dsc = tile_desc[blockIdx.y];
    if (dsc == 0xFFFFFFFFu) return;

    const int e   = (int)(dsc & 0xFFFFu);
    const int jt  = (int)(dsc >> 16);
    const int r0  = bounds[e] + jt * ERGO_BN;
    const int cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int n_valid = (cnt < ERGO_BN) ? cnt : ERGO_BN;
    const int m0  = (int)blockIdx.x * ERGO_BM;

    __shared__ __align__(16) uint16_t As[ERGO_BM * ERGO_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[ERGO_BN * ERGO_LDS_STRIDE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;   // 0..7
    const int wm   = wave & 3;   // 0..3 -> 4 waves along M (each wave: WTM=32 -> TM=2)
    const int wn   = wave >> 2;  // 0..1 -> 2 waves along N (each wave: WTN=16 -> TN=1)

    // Precompute A-load coordinates: 256 threads = 128 rows x 2 blocks of 32 weights
    const int a_row  = tid >> 1; // 0..127
    const int a_half = tid & 1;  // 0..1
    const int m_glob = m0 + a_row;
    const bool a_ok  = (m_glob < M_out);
    const size_t pk_stride = (size_t)(K_in >> 1);
    const size_t sc_stride = (size_t)(K_in >> 5);
    const uint8_t* wpk_row = W_pk + ((size_t)e * (size_t)M_out + (size_t)m_glob) * pk_stride;
    const uint8_t* wsc_row = W_sc + ((size_t)e * (size_t)M_out + (size_t)m_glob) * sc_stride;

    // Precompute B-load coordinates: 256 threads = 32 token rows x 8 uint4s (64 BF16s)
    const int b_row  = tid >> 3; // 0..31
    const int b_col8 = (tid & 7) * 8;
    const bool b_ok  = (b_row < n_valid);
    const uint16_t* x_row = X + (size_t)(r0 + b_row) * (size_t)K_in;

    // Prefetch registers
    uint4   pk_reg = make_uint4(0, 0, 0, 0);
    uint8_t sc_reg = 0;
    uint4   b_reg  = make_uint4(0, 0, 0, 0);

    auto load_regs = [&](int ks) {
        if (a_ok) {
            pk_reg = *reinterpret_cast<const uint4*>(wpk_row + (size_t)ks * 32u + (size_t)a_half * 16u);
            sc_reg = wsc_row[(size_t)ks * 2u + (size_t)a_half];
        }
        if (b_ok) {
            b_reg = *reinterpret_cast<const uint4*>(x_row + (size_t)ks * ERGO_BK + (size_t)b_col8);
        }
    };

    auto store_lds = [&]() {
        decode_mxfp4_block32_to_lds(pk_reg, sc_reg, As + a_row * ERGO_LDS_STRIDE + a_half * 32);
        *reinterpret_cast<uint4*>(Bs + b_row * ERGO_LDS_STRIDE + b_col8) = b_reg;
    };

    v8f acc0, acc1;
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    const int nks = K_in / ERGO_BK;
    load_regs(0);
    store_lds();
    __syncthreads();

    const int r = lane & 15;
    const int a_base0 = (wm * 32 + r) * ERGO_LDS_STRIDE;
    const int a_base1 = (wm * 32 + 16 + r) * ERGO_LDS_STRIDE;
    const int b_base  = (wn * 16 + r) * ERGO_LDS_STRIDE;

    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);

#pragma unroll
        for (int kk = 0; kk < ERGO_BK; kk += 16) {
            const uint4 a0_0 = *reinterpret_cast<const uint4*>(As + a_base0 + kk);
            const uint4 a0_1 = *reinterpret_cast<const uint4*>(As + a_base0 + kk + 8);
            const v16s  af0  = __builtin_bit_cast(v16s, (uint4[2]){a0_0, a0_1});

            const uint4 a1_0 = *reinterpret_cast<const uint4*>(As + a_base1 + kk);
            const uint4 a1_1 = *reinterpret_cast<const uint4*>(As + a_base1 + kk + 8);
            const v16s  af1  = __builtin_bit_cast(v16s, (uint4[2]){a1_0, a1_1});

            const uint4 b0_0 = *reinterpret_cast<const uint4*>(Bs + b_base + kk);
            const uint4 b0_1 = *reinterpret_cast<const uint4*>(Bs + b_base + kk + 8);
            const v16s  bf0  = __builtin_bit_cast(v16s, (uint4[2]){b0_0, b0_1});

            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af1, acc1);
        }

        if (ks + 1 < nks) {
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    // Coalesced BF16 store (optional fused relu^2 epilogue)
    const int cm = lane & 15;
    const int cn = lane >> 4;
    const int m_out0 = m0 + wm * 32 + cm;
    const int m_out1 = m0 + wm * 32 + 16 + cm;
    const bool ok0 = (m_out0 < M_out);
    const bool ok1 = (m_out1 < M_out);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n_loc = wn * 16 + 2 * i + cn;
        if (n_loc < n_valid) {
            const size_t row_off = (size_t)(r0 + n_loc) * (size_t)M_out;
            if constexpr (FUSE_RELU2) {
                if (ok0) {
                    const float v0 = acc0[i] > 0.0f ? acc0[i] : 0.0f;
                    const uint16_t r0_bf = f2bf_rne(v0);
                    const float r0_f = bf2f(r0_bf);
                    R_out[row_off + (size_t)m_out0] = r0_bf;
                    Y_out[row_off + (size_t)m_out0] = f2bf_rne(r0_f * r0_f);
                }
                if (ok1) {
                    const float v1 = acc1[i] > 0.0f ? acc1[i] : 0.0f;
                    const uint16_t r1_bf = f2bf_rne(v1);
                    const float r1_f = bf2f(r1_bf);
                    R_out[row_off + (size_t)m_out1] = r1_bf;
                    Y_out[row_off + (size_t)m_out1] = f2bf_rne(r1_f * r1_f);
                }
            } else {
                if (ok0) Y_out[row_off + (size_t)m_out0] = f2bf_rne(acc0[i]);
                if (ok1) Y_out[row_off + (size_t)m_out1] = f2bf_rne(acc1[i]);
            }
        }
    }
}

// ======================================================================================
// KERNEL 2B: Large-K (K_in >= 2048, e.g. up_proj K=8192) Coalesced BK=128 Forward Kernel
//   BM=64, BN=32, BK=128, NT=256: 4 adjacent threads read 64 contiguous bytes (4x uint4)
//   of each MXFP4 weight row -> 100% cache-line efficiency & 2x fewer K-steps/barriers!
// ======================================================================================
template <bool FUSE_RELU2>
__launch_bounds__(ERGO_NT, 2)
__global__ void mxfp4_grouped_fwd_bk128_kernel(
    const uint16_t* __restrict__ X,          // [n_slots, K_in] BF16
    const uint8_t*  __restrict__ W_pk,       // [E, M_out, K_in / 2] uint8
    const uint8_t*  __restrict__ W_sc,       // [E, M_out, K_in / 32] uint8
    const int32_t*  __restrict__ bounds,     // [E + 1]
    const uint32_t* __restrict__ tile_desc,  // [max_tiles]
    uint16_t*       __restrict__ Y_out,      // [n_slots, M_out] BF16
    uint16_t*       __restrict__ R_out,      // [n_slots, M_out] BF16
    const int M_out,
    const int K_in
) {
    const uint32_t dsc = tile_desc[blockIdx.y];
    if (dsc == 0xFFFFFFFFu) return;

    const int e   = (int)(dsc & 0xFFFFu);
    const int jt  = (int)(dsc >> 16);
    const int r0  = bounds[e] + jt * ERGO_BN;
    const int cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int n_valid = (cnt < ERGO_BN) ? cnt : ERGO_BN;

    constexpr int BM128 = 64;
    constexpr int BK128 = 128;
    constexpr int LDS128 = BK128 + 8; // 136 BF16 = 272 bytes (16B aligned)
    const int m0 = (int)blockIdx.x * BM128;

    __shared__ __align__(16) uint16_t As[BM128 * LDS128];   // 17,408 B
    __shared__ __align__(16) uint16_t Bs[ERGO_BN * LDS128]; //  8,704 B -> 25.5 KiB total

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;   // 0..7
    const int wm   = wave & 3;   // 0..3 -> 4 waves along M (WTM=16)
    const int wn   = wave >> 2;  // 0..1 -> 2 waves along N (WTN=16)

    // A-load: 256 threads = 64 rows x 4 contiguous MXFP4 blocks of 32 weights (64 bytes/row!)
    const int a_row  = tid >> 2; // 0..63
    const int a_blk4 = tid & 3;  // 0..3
    const int m_glob = m0 + a_row;
    const bool a_ok  = (m_glob < M_out);
    const size_t pk_stride = (size_t)(K_in >> 1);
    const size_t sc_stride = (size_t)(K_in >> 5);
    const uint8_t* wpk_row = W_pk + ((size_t)e * (size_t)M_out + (size_t)m_glob) * pk_stride;
    const uint8_t* wsc_row = W_sc + ((size_t)e * (size_t)M_out + (size_t)m_glob) * sc_stride;

    // B-load: 32 rows x 128 BF16 = 512 uint4s = 2 uint4s per thread!
    // Thread tid handles row0 = (tid >> 4) [0..15] and row1 = row0 + 16 [16..31], col8 = (tid & 15) * 8
    const int b_row0 = tid >> 4;        // 0..15
    const int b_row1 = b_row0 + 16;     // 16..31
    const int b_col8 = (tid & 15) * 8;  // 0..120 step 8 (16 threads read 256B coalesced per row!)
    const bool b_ok0 = (b_row0 < n_valid);
    const bool b_ok1 = (b_row1 < n_valid);
    const uint16_t* x_row0 = X + (size_t)(r0 + b_row0) * (size_t)K_in;
    const uint16_t* x_row1 = X + (size_t)(r0 + b_row1) * (size_t)K_in;

    uint4   pk_reg = make_uint4(0, 0, 0, 0);
    uint8_t sc_reg = 0;
    uint4   b_reg0 = make_uint4(0, 0, 0, 0);
    uint4   b_reg1 = make_uint4(0, 0, 0, 0);

    auto load_regs = [&](int ks) {
        if (a_ok) {
            pk_reg = *reinterpret_cast<const uint4*>(wpk_row + (size_t)ks * 64u + (size_t)a_blk4 * 16u);
            sc_reg = wsc_row[(size_t)ks * 4u + (size_t)a_blk4];
        }
        if (b_ok0) {
            b_reg0 = *reinterpret_cast<const uint4*>(x_row0 + (size_t)ks * BK128 + (size_t)b_col8);
        }
        if (b_ok1) {
            b_reg1 = *reinterpret_cast<const uint4*>(x_row1 + (size_t)ks * BK128 + (size_t)b_col8);
        }
    };

    auto store_lds = [&]() {
        decode_mxfp4_block32_to_lds(pk_reg, sc_reg, As + a_row * LDS128 + a_blk4 * 32);
        *reinterpret_cast<uint4*>(Bs + b_row0 * LDS128 + b_col8) = b_reg0;
        *reinterpret_cast<uint4*>(Bs + b_row1 * LDS128 + b_col8) = b_reg1;
    };

    v8f acc0;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc0[i] = 0.0f;

    const int nks = K_in / BK128;
    load_regs(0);
    store_lds();
    __syncthreads();

    const int r = lane & 15;
    const int a_base = (wm * 16 + r) * LDS128;
    const int b_base = (wn * 16 + r) * LDS128;

    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);

#pragma unroll
        for (int kk = 0; kk < BK128; kk += 16) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(As + a_base + kk);
            const uint4 a1 = *reinterpret_cast<const uint4*>(As + a_base + kk + 8);
            const v16s  af = __builtin_bit_cast(v16s, (uint4[2]){a0, a1});

            const uint4 b0 = *reinterpret_cast<const uint4*>(Bs + b_base + kk);
            const uint4 b1 = *reinterpret_cast<const uint4*>(Bs + b_base + kk + 8);
            const v16s  bf = __builtin_bit_cast(v16s, (uint4[2]){b0, b1});

            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf, af, acc0);
        }

        if (ks + 1 < nks) {
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    const int cm = lane & 15;
    const int cn = lane >> 4;
    const int m_out = m0 + wm * 16 + cm;
    if (m_out >= M_out) return;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n_loc = wn * 16 + 2 * i + cn;
        if (n_loc < n_valid) {
            const size_t row_off = (size_t)(r0 + n_loc) * (size_t)M_out + (size_t)m_out;
            if constexpr (FUSE_RELU2) {
                const float v0 = acc0[i] > 0.0f ? acc0[i] : 0.0f;
                const uint16_t r_bf = f2bf_rne(v0);
                const float r_f = bf2f(r_bf);
                R_out[row_off] = r_bf;
                Y_out[row_off] = f2bf_rne(r_f * r_f);
            } else {
                Y_out[row_off] = f2bf_rne(acc0[i]);
            }
        }
    }
}

// ======================================================================================
// KERNEL 3: 1-Launch 256-Expert OCP MXFP4 Grouped-GEMM Backward (dX = dY @ W)
//   Uses the EXACT SAME packed OCP MXFP4 weight buffer (0 extra VRAM!).
//   Optional FUSE_DRELU2: multiplies dY by (2.0 * R_saved) on the fly during B-tile load!
// ======================================================================================
template <bool FUSE_DRELU2>
__launch_bounds__(ERGO_NT, 2)
__global__ void mxfp4_grouped_bwd_kernel(
    const uint16_t* __restrict__ dY,         // [n_slots, M_out] BF16
    const uint16_t* __restrict__ R_saved,    // [n_slots, M_out] BF16 (only if FUSE_DRELU2)
    const uint8_t*  __restrict__ W_pk,       // [E, M_out, K_in / 2] uint8
    const uint8_t*  __restrict__ W_sc,       // [E, M_out, K_in / 32] uint8
    const int32_t*  __restrict__ bounds,     // [E + 1]
    const uint32_t* __restrict__ tile_desc,  // [max_tiles]
    uint16_t*       __restrict__ dX_out,     // [n_slots, K_in] BF16
    const int M_out,
    const int K_in
) {
    const uint32_t dsc = tile_desc[blockIdx.y];
    if (dsc == 0xFFFFFFFFu) return;

    const int e   = (int)(dsc & 0xFFFFu);
    const int jt  = (int)(dsc >> 16);
    const int r0  = bounds[e] + jt * ERGO_BN;
    const int cnt = bounds[e + 1] - r0;
    if (cnt <= 0) return;
    const int n_valid = (cnt < ERGO_BN) ? cnt : ERGO_BN;
    const int k0  = (int)blockIdx.x * ERGO_BM; // ERGO_BM = 128 output K_in columns per block!

    __shared__ __align__(16) uint16_t As_T[ERGO_BM * ERGO_LDS_STRIDE]; // [128 k_loc, 64 m_loc (+8 pad)]
    __shared__ __align__(16) uint16_t Bs[ERGO_BN * ERGO_LDS_STRIDE];   // [32 n_loc,  64 m_loc (+8 pad)]

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm   = wave & 3;   // 0..3 -> 4 waves along K_in (each wave: 32 cols -> 2 WMMAs)
    const int wn   = wave >> 2;  // 0..1 -> 2 waves along N (each wave: 16 tokens -> 1 WMMA)

    // A-load (coalesced along K_in!): 256 threads = 64 m_rows x 4 blocks of 32 k-weights (= 128 k-cols!)
    const int m_loc = tid >> 2;  // 0..63
    const int blk4  = tid & 3;   // 0..3
    const int k_blk_base = (k0 >> 5) + blk4;
    const bool k_ok = ((k0 + blk4 * 32) < K_in);
    const size_t pk_stride = (size_t)(K_in >> 1);
    const size_t sc_stride = (size_t)(K_in >> 5);
    const uint8_t* wpk_e = W_pk + (size_t)e * (size_t)M_out * pk_stride;
    const uint8_t* wsc_e = W_sc + (size_t)e * (size_t)M_out * sc_stride;

    // B-load: 256 threads = 32 token rows x 8 uint4s (64 BF16s along M_out)
    const int b_row  = tid >> 3; // 0..31
    const int b_col8 = (tid & 7) * 8;
    const bool b_ok  = (b_row < n_valid);
    const uint16_t* dy_row = dY + (size_t)(r0 + b_row) * (size_t)M_out;
    const uint16_t* rs_row = FUSE_DRELU2 ? (R_saved + (size_t)(r0 + b_row) * (size_t)M_out) : nullptr;

    uint4   pk_reg = make_uint4(0, 0, 0, 0);
    uint8_t sc_reg = 0;
    uint4   b_reg  = make_uint4(0, 0, 0, 0);
    uint4   r_reg  = make_uint4(0, 0, 0, 0);

    auto load_regs = [&](int ms) {
        const int m_glob = ms * ERGO_BK + m_loc;
        if (k_ok && m_glob < M_out) {
            pk_reg = *reinterpret_cast<const uint4*>(wpk_e + (size_t)m_glob * pk_stride + (size_t)k_blk_base * 16u);
            sc_reg = wsc_e[(size_t)m_glob * sc_stride + (size_t)k_blk_base];
        } else {
            pk_reg = make_uint4(0, 0, 0, 0);
            sc_reg = 0;
        }
        if (b_ok) {
            b_reg = *reinterpret_cast<const uint4*>(dy_row + (size_t)ms * ERGO_BK + (size_t)b_col8);
            if constexpr (FUSE_DRELU2) {
                r_reg = *reinterpret_cast<const uint4*>(rs_row + (size_t)ms * ERGO_BK + (size_t)b_col8);
            }
        }
    };

    auto store_lds = [&]() {
        decode_mxfp4_block32_to_lds_T(pk_reg, sc_reg, As_T, blk4 * 32, m_loc, blk4);
        if constexpr (FUSE_DRELU2) {
            // Multiply 8 BF16 dY elements by (2.0 * R_saved) in FP32 -> BF16
            uint16_t dy8[8], rs8[8], out8[8];
            *reinterpret_cast<uint4*>(dy8) = b_reg;
            *reinterpret_cast<uint4*>(rs8) = r_reg;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float g = bf2f(dy8[q]) * (2.0f * bf2f(rs8[q]));
                out8[q] = f2bf_rne(g);
            }
            *reinterpret_cast<uint4*>(Bs + b_row * ERGO_LDS_STRIDE + b_col8) = *reinterpret_cast<const uint4*>(out8);
        } else {
            *reinterpret_cast<uint4*>(Bs + b_row * ERGO_LDS_STRIDE + b_col8) = b_reg;
        }
    };

    v8f acc0, acc1;
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    const int nms = M_out / ERGO_BK;
    load_regs(0);
    store_lds();
    __syncthreads();

    const int r = lane & 15;
    const int a_base0 = (wm * 32 + r) * ERGO_LDS_STRIDE;
    const int a_base1 = (wm * 32 + 16 + r) * ERGO_LDS_STRIDE;
    const int b_base  = (wn * 16 + r) * ERGO_LDS_STRIDE;

    for (int ms = 0; ms < nms; ++ms) {
        if (ms + 1 < nms) load_regs(ms + 1);

#pragma unroll
        for (int mm = 0; mm < ERGO_BK; mm += 16) {
            const uint4 a0_0 = *reinterpret_cast<const uint4*>(As_T + a_base0 + mm);
            const uint4 a0_1 = *reinterpret_cast<const uint4*>(As_T + a_base0 + mm + 8);
            const v16s  af0  = __builtin_bit_cast(v16s, (uint4[2]){a0_0, a0_1});

            const uint4 a1_0 = *reinterpret_cast<const uint4*>(As_T + a_base1 + mm);
            const uint4 a1_1 = *reinterpret_cast<const uint4*>(As_T + a_base1 + mm + 8);
            const v16s  af1  = __builtin_bit_cast(v16s, (uint4[2]){a1_0, a1_1});

            const uint4 b0_0 = *reinterpret_cast<const uint4*>(Bs + b_base + mm);
            const uint4 b0_1 = *reinterpret_cast<const uint4*>(Bs + b_base + mm + 8);
            const v16s  bf0  = __builtin_bit_cast(v16s, (uint4[2]){b0_0, b0_1});

            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af1, acc1);
        }

        if (ms + 1 < nms) {
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    const int cm = lane & 15;
    const int cn = lane >> 4;
    const int k_out0 = k0 + wm * 32 + cm;
    const int k_out1 = k0 + wm * 32 + 16 + cm;
    const bool ok0 = (k_out0 < K_in);
    const bool ok1 = (k_out1 < K_in);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n_loc = wn * 16 + 2 * i + cn;
        if (n_loc < n_valid) {
            const size_t row_off = (size_t)(r0 + n_loc) * (size_t)K_in;
            if (ok0) dX_out[row_off + (size_t)k_out0] = f2bf_rne(acc0[i]);
            if (ok1) dX_out[row_off + (size_t)k_out1] = f2bf_rne(acc1[i]);
        }
    }
}

// ======================================================================================
// C-ABI HOST LAUNCHERS (linked directly by pure Python C-API wrapper, zero Torch ABI!)
// ======================================================================================
extern "C" int launch_moe_csr_dispatch(
    uint64_t topk_idx_ptr,
    uint64_t expert_bounds_ptr,
    uint64_t s_tok_ptr,
    uint64_t s_e_ptr,
    uint64_t order_ptr,
    uint64_t inv_order_ptr,
    uint64_t tile_desc_ptr,
    int n_tokens,
    int k_top,
    int n_experts,
    int max_tiles,
    uint64_t stream_ptr
) {
    if (n_experts > ERGO_MAX_E) return -1;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    moe_csr_dispatch_kernel<<<dim3(1), dim3(1024), 0, stream>>>(
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(topk_idx_ptr)),
        reinterpret_cast<int32_t*>(static_cast<uintptr_t>(expert_bounds_ptr)),
        reinterpret_cast<int64_t*>(static_cast<uintptr_t>(s_tok_ptr)),
        reinterpret_cast<int64_t*>(static_cast<uintptr_t>(s_e_ptr)),
        reinterpret_cast<int64_t*>(static_cast<uintptr_t>(order_ptr)),
        reinterpret_cast<int64_t*>(static_cast<uintptr_t>(inv_order_ptr)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
        n_tokens, k_top, n_experts, max_tiles
    );
    return (int)hipGetLastError();
}

extern "C" int launch_mxfp4_grouped_fwd(
    uint64_t x_ptr,
    uint64_t w_pk_ptr,
    uint64_t w_sc_ptr,
    uint64_t bounds_ptr,
    uint64_t tile_desc_ptr,
    uint64_t y_ptr,
    uint64_t r_ptr,
    int M_out,
    int K_in,
    int max_tiles,
    int fuse_relu2,
    uint64_t stream_ptr
) {
    if ((K_in % ERGO_BK) != 0) return -2;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const dim3 block(ERGO_NT, 1, 1);
    // Use BK=128 coalesced kernel for wide-K projections (e.g. up_proj K=8192 -> 4x faster L1/DRAM coalescing!)
    if (K_in >= 2048 && (K_in % 128) == 0) {
        const dim3 grid((unsigned)((M_out + 64 - 1) / 64), (unsigned)max_tiles, 1);
        if (fuse_relu2) {
            mxfp4_grouped_fwd_bk128_kernel<true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(x_ptr)),
                reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
                reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
                reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
                reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(y_ptr)),
                reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(r_ptr)),
                M_out, K_in
            );
        } else {
            mxfp4_grouped_fwd_bk128_kernel<false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(x_ptr)),
                reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
                reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
                reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
                reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(y_ptr)),
                nullptr,
                M_out, K_in
            );
        }
        return (int)hipGetLastError();
    }
    const dim3 grid((unsigned)((M_out + ERGO_BM - 1) / ERGO_BM), (unsigned)max_tiles, 1);
    if (fuse_relu2) {
        mxfp4_grouped_fwd_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(x_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(y_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(r_ptr)),
            M_out, K_in
        );
    } else {
        mxfp4_grouped_fwd_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(x_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(y_ptr)),
            nullptr,
            M_out, K_in
        );
    }
    return (int)hipGetLastError();
}

extern "C" int launch_mxfp4_grouped_bwd(
    uint64_t dy_ptr,
    uint64_t r_saved_ptr,
    uint64_t w_pk_ptr,
    uint64_t w_sc_ptr,
    uint64_t bounds_ptr,
    uint64_t tile_desc_ptr,
    uint64_t dx_ptr,
    int M_out,
    int K_in,
    int max_tiles,
    int fuse_drelu2,
    uint64_t stream_ptr
) {
    if ((M_out % ERGO_BK) != 0 || (K_in % 32) != 0) return -3;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const dim3 grid((unsigned)((K_in + ERGO_BM - 1) / ERGO_BM), (unsigned)max_tiles, 1);
    const dim3 block(ERGO_NT, 1, 1);
    if (fuse_drelu2) {
        mxfp4_grouped_bwd_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(dy_ptr)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(r_saved_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(dx_ptr)),
            M_out, K_in
        );
    } else {
        mxfp4_grouped_bwd_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(dy_ptr)),
            nullptr,
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_pk_ptr)),
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w_sc_ptr)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tile_desc_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(dx_ptr)),
            M_out, K_in
        );
    }
    return (int)hipGetLastError();
}

// ======================================================================================
// KERNEL 4: Fused Post-Expert FP32 RMSNorm + Weighted Top-K Combine (FWD & ZERO-ATOMIC BWD)
//   Replaces ~10 eager PyTorch FP32 ops on [N*K, H] (12.0s @ B4x512 -> ~0.6s!)
// ======================================================================================
__device__ __forceinline__ float warp_reduce_sum_w32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// 4A. Compute inv_rms[p] = rsqrt(mean(o_sorted[p]^2) + eps) for every sorted row p in [0 .. n_slots-1]
__launch_bounds__(256, 4)
__global__ void compute_row_inv_rms_kernel(
    const uint16_t* __restrict__ o_sorted, // [n_slots, H] BF16
    float*          __restrict__ inv_rms,  // [n_slots] FP32
    const int H,
    const float eps
) {
    const int p = (int)blockIdx.x;
    const int tid = threadIdx.x;
    const uint16_t* row = o_sorted + (size_t)p * (size_t)H;

    float sum_sq = 0.0f;
    // Vectorized uint4 loads (8 BF16s = 16B per load)
    const int n_vec = H >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < n_vec; i += 256) {
        uint16_t v8[8];
        *reinterpret_cast<uint4*>(v8) = row4[i];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float f = bf2f(v8[q]);
            sum_sq += f * f;
        }
    }

    sum_sq = warp_reduce_sum_w32(sum_sq);
    __shared__ float smem[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) smem[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum_w32(tot);
        if (lane == 0) {
            inv_rms[p] = rsqrtf(tot / (float)H + eps);
        }
    }
}

// 4B. Fused forward: out[t, c] = sum_{k=0}^{K-1} (o_sorted[inv_order[t*K+k], c] * inv_rms[p] * weight[e, c] * topk_w[t, k])
//     grid = (H / 1024, N), block = 256 -> each thread handles 4 consecutive cols (2048B coalesced per block!)
__launch_bounds__(256, 4)
__global__ void post_expert_norm_combine_fwd_kernel(
    const uint16_t* __restrict__ o_sorted,     // [N*K, H] BF16
    const float*    __restrict__ inv_rms,      // [N*K] FP32
    const float*    __restrict__ weight,       // [E, H] FP32
    const int64_t*  __restrict__ inv_order,    // [N*K] int64
    const int64_t*  __restrict__ topk_idx,     // [N*K] int64
    const float*    __restrict__ topk_weights, // [N*K] FP32
    uint16_t*       __restrict__ out,          // [N, H] BF16
    const int H,
    const int k_top,
    const int n_experts
) {
    const int t   = (int)blockIdx.y;
    const int c0  = (int)blockIdx.x * 1024 + threadIdx.x * 4;
    if (c0 >= H) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int base_slot = t * k_top;

    for (int k = 0; k < k_top; ++k) {
        const int slot = base_slot + k;
        const int p = (int)inv_order[slot];
        int e = (int)topk_idx[slot];
        if (e < 0) e = 0;
        if (e >= n_experts) e = n_experts - 1;
        const float s = inv_rms[p] * topk_weights[slot];

        uint16_t o4[4];
        *reinterpret_cast<uint2*>(o4) = *reinterpret_cast<const uint2*>(o_sorted + (size_t)p * (size_t)H + (size_t)c0);
        const float4 w4 = *reinterpret_cast<const float4*>(weight + (size_t)e * (size_t)H + (size_t)c0);

        acc0 += bf2f(o4[0]) * w4.x * s;
        acc1 += bf2f(o4[1]) * w4.y * s;
        acc2 += bf2f(o4[2]) * w4.z * s;
        acc3 += bf2f(o4[3]) * w4.w * s;
    }

    uint16_t out4[4];
    out4[0] = f2bf_rne(acc0);
    out4[1] = f2bf_rne(acc1);
    out4[2] = f2bf_rne(acc2);
    out4[3] = f2bf_rne(acc3);
    *reinterpret_cast<uint2*>(out + (size_t)t * (size_t)H + (size_t)c0) = *reinterpret_cast<const uint2*>(out4);
}

// 4C. Fused backward w.r.t. o_sorted AND topk_weights (100% in-register, single pass over o_sorted/grad_out/weight!)
//     grid = n_slots, block = 512 (for H=8192 -> 16 elements/thread = 2 uint4s!)
template <bool NEED_GRAD_O, bool NEED_GRAD_TKW>
__launch_bounds__(512, 2)
__global__ void post_expert_norm_bwd_o_tkw_kernel(
    const uint16_t* __restrict__ grad_out,     // [N, H] BF16
    const uint16_t* __restrict__ o_sorted,     // [n_slots, H] BF16
    const float*    __restrict__ inv_rms,      // [n_slots] FP32
    const float*    __restrict__ weight,       // [E, H] FP32
    const int64_t*  __restrict__ s_e,          // [n_slots] int64
    const int64_t*  __restrict__ order,        // [n_slots] int64
    const float*    __restrict__ topk_weights, // [n_slots] FP32
    uint16_t*       __restrict__ grad_o,       // [n_slots, H] BF16
    float*          __restrict__ grad_tkw,     // [n_slots] FP32 (indexed by flat slot!)
    const int H,
    const int k_top
) {
    const int p    = (int)blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5; // 0..15

    const int flat_slot = (int)order[p];
    const int t = flat_slot / k_top;
    const int e = (int)s_e[p];
    const float ir   = inv_rms[p];
    const float w_tk = topk_weights[flat_slot];

    // Fast path for H == 8192 (16 elements per thread held completely in registers -> 1 single DRAM read!)
    const uint16_t* o_row = o_sorted + (size_t)p * (size_t)H;
    const uint16_t* g_row = grad_out + (size_t)t * (size_t)H;
    const float*    w_row = weight   + (size_t)e * (size_t)H;

    // Supports any H multiple of 4096 (max 2 chunks of 8 elements per thread for H=8192; generic loop otherwise)
    if (H == 8192) {
        const int c0 = tid * 8;
        const int c1 = c0 + 4096;
        uint16_t o0[8], o1[8], g0[8], g1[8];
        *reinterpret_cast<uint4*>(o0) = *reinterpret_cast<const uint4*>(o_row + c0);
        *reinterpret_cast<uint4*>(o1) = *reinterpret_cast<const uint4*>(o_row + c1);
        *reinterpret_cast<uint4*>(g0) = *reinterpret_cast<const uint4*>(g_row + c0);
        *reinterpret_cast<uint4*>(g1) = *reinterpret_cast<const uint4*>(g_row + c1);
        const float4 w0a = *reinterpret_cast<const float4*>(w_row + c0);
        const float4 w0b = *reinterpret_cast<const float4*>(w_row + c0 + 4);
        const float4 w1a = *reinterpret_cast<const float4*>(w_row + c1);
        const float4 w1b = *reinterpret_cast<const float4*>(w_row + c1 + 4);

        const float wf[16] = {
            w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w,
            w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w
        };
        float ou[16], gu[16];
        float sum_tkw = 0.0f;
        float sum_rms = 0.0f;

#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float u = bf2f(o0[q]) * ir;
            const float gt = bf2f(g0[q]);
            const float uw = u * wf[q];
            if constexpr (NEED_GRAD_TKW) sum_tkw += gt * uw;
            const float g_u = (gt * w_tk) * wf[q];
            ou[q] = u;
            gu[q] = g_u;
            if constexpr (NEED_GRAD_O) sum_rms += g_u * u;
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float u = bf2f(o1[q]) * ir;
            const float gt = bf2f(g1[q]);
            const float uw = u * wf[8 + q];
            if constexpr (NEED_GRAD_TKW) sum_tkw += gt * uw;
            const float g_u = (gt * w_tk) * wf[8 + q];
            ou[8 + q] = u;
            gu[8 + q] = g_u;
            if constexpr (NEED_GRAD_O) sum_rms += g_u * u;
        }

        __shared__ float s_tkw[16];
        __shared__ float s_rms[16];
        if constexpr (NEED_GRAD_TKW) {
            sum_tkw = warp_reduce_sum_w32(sum_tkw);
            if (lane == 0) s_tkw[wave] = sum_tkw;
        }
        if constexpr (NEED_GRAD_O) {
            sum_rms = warp_reduce_sum_w32(sum_rms);
            if (lane == 0) s_rms[wave] = sum_rms;
        }
        __syncthreads();

        __shared__ float b_dot_mean;
        if (wave == 0) {
            if constexpr (NEED_GRAD_TKW) {
                float vt = (lane < 16) ? s_tkw[lane] : 0.0f;
                vt = warp_reduce_sum_w32(vt);
                if (lane == 0) grad_tkw[flat_slot] = vt;
            }
            if constexpr (NEED_GRAD_O) {
                float vr = (lane < 16) ? s_rms[lane] : 0.0f;
                vr = warp_reduce_sum_w32(vr);
                if (lane == 0) b_dot_mean = vr / 8192.0f;
            }
        }
        if constexpr (NEED_GRAD_O) {
            __syncthreads();
            const float dm = b_dot_mean;
            uint16_t out0[8], out1[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                out0[q] = f2bf_rne(ir * (gu[q] - ou[q] * dm));
                out1[q] = f2bf_rne(ir * (gu[8 + q] - ou[8 + q] * dm));
            }
            *reinterpret_cast<uint4*>(grad_o + (size_t)p * 8192u + c0) = *reinterpret_cast<const uint4*>(out0);
            *reinterpret_cast<uint4*>(grad_o + (size_t)p * 8192u + c1) = *reinterpret_cast<const uint4*>(out1);
        }
        return;
    }

    // Generic fallback for any other H multiple of 8
    float sum_tkw = 0.0f, sum_rms = 0.0f;
    for (int c = tid * 8; c < H; c += 512 * 8) {
        uint16_t o8[8], g8[8];
        *reinterpret_cast<uint4*>(o8) = *reinterpret_cast<const uint4*>(o_row + c);
        *reinterpret_cast<uint4*>(g8) = *reinterpret_cast<const uint4*>(g_row + c);
        const float4 wa = *reinterpret_cast<const float4*>(w_row + c);
        const float4 wb = *reinterpret_cast<const float4*>(w_row + c + 4);
        const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float u = bf2f(o8[q]) * ir;
            const float gt = bf2f(g8[q]);
            if constexpr (NEED_GRAD_TKW) sum_tkw += gt * (u * wf[q]);
            if constexpr (NEED_GRAD_O) sum_rms += ((gt * w_tk) * wf[q]) * u;
        }
    }
    __shared__ float s_tkw[16], s_rms[16], b_dm;
    if constexpr (NEED_GRAD_TKW) { sum_tkw = warp_reduce_sum_w32(sum_tkw); if (lane == 0) s_tkw[wave] = sum_tkw; }
    if constexpr (NEED_GRAD_O)   { sum_rms = warp_reduce_sum_w32(sum_rms); if (lane == 0) s_rms[wave] = sum_rms; }
    __syncthreads();
    if (wave == 0) {
        if constexpr (NEED_GRAD_TKW) { float vt = warp_reduce_sum_w32((lane < 16) ? s_tkw[lane] : 0.0f); if (lane == 0) grad_tkw[flat_slot] = vt; }
        if constexpr (NEED_GRAD_O)   { float vr = warp_reduce_sum_w32((lane < 16) ? s_rms[lane] : 0.0f); if (lane == 0) b_dm = vr / (float)H; }
    }
    if constexpr (NEED_GRAD_O) {
        __syncthreads();
        const float dm = b_dm;
        for (int c = tid * 8; c < H; c += 512 * 8) {
            uint16_t o8[8], g8[8], out8[8];
            *reinterpret_cast<uint4*>(o8) = *reinterpret_cast<const uint4*>(o_row + c);
            *reinterpret_cast<uint4*>(g8) = *reinterpret_cast<const uint4*>(g_row + c);
            const float4 wa = *reinterpret_cast<const float4*>(w_row + c);
            const float4 wb = *reinterpret_cast<const float4*>(w_row + c + 4);
            const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float u = bf2f(o8[q]) * ir;
                const float g_u = (bf2f(g8[q]) * w_tk) * wf[q];
                out8[q] = f2bf_rne(ir * (g_u - u * dm));
            }
            *reinterpret_cast<uint4*>(grad_o + (size_t)p * (size_t)H + c) = *reinterpret_cast<const uint4*>(out8);
        }
    }
}

// 4D. Zero-atomic deterministic FP32 segmented reduction for grad_weight[E, H]!
//     grid = (H / 1024, E), block = 256 -> each block sums all rows [bounds[e] .. bounds[e+1]) for expert e!
__launch_bounds__(256, 4)
__global__ void post_expert_norm_bwd_w_kernel(
    const uint16_t* __restrict__ grad_out,     // [N, H] BF16
    const uint16_t* __restrict__ o_sorted,     // [n_slots, H] BF16
    const float*    __restrict__ inv_rms,      // [n_slots] FP32
    const int32_t*  __restrict__ bounds,       // [E + 1]
    const int64_t*  __restrict__ order,        // [n_slots]
    const float*    __restrict__ topk_weights, // [n_slots] FP32
    float*          __restrict__ grad_weight,  // [E, H] FP32
    const int H,
    const int k_top
) {
    const int e  = (int)blockIdx.y;
    const int c0 = (int)blockIdx.x * 1024 + threadIdx.x * 4;
    if (c0 >= H) return;

    const int p0 = bounds[e];
    const int p1 = bounds[e + 1];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int p = p0; p < p1; ++p) {
        const int flat_slot = (int)order[p];
        const int t = flat_slot / k_top;
        const float s = inv_rms[p] * topk_weights[flat_slot];

        uint16_t o4[4], g4[4];
        *reinterpret_cast<uint2*>(o4) = *reinterpret_cast<const uint2*>(o_sorted + (size_t)p * (size_t)H + (size_t)c0);
        *reinterpret_cast<uint2*>(g4) = *reinterpret_cast<const uint2*>(grad_out + (size_t)t * (size_t)H + (size_t)c0);

        acc0 += (bf2f(g4[0]) * bf2f(o4[0])) * s;
        acc1 += (bf2f(g4[1]) * bf2f(o4[1])) * s;
        acc2 += (bf2f(g4[2]) * bf2f(o4[2])) * s;
        acc3 += (bf2f(g4[3]) * bf2f(o4[3])) * s;
    }

    *reinterpret_cast<float4*>(grad_weight + (size_t)e * (size_t)H + (size_t)c0) = make_float4(acc0, acc1, acc2, acc3);
}

// 4E. Fused Zero-Atomic Token Unpermute + FP32 Sum (eliminates 768 MB FP32 temp in _ZeroAtomicTokenPermuteFn.bwd!)
//     out[t, c] = bf16( sum_{k=0}^{K-1} float(src_sorted[inv_order[t*K + k], c]) )
__launch_bounds__(256, 4)
__global__ void moe_unpermute_sum_bf16_kernel(
    const uint16_t* __restrict__ src_sorted, // [N*K, H] BF16
    const int64_t*  __restrict__ inv_order,  // [N*K] int64
    uint16_t*       __restrict__ out,        // [N, H] BF16
    const int H,
    const int k_top
) {
    const int t  = (int)blockIdx.y;
    const int c0 = (int)blockIdx.x * 1024 + threadIdx.x * 4;
    if (c0 >= H) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int base_slot = t * k_top;
    for (int k = 0; k < k_top; ++k) {
        const int p = (int)inv_order[base_slot + k];
        uint16_t v4[4];
        *reinterpret_cast<uint2*>(v4) = *reinterpret_cast<const uint2*>(src_sorted + (size_t)p * (size_t)H + (size_t)c0);
        acc0 += bf2f(v4[0]);
        acc1 += bf2f(v4[1]);
        acc2 += bf2f(v4[2]);
        acc3 += bf2f(v4[3]);
    }
    uint16_t o4[4];
    o4[0] = f2bf_rne(acc0);
    o4[1] = f2bf_rne(acc1);
    o4[2] = f2bf_rne(acc2);
    o4[3] = f2bf_rne(acc3);
    *reinterpret_cast<uint2*>(out + (size_t)t * (size_t)H + (size_t)c0) = *reinterpret_cast<const uint2*>(o4);
}

// ======================================================================================
// KERNEL 5: Dense Per-Channel INT8 W8A16 WMMA BF16->FP32 (Forward & Backward dX)
//   Eliminates 280 GB/micro-batch of `w_int8.to(bfloat16)` DRAM roundtrips!
//   Tile: BM=128, BN=64, BK=64, NT=256 (8 waves = 4x2, each wave 2x2 WMMAs = 32x32)
// ======================================================================================
__device__ __forceinline__ uint32_t int8_pair_to_bf16(int8_t a, int8_t b) {
    // All integers in [-128..127] are 100% EXACT in BF16 (low 16 bits of FP32 are identically 0!)
    const uint32_t ua = __float_as_uint((float)a);
    const uint32_t ub = __float_as_uint((float)b);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

__device__ __forceinline__ void decode_int8_16_to_lds(uint4 q16, uint16_t* __restrict__ dst_lds) {
    const uint32_t ws[4] = {q16.x, q16.y, q16.z, q16.w};
    uint32_t* out2 = reinterpret_cast<uint32_t*>(dst_lds);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ws[w];
        out2[2 * w]     = int8_pair_to_bf16((int8_t)(v & 0xFFu), (int8_t)((v >> 8) & 0xFFu));
        out2[2 * w + 1] = int8_pair_to_bf16((int8_t)((v >> 16) & 0xFFu), (int8_t)((v >> 24) & 0xFFu));
    }
}

__device__ __forceinline__ void decode_int8_16_to_lds_T(
    uint4 q16, uint16_t* __restrict__ As_T, int k_base, int m_loc, int blk8
) {
    const uint32_t ws[4] = {q16.x, q16.y, q16.z, q16.w};
    uint16_t vals[16];
    uint32_t* v2 = reinterpret_cast<uint32_t*>(vals);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = ws[w];
        v2[2 * w]     = int8_pair_to_bf16((int8_t)(v & 0xFFu), (int8_t)((v >> 8) & 0xFFu));
        v2[2 * w + 1] = int8_pair_to_bf16((int8_t)((v >> 16) & 0xFFu), (int8_t)((v >> 24) & 0xFFu));
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int j = (t + blk8) & 15;
        As_T[(k_base + j) * ERGO_LDS_STRIDE + m_loc] = vals[j];
    }
}

// 5A. Dense INT8 W8A16 Forward: Y[n, m] = (X[n, :] @ W_i8[m, :]^T) * scale[m]
__launch_bounds__(ERGO_NT, 2)
__global__ void int8_w8a16_fwd_kernel(
    const uint16_t* __restrict__ X,      // [N, K_in] BF16
    const int8_t*   __restrict__ W_i8,   // [M_out, K_in] int8
    const float*    __restrict__ scale,  // [M_out] FP32
    uint16_t*       __restrict__ Y_out,  // [N, M_out] BF16
    const int N,
    const int M_out,
    const int K_in
) {
    constexpr int BM_D = 128;
    constexpr int BN_D = 64;
    const int m0 = (int)blockIdx.x * BM_D;
    const int n0 = (int)blockIdx.y * BN_D;

    __shared__ __align__(16) uint16_t As[BM_D * ERGO_LDS_STRIDE]; // 18 KiB
    __shared__ __align__(16) uint16_t Bs[BN_D * ERGO_LDS_STRIDE]; //  9 KiB -> 27 KiB total

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm   = wave & 3;   // 0..3 -> 32 rows/wave (TM=2)
    const int wn   = wave >> 2;  // 0..1 -> 32 cols/wave (TN=2)

    // A-load: 128 rows x 64 int8 = 512 uint4s = 2 uint4s/thread (4 adjacent threads = 64B coalesced!)
    const int a_row0  = tid >> 2;        // 0..63
    const int a_row1  = a_row0 + 64;     // 64..127
    const int a_col16 = (tid & 3) * 16;  // 0, 16, 32, 48
    const bool a_ok0  = (m0 + a_row0 < M_out);
    const bool a_ok1  = (m0 + a_row1 < M_out);
    const int8_t* w_r0 = W_i8 + (size_t)(m0 + a_row0) * (size_t)K_in;
    const int8_t* w_r1 = W_i8 + (size_t)(m0 + a_row1) * (size_t)K_in;

    // B-load: 64 rows x 64 BF16 = 512 uint4s = 2 uint4s/thread (8 adjacent threads = 128B coalesced!)
    const int b_row0 = tid >> 3;        // 0..31
    const int b_row1 = b_row0 + 32;     // 32..63
    const int b_col8 = (tid & 7) * 8;
    const bool b_ok0 = (n0 + b_row0 < N);
    const bool b_ok1 = (n0 + b_row1 < N);
    const uint16_t* x_r0 = X + (size_t)(n0 + b_row0) * (size_t)K_in;
    const uint16_t* x_r1 = X + (size_t)(n0 + b_row1) * (size_t)K_in;

    uint4 a_reg0 = make_uint4(0,0,0,0), a_reg1 = make_uint4(0,0,0,0);
    uint4 b_reg0 = make_uint4(0,0,0,0), b_reg1 = make_uint4(0,0,0,0);

    auto load_regs = [&](int ks) {
        const size_t koff = (size_t)ks * ERGO_BK;
        if (a_ok0) a_reg0 = *reinterpret_cast<const uint4*>(w_r0 + koff + a_col16);
        if (a_ok1) a_reg1 = *reinterpret_cast<const uint4*>(w_r1 + koff + a_col16);
        if (b_ok0) b_reg0 = *reinterpret_cast<const uint4*>(x_r0 + koff + b_col8);
        if (b_ok1) b_reg1 = *reinterpret_cast<const uint4*>(x_r1 + koff + b_col8);
    };

    auto store_lds = [&]() {
        decode_int8_16_to_lds(a_reg0, As + a_row0 * ERGO_LDS_STRIDE + a_col16);
        decode_int8_16_to_lds(a_reg1, As + a_row1 * ERGO_LDS_STRIDE + a_col16);
        *reinterpret_cast<uint4*>(Bs + b_row0 * ERGO_LDS_STRIDE + b_col8) = b_reg0;
        *reinterpret_cast<uint4*>(Bs + b_row1 * ERGO_LDS_STRIDE + b_col8) = b_reg1;
    };

    v8f acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int nks = K_in / ERGO_BK;
    load_regs(0);
    store_lds();
    __syncthreads();

    const int r = lane & 15;
    const int ab0 = (wm * 32 + r) * ERGO_LDS_STRIDE;
    const int ab1 = (wm * 32 + 16 + r) * ERGO_LDS_STRIDE;
    const int bb0 = (wn * 32 + r) * ERGO_LDS_STRIDE;
    const int bb1 = (wn * 32 + 16 + r) * ERGO_LDS_STRIDE;

    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);

#pragma unroll
        for (int kk = 0; kk < ERGO_BK; kk += 16) {
            const v16s af0 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(As + ab0 + kk), *reinterpret_cast<const uint4*>(As + ab0 + kk + 8)});
            const v16s af1 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(As + ab1 + kk), *reinterpret_cast<const uint4*>(As + ab1 + kk + 8)});
            const v16s bf0 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(Bs + bb0 + kk), *reinterpret_cast<const uint4*>(Bs + bb0 + kk + 8)});
            const v16s bf1 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(Bs + bb1 + kk), *reinterpret_cast<const uint4*>(Bs + bb1 + kk + 8)});

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf1, af0, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af1, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf1, af1, acc[1][1]);
        }

        if (ks + 1 < nks) {
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    const int cm = lane & 15;
    const int cn = lane >> 4;
    const int m_out0 = m0 + wm * 32 + cm;
    const int m_out1 = m0 + wm * 32 + 16 + cm;
    const bool ok0 = (m_out0 < M_out);
    const bool ok1 = (m_out1 < M_out);
    const float sc0 = ok0 ? scale[m_out0] : 0.0f;
    const float sc1 = ok1 ? scale[m_out1] : 0.0f;

#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int n_glob = n0 + wn * 32 + j * 16 + 2 * e + cn;
            if (n_glob < N) {
                const size_t roff = (size_t)n_glob * (size_t)M_out;
                if (ok0) Y_out[roff + (size_t)m_out0] = f2bf_rne(acc[0][j][e] * sc0);
                if (ok1) Y_out[roff + (size_t)m_out1] = f2bf_rne(acc[1][j][e] * sc1);
            }
        }
    }
}

// 5B. Dense INT8 W8A16 Backward: dX[n, k] = sum_m (dY[n, m] * scale[m]) * W_i8[m, k]
__launch_bounds__(ERGO_NT, 2)
__global__ void int8_w8a16_bwd_kernel(
    const uint16_t* __restrict__ dY,     // [N, M_out] BF16
    const int8_t*   __restrict__ W_i8,   // [M_out, K_in] int8
    const float*    __restrict__ scale,  // [M_out] FP32
    uint16_t*       __restrict__ dX_out, // [N, K_in] BF16
    const int N,
    const int M_out,
    const int K_in
) {
    constexpr int BK_D = 128;
    constexpr int BN_D = 64;
    const int k0 = (int)blockIdx.x * BK_D;
    const int n0 = (int)blockIdx.y * BN_D;

    __shared__ __align__(16) uint16_t As_T[BK_D * ERGO_LDS_STRIDE]; // [128 k_loc, 64 m_loc (+8)]
    __shared__ __align__(16) uint16_t Bs[BN_D * ERGO_LDS_STRIDE];   // [64  n_loc, 64 m_loc (+8)]
    __shared__ float S_tile[ERGO_BK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm   = wave & 3;
    const int wn   = wave >> 2;

    // A-load (coalesced along K_in!): 64 m_rows x 128 k_cols = 512 uint4s = 2 uint4s/thread
    const int m_loc0 = tid >> 3;        // 0..31
    const int m_loc1 = m_loc0 + 32;     // 32..63
    const int blk8   = tid & 7;         // 0..7 -> k_loc = blk8 * 16 (8 threads read 128B coalesced!)
    const int k_glob = k0 + blk8 * 16;
    const bool k_ok  = (k_glob < K_in);

    // B-load: 64 n_rows x 64 m_cols = 512 uint4s = 2 uint4s/thread
    const int b_row0 = tid >> 3;        // 0..31
    const int b_row1 = b_row0 + 32;     // 32..63
    const int b_col8 = (tid & 7) * 8;
    const bool b_ok0 = (n0 + b_row0 < N);
    const bool b_ok1 = (n0 + b_row1 < N);
    const uint16_t* dy_r0 = dY + (size_t)(n0 + b_row0) * (size_t)M_out;
    const uint16_t* dy_r1 = dY + (size_t)(n0 + b_row1) * (size_t)M_out;

    uint4 a_reg0 = make_uint4(0,0,0,0), a_reg1 = make_uint4(0,0,0,0);
    uint4 b_reg0 = make_uint4(0,0,0,0), b_reg1 = make_uint4(0,0,0,0);
    float sc_reg = 0.0f;

    auto load_regs = [&](int ms) {
        const int m_base = ms * ERGO_BK;
        if (k_ok && (m_base + m_loc0) < M_out)
            a_reg0 = *reinterpret_cast<const uint4*>(W_i8 + (size_t)(m_base + m_loc0) * (size_t)K_in + k_glob);
        else
            a_reg0 = make_uint4(0,0,0,0);
        if (k_ok && (m_base + m_loc1) < M_out)
            a_reg1 = *reinterpret_cast<const uint4*>(W_i8 + (size_t)(m_base + m_loc1) * (size_t)K_in + k_glob);
        else
            a_reg1 = make_uint4(0,0,0,0);
        if (b_ok0) b_reg0 = *reinterpret_cast<const uint4*>(dy_r0 + (size_t)m_base + b_col8);
        if (b_ok1) b_reg1 = *reinterpret_cast<const uint4*>(dy_r1 + (size_t)m_base + b_col8);
        if (tid < ERGO_BK) sc_reg = (m_base + tid < M_out) ? scale[m_base + tid] : 0.0f;
    };

    auto store_lds = [&]() {
        if (tid < ERGO_BK) S_tile[tid] = sc_reg;
        decode_int8_16_to_lds_T(a_reg0, As_T, blk8 * 16, m_loc0, blk8);
        decode_int8_16_to_lds_T(a_reg1, As_T, blk8 * 16, m_loc1, blk8);
        __syncthreads();
        // Multiply dY by scale[m] in FP32 -> BF16 while writing Bs!
        const float4 sa = *reinterpret_cast<const float4*>(S_tile + b_col8);
        const float4 sb = *reinterpret_cast<const float4*>(S_tile + b_col8 + 4);
        const float sf[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
        uint16_t d0[8], d1[8], o0[8], o1[8];
        *reinterpret_cast<uint4*>(d0) = b_reg0;
        *reinterpret_cast<uint4*>(d1) = b_reg1;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            o0[q] = f2bf_rne(bf2f(d0[q]) * sf[q]);
            o1[q] = f2bf_rne(bf2f(d1[q]) * sf[q]);
        }
        *reinterpret_cast<uint4*>(Bs + b_row0 * ERGO_LDS_STRIDE + b_col8) = *reinterpret_cast<const uint4*>(o0);
        *reinterpret_cast<uint4*>(Bs + b_row1 * ERGO_LDS_STRIDE + b_col8) = *reinterpret_cast<const uint4*>(o1);
    };

    v8f acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int nms = M_out / ERGO_BK;
    load_regs(0);
    store_lds();
    __syncthreads();

    const int r = lane & 15;
    const int ab0 = (wm * 32 + r) * ERGO_LDS_STRIDE;
    const int ab1 = (wm * 32 + 16 + r) * ERGO_LDS_STRIDE;
    const int bb0 = (wn * 32 + r) * ERGO_LDS_STRIDE;
    const int bb1 = (wn * 32 + 16 + r) * ERGO_LDS_STRIDE;

    for (int ms = 0; ms < nms; ++ms) {
        if (ms + 1 < nms) load_regs(ms + 1);

#pragma unroll
        for (int mm = 0; mm < ERGO_BK; mm += 16) {
            const v16s af0 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(As_T + ab0 + mm), *reinterpret_cast<const uint4*>(As_T + ab0 + mm + 8)});
            const v16s af1 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(As_T + ab1 + mm), *reinterpret_cast<const uint4*>(As_T + ab1 + mm + 8)});
            const v16s bf0 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(Bs + bb0 + mm), *reinterpret_cast<const uint4*>(Bs + bb0 + mm + 8)});
            const v16s bf1 = __builtin_bit_cast(v16s, (uint4[2]){*reinterpret_cast<const uint4*>(Bs + bb1 + mm), *reinterpret_cast<const uint4*>(Bs + bb1 + mm + 8)});

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf1, af0, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf0, af1, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf1, af1, acc[1][1]);
        }

        if (ms + 1 < nms) {
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    const int cm = lane & 15;
    const int cn = lane >> 4;
    const int k_out0 = k0 + wm * 32 + cm;
    const int k_out1 = k0 + wm * 32 + 16 + cm;
    const bool ok0 = (k_out0 < K_in);
    const bool ok1 = (k_out1 < K_in);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int n_glob = n0 + wn * 32 + j * 16 + 2 * e + cn;
            if (n_glob < N) {
                const size_t roff = (size_t)n_glob * (size_t)K_in;
                if (ok0) dX_out[roff + (size_t)k_out0] = f2bf_rne(acc[0][j][e]);
                if (ok1) dX_out[roff + (size_t)k_out1] = f2bf_rne(acc[1][j][e]);
            }
        }
    }
}

// ======================================================================================
// ADDITIONAL C-ABI HOST LAUNCHERS (Post-Expert Norm Combine + Int8 W8A16)
// ======================================================================================
extern "C" int launch_post_expert_norm_combine_fwd(
    uint64_t o_sorted_ptr, uint64_t weight_ptr, uint64_t inv_order_ptr,
    uint64_t topk_idx_ptr, uint64_t topk_weights_ptr,
    uint64_t out_ptr, uint64_t inv_rms_ptr,
    int n_tokens, int k_top, int n_experts, int H, float eps, uint64_t stream_ptr
) {
    if ((H % 8) != 0) return -4;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_slots = n_tokens * k_top;
    compute_row_inv_rms_kernel<<<dim3((unsigned)n_slots), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(inv_rms_ptr)),
        H, eps
    );
    post_expert_norm_combine_fwd_kernel<<<dim3((unsigned)((H + 1023) / 1024), (unsigned)n_tokens), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(inv_rms_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(weight_ptr)),
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(inv_order_ptr)),
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(topk_idx_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_ptr)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(out_ptr)),
        H, k_top, n_experts
    );
    return (int)hipGetLastError();
}

extern "C" int launch_post_expert_norm_combine_bwd(
    uint64_t grad_out_ptr, uint64_t o_sorted_ptr, uint64_t inv_rms_ptr,
    uint64_t weight_ptr, uint64_t bounds_ptr, uint64_t s_e_ptr,
    uint64_t order_ptr, uint64_t topk_weights_ptr,
    uint64_t grad_o_ptr, uint64_t grad_w_ptr, uint64_t grad_tkw_ptr,
    int n_tokens, int k_top, int n_experts, int H,
    int need_grad_o, int need_grad_w, int need_grad_tkw, uint64_t stream_ptr
) {
    if ((H % 8) != 0) return -5;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_slots = n_tokens * k_top;

    if (need_grad_o && need_grad_tkw) {
        post_expert_norm_bwd_o_tkw_kernel<true, true><<<dim3((unsigned)n_slots), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(grad_out_ptr)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(inv_rms_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(weight_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(s_e_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(order_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(grad_o_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(grad_tkw_ptr)),
            H, k_top
        );
    } else if (need_grad_o) {
        post_expert_norm_bwd_o_tkw_kernel<true, false><<<dim3((unsigned)n_slots), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(grad_out_ptr)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(inv_rms_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(weight_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(s_e_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(order_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_ptr)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(grad_o_ptr)),
            nullptr,
            H, k_top
        );
    } else if (need_grad_tkw) {
        post_expert_norm_bwd_o_tkw_kernel<false, true><<<dim3((unsigned)n_slots), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(grad_out_ptr)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(inv_rms_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(weight_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(s_e_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(order_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_ptr)),
            nullptr,
            reinterpret_cast<float*>(static_cast<uintptr_t>(grad_tkw_ptr)),
            H, k_top
        );
    }

    if (need_grad_w) {
        post_expert_norm_bwd_w_kernel<<<dim3((unsigned)((H + 1023) / 1024), (unsigned)n_experts), dim3(256), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(grad_out_ptr)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(o_sorted_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(inv_rms_ptr)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(bounds_ptr)),
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(order_ptr)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(grad_w_ptr)),
            H, k_top
        );
    }
    return (int)hipGetLastError();
}

extern "C" int launch_int8_w8a16_fwd(
    uint64_t x_ptr, uint64_t w_i8_ptr, uint64_t scale_ptr, uint64_t y_ptr,
    int N, int M_out, int K_in, uint64_t stream_ptr
) {
    if ((K_in % ERGO_BK) != 0) return -6;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const dim3 grid((unsigned)((M_out + 127) / 128), (unsigned)((N + 63) / 64), 1);
    int8_w8a16_fwd_kernel<<<grid, dim3(ERGO_NT), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(x_ptr)),
        reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(w_i8_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(scale_ptr)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(y_ptr)),
        N, M_out, K_in
    );
    return (int)hipGetLastError();
}

extern "C" int launch_int8_w8a16_bwd(
    uint64_t dy_ptr, uint64_t w_i8_ptr, uint64_t scale_ptr, uint64_t dx_ptr,
    int N, int M_out, int K_in, uint64_t stream_ptr
) {
    if ((M_out % ERGO_BK) != 0 || (K_in % 16) != 0) return -7;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    const dim3 grid((unsigned)((K_in + 127) / 128), (unsigned)((N + 63) / 64), 1);
    int8_w8a16_bwd_kernel<<<grid, dim3(ERGO_NT), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(dy_ptr)),
        reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(w_i8_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(scale_ptr)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(dx_ptr)),
        N, M_out, K_in
    );
    return (int)hipGetLastError();
}

extern "C" int launch_moe_unpermute_sum_bf16(
    uint64_t src_sorted_ptr, uint64_t inv_order_ptr, uint64_t out_ptr,
    int n_tokens, int k_top, int H, uint64_t stream_ptr
) {
    if ((H % 4) != 0) return -8;
    hipStream_t stream = reinterpret_cast<hipStream_t>(static_cast<uintptr_t>(stream_ptr));
    moe_unpermute_sum_bf16_kernel<<<dim3((unsigned)((H + 1023) / 1024), (unsigned)n_tokens), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(src_sorted_ptr)),
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(inv_order_ptr)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(out_ptr)),
        H, k_top
    );
    return (int)hipGetLastError();
}
