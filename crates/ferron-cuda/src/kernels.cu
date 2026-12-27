// Ferron's CUDA kernels, compiled at runtime by NVRTC for the exact GPU.
//
// Every kernel's parameter list MUST match its entry in `kernels.rs`
// (SIGNATURES): launches are checked against that table.

#define NEG_FLT_MAX (-3.402823466e+38f)

// ---------------------------------------------------------------------------
// SGEMM: C[M,N] = A[M,K] · B[K,N], batched, with optional split-K.
//
// Operands are addressed through strides, so transposed views need no copy:
//   A(m,k) = A[m*sam + k*sak]      B(k,n) = B[k*sbk + n*sbn]
//
// Each 256-thread block computes a BM×BN tile of C (BM, BN ∈ {16, 32, 64},
// chosen per call to fit the shape), staging BM×16 slices of A and 16×BN
// slices of B through shared memory; thread (ty, tx) accumulates rows
// ty+16i and columns tx+16j, so neighbouring threads touch neighbouring
// shared-memory banks.
//
// blockIdx.z = batch·splits + split. Split `s` covers k in
// [s·k_chunk, (s+1)·k_chunk); every (batch, split) writes its own M×N
// slab at C + z·M·N. With splits = 1 that is the result itself; otherwise
// it is a workspace whose slabs a reduction then sums in a fixed order
// (deterministic, unlike atomics).
// ---------------------------------------------------------------------------
#define TK 16

template <int BM, int BN>
__device__ __forceinline__ void sgemm_tile(int M, int N, int K,
                                           const float* __restrict__ A, int sam, int sak,
                                           const float* __restrict__ B, int sbk, int sbn,
                                           float* __restrict__ C, int sa_batch, int sb_batch,
                                           int splits, int k_chunk)
{
    constexpr int TM = BM / 16, TN = BN / 16;
    __shared__ float As[TK][BM + 1];  // +1 column avoids bank conflicts
    __shared__ float Bs[TK][BN + 1];

    const int z = blockIdx.z;
    const int batch = z / splits, split = z - batch * splits;
    A += (long long)batch * sa_batch;
    B += (long long)batch * sb_batch;
    C += (long long)z * M * N;
    const int k_begin = split * k_chunk;
    const int k_end = min(K, k_begin + k_chunk);

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // Neighbouring threads load along whichever axis is contiguous in
    // global memory, so plain and transposed operands both coalesce.
    // Each thread stages LA elements of every A slice and LB of every B
    // slice; the next slice is fetched into registers while the current
    // one is multiplied, hiding global-memory latency.
    constexpr int LA = BM * TK / 256, LB = TK * BN / 256;
    const bool a_rows = sak == 1, b_rows = sbn == 1 || sbk != 1;
    float ra[LA], rb[LB];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / TK : i % BM, k = a_rows ? i % TK : i / BM;
            int gm = row0 + m, gk = k0 + k;
            ra[l] = (gm < M && gk < k_end) ? A[(long long)gm * sam + (long long)gk * sak] : 0.0f;
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % TK, n = b_rows ? i % BN : i / TK;
            int gk = k0 + k, gn = col0 + n;
            rb[l] = (gk < k_end && gn < N) ? B[(long long)gk * sbk + (long long)gn * sbn] : 0.0f;
        }
    };

    fetch(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += TK) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / TK : i % BM, k = a_rows ? i % TK : i / BM;
            As[k][m] = ra[l];
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % TK, n = b_rows ? i % BN : i / TK;
            Bs[k][n] = rb[l];
        }
        __syncthreads();
        if (k0 + TK < k_end) fetch(k0 + TK);

#pragma unroll
        for (int k = 0; k < TK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[k][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = row0 + ty + 16 * i;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = col0 + tx + 16 * j;
            if (r < M && c < N) C[(long long)r * N + c] = acc[i][j];
        }
    }
}

// The large-tile variant for BM, BN ∈ {64, 128}: thread (ty, tx) owns
// rows ty·4 + {0..3} (+64 for 128-row tiles) and the same pattern of
// columns, so each k step reads its A and B values from shared memory as
// float4s and performs TM·TN fused multiply-adds per 4·(TM+TN)/4 reads (an
// 8×8 tile does 64 FMAs for 4 vector reads, against 16 FMAs for 8 scalar
// reads in sgemm_tile's 4×4). Rows of the staging buffers are padded by 4
// floats: aligned for float4, and only 2-way bank conflicts on the stores.
template <int BM, int BN>
__device__ __forceinline__ void sgemm_tile_wide(int M, int N, int K,
                                                const float* __restrict__ A, int sam, int sak,
                                                const float* __restrict__ B, int sbk, int sbn,
                                                float* __restrict__ C, int sa_batch, int sb_batch,
                                                int splits, int k_chunk)
{
    constexpr int TM = BM / 16, TN = BN / 16;
    __shared__ __align__(16) float As[TK][BM + 4];
    __shared__ __align__(16) float Bs[TK][BN + 4];

    const int z = blockIdx.z;
    const int batch = z / splits, split = z - batch * splits;
    A += (long long)batch * sa_batch;
    B += (long long)batch * sb_batch;
    C += (long long)z * M * N;
    const int k_begin = split * k_chunk;
    const int k_end = min(K, k_begin + k_chunk);

    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    constexpr int LA = BM * TK / 256, LB = TK * BN / 256;
    const bool a_rows = sak == 1, b_rows = sbn == 1 || sbk != 1;
    float ra[LA], rb[LB];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / TK : i % BM, k = a_rows ? i % TK : i / BM;
            int gm = row0 + m, gk = k0 + k;
            ra[l] = (gm < M && gk < k_end) ? A[(long long)gm * sam + (long long)gk * sak] : 0.0f;
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % TK, n = b_rows ? i % BN : i / TK;
            int gk = k0 + k, gn = col0 + n;
            rb[l] = (gk < k_end && gn < N) ? B[(long long)gk * sbk + (long long)gn * sbn] : 0.0f;
        }
    };

    fetch(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += TK) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / TK : i % BM, k = a_rows ? i % TK : i / BM;
            As[k][m] = ra[l];
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % TK, n = b_rows ? i % BN : i / TK;
            Bs[k][n] = rb[l];
        }
        __syncthreads();
        if (k0 + TK < k_end) fetch(k0 + TK);

#pragma unroll
        for (int k = 0; k < TK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int g = 0; g < TM / 4; ++g) {
                float4 v = *reinterpret_cast<const float4*>(&As[k][g * 64 + ty * 4]);
                a[4 * g] = v.x; a[4 * g + 1] = v.y; a[4 * g + 2] = v.z; a[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int g = 0; g < TN / 4; ++g) {
                float4 v = *reinterpret_cast<const float4*>(&Bs[k][g * 64 + tx * 4]);
                b[4 * g] = v.x; b[4 * g + 1] = v.y; b[4 * g + 2] = v.z; b[4 * g + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = row0 + (i / 4) * 64 + ty * 4 + (i % 4);
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = col0 + (j / 4) * 64 + tx * 4 + (j % 4);
            if (c < N) C[(long long)r * N + c] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------------------
// BF16 tensor-core GEMM (opt-in: Device::set_matmul_precision).
//
// Same interface as the SGEMM kernels (FP32 operands through strides,
// split-K slabs), but each BK = 32 slice is rounded to bfloat16 while
// being staged in shared memory, and multiplied with the tensor cores'
// mma.sync m16n8k16 instruction, accumulating in FP32. bfloat16 keeps
// FP32's exponent range with an 8-bit significand, so products lose
// precision (≈3 significant digits per input) but never overflow.
//
// 256 threads = 8 warps in a 2 × 4 grid; each warp computes a
// (BM/2) × (BN/4) part of the tile as (BM/32) × (BN/32) mma tiles. Shared
// memory holds A as [m][k] and B as [n][k] (k contiguous), rows padded
// by 8 halves so the fragment loads of a warp hit distinct banks.
// Requires sm_80 or newer; the host only selects it there.
// ---------------------------------------------------------------------------
#define BK16 32
#define BPAD 8

__device__ __forceinline__ unsigned short to_bf16(float x)
{
#if __CUDA_ARCH__ >= 800
    unsigned short r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
#else
    return 0;
#endif
}

template <int BM, int BN>
__device__ __forceinline__ void bgemm_tile(int M, int N, int K, const float* __restrict__ A,
                                           int sam, int sak, const float* __restrict__ B, int sbk,
                                           int sbn, float* __restrict__ C, int sa_batch,
                                           int sb_batch, int splits, int k_chunk)
{
#if __CUDA_ARCH__ >= 800
    constexpr int WM = BM / 2, WN = BN / 4;  // warp tile
    constexpr int MT = WM / 16, NT = WN / 8;  // mma tiles per warp
    __shared__ __align__(16) unsigned short As[BM][BK16 + BPAD];
    __shared__ __align__(16) unsigned short Bs[BN][BK16 + BPAD];

    const int z = blockIdx.z;
    const int batch = z / splits, split = z - batch * splits;
    A += (long long)batch * sa_batch;
    B += (long long)batch * sb_batch;
    C += (long long)z * M * N;
    const int k_begin = split * k_chunk;
    const int k_end = min(K, k_begin + k_chunk);

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / 4, wn = warp % 4;
    const int g = lane / 4, t = lane % 4;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int x = 0; x < 4; ++x) acc[i][j][x] = 0.0f;

    // Global loads coalesce along whichever axis is contiguous, as in
    // sgemm_tile; the next slice is fetched while the current one is used.
    constexpr int LA = BM * BK16 / 256, LB = BN * BK16 / 256;
    const bool a_rows = sak == 1, b_rows = sbn == 1 || sbk != 1;
    float ra[LA], rb[LB];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / BK16 : i % BM, k = a_rows ? i % BK16 : i / BM;
            int gm = row0 + m, gk = k0 + k;
            ra[l] = (gm < M && gk < k_end) ? A[(long long)gm * sam + (long long)gk * sak] : 0.0f;
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % BK16, n = b_rows ? i % BN : i / BK16;
            int gk = k0 + k, gn = col0 + n;
            rb[l] = (gk < k_end && gn < N) ? B[(long long)gk * sbk + (long long)gn * sbn] : 0.0f;
        }
    };

    fetch(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += BK16) {
#pragma unroll
        for (int l = 0; l < LA; ++l) {
            int i = tid + 256 * l;
            int m = a_rows ? i / BK16 : i % BM, k = a_rows ? i % BK16 : i / BM;
            As[m][k] = to_bf16(ra[l]);
        }
#pragma unroll
        for (int l = 0; l < LB; ++l) {
            int i = tid + 256 * l;
            int k = b_rows ? i / BN : i % BK16, n = b_rows ? i % BN : i / BK16;
            Bs[n][k] = to_bf16(rb[l]);
        }
        __syncthreads();
        if (k0 + BK16 < k_end) fetch(k0 + BK16);

#pragma unroll
        for (int kk = 0; kk < BK16; kk += 16) {
            unsigned a[MT][4], b[NT][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wm * WM + i * 16 + g;
                a[i][0] = *reinterpret_cast<const unsigned*>(&As[r][kk + t * 2]);
                a[i][1] = *reinterpret_cast<const unsigned*>(&As[r + 8][kk + t * 2]);
                a[i][2] = *reinterpret_cast<const unsigned*>(&As[r][kk + t * 2 + 8]);
                a[i][3] = *reinterpret_cast<const unsigned*>(&As[r + 8][kk + t * 2 + 8]);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int n = wn * WN + j * 8 + g;
                b[j][0] = *reinterpret_cast<const unsigned*>(&Bs[n][kk + t * 2]);
                b[j][1] = *reinterpret_cast<const unsigned*>(&Bs[n][kk + t * 2 + 8]);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]),
                          "+f"(acc[i][j][3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]),
                          "r"(b[j][1]));
        }
        __syncthreads();
    }

    // Accumulator layout: (row g, cols 2t, 2t+1) and (row g + 8, same cols).
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = row0 + wm * WM + i * 16 + g + 8 * h;
                if (r >= M) continue;
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int c = col0 + wn * WN + j * 8 + t * 2 + x;
                    if (c < N) C[(long long)r * N + c] = acc[i][j][2 * h + x];
                }
            }
#endif
}

#define SGEMM_PARAMS                                                                     \
    int M, int N, int K, const float* __restrict__ A, int sam, int sak,                  \
        const float* __restrict__ B, int sbk, int sbn, float* __restrict__ C, int sa_batch, \
        int sb_batch, int splits, int k_chunk
#define SGEMM_ARGS M, N, K, A, sam, sak, B, sbk, sbn, C, sa_batch, sb_batch, splits, k_chunk
#define SGEMM_KERNEL(BM, BN)                                                     \
    extern "C" __global__ void __launch_bounds__(256) sgemm_##BM##x##BN(SGEMM_PARAMS) \
    {                                                                            \
        sgemm_tile<BM, BN>(SGEMM_ARGS);                                          \
    }

SGEMM_KERNEL(16, 16)
SGEMM_KERNEL(16, 32)
SGEMM_KERNEL(16, 64)
SGEMM_KERNEL(32, 16)
SGEMM_KERNEL(32, 32)
SGEMM_KERNEL(32, 64)
SGEMM_KERNEL(64, 16)
SGEMM_KERNEL(64, 32)
SGEMM_KERNEL(64, 64)

#define SGEMM_WIDE_KERNEL(BM, BN)                                                         \
    extern "C" __global__ void __launch_bounds__(256, 2) sgemm_##BM##x##BN(SGEMM_PARAMS) \
    {                                                                                     \
        sgemm_tile_wide<BM, BN>(SGEMM_ARGS);                                              \
    }

SGEMM_WIDE_KERNEL(64, 128)
SGEMM_WIDE_KERNEL(128, 64)
SGEMM_WIDE_KERNEL(128, 128)

#define BGEMM_KERNEL(BM, BN)                                                         \
    extern "C" __global__ void __launch_bounds__(256) bgemm_##BM##x##BN(SGEMM_PARAMS) \
    {                                                                                \
        bgemm_tile<BM, BN>(SGEMM_ARGS);                                              \
    }

BGEMM_KERNEL(64, 64)
BGEMM_KERNEL(64, 128)
BGEMM_KERNEL(128, 64)
BGEMM_KERNEL(128, 128)

// ---------------------------------------------------------------------------
// Element-wise
// ---------------------------------------------------------------------------

#define MAX_RANK 6

// Decomposes a flat output index over up to MAX_RANK dims (row-major) into
// an offset with the given strides.
__device__ __forceinline__ long long strided_offset(int i, int rank, const int* dims,
                                                   const int* strides)
{
    // Fully unrolled over MAX_RANK so `dims` and `strides` stay in
    // registers (a loop bounded by `rank` would index them dynamically and
    // push them to local memory); indices fit in 32 bits, and 32-bit
    // division is several times cheaper than 64-bit.
    long long off = 0;
#pragma unroll
    for (int d = MAX_RANK - 1; d >= 0; --d) {
        if (d < rank) {
            int q = i / dims[d];
            off += (long long)(i - q * dims[d]) * strides[d];
            i = q;
        }
    }
    return off;
}

extern "C" __global__ void fill(int n, float value, float* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = value;
}

// out[i] = src[offset + strided(i)] — permutes, transposes, broadcasts, slices.
extern "C" __global__ void gather(int n, int rank, float* out, const float* src, int offset,
                                  int d0, int d1, int d2, int d3, int d4, int d5,
                                  int s0, int s1, int s2, int s3, int s4, int s5)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int dims[MAX_RANK] = {d0, d1, d2, d3, d4, d5};
    const int st[MAX_RANK] = {s0, s1, s2, s3, s4, s5};
    out[i] = src[offset + strided_offset(i, rank, dims, st)];
}

// GELU tanh approximation constants: sqrt(2/pi) and the cubic coefficient.
#define GELU_C 0.7978845608f
#define GELU_A 0.044715f

// Broadcasting binary op. op: 0 add, 1 sub, 2 mul, 3 div,
// 4 relu-backward (a where b > 0), 5 sigmoid-backward a·b·(1−b),
// 6 tanh-backward a·(1−b²), 7 gelu-backward a·gelu′(b).
extern "C" __global__ void binary(int op, int n, int rank, const float* a, const float* b,
                                  float* out,
                                  int d0, int d1, int d2, int d3, int d4, int d5,
                                  int a0, int a1, int a2, int a3, int a4, int a5,
                                  int b0, int b1, int b2, int b3, int b4, int b5)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x, y;
    if (rank == 1 && a0 == 1 && b0 == 1) {
        // Same-shape operands (coalesced to one contiguous dimension).
        x = a[i];
        y = b[i];
    } else {
        const int dims[MAX_RANK] = {d0, d1, d2, d3, d4, d5};
        const int sa[MAX_RANK] = {a0, a1, a2, a3, a4, a5};
        const int sb[MAX_RANK] = {b0, b1, b2, b3, b4, b5};
        x = a[strided_offset(i, rank, dims, sa)];
        y = b[strided_offset(i, rank, dims, sb)];
    }
    float r;
    switch (op) {
        case 0: r = x + y; break;
        case 1: r = x - y; break;
        case 2: r = x * y; break;
        case 3: r = x / y; break;
        case 4: r = y > 0.0f ? x : 0.0f; break;
        case 5: r = x * y * (1.0f - y); break;
        case 6: r = x * (1.0f - y * y); break;
        default: {
            float t = tanhf(GELU_C * (y + GELU_A * y * y * y));
            r = x * (0.5f * (1.0f + t)
                     + 0.5f * y * (1.0f - t * t) * GELU_C * (1.0f + 3.0f * GELU_A * y * y));
            break;
        }
    }
    out[i] = r;
}

// op: 0 neg, 1 exp, 2 ln, 3 sqrt, 4 abs, 5 relu, 6 sigmoid, 7 tanh,
// 8 powf(p), 9 add p, 10 mul p, 11 clamp(p, q), 12 gelu (tanh approximation)
extern "C" __global__ void unary(int op, int n, const float* a, float* out, float p, float q)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y;
    switch (op) {
        case 0: y = -x; break;
        case 1: y = expf(x); break;
        case 2: y = logf(x); break;
        case 3: y = sqrtf(x); break;
        case 4: y = fabsf(x); break;
        case 5: y = fmaxf(x, 0.0f); break;
        case 6: y = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x)); break;
        case 7: y = tanhf(x); break;
        case 8: y = powf(x, p); break;
        case 9: y = x + p; break;
        case 10: y = x * p; break;
        case 11: y = fminf(fmaxf(x, p), q); break;
        default: y = 0.5f * x * (1.0f + tanhf(GELU_C * (x + GELU_A * x * x * x))); break;
    }
    out[i] = y;
}

// Bias add + GELU over rows of dim, bias broadcast over rows. With DY null:
// out = gelu(x + b); otherwise the input gradient out = dy · gelu'(x + b).
extern "C" __global__ void bias_gelu(int n, int dim, const float* __restrict__ X,
                                     const float* __restrict__ B,
                                     const float* __restrict__ DY, float* __restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = X[i] + B[i % dim];
    const float t = tanhf(GELU_C * (x + GELU_A * x * x * x));
    if (DY == nullptr) {
        out[i] = 0.5f * x * (1.0f + t);
    } else {
        out[i] = DY[i] * (0.5f * (1.0f + t)
                          + 0.5f * x * (1.0f - t * t) * GELU_C * (1.0f + 3.0f * GELU_A * x * x));
    }
}

// out = g where x > 0, else 0
extern "C" __global__ void relu_backward(int n, const float* g, const float* x, float* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] > 0.0f ? g[i] : 0.0f;
}

// out[r, c] = a[r, c] + row[c]
extern "C" __global__ void add_row(int m, int n, const float* a, const float* row, float* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m * n) out[i] = a[i] + row[i % n];
}

// y += alpha * x (in place)
extern "C" __global__ void axpy(int n, float alpha, const float* x, float* y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

// out[c] = sum over rows of a[r, c]; one thread per column (coalesced).
extern "C" __global__ void sum_cols(int m, int n, const float* a, float* out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float s = 0.0f;
    for (int r = 0; r < m; ++r) s += a[(long long)r * n + c];
    out[c] = s;
}

// Numerically stable softmax of each row; one 256-thread block per row.
extern "C" __global__ void softmax_rows(int m, int n, const float* a, float* out)
{
    __shared__ float red[256];
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= m) return;
    const float* x = a + (long long)row * n;
    float* y = out + (long long)row * n;

    float mx = NEG_FLT_MAX;
    for (int j = t; j < n; j += 256) mx = fmaxf(mx, x[j]);
    red[t] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = t; j < n; j += 256) {
        float e = expf(x[j] - mx);
        y[j] = e;
        sum += e;
    }
    red[t] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int j = t; j < n; j += 256) y[j] *= inv;
}

// Softmax cross-entropy backward for class ids stored as floats:
//   grad[r, c] = (probs[r, c] - [c == label[r]]) / m
//   loss[r]    = -ln probs[r, label[r]]
extern "C" __global__ void xent_backward(int m, int n, const float* probs, const float* labels,
                                         float* grad, float* loss)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    int r = i / n, c = i % n;
    int target = (int)labels[r];
    float p = probs[i];
    grad[i] = (p - (c == target ? 1.0f : 0.0f)) / (float)m;
    if (c == target) loss[r] = -logf(fmaxf(p, 1e-30f));
}

// ---------------------------------------------------------------------------
// Axis reductions over src viewed as [outer, len, inner] → [outer, inner].
// op: 0 sum, 1 max, 2 min
// ---------------------------------------------------------------------------
__device__ __forceinline__ float reduce_init(int op)
{
    return op == 0 ? 0.0f : op == 1 ? NEG_FLT_MAX : -NEG_FLT_MAX;
}

__device__ __forceinline__ float reduce_step(int op, float acc, float x)
{
    return op == 0 ? acc + x : op == 1 ? fmaxf(acc, x) : fminf(acc, x);
}

// inner > 1: one thread per output, walking the reduced axis (coalesced
// across neighbouring threads).
extern "C" __global__ void reduce_strided(int op, int outer, int len, int inner, const float* src,
                                          float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)outer * inner) return;
    long long o = i / inner, j = i - o * inner;
    const float* p = src + o * len * inner + j;
    float acc = reduce_init(op);
    for (int d = 0; d < len; ++d) acc = reduce_step(op, acc, p[(long long)d * inner]);
    out[i] = acc;
}

// inner == 1: one 256-thread block per row with a shared-memory tree.
extern "C" __global__ void reduce_rows(int op, int outer, int len, const float* src, float* out)
{
    __shared__ float red[256];
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= outer) return;
    const float* x = src + (long long)row * len;
    float acc = reduce_init(op);
    for (int j = t; j < len; j += 256) acc = reduce_step(op, acc, x[j]);
    red[t] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = reduce_step(op, red[t], red[t + s]);
        __syncthreads();
    }
    if (t == 0) out[row] = red[0];
}

// ---------------------------------------------------------------------------
// Log-softmax along the middle axis of [outer, len, inner]
//   mode 0 (forward):  out = (x − max) − log Σ exp(x − max)
//   mode 1 (backward): out = g − exp(y) · Σ g, with g = x the upstream
//                      gradient and y the forward output
// ---------------------------------------------------------------------------
#define NEG_INF __int_as_float(0xff800000)

// inner > 1: one thread per lane, walking the axis with stride `inner`.
extern "C" __global__ void log_softmax_lanes(int mode, int outer, int len, int inner,
                                             const float* x, const float* y, float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)outer * inner) return;
    long long o = i / inner, j = i - o * inner;
    long long base = o * len * inner + j;
    if (mode == 0) {
        float mx = NEG_INF, s = 0.0f;
        for (int d = 0; d < len; ++d) mx = fmaxf(mx, x[base + (long long)d * inner]);
        for (int d = 0; d < len; ++d) s += expf(x[base + (long long)d * inner] - mx);
        float ls = logf(s);
        for (int d = 0; d < len; ++d) {
            long long p = base + (long long)d * inner;
            out[p] = (x[p] - mx) - ls;
        }
    } else {
        float s = 0.0f;
        for (int d = 0; d < len; ++d) s += x[base + (long long)d * inner];
        for (int d = 0; d < len; ++d) {
            long long p = base + (long long)d * inner;
            out[p] = x[p] - expf(y[p]) * s;
        }
    }
}

// Reduces `v` over a 256-thread block (op as in reduce_step); every thread
// gets the result.
__device__ __forceinline__ float block_reduce(int op, float v, float* red)
{
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = reduce_step(op, red[t], red[t + s]);
        __syncthreads();
    }
    v = red[0];
    __syncthreads();
    return v;
}

// inner == 1: one 256-thread block per row.
extern "C" __global__ void log_softmax_rows(int mode, int outer, int len, const float* x,
                                            const float* y, float* out)
{
    __shared__ float red[256];
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= outer) return;
    const long long base = (long long)row * len;
    if (mode == 0) {
        float mx = NEG_INF;
        for (int j = t; j < len; j += 256) mx = fmaxf(mx, x[base + j]);
        mx = block_reduce(1, mx, red);
        float s = 0.0f;
        for (int j = t; j < len; j += 256) s += expf(x[base + j] - mx);
        float ls = logf(block_reduce(0, s, red));
        for (int j = t; j < len; j += 256) out[base + j] = (x[base + j] - mx) - ls;
    } else {
        float s = 0.0f;
        for (int j = t; j < len; j += 256) s += x[base + j];
        s = block_reduce(0, s, red);
        for (int j = t; j < len; j += 256) out[base + j] = x[base + j] - expf(y[base + j]) * s;
    }
}

// ---------------------------------------------------------------------------
// Row gather / scatter-add (embedding lookups and their gradients)
// ---------------------------------------------------------------------------

// out[r, c] = src[idx[r], c] for r < n, c < row.
extern "C" __global__ void select_rows(int n, int row, const int* idx, const float* src,
                                       float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * row) return;
    long long r = i / row, c = i - r * row;
    out[i] = src[(long long)idx[r] * row + c];
}

// For each touched destination u: out[dests[u], c] = Σ src[order[j], c]
// over j in [offsets[u], offsets[u+1]): the source rows for that
// destination, in their original order. Untouched rows stay zero. Work is
// proportional to the source rows, not the destination rows (which can be
// tens of millions, e.g. gathering one log-probability per position).
// Deterministic (no atomics), and sums in the same order as the CPU.
extern "C" __global__ void index_add_rows(int touched, int row, const int* dests,
                                          const int* offsets, const int* order,
                                          const float* src, float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)touched * row) return;
    long long u = i / row, c = i - u * row;
    float acc = 0.0f;
    for (int j = offsets[u]; j < offsets[u + 1]; ++j) acc += src[(long long)order[j] * row + c];
    out[(long long)dests[u] * row + c] = acc;
}

// ---------------------------------------------------------------------------
// Joining and padding rows
// ---------------------------------------------------------------------------

// Copies a [rows, cols] block (row stride src_ld) into dst at column dst_off
// of a [rows, dst_ld] matrix.
extern "C" __global__ void copy_block(int rows, int cols, const float* src, int src_ld, float* dst,
                                      int dst_ld, int dst_off)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    long long r = i / cols, c = i - r * cols;
    dst[r * dst_ld + dst_off + c] = src[r * src_ld + c];
}

// [outer, width] → [outer, total] with the row placed at column `before`.
extern "C" __global__ void pad_rows(int outer, int width, int before, int total, const float* src,
                                    float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)outer * total) return;
    long long r = i / total;
    int c = (int)(i - r * total) - before;
    out[i] = (c >= 0 && c < width) ? src[r * width + c] : 0.0f;
}

// ---------------------------------------------------------------------------
// Sliding windows over NCHW images. A window geometry is
// (kh, kw, sh, sw, ph, pw) with output size (oh, ow).
// ---------------------------------------------------------------------------

// One thread per column element of [n, c·kh·kw, oh·ow].
extern "C" __global__ void im2col(int n, int c, int h, int w, int kh, int kw, int sh, int sw,
                                  int ph, int pw, int oh, int ow, const float* src, float* out)
{
    long long L = (long long)oh * ow;
    long long total = (long long)n * c * kh * kw * L;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long pos = i % L, row = i / L;            // row = (b*c + ch)*kh*kw + ki*kw + kj
    int kj = (int)(row % kw), ki = (int)((row / kw) % kh);
    long long plane = row / ((long long)kh * kw);  // b*c + ch
    int y = (int)(pos / ow), x = (int)(pos % ow);
    int iy = y * sh + ki - ph, ix = x * sw + kj - pw;
    out[i] = (iy >= 0 && iy < h && ix >= 0 && ix < w) ? src[(plane * h + iy) * w + ix] : 0.0f;
}

// One thread per image pixel, gathering every column entry that read it
// (deterministic, no atomics).
extern "C" __global__ void col2im(int n, int c, int h, int w, int kh, int kw, int sh, int sw,
                                  int ph, int pw, int oh, int ow, const float* cols, float* out)
{
    long long total = (long long)n * c * h * w;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int ix = (int)(i % w), iy = (int)((i / w) % h);
    long long plane = i / ((long long)h * w);
    long long L = (long long)oh * ow;
    float acc = 0.0f;
    for (int ki = 0; ki < kh; ++ki) {
        int ty = iy + ph - ki;
        if (ty < 0 || ty % sh) continue;
        int y = ty / sh;
        if (y >= oh) continue;
        for (int kj = 0; kj < kw; ++kj) {
            int tx = ix + pw - kj;
            if (tx < 0 || tx % sw) continue;
            int x = tx / sw;
            if (x >= ow) continue;
            long long row = (plane * kh + ki) * kw + kj;
            acc += cols[row * L + (long long)y * ow + x];
        }
    }
    out[i] = acc;
}

// The winning index within the plane for output (y, x): the first value
// strictly greater than everything before it, starting from -inf — exactly
// the CPU rule, so ties, -inf and NaN windows (index 0) behave identically.
__device__ __forceinline__ int pool_winner(const float* img, int h, int w, int kh, int kw, int sh,
                                           int sw, int ph, int pw, int y, int x)
{
    float best = __int_as_float(0xff800000);  // -inf
    int best_i = 0;
    for (int ki = 0; ki < kh; ++ki) {
        int iy = y * sh + ki - ph;
        if (iy < 0 || iy >= h) continue;
        for (int kj = 0; kj < kw; ++kj) {
            int ix = x * sw + kj - pw;
            if (ix < 0 || ix >= w) continue;
            float v = img[iy * w + ix];
            if (v > best) {
                best = v;
                best_i = iy * w + ix;
            }
        }
    }
    return best_i;
}

extern "C" __global__ void max_pool2d(int n, int c, int h, int w, int kh, int kw, int sh, int sw,
                                      int ph, int pw, int oh, int ow, const float* src, float* out)
{
    long long total = (long long)n * c * oh * ow;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int x = (int)(i % ow), y = (int)((i / ow) % oh);
    const float* img = src + (i / ((long long)oh * ow)) * h * w;
    out[i] = img[pool_winner(img, h, w, kh, kw, sh, sw, ph, pw, y, x)];
}

// One thread per pooled output; `out` must be zeroed first. Windows only
// collide when they overlap, which atomicAdd resolves.
extern "C" __global__ void max_pool2d_backward(int n, int c, int h, int w, int kh, int kw, int sh,
                                               int sw, int ph, int pw, int oh, int ow,
                                               const float* src, const float* grad, float* out)
{
    long long total = (long long)n * c * oh * ow;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int x = (int)(i % ow), y = (int)((i / ow) % oh);
    long long base = (i / ((long long)oh * ow)) * h * w;
    int win = pool_winner(src + base, h, w, kh, kw, sh, sw, ph, pw, y, x);
    atomicAdd(out + base + win, grad[i]);
}

// ---------------------------------------------------------------------------
// Fused optimizer updates (new buffers out; mirrors Tensor::apply_step)
// ---------------------------------------------------------------------------

extern "C" __global__ void sgd_step(int n, float lr, float mu, float wd, int has_momentum,
                                    const float* w, const float* g, const float* v,
                                    float* w_out, float* v_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wi = w[i], gi = g[i];
    if (has_momentum) {
        float vi = mu * v[i] + gi + wd * wi;
        v_out[i] = vi;
        w_out[i] = wi - lr * vi;
    } else {
        w_out[i] = wi - lr * (gi + wd * wi);
    }
}

extern "C" __global__ void adam_step(int n, float lr, float b1, float b2, float eps, float wd,
                                     float bc1, float bc2, const float* w, const float* g,
                                     const float* m, const float* v, float* w_out, float* m_out,
                                     float* v_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wi = w[i], gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m_out[i] = mi;
    v_out[i] = vi;
    w_out[i] = wi - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * wi);
}

extern "C" __global__ void rmsprop_step(int n, float lr, float alpha, float eps, float mu, float wd,
                                        const float* w, const float* g, const float* sq,
                                        const float* buf, float* w_out, float* sq_out,
                                        float* buf_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wi = w[i];
    float gi = g[i] + wd * wi;
    float si = alpha * sq[i] + (1.0f - alpha) * gi * gi;
    float bi = mu * buf[i] + gi / (sqrtf(si) + eps);
    sq_out[i] = si;
    buf_out[i] = bi;
    w_out[i] = wi - lr * bi;
}

// ---------------------------------------------------------------------------
// Fused attention ("flash attention", FP32)
//
// Q holds bh blocks of [tq, d], K and V blocks of [tk, d], all contiguous.
// With `causal`, query i (absolute position tk − tq + i) sees keys
// j ≤ tk − tq + i. Kernels are templated on DM, the head size rounded up
// (32 or 64); columns beyond d are zero-padded in shared memory.
//
// Forward: a block owns 64 query rows of one head and streams over key
// tiles of 32 with an online softmax (running max m and sum l per row),
// never storing the score matrix; key tiles past the causal diagonal are
// skipped. It writes O and L = m + ln l per row for the backward pass.
//
// Backward recomputes P = exp(S·scale − L) tile by tile. Without atomics
// (deterministic, like the rest of Ferron) it runs as two kernels: one per
// key tile accumulating dK and dV over the query tiles that see it, one
// per query tile accumulating dQ over the key tiles it sees. Both need
// Δ = rowsum(dO ∘ O), computed first.
//
// Thread layout: 256 threads, tx = tid % 16, ty = tid / 16. A row's
// values are spread over the 16 lanes sharing a ty, so row reductions are
// four xor-shuffles within half a warp.
// ---------------------------------------------------------------------------

// Memory layout of the attention operands. Block y = b·heads + h works on
// batch b, head h: Q, K, V (and dQ, dK, dV) rows start at b·q_bs (or
// b·k_bs for K, V) + h·d and are `rs` apart; O and dO rows start at b·o_bs
// + h·d and are `o_rs` apart. Contiguous [bh, t, d] tensors are heads = 1,
// q_bs = tq·d, k_bs = tk·d, rs = d, o_bs = tq·d, o_rs = d; GPT's packed
// [n, t, 3·D] projections (K and V passed at offsets D and 2·D) with a
// [n, t, D] output are q_bs = k_bs = t·3D, rs = 3D, o_bs = t·D, o_rs = D.
// L and Δ are always [bh, tq].
#define ATTN_LAYOUT int heads, int q_bs, int k_bs, int rs, int o_bs, int o_rs

#define ATT_BQ 64
#define ATT_BK 32
#define NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ float half_warp_max(float v)
{
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v)
{
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int DM>
__device__ __forceinline__ void attn_fwd(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT,
                                         const float* __restrict__ Q,
                                         const float* __restrict__ K,
                                         const float* __restrict__ V, float* __restrict__ O,
                                         float* __restrict__ L)
{
    constexpr int CD = DM / 16;
    __shared__ float Qs[DM][ATT_BQ + 1];
    __shared__ float Ks[DM][ATT_BK + 1];
    __shared__ float Vs[ATT_BK][DM + 1];
    __shared__ float Ps[ATT_BK][ATT_BQ + 1];

    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int q0 = blockIdx.x * ATT_BQ;
    Q += hb * q_bs + hoff;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    O += hb * o_bs + hoff;
    L += bh * tq;
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int off = tk - tq;

    for (int i = tid; i < ATT_BQ * DM; i += 256) {
        int r = i / DM, c = i % DM, gr = q0 + r;
        Qs[c][r] = (gr < tq && c < d) ? Q[(long long)gr * rs + c] : 0.0f;
    }
    float m[4], l[4], acc[4][CD];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = NEG_INF;
        l[i] = 0.0f;
#pragma unroll
        for (int c = 0; c < CD; ++c) acc[i][c] = 0.0f;
    }

    const int k_end = causal ? min(tk, off + q0 + ATT_BQ) : tk;
    for (int k0 = 0; k0 < k_end; k0 += ATT_BK) {
        __syncthreads();  // Qs is loaded; the previous tile is finished
        for (int i = tid; i < ATT_BK * DM; i += 256) {
            int r = i / DM, c = i % DM, gk = k0 + r;
            bool ok = gk < tk && c < d;
            Ks[c][r] = ok ? K[(long long)gk * rs + c] : 0.0f;
            Vs[r][c] = ok ? V[(long long)gk * rs + c] : 0.0f;
        }
        __syncthreads();

        float s[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i][0] = s[i][1] = 0.0f;
#pragma unroll 8
        for (int c = 0; c < DM; ++c) {
            float b0 = Ks[c][tx], b1 = Ks[c][tx + 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = Qs[c][ty * 4 + i];
                s[i][0] = fmaf(a, b0, s[i][0]);
                s[i][1] = fmaf(a, b1, s[i][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = q0 + ty * 4 + i;
            float row_max = NEG_INF;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int kc = k0 + tx + 16 * j;
                bool ok = kc < tk && (!causal || kc <= off + r);
                s[i][j] = ok ? s[i][j] * scale : NEG_INF;
                row_max = fmaxf(row_max, s[i][j]);
            }
            row_max = half_warp_max(row_max);
            const float m_new = fmaxf(m[i], row_max);
            // Rows that have seen no key yet keep everything at zero.
            const float alpha = m_new == NEG_INF ? 1.0f : expf(m[i] - m_new);
            float row_sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float p = s[i][j] == NEG_INF ? 0.0f : expf(s[i][j] - m_new);
                Ps[tx + 16 * j][ty * 4 + i] = p;
                row_sum += p;
            }
            row_sum = half_warp_sum(row_sum);
            l[i] = l[i] * alpha + row_sum;
            m[i] = m_new;
#pragma unroll
            for (int c = 0; c < CD; ++c) acc[i][c] *= alpha;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < ATT_BK; ++kk) {
            float b[CD];
#pragma unroll
            for (int c = 0; c < CD; ++c) b[c] = Vs[kk][tx + 16 * c];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = Ps[kk][ty * 4 + i];
#pragma unroll
                for (int c = 0; c < CD; ++c) acc[i][c] = fmaf(a, b[c], acc[i][c]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = q0 + ty * 4 + i;
        if (r >= tq) continue;
        const float inv = 1.0f / l[i];
#pragma unroll
        for (int c = 0; c < CD; ++c) {
            int col = tx + 16 * c;
            if (col < d) O[(long long)r * o_rs + col] = acc[i][c] * inv;
        }
        if (tx == 0) L[r] = m[i] + logf(l[i]);
    }
}

// Δ[r] = Σ_c dO[r, c] · O[r, c], one thread per row.
extern "C" __global__ void attn_bwd_delta(int rows, int d, int tq, int heads, int o_bs,
                                          int o_rs, const float* __restrict__ O,
                                          const float* __restrict__ dO, float* __restrict__ D)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const long long bh = r / tq;
    const long long at = bh / heads * o_bs + bh % heads * d + (long long)(r % tq) * o_rs;
    const float* o = O + at;
    const float* g = dO + at;
    float acc = 0.0f;
    for (int c = 0; c < d; ++c) acc = fmaf(o[c], g[c], acc);
    D[r] = acc;
}

// One 32×32 tile of P and dS for query rows q0.. and key rows c0..: thread
// (ty, tx) computes rows ty·2 + {0,1} and columns tx + {0,16}, reading Q,
// dO rows from Qs/dOs and K, V rows from Ks/Vs (all [32][DM+1]).
template <int DM>
__device__ __forceinline__ void attn_bwd_tile(int q0, int c0, int tq, int tk, float scale,
                                              int causal, float (*Qs)[DM + 1],
                                              float (*dOs)[DM + 1], float (*Ks)[DM + 1],
                                              float (*Vs)[DM + 1], const float* Ls,
                                              const float* Ds, float (*Ps)[ATT_BK + 1],
                                              float (*dSs)[ATT_BK + 1])
{
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int off = tk - tq;
    float s[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, dp[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll 8
    for (int x = 0; x < DM; ++x) {
        float k0 = Ks[tx][x], k1 = Ks[tx + 16][x];
        float v0 = Vs[tx][x], v1 = Vs[tx + 16][x];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float q = Qs[ty * 2 + i][x], g = dOs[ty * 2 + i][x];
            s[i][0] = fmaf(q, k0, s[i][0]);
            s[i][1] = fmaf(q, k1, s[i][1]);
            dp[i][0] = fmaf(g, v0, dp[i][0]);
            dp[i][1] = fmaf(g, v1, dp[i][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int lr = ty * 2 + i, r = q0 + lr;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int lc = tx + 16 * j, c = c0 + lc;
            const bool ok = r < tq && c < tk && (!causal || c <= off + r);
            const float p = ok ? expf(s[i][j] * scale - Ls[lr]) : 0.0f;
            Ps[lr][lc] = p;
            dSs[lr][lc] = p * (dp[i][j] - Ds[lr]);
        }
    }
}

// Loads `rows` rows of a [n, d] matrix starting at row `r0` into S[32][DM+1],
// zero-padding past n and d.
template <int DM>
__device__ __forceinline__ void attn_load_rows(float (*S)[DM + 1], const float* __restrict__ X,
                                               int r0, int n, int d, int stride)
{
    for (int i = threadIdx.x; i < ATT_BK * DM; i += 256) {
        int r = i / DM, c = i % DM, gr = r0 + r;
        S[r][c] = (gr < n && c < d) ? X[(long long)gr * stride + c] : 0.0f;
    }
}

template <int DM>
__device__ __forceinline__ void attn_bwd_kv(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT,
                                            const float* __restrict__ Q,
                                            const float* __restrict__ K,
                                            const float* __restrict__ V,
                                            const float* __restrict__ dO,
                                            const float* __restrict__ L,
                                            const float* __restrict__ D, float* __restrict__ dK,
                                            float* __restrict__ dV)
{
    constexpr int CD = DM / 16;
    __shared__ float Ks[ATT_BK][DM + 1], Vs[ATT_BK][DM + 1];
    __shared__ float Qs[ATT_BK][DM + 1], dOs[ATT_BK][DM + 1];
    __shared__ float Ps[ATT_BK][ATT_BK + 1], dSs[ATT_BK][ATT_BK + 1];
    __shared__ float Ls[ATT_BK], Ds[ATT_BK];

    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int c0 = blockIdx.x * ATT_BK;
    Q += hb * q_bs + hoff;
    dO += hb * o_bs + hoff;
    L += bh * tq;
    D += bh * tq;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    dK += hb * k_bs + hoff;
    dV += hb * k_bs + hoff;
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;

    attn_load_rows<DM>(Ks, K, c0, tk, d, rs);
    attn_load_rows<DM>(Vs, V, c0, tk, d, rs);
    float dk[2][CD], dv[2][CD];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int c = 0; c < CD; ++c) dk[i][c] = dv[i][c] = 0.0f;

    // The first query that sees key c0 is c0 − (tk − tq).
    const int first = causal ? max(0, c0 - (tk - tq)) / ATT_BK * ATT_BK : 0;
    for (int q0 = first; q0 < tq; q0 += ATT_BK) {
        __syncthreads();
        attn_load_rows<DM>(Qs, Q, q0, tq, d, rs);
        attn_load_rows<DM>(dOs, dO, q0, tq, d, o_rs);
        if (tid < ATT_BK) {
            Ls[tid] = q0 + tid < tq ? L[q0 + tid] : 0.0f;
            Ds[tid] = q0 + tid < tq ? D[q0 + tid] : 0.0f;
        }
        __syncthreads();
        attn_bwd_tile<DM>(q0, c0, tq, tk, scale, causal, Qs, dOs, Ks, Vs, Ls, Ds, Ps, dSs);
        __syncthreads();
        // dV[c] += Σ_q P[q][c]·dO[q];  dK[c] += Σ_q dS[q][c]·Q[q]
#pragma unroll 4
        for (int q = 0; q < ATT_BK; ++q) {
            float g[CD], x[CD];
#pragma unroll
            for (int c = 0; c < CD; ++c) {
                g[c] = dOs[q][tx + 16 * c];
                x[c] = Qs[q][tx + 16 * c];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float p = Ps[q][ty * 2 + i], ds = dSs[q][ty * 2 + i];
#pragma unroll
                for (int c = 0; c < CD; ++c) {
                    dv[i][c] = fmaf(p, g[c], dv[i][c]);
                    dk[i][c] = fmaf(ds, x[c], dk[i][c]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = c0 + ty * 2 + i;
        if (r >= tk) continue;
#pragma unroll
        for (int c = 0; c < CD; ++c) {
            int col = tx + 16 * c;
            if (col < d) {
                dK[(long long)r * rs + col] = dk[i][c] * scale;
                dV[(long long)r * rs + col] = dv[i][c];
            }
        }
    }
}

template <int DM>
__device__ __forceinline__ void attn_bwd_q(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT,
                                           const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           const float* __restrict__ dO,
                                           const float* __restrict__ L,
                                           const float* __restrict__ D, float* __restrict__ dQ)
{
    constexpr int CD = DM / 16;
    __shared__ float Ks[ATT_BK][DM + 1], Vs[ATT_BK][DM + 1];
    __shared__ float Qs[ATT_BK][DM + 1], dOs[ATT_BK][DM + 1];
    __shared__ float Ps[ATT_BK][ATT_BK + 1], dSs[ATT_BK][ATT_BK + 1];
    __shared__ float Ls[ATT_BK], Ds[ATT_BK];

    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int q0 = blockIdx.x * ATT_BK;
    Q += hb * q_bs + hoff;
    dO += hb * o_bs + hoff;
    dQ += hb * q_bs + hoff;
    L += bh * tq;
    D += bh * tq;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;

    attn_load_rows<DM>(Qs, Q, q0, tq, d, rs);
    attn_load_rows<DM>(dOs, dO, q0, tq, d, o_rs);
    if (tid < ATT_BK) {
        Ls[tid] = q0 + tid < tq ? L[q0 + tid] : 0.0f;
        Ds[tid] = q0 + tid < tq ? D[q0 + tid] : 0.0f;
    }
    float dq[2][CD];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int c = 0; c < CD; ++c) dq[i][c] = 0.0f;

    const int k_end = causal ? min(tk, (tk - tq) + q0 + ATT_BK) : tk;
    for (int c0 = 0; c0 < k_end; c0 += ATT_BK) {
        __syncthreads();
        attn_load_rows<DM>(Ks, K, c0, tk, d, rs);
        attn_load_rows<DM>(Vs, V, c0, tk, d, rs);
        __syncthreads();
        attn_bwd_tile<DM>(q0, c0, tq, tk, scale, causal, Qs, dOs, Ks, Vs, Ls, Ds, Ps, dSs);
        __syncthreads();
        // dQ[q] += Σ_c dS[q][c]·K[c]
#pragma unroll 4
        for (int c = 0; c < ATT_BK; ++c) {
            float k[CD];
#pragma unroll
            for (int x = 0; x < CD; ++x) k[x] = Ks[c][tx + 16 * x];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float ds = dSs[ty * 2 + i][c];
#pragma unroll
                for (int x = 0; x < CD; ++x) dq[i][x] = fmaf(ds, k[x], dq[i][x]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = q0 + ty * 2 + i;
        if (r >= tq) continue;
#pragma unroll
        for (int x = 0; x < CD; ++x) {
            int col = tx + 16 * x;
            if (col < d) dQ[(long long)r * rs + col] = dq[i][x] * scale;
        }
    }
}

#define ATTN_KERNELS(DM)                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                         \
        attn_fwd_##DM(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* Q,          \
                      const float* K, const float* V, float* O, float* L)                       \
    {                                                                                         \
        attn_fwd<DM>(tq, tk, d, scale, causal, heads, q_bs, k_bs, rs, o_bs, o_rs, Q, K, V, O, L);                                \
    }                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                         \
        attn_bwd_kv_##DM(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* Q,       \
                         const float* K, const float* V, const float* dO, const float* L,      \
                         const float* D, float* dK, float* dV)                                 \
    {                                                                                         \
        attn_bwd_kv<DM>(tq, tk, d, scale, causal, heads, q_bs, k_bs, rs, o_bs, o_rs, Q, K, V, dO, L, D, dK, dV);                 \
    }                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                         \
        attn_bwd_q_##DM(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* Q,        \
                        const float* K, const float* V, const float* dO, const float* L,       \
                        const float* D, float* dQ)                                             \
    {                                                                                         \
        attn_bwd_q<DM>(tq, tk, d, scale, causal, heads, q_bs, k_bs, rs, o_bs, o_rs, Q, K, V, dO, L, D, dQ);                      \
    }

ATTN_KERNELS(32)
ATTN_KERNELS(64)

// ---------------------------------------------------------------------------
// Fused attention on BF16 tensor cores (head size 64; used with
// MatmulPrecision::Bf16). Same contract as attn_fwd/attn_bwd_* above.
//
// 128 threads = 4 warps; each warp owns 16 rows of a 64-row block (query
// rows in the forward and dQ kernels, key rows in the dK/dV kernel) and
// multiplies with mma.sync m16n8k16 (BF16 in, FP32 accumulate). Softmax
// statistics, masking, L and Δ stay in FP32. As in FlashAttention-2, a
// score tile computed into accumulator registers is reused directly as
// the A operand of the next product (the m16n8 accumulator layout of two
// adjacent tiles is exactly the m16k16 A-fragment layout), so P and dS
// never pass through shared memory.
//
// Shared tiles are [64][72] halves: rows of 64 plus 8 padding, so the
// 32-bit fragment loads of a warp fall in distinct banks.
// ---------------------------------------------------------------------------

#define TC_LD 72

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi)
{
#if __CUDA_ARCH__ >= 800
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return 0;
#endif
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1)
{
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned ld32(const unsigned short* p)
{
    return *reinterpret_cast<const unsigned*>(p);
}

// Rows [r0, r0 + 64) of X ([n][64] FP32) as BF16 into S[row][col] and/or
// transposed into T[col][row]; rows past n become zero.
__device__ __forceinline__ void tc_load(unsigned short (*S)[TC_LD], unsigned short (*T)[TC_LD],
                                        const float* __restrict__ X, int r0, int n, int stride)
{
    for (int i = threadIdx.x; i < 64 * 64; i += 128) {
        int r = i / 64, c = i % 64;
        unsigned short h = to_bf16(r0 + r < n ? X[(long long)(r0 + r) * stride + c] : 0.0f);
        if (S) S[r][c] = h;
        if (T) T[c][r] = h;
    }
}

// A fragment (rows row0.., k k0..) from a [row][k] tile.
__device__ __forceinline__ void tc_frag_a(unsigned (&a)[4], unsigned short (*S)[TC_LD], int row0,
                                          int k0)
{
    const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    a[0] = ld32(&S[row0 + g][k0 + t * 2]);
    a[1] = ld32(&S[row0 + g + 8][k0 + t * 2]);
    a[2] = ld32(&S[row0 + g][k0 + t * 2 + 8]);
    a[3] = ld32(&S[row0 + g + 8][k0 + t * 2 + 8]);
}

// c[16 rows][n-tiles n0/8..] += A(16 × 64, k-fragments a[4]) · Bᵀ where
// B rows (the n index) come from M[n][k].
__device__ __forceinline__ void tc_mul_nt(float (*c)[4], const unsigned (*a)[4],
                                          unsigned short (*M)[TC_LD])
{
    const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_bf16(c[j], a[kk], ld32(&M[j * 8 + g][kk * 16 + t * 2]),
                     ld32(&M[j * 8 + g][kk * 16 + t * 2 + 8]));
}

// c[16 × 64] += P(16 × 64, from accumulator tiles p) · B where B[k][n]
// is read from Mt[n][k] (k = the 64 columns of p).
__device__ __forceinline__ void tc_mul_acc(float (*c)[4], float (*p)[4],
                                           unsigned short (*Mt)[TC_LD])
{
    const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const unsigned a[4] = {
            pack_bf16(p[2 * kk][0], p[2 * kk][1]),
            pack_bf16(p[2 * kk][2], p[2 * kk][3]),
            pack_bf16(p[2 * kk + 1][0], p[2 * kk + 1][1]),
            pack_bf16(p[2 * kk + 1][2], p[2 * kk + 1][3]),
        };
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_bf16(c[j], a, ld32(&Mt[j * 8 + g][kk * 16 + t * 2]),
                     ld32(&Mt[j * 8 + g][kk * 16 + t * 2 + 8]));
    }
}

__device__ __forceinline__ void tc_zero(float (*c)[4])
{
#pragma unroll
    for (int j = 0; j < 8; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.0f;
}

extern "C" __global__ void __launch_bounds__(128)
    attn_fwd_tc(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* __restrict__ Q,
                const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
                float* __restrict__ L)
{
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short Qs[64][TC_LD], Ks[64][TC_LD], Vt[64][TC_LD];
    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int q0 = blockIdx.x * 64;
    Q += hb * q_bs + hoff;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    O += hb * o_bs + hoff;
    L += bh * tq;
    const int warp = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    const int off = tk - tq;

    tc_load(Qs, nullptr, Q, q0, tq, rs);
    __syncthreads();
    unsigned qa[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) tc_frag_a(qa[kk], Qs, warp * 16, kk * 16);

    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f}, o[8][4];
    tc_zero(o);
    const int k_end = causal ? min(tk, off + q0 + 64) : tk;
    for (int k0 = 0; k0 < k_end; k0 += 64) {
        __syncthreads();
        tc_load(Ks, nullptr, K, k0, tk, rs);
        tc_load(nullptr, Vt, V, k0, tk, rs);
        __syncthreads();
        float s[8][4];
        tc_zero(s);
        tc_mul_nt(s, qa, Ks);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = q0 + warp * 16 + g + 8 * h;
            float mx = NEG_INF;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int c = k0 + j * 8 + t * 2 + x;
                    const bool ok = c < tk && (!causal || c <= off + r);
                    float v = ok ? s[j][2 * h + x] * scale : NEG_INF;
                    s[j][2 * h + x] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_new = fmaxf(m[h], mx);
            const float alpha = m_new == NEG_INF ? 1.0f : expf(m[h] - m_new);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    float v = s[j][2 * h + x];
                    float p = v == NEG_INF ? 0.0f : expf(v - m_new);
                    s[j][2 * h + x] = p;
                    sum += p;
                }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l[h] = l[h] * alpha + sum;
            m[h] = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j][2 * h] *= alpha;
                o[j][2 * h + 1] *= alpha;
            }
        }
        tc_mul_acc(o, s, Vt);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = q0 + warp * 16 + g + 8 * h;
        if (r >= tq) continue;
        const float inv = 1.0f / l[h];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x) O[(long long)r * o_rs + j * 8 + t * 2 + x] = o[j][2 * h + x] * inv;
        if (t == 0) L[r] = m[h] + logf(l[h]);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
    attn_bwd_kv_tc(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* __restrict__ Q,
                   const float* __restrict__ K, const float* __restrict__ V,
                   const float* __restrict__ dO, const float* __restrict__ L,
                   const float* __restrict__ D, float* __restrict__ dK, float* __restrict__ dV)
{
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short Qs[64][TC_LD], Qt[64][TC_LD];
    __shared__ __align__(16) unsigned short Gs[64][TC_LD], Gt[64][TC_LD];
    __shared__ float Ls[64], Ds[64];
    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int c0 = blockIdx.x * 64;
    Q += hb * q_bs + hoff;
    dO += hb * o_bs + hoff;
    L += bh * tq;
    D += bh * tq;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    dK += hb * k_bs + hoff;
    dV += hb * k_bs + hoff;
    const int warp = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    const int off = tk - tq;

    // This warp's 16 key and value rows, as A fragments (via Qs / Gs).
    tc_load(Qs, nullptr, K, c0, tk, rs);
    tc_load(Gs, nullptr, V, c0, tk, rs);
    __syncthreads();
    unsigned ka[4][4], va[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        tc_frag_a(ka[kk], Qs, warp * 16, kk * 16);
        tc_frag_a(va[kk], Gs, warp * 16, kk * 16);
    }
    float dk[8][4], dv[8][4];
    tc_zero(dk);
    tc_zero(dv);

    const int first = causal ? max(0, c0 - off) / 64 * 64 : 0;
    for (int q0 = first; q0 < tq; q0 += 64) {
        __syncthreads();
        tc_load(Qs, Qt, Q, q0, tq, rs);
        tc_load(Gs, Gt, dO, q0, tq, o_rs);
        if (threadIdx.x < 64) {
            const int q = q0 + threadIdx.x;
            Ls[threadIdx.x] = q < tq ? L[q] : 0.0f;
            Ds[threadIdx.x] = q < tq ? D[q] : 0.0f;
        }
        __syncthreads();
        // Sᵀ = K·Qᵀ and dPᵀ = V·dOᵀ: rows are keys, columns queries.
        float s[8][4], dp[8][4];
        tc_zero(s);
        tc_zero(dp);
        tc_mul_nt(s, ka, Qs);
        tc_mul_nt(dp, va, Gs);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int key = c0 + warp * 16 + g + 8 * h, lq = j * 8 + t * 2 + x,
                              q = q0 + lq;
                    const bool ok = key < tk && q < tq && (!causal || key <= off + q);
                    const float p = ok ? expf(s[j][2 * h + x] * scale - Ls[lq]) : 0.0f;
                    s[j][2 * h + x] = p;
                    dp[j][2 * h + x] = p * (dp[j][2 * h + x] - Ds[lq]);
                }
        // dV += Pᵀ·dO, dK += dSᵀ·Q (scaled at the end).
        tc_mul_acc(dv, s, Gt);
        tc_mul_acc(dk, dp, Qt);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = c0 + warp * 16 + g + 8 * h;
        if (r >= tk) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const long long i = (long long)r * rs + j * 8 + t * 2 + x;
                dK[i] = dk[j][2 * h + x] * scale;
                dV[i] = dv[j][2 * h + x];
            }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
    attn_bwd_q_tc(int tq, int tk, int d, float scale, int causal, ATTN_LAYOUT, const float* __restrict__ Q,
                  const float* __restrict__ K, const float* __restrict__ V,
                  const float* __restrict__ dO, const float* __restrict__ L,
                  const float* __restrict__ D, float* __restrict__ dQ)
{
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short Ks[64][TC_LD], Kt[64][TC_LD], Vs[64][TC_LD];
    const long long bh = blockIdx.y, hb = bh / heads, hoff = bh % heads * d;
    const int q0 = blockIdx.x * 64;
    Q += hb * q_bs + hoff;
    dO += hb * o_bs + hoff;
    dQ += hb * q_bs + hoff;
    L += bh * tq;
    D += bh * tq;
    K += hb * k_bs + hoff;
    V += hb * k_bs + hoff;
    const int warp = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    const int off = tk - tq;

    // This warp's 16 query and output-gradient rows, as A fragments.
    tc_load(Ks, nullptr, Q, q0, tq, rs);
    tc_load(Vs, nullptr, dO, q0, tq, o_rs);
    __syncthreads();
    unsigned qa[4][4], ga[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        tc_frag_a(qa[kk], Ks, warp * 16, kk * 16);
        tc_frag_a(ga[kk], Vs, warp * 16, kk * 16);
    }
    float lr[2], dr[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = q0 + warp * 16 + g + 8 * h;
        lr[h] = r < tq ? L[r] : 0.0f;
        dr[h] = r < tq ? D[r] : 0.0f;
    }
    float dq[8][4];
    tc_zero(dq);

    const int k_end = causal ? min(tk, off + q0 + 64) : tk;
    for (int c0 = 0; c0 < k_end; c0 += 64) {
        __syncthreads();
        tc_load(Ks, Kt, K, c0, tk, rs);
        tc_load(Vs, nullptr, V, c0, tk, rs);
        __syncthreads();
        float s[8][4], dp[8][4];
        tc_zero(s);
        tc_zero(dp);
        tc_mul_nt(s, qa, Ks);
        tc_mul_nt(dp, ga, Vs);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int r = q0 + warp * 16 + g + 8 * h, c = c0 + j * 8 + t * 2 + x;
                    const bool ok = r < tq && c < tk && (!causal || c <= off + r);
                    const float p = ok ? expf(s[j][2 * h + x] * scale - lr[h]) : 0.0f;
                    s[j][2 * h + x] = p * (dp[j][2 * h + x] - dr[h]);
                }
        // dQ += dS·K (scaled at the end).
        tc_mul_acc(dq, s, Kt);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = q0 + warp * 16 + g + 8 * h;
        if (r >= tq) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int x = 0; x < 2; ++x)
                dQ[(long long)r * rs + j * 8 + t * 2 + x] = dq[j][2 * h + x] * scale;
    }
#endif
}

// ---------------------------------------------------------------------------
// Layer norm (fused): one warp per row of `dim`, 8 rows per 256-thread
// block. Statistics in two passes (mean, then the variance around it) for
// accuracy; the row stays in L1 between passes.
//
// Backward: dx = rstd · (ĝ − mean(ĝ) − x̂ · mean(ĝ·x̂)) with ĝ = dy·γ, one
// warp per row; dγ = Σ dy·x̂ and dβ = Σ dy over rows, deterministically:
// blocks of 32 columns × 8 row lanes write per-chunk partial sums (in a
// fixed order), which reduce_strided then adds up.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void layer_norm_fwd(int rows, int dim, float eps,
                                          const float* __restrict__ X,
                                          const float* __restrict__ G,
                                          const float* __restrict__ B, float* __restrict__ Y,
                                          float* __restrict__ M, float* __restrict__ R)
{
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* x = X + (long long)row * dim;
    float s = 0.0f;
    for (int c = lane; c < dim; c += 32) s += x[c];
    const float mean = warp_sum(s) / dim;
    float v = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        float d = x[c] - mean;
        v = fmaf(d, d, v);
    }
    const float rstd = rsqrtf(warp_sum(v) / dim + eps);
    float* y = Y + (long long)row * dim;
    for (int c = lane; c < dim; c += 32) y[c] = fmaf((x[c] - mean) * rstd, G[c], B[c]);
    if (lane == 0) {
        M[row] = mean;
        R[row] = rstd;
    }
}

extern "C" __global__ void layer_norm_bwd_dx(int rows, int dim, const float* __restrict__ X,
                                             const float* __restrict__ G,
                                             const float* __restrict__ M,
                                             const float* __restrict__ R,
                                             const float* __restrict__ DY,
                                             float* __restrict__ DX)
{
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float* x = X + (long long)row * dim;
    const float* dy = DY + (long long)row * dim;
    const float mean = M[row], rstd = R[row];
    float sum = 0.0f, dot = 0.0f;
    for (int c = lane; c < dim; c += 32) {
        const float gh = dy[c] * G[c];
        sum += gh;
        dot = fmaf(gh, (x[c] - mean) * rstd, dot);
    }
    sum = warp_sum(sum) / dim;
    dot = warp_sum(dot) / dim;
    float* dx = DX + (long long)row * dim;
    for (int c = lane; c < dim; c += 32)
        dx[c] = rstd * (dy[c] * G[c] - sum - (x[c] - mean) * rstd * dot);
}

#define LN_CHUNK 64

// Partial dγ, dβ: block (column group blockIdx.x, row chunk blockIdx.y)
// writes PG/PB[chunk·dim + col].
extern "C" __global__ void layer_norm_bwd_params(int rows, int dim, const float* __restrict__ X,
                                                 const float* __restrict__ M,
                                                 const float* __restrict__ R,
                                                 const float* __restrict__ DY,
                                                 float* __restrict__ PG, float* __restrict__ PB)
{
    __shared__ float sg[8][33], sb[8][33];
    const int lc = threadIdx.x % 32, ly = threadIdx.x / 32;
    const int col = blockIdx.x * 32 + lc, chunk = blockIdx.y;
    const int r0 = chunk * LN_CHUNK, r1 = min(rows, r0 + LN_CHUNK);
    float g = 0.0f, b = 0.0f;
    if (col < dim)
        for (int r = r0 + ly; r < r1; r += 8) {
            const long long i = (long long)r * dim + col;
            const float dy = DY[i];
            g = fmaf(dy, (X[i] - M[r]) * R[r], g);
            b += dy;
        }
    sg[ly][lc] = g;
    sb[ly][lc] = b;
    __syncthreads();
    if (ly == 0 && col < dim) {
        float tg = 0.0f, tb = 0.0f;
#pragma unroll
        for (int y = 0; y < 8; ++y) {
            tg += sg[y][lc];
            tb += sb[y][lc];
        }
        PG[(long long)chunk * dim + col] = tg;
        PB[(long long)chunk * dim + col] = tb;
    }
}

// ---------------------------------------------------------------------------
// Product-key memory search (Tensor::product_key_top_k): one block per row.
// The order is total and matches the CPU exactly: a higher score first, for
// equal scores the lower index; NaN counts as -inf. Ranks come from
// counting better elements, so every element knows its place without a sort.
// ---------------------------------------------------------------------------

#define PK_MAX_KEYS 1024
#define PK_MAX_K 64
#define PK_MAX_CANDIDATES 280  // sum over p = 1..64 of 64 / p

__device__ __forceinline__ float pk_score(float v)
{
    return v != v ? __int_as_float(0xff800000) : v;
}

__device__ __forceinline__ bool pk_better(float a, int ia, float b, int ib)
{
    return a > b || (a == b && ia < ib);
}

extern "C" __global__ void product_key_topk(int rows, int keys, int k,
                                            const float* __restrict__ S1,
                                            const float* __restrict__ S2,
                                            float* __restrict__ OUT)
{
    __shared__ float v1[PK_MAX_KEYS], v2[PK_MAX_KEYS];
    __shared__ int best1[PK_MAX_K], best2[PK_MAX_K];
    __shared__ float cand_score[PK_MAX_CANDIDATES];
    __shared__ int cand_slot[PK_MAX_CANDIDATES];
    const int row = blockIdx.x;
    if (row >= rows) return;  // the whole block leaves together
    const float* s1 = S1 + (long long)row * keys;
    const float* s2 = S2 + (long long)row * keys;
    for (int e = threadIdx.x; e < keys; e += blockDim.x) {
        v1[e] = pk_score(s1[e]);
        v2[e] = pk_score(s2[e]);
    }
    __syncthreads();

    // The k best sub-keys of each half, best first.
    for (int e = threadIdx.x; e < keys; e += blockDim.x) {
        const float a = v1[e], b = v2[e];
        int r1 = 0, r2 = 0;
        for (int j = 0; j < keys; ++j) {
            r1 += pk_better(v1[j], j, a, e);
            r2 += pk_better(v2[j], j, b, e);
        }
        if (r1 < k) best1[r1] = e;
        if (r2 < k) best2[r2] = e;
    }
    __syncthreads();

    // Candidates (a, b) with (a+1)(b+1) <= k, rank a of the first half
    // major: rank a contributes k / (a+1) of them.
    int total = 0;
    for (int p = 1; p <= k; ++p) total += k / p;
    for (int a = threadIdx.x; a < k; a += blockDim.x) {
        int at = 0;
        for (int p = 1; p <= a; ++p) at += k / p;
        const int i = best1[a];
        const float si = v1[i];
        for (int b = 0; b < k / (a + 1); ++b) {
            const int j = best2[b];
            cand_score[at + b] = pk_score(si + v2[j]);
            cand_slot[at + b] = i * keys + j;
        }
    }
    __syncthreads();

    for (int c = threadIdx.x; c < total; c += blockDim.x) {
        const float s = cand_score[c];
        const int slot = cand_slot[c];
        int r = 0;
        for (int j = 0; j < total; ++j) r += pk_better(cand_score[j], cand_slot[j], s, slot);
        if (r < k) OUT[(long long)row * k + r] = (float)slot;
    }
}

// ---------------------------------------------------------------------------
// Row operations by index (Tensor::gather_dot, Tensor::scatter_weighted):
// read rows straight from their tables instead of gathering them first.
// ---------------------------------------------------------------------------

// One warp per output: OUT[i] = A[AI[i]] . B[BI[i]].
extern "C" __global__ void gather_dot(int n, int width, const int* __restrict__ AI,
                                      const int* __restrict__ BI, const float* __restrict__ A,
                                      const float* __restrict__ B, float* __restrict__ OUT)
{
    const long long i = (long long)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (i >= n) return;  // the whole warp leaves together
    const float* a = A + (long long)AI[i] * width;
    const float* b = B + (long long)BI[i] * width;
    float s = 0.0f;
    for (int c = lane; c < width; c += 32) s = fmaf(a[c], b[c], s);
    s = warp_sum(s);
    if (lane == 0) OUT[i] = s;
}

// One thread per (touched destination, column): the destination's entries,
// in increasing order (grouped on the host like index_add_rows), each
// adding W[e] * X[SRC[e]].
extern "C" __global__ void scatter_weighted(int touched, int width, const int* __restrict__ dests,
                                            const int* __restrict__ offsets,
                                            const int* __restrict__ order,
                                            const int* __restrict__ SRC,
                                            const float* __restrict__ W,
                                            const float* __restrict__ X, float* __restrict__ OUT)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)touched * width) return;
    const long long u = i / width, c = i - u * width;
    float acc = 0.0f;
    for (int j = offsets[u]; j < offsets[u + 1]; ++j) {
        const int e = order[j];
        acc = fmaf(W[e], X[(long long)SRC[e] * width + c], acc);
    }
    OUT[(long long)dests[u] * width + c] = acc;
}
