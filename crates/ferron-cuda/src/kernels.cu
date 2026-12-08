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

// out[r, c] = Σ src[order[j], c] over j in [offsets[r], offsets[r+1]): the
// source rows for destination r, in their original order. Deterministic
// (no atomics), and sums in the same order as the CPU.
extern "C" __global__ void index_add_rows(int rows, int row, const int* offsets, const int* order,
                                          const float* src, float* out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * row) return;
    long long r = i / row, c = i - r * row;
    float acc = 0.0f;
    for (int j = offsets[r]; j < offsets[r + 1]; ++j) acc += src[(long long)order[j] * row + c];
    out[i] = acc;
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
