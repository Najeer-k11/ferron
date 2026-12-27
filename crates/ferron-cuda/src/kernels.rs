//! The CUDA source shipped with Ferron and the parameter list of every
//! kernel in it. Launches are validated against these signatures.

use crate::sys::ArgKind::{self, F32, I32, Ptr};

/// CUDA C source for all kernels.
pub(crate) const SOURCE: &str = include_str!("kernels.cu");

/// `(kernel name, parameter kinds)` — must mirror `kernels.cu` exactly.
pub(crate) const SIGNATURES: &[(&str, &[ArgKind])] = &[
    ("log_softmax_lanes", &[I32, I32, I32, I32, Ptr, Ptr, Ptr]),
    ("log_softmax_rows", &[I32, I32, I32, Ptr, Ptr, Ptr]),
    ("select_rows", &[I32, I32, Ptr, Ptr, Ptr]),
    ("index_add_rows", &[I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr]),
    ("sgemm_16x16", SGEMM),
    ("sgemm_16x32", SGEMM),
    ("sgemm_16x64", SGEMM),
    ("sgemm_32x16", SGEMM),
    ("sgemm_32x32", SGEMM),
    ("sgemm_32x64", SGEMM),
    ("sgemm_64x16", SGEMM),
    ("sgemm_64x32", SGEMM),
    ("sgemm_64x64", SGEMM),
    ("sgemm_64x128", SGEMM),
    ("sgemm_128x64", SGEMM),
    ("sgemm_128x128", SGEMM),
    ("bgemm_64x64", SGEMM),
    ("bgemm_64x128", SGEMM),
    ("bgemm_128x64", SGEMM),
    ("bgemm_128x128", SGEMM),
    ("fill", &[I32, F32, Ptr]),
    ("attn_fwd_32", ATTN_FWD),
    ("attn_fwd_64", ATTN_FWD),
    ("attn_bwd_kv_32", ATTN_BWD_KV),
    ("attn_bwd_kv_64", ATTN_BWD_KV),
    ("attn_bwd_q_32", ATTN_BWD_Q),
    ("attn_bwd_q_64", ATTN_BWD_Q),
    (
        "attn_bwd_delta",
        &[I32, I32, I32, I32, I32, I32, Ptr, Ptr, Ptr],
    ),
    (
        "layer_norm_fwd",
        &[I32, I32, F32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    ),
    (
        "layer_norm_bwd_dx",
        &[I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    ),
    (
        "layer_norm_bwd_params",
        &[I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    ),
    ("bias_gelu", &[I32, I32, Ptr, Ptr, Ptr, Ptr]),
    ("product_key_topk", &[I32, I32, I32, Ptr, Ptr, Ptr]),
    ("gather_dot", &[I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr]),
    (
        "scatter_weighted",
        &[I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    ),
    ("attn_fwd_tc", ATTN_FWD),
    ("attn_bwd_kv_tc", ATTN_BWD_KV),
    ("attn_bwd_q_tc", ATTN_BWD_Q),
    (
        "gather",
        &[
            I32, I32, Ptr, Ptr, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32,
        ],
    ),
    (
        "binary",
        &[
            I32, I32, I32, Ptr, Ptr, Ptr, // op, n, rank, a, b, out
            I32, I32, I32, I32, I32, I32, // dims
            I32, I32, I32, I32, I32, I32, // a strides
            I32, I32, I32, I32, I32, I32, // b strides
        ],
    ),
    ("unary", &[I32, I32, Ptr, Ptr, F32, F32]),
    ("relu_backward", &[I32, Ptr, Ptr, Ptr]),
    ("add_row", &[I32, I32, Ptr, Ptr, Ptr]),
    ("axpy", &[I32, F32, Ptr, Ptr]),
    ("sum_cols", &[I32, I32, Ptr, Ptr]),
    ("softmax_rows", &[I32, I32, Ptr, Ptr]),
    ("xent_backward", &[I32, I32, Ptr, Ptr, Ptr, Ptr]),
    ("reduce_strided", &[I32, I32, I32, I32, Ptr, Ptr]),
    ("reduce_rows", &[I32, I32, I32, Ptr, Ptr]),
    ("copy_block", &[I32, I32, Ptr, I32, Ptr, I32, I32]),
    ("pad_rows", &[I32, I32, I32, I32, Ptr, Ptr]),
    ("im2col", WINDOW),
    ("col2im", WINDOW),
    ("max_pool2d", WINDOW),
    (
        "max_pool2d_backward",
        &[
            I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, Ptr, Ptr, Ptr,
        ],
    ),
    (
        "sgd_step",
        &[I32, F32, F32, F32, I32, Ptr, Ptr, Ptr, Ptr, Ptr],
    ),
    (
        "adam_step",
        &[
            I32, F32, F32, F32, F32, F32, F32, F32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
        ],
    ),
    (
        "rmsprop_step",
        &[
            I32, F32, F32, F32, F32, F32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
        ],
    ),
];

/// `M, N, K, A, sam, sak, B, sbk, sbn, C, sa_batch, sb_batch, splits, k_chunk`.
const SGEMM: &[ArgKind] = &[
    I32, I32, I32, Ptr, I32, I32, Ptr, I32, I32, Ptr, I32, I32, I32, I32,
];

/// `n, c, h, w, kh, kw, sh, sw, ph, pw, oh, ow, src, out`.
const WINDOW: &[ArgKind] = &[
    I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, Ptr, Ptr,
];

/// `attn_fwd_*`: tq, tk, d, scale, causal, layout (heads, q_bs, k_bs, rs,
/// o_bs, o_rs), Q, K, V, O, L.
const ATTN_FWD: &[ArgKind] = &[
    I32, I32, I32, F32, I32, I32, I32, I32, I32, I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr,
];
/// `attn_bwd_kv_*`: tq, tk, d, scale, causal, layout, Q, K, V, dO, L, D,
/// dK, dV.
const ATTN_BWD_KV: &[ArgKind] = &[
    I32, I32, I32, F32, I32, I32, I32, I32, I32, I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
];
/// `attn_bwd_q_*`: tq, tk, d, scale, causal, layout, Q, K, V, dO, L, D, dQ.
const ATTN_BWD_Q: &[ArgKind] = &[
    I32, I32, I32, F32, I32, I32, I32, I32, I32, I32, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr,
];
