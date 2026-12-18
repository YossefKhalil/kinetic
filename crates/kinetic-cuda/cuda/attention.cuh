#pragma once

#include "quantize.cuh"

// Gated attention over an f16 KV cache, for a batch of tokens at consecutive
// positions. `attn_norm_rows` applies query and key norms that span all
// heads of a token; `attn_prepare` normalizes and rotates queries and keys and
// stores keys and values; `attn_chunk` attends each (token, head) over one
// chunk of positions; `attn_combine` merges the chunks and applies the gate.
// Chunks start at fixed multiples of ATTN_CHUNK, so a token's result does not
// depend on how many other tokens share its batch.

constexpr unsigned ATTN_CHUNK = 64;
constexpr unsigned ATTN_WARPS = 4;
constexpr unsigned ATTN_STREAMS = 4;

struct AttnArgs {
    // [first position, token ids...]
    const unsigned* batch;
    // Per token, n_head query heads `q_head_stride` apart; with an
    // interleaved gate each head's queries are followed by its gate values.
    float* q;
    const float* k;
    const float* v;
    const float* q_norm;
    const float* k_norm;
    const float* rope_factors;
    // f16 values, or q8_0 quants when the matching scales are set.
    void* k_cache;
    void* v_cache;
    // One gate value per head and token, or null.
    const float* head_gate;
    // Per (token, head, chunk): max score, sum of weights, weighted values.
    float* partial;
    Act out;
    unsigned q_stride;
    unsigned q_head_stride;
    unsigned n_head;
    unsigned n_head_kv;
    unsigned head_dim;
    unsigned rope_dims;
    float rope_base;
    float eps;
    float scale;
    // Positions kept, 0 for all; a window is a ring of `slots` entries.
    unsigned window;
    unsigned slots;
    unsigned max_chunks;
    unsigned interleaved_gate;
    // Rotated pairs are (2i, 2i + 1) rather than (i, i + rope_dims / 2).
    unsigned rope_adjacent;
    unsigned norm_after_rope;
    // The query or key norm spans all heads of a token.
    unsigned q_norm_rows;
    unsigned k_norm_rows;
    // Multiplies the rotated values.
    float rope_mscale;
    // Added to the projected queries, keys and values, or null.
    const float* q_bias;
    const float* k_bias;
    const float* v_bias;
    // One f16 scale per 32 cached values of a quantized cache, or null.
    __half* k_scale;
    __half* v_scale;
    // Cache formats: 0 f16, 1 q8_0, 2 q4_0, 3 ternary, 4 turbo4 keys.
    unsigned k_format;
    unsigned v_format;
    // (time, row, column) rotary positions per token, pair j turning by the
    // (j % 3)-th, or null to turn every pair by the cache position.
    const unsigned* grid;
    // RMS-normalizes each value head, without weights.
    unsigned v_norm;
    // Per token, `keep_words` words of one bit per block of `keep_ratio`
    // positions, set for the blocks it attends to; null attends to all.
    const unsigned* keep;
    unsigned keep_ratio;
    unsigned keep_words;
    // Per block of `keep_ratio` positions, the block of the cache that
    // holds it, or null when position p sits at slot p.
    const unsigned* blocks;
    // Per token, how many chunks it attends to, then their indices in
    // order, `max_chunks + 1` values in all; null for every chunk.
    unsigned* chunks;
};

// Whether token `t` of the launch attends to position `p`.
__device__ __forceinline__ bool attn_kept(const AttnArgs& a, unsigned t, unsigned p) {
    if (!a.keep) return true;
    const unsigned b = p / a.keep_ratio;
    return (a.keep[static_cast<size_t>(t) * a.keep_words + b / 32] >> (b % 32)) & 1u;
}

// The first tile of `len` positions from `p`, which is on that grid, and
// below `hi` that holds a position some token from `t0` to `last` of the
// launch keeps, or `hi`. Tiles none keeps would add only exact zeros to the
// running sums of large batches, so skipping them changes no bit. Every
// thread of the block calls it and gets the same answer.
__device__ unsigned attn_next_kept(const AttnArgs& a, unsigned t0, unsigned last, unsigned p, unsigned hi,
                                   unsigned len) {
    __shared__ unsigned found;
    if (!a.keep) return p;
    while (p < hi) {
        const unsigned b = p / a.keep_ratio, w = b / 32;
        __syncthreads();
        if (threadIdx.x == 0) found = 0;
        __syncthreads();
        unsigned bits = 0;
        for (unsigned t = t0 + threadIdx.x; t <= last; t += blockDim.x)
            bits |= a.keep[static_cast<size_t>(t) * a.keep_words + w];
        bits &= ~0u << (b % 32);
        if (bits) atomicOr(&found, bits);
        __syncthreads();
        if (found) {
            const unsigned kept = (w * 32 + __ffs(found) - 1) * a.keep_ratio;
            return max(p, kept / len * len);
        }
        p = ((w + 1) * 32 * a.keep_ratio) / len * len;
    }
    return hi;
}

__device__ __forceinline__ unsigned attn_slot(const AttnArgs& a, unsigned pos) {
    if (a.window) return pos % a.slots;
    if (a.blocks) return a.blocks[pos / a.keep_ratio] * a.keep_ratio + pos % a.keep_ratio;
    return pos;
}

// A full cache holds positions below `slots`; the host never runs past
// them, and the kernels do nothing for positions that would.
__device__ __forceinline__ bool attn_fits(const AttnArgs& a, unsigned pos) {
    return a.window || pos < a.slots;
}

__device__ __forceinline__ unsigned attn_start(const AttnArgs& a, unsigned pos) {
    return a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
}

// The 16 Lloyd-Max centroids of TurboQuant's 4-bit codebook for the
// coordinates of a unit-length vector after its rotation, and the midpoints
// between them.
__device__ float TURBO_C4[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f, -0.083292f, -0.058050f, -0.034299f, -0.011349f,
    0.011349f,  0.034299f,  0.058050f,  0.083292f,  0.111036f,  0.143016f,  0.182877f,  0.241529f,
};
__device__ float TURBO_M4[15] = {
    -0.212203f, -0.162947f, -0.127026f, -0.097164f, -0.070671f, -0.046174f, -0.022824f, 0.0f,
    0.022824f,  0.046174f,  0.070671f,  0.097164f,  0.127026f,  0.162947f,  0.212203f,
};

// The sign of coordinate `i` of a turbo4 block: a fixed pseudo-random
// pattern, so queries and keys turn by the same transform.
__device__ __forceinline__ float turbo_sign(unsigned i) {
    unsigned x = i * 0x9E3779B1u + 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// The code of the nearest 4-bit centroid to `v`.
__device__ __forceinline__ unsigned turbo_quantize(float v) {
    unsigned c = 0;
    while (c < 15 && !(v < __ldg(&TURBO_M4[c]))) ++c;
    return c;
}

// Turns each block of 128 values of `x` by the orthonormal, randomly signed
// Hadamard transform turbo4 keys and queries share. Every thread of the
// block calls it; `x` holds `hd` values and hd is a multiple of 128.
__device__ __forceinline__ void turbo_rotate(float* x, unsigned hd) {
    const unsigned i = threadIdx.x;
    for (unsigned b = 0; b < hd; b += 128) {
        float* block = x + b;
        if (i < 128) block[i] *= turbo_sign(i);
        __syncthreads();
        for (unsigned step = 1; step < 128; step <<= 1) {
            if (i < 128) {
                const unsigned j = i ^ step;
                if (j > i) {
                    const float p = block[i], q = block[j];
                    block[i] = p + q;
                    block[j] = p - q;
                }
            }
            __syncthreads();
        }
        if (i < 128) block[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
        __syncthreads();
    }
}

// Stores element `i` of a rotated turbo4 key block: 4-bit codes packed two
// per byte and the block's f16 norm, 66 bytes where f16 takes 256.
__device__ __forceinline__ void turbo_store(void* cache, __half* norm, size_t at, float v,
                                            unsigned i) {
    float ss = v * v;
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) ss += __shfl_xor_sync(FULL_MASK, ss, o);
    __shared__ float warps[16];
    if (i % WARP == 0) warps[i / WARP] = ss;
    __syncthreads();
    float sum = 0.0f;
    const unsigned w0 = (i / 128) * (128 / WARP);
#pragma unroll
    for (unsigned w = 0; w < 128 / WARP; ++w) sum += warps[w0 + w];
    const float d = sqrtf(sum);
    const unsigned code = d != 0.0f ? turbo_quantize(v / d) : 8u;
    const unsigned partner = __shfl_down_sync(FULL_MASK, code, 1);
    if ((i & 1) == 0) {
        static_cast<uint8_t*>(cache)[at / 2] =
            static_cast<uint8_t>(code | (partner << 4));
    }
    if (i % 128 == 0) norm[at / 128] = __float2half(d);
}

// Stores element `at` of a cache. Quantized caches keep blocks of 32 values,
// one warp's: q8_0 as int8 multiples of the largest magnitude over 127, q4_0
// as packed offset nibbles times a scale of the largest magnitude over 7.5, and
// ternary as packed two-bit codes (-1, 0, 1) times the mean magnitude.
__device__ __forceinline__ void attn_store(void* cache, __half* scale, unsigned format, size_t at,
                                           float x) {
    if (format == 0) {
        static_cast<__half*>(cache)[at] = __float2half(x);
        return;
    }
    const unsigned lane = threadIdx.x % WARP;
    if (format == 3) {
        float sum = fabsf(x);
#pragma unroll
        for (unsigned o = WARP / 2; o > 0; o /= 2)
            sum += __shfl_xor_sync(FULL_MASK, sum, o);
        const float d = __half2float(__float2half(sum / 32.0f));
        const int t = d != 0.0f ? min(max(__float2int_rn(x / d), -1), 1) : 0;
        const unsigned code = static_cast<unsigned>(t + 1);
        const unsigned c1 = __shfl_sync(FULL_MASK, code, min(lane + 1, WARP - 1));
        const unsigned c2 = __shfl_sync(FULL_MASK, code, min(lane + 2, WARP - 1));
        const unsigned c3 = __shfl_sync(FULL_MASK, code, min(lane + 3, WARP - 1));
        if ((lane & 3) == 0) {
            static_cast<uint8_t*>(cache)[at / 4] =
                static_cast<uint8_t>(code | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
        if (at % 32 == 0) scale[at / 32] = __float2half(d);
        return;
    }
    float amax = fabsf(x);
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, o));
    if (format == 1) {
        const float d = __half2float(__float2half(amax / 127.0f));
        static_cast<int8_t*>(cache)[at] =
            static_cast<int8_t>(d != 0.0f ? __float2int_rn(x / d) : 0);
        if (at % 32 == 0) scale[at / 32] = __float2half(d);
        return;
    }
    const float d = __half2float(__float2half(amax / 7.5f));
    const int q = d != 0.0f ? min(max(__float2int_rn(x / d + 7.5f), 0), 15) : 8;
    const unsigned partner =
        __shfl_sync(FULL_MASK, static_cast<unsigned>(q), min(lane + 1, WARP - 1));
    if ((lane & 1) == 0) {
        static_cast<uint8_t*>(cache)[at / 2] =
            static_cast<uint8_t>(static_cast<unsigned>(q) | (partner << 4));
    }
    if (at % 32 == 0) scale[at / 32] = __float2half(d);
}

// E consecutive values of a cache row as one lane loads them: f16 when the
// format is 0, or quantized codes with the scale of their block (1 q8_0,
// 2 q4_0, 3 ternary).
template <unsigned E, unsigned FORMAT>
struct AttnRow {
    __half2 h[E / 2];

    __device__ __forceinline__ void load(const void* cache, const __half*, size_t at) {
        const __half2* p = reinterpret_cast<const __half2*>(static_cast<const __half*>(cache) + at);
#pragma unroll
        for (unsigned e = 0; e < E / 2; ++e) h[e] = p[e];
    }

    __device__ __forceinline__ float2 pair(unsigned e) const { return __half22float2(h[e]); }
};

template <unsigned E>
struct AttnRow<E, 1> {
    unsigned w[(E + 3) / 4];
    float d;

    __device__ __forceinline__ void load(const void* cache, const __half* scale, size_t at) {
        const int8_t* p = static_cast<const int8_t*>(cache) + at;
        if constexpr (E == 2) {
            w[0] = *reinterpret_cast<const unsigned short*>(p);
        } else if constexpr (E == 4) {
            w[0] = *reinterpret_cast<const unsigned*>(p);
        } else {
            const uint2 x = *reinterpret_cast<const uint2*>(p);
            w[0] = x.x;
            w[1] = x.y;
        }
        d = __half2float(scale[at / 32]);
    }

    __device__ __forceinline__ float2 pair(unsigned e) const {
        const unsigned word = w[e / 2] >> (16 * (e % 2));
        return make_float2(d * static_cast<int8_t>(word), d * static_cast<int8_t>(word >> 8));
    }
};

template <unsigned E>
struct AttnRow<E, 2> {
    unsigned w[(E + 3) / 4];
    float d;

    __device__ __forceinline__ void load(const void* cache, const __half* scale, size_t at) {
        const uint8_t* p = static_cast<const uint8_t*>(cache) + at / 2;
        uint8_t* dst = reinterpret_cast<uint8_t*>(w);
#pragma unroll
        for (unsigned i = 0; i < E / 2; ++i) dst[i] = p[i];
        d = __half2float(scale[at / 32]);
    }

    __device__ __forceinline__ float2 pair(unsigned e) const {
        const unsigned word = w[e / 2] >> (8 * (e % 2));
        const unsigned lo = word & 0x0fu;
        const unsigned hi = (word >> 4) & 0x0fu;
        return make_float2(d * (static_cast<float>(lo) - 7.5f),
                           d * (static_cast<float>(hi) - 7.5f));
    }
};

template <unsigned E>
struct AttnRow<E, 3> {
    unsigned w[(E + 3) / 4];
    float d;

    __device__ __forceinline__ void load(const void* cache, const __half* scale, size_t at) {
        const uint8_t* p = static_cast<const uint8_t*>(cache) + at / 4;
        uint8_t* dst = reinterpret_cast<uint8_t*>(w);
#pragma unroll
        for (unsigned i = 0; i < (E + 3) / 4; ++i) dst[i] = p[i];
        d = __half2float(scale[at / 32]);
    }

    __device__ __forceinline__ float2 pair(unsigned e) const {
        const unsigned word = w[e / 4] >> (8 * (e % 4));
        const int lo = static_cast<int>(word & 0x03u) - 1;
        const int hi = static_cast<int>((word >> 2) & 0x03u) - 1;
        return make_float2(d * static_cast<float>(lo), d * static_cast<float>(hi));
    }
};

// turbo4: a block of 128 values as 64 code bytes, each two 4-bit codebook
// indices, times the block's f16 norm.
template <unsigned E>
struct AttnRow<E, 4> {
    unsigned w[(E + 7) / 8];
    float d;

    __device__ __forceinline__ void load(const void* cache, const __half* norm, size_t at) {
        const uint8_t* p = static_cast<const uint8_t*>(cache) + at / 2;
        uint8_t* dst = reinterpret_cast<uint8_t*>(w);
#pragma unroll
        for (unsigned i = 0; i < E / 2; ++i) dst[i] = p[i];
        d = __half2float(norm[at / 128]);
    }

    __device__ __forceinline__ float2 pair(unsigned e) const {
        const unsigned byte = reinterpret_cast<const uint8_t*>(w)[e];
        return make_float2(d * __ldg(&TURBO_C4[byte & 0x0f]),
                           d * __ldg(&TURBO_C4[byte >> 4]));
    }
};

// grid (tokens, 2), block a multiple of 32: normalizes all query heads
// (y = 0) or all key heads (y = 1) of a token together, in place.
extern "C" __global__ void attn_norm_rows(AttnArgs a) {
    const unsigned t = blockIdx.x;
    const bool is_q = blockIdx.y == 0;
    if (!(is_q ? a.q_norm_rows : a.k_norm_rows) || !attn_fits(a, a.batch[0] + t)) return;
    const unsigned len = (is_q ? a.n_head : a.n_head_kv) * a.head_dim;
    float* x = is_q ? a.q + t * a.q_stride : const_cast<float*>(a.k) + t * len;
    const float* w = is_q ? a.q_norm : a.k_norm;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float scale = 1.0f / sqrtf(block_sum(ss) / static_cast<float>(len) + a.eps);
    for (unsigned i = threadIdx.x; i < len; i += blockDim.x) x[i] *= scale * w[i];
}

// RMS norm of one head, element `i` of which this thread holds.
__device__ __forceinline__ float attn_head_norm(const AttnArgs& a, float v, float w) {
    const float scale =
        1.0f / sqrtf(block_sum(v * v) / static_cast<float>(a.head_dim) + a.eps);
    return v * (scale * w);
}

// grid (tokens, n_head + n_head_kv), block head_dim.
extern "C" __global__ void attn_prepare(AttnArgs a) {
    __shared__ float rotated[1024];
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, hd = a.head_dim;
    const unsigned pos = a.batch[0] + t;
    if (!attn_fits(a, pos)) return;
    const unsigned kv_dim = a.n_head_kv * hd;
    const bool is_q = h < a.n_head;
    const unsigned kvh = h - a.n_head;
    const float* src = is_q ? a.q + t * a.q_stride + h * a.q_head_stride
                            : a.k + t * kv_dim + kvh * hd;
    const bool rows = is_q ? a.q_norm_rows : a.k_norm_rows;
    const float* norm = rows ? nullptr : is_q ? a.q_norm : a.k_norm;

    const float* bias = is_q ? a.q_bias : a.k_bias;
    float v = src[i];
    if (bias) v += bias[(is_q ? h : kvh) * hd + i];
    if (norm && !a.norm_after_rope) v = attn_head_norm(a, v, norm[i]);
    rotated[i] = v;
    __syncthreads();
    if (i < a.rope_dims) {
        const unsigned half = a.rope_dims / 2;
        const unsigned j = a.rope_adjacent ? i / 2 : i % half;
        const unsigned turn = a.grid ? a.grid[3 * t + j % 3] : pos;
        float theta = static_cast<float>(turn) *
                      powf(a.rope_base, -static_cast<float>(2 * j) / static_cast<float>(a.rope_dims));
        if (a.rope_factors) theta /= a.rope_factors[j];
        float s, c;
        sincosf(theta, &s, &c);
        s *= a.rope_mscale;
        c *= a.rope_mscale;
        const unsigned lo = a.rope_adjacent ? 2 * j : j, hi = a.rope_adjacent ? 2 * j + 1 : j + half;
        const float x0 = rotated[lo], x1 = rotated[hi];
        v = i == lo ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (norm && a.norm_after_rope) v = attn_head_norm(a, v, norm[i]);
    // Every thread is done reading `rotated` for the turn above; turbo4
    // reuses it to turn queries and keys.
    __syncthreads();
    if (is_q) {
        if (a.k_format == 4) {
            rotated[i] = v;
            __syncthreads();
            turbo_rotate(rotated, hd);
            v = rotated[i];
        }
        a.q[t * a.q_stride + h * a.q_head_stride + i] = v;
        return;
    }
    const size_t at = static_cast<size_t>(attn_slot(a, pos)) * kv_dim + kvh * hd + i;
    float value = a.v[t * kv_dim + kvh * hd + i];
    if (a.v_bias) value += a.v_bias[kvh * hd + i];
    if (a.v_norm) value = attn_head_norm(a, value, 1.0f);
    attn_store(a.v_cache, a.v_scale, a.v_format, at, value);
    if (a.k_format == 4) {
        rotated[i] = v;
        __syncthreads();
        turbo_rotate(rotated, hd);
        turbo_store(a.k_cache, a.k_scale, at, rotated[i], i);
    } else {
        attn_store(a.k_cache, a.k_scale, a.k_format, at, v);
    }
}

// Chunk `c` of token `t` for query heads h0..h0 + G, all on one warp. Stream
// w of the chunk takes positions lo + w, lo + w + ATTN_STREAMS, ... with its
// own running max, weight sum and weighted values; the streams are merged in
// order at the end. One step loads a position of every stream, so a warp has
// ATTN_STREAMS rows in flight and its score reductions overlap.
template <unsigned E, unsigned HD, unsigned G, unsigned KM, unsigned VM>
__device__ __forceinline__ void attn_chunk_one(const AttnArgs& a, unsigned t, unsigned h0, unsigned chunk,
                                               unsigned c) {
    constexpr unsigned S = ATTN_STREAMS;
    const unsigned kvh = h0 / (a.n_head / a.n_head_kv);
    const unsigned pos = a.batch[0] + t;
    const unsigned start = attn_start(a, pos);
    const unsigned lo = max(chunk * ATTN_CHUNK, start), hi = min(chunk * ATTN_CHUNK + ATTN_CHUNK, pos + 1);

    const unsigned lane = threadIdx.x % WARP;
    const bool active = lane * E < HD;
    const unsigned kv_dim = a.n_head_kv * HD;
    float q[G][E], acc[S][G][E], m[S][G], l[S][G];
#pragma unroll
    for (unsigned g = 0; g < G; ++g) {
        const float* qp = HD == E * WARP || active
                              ? a.q + t * a.q_stride + (h0 + g) * a.q_head_stride + lane * E
                              : nullptr;
#pragma unroll
        for (unsigned e = 0; e < E; ++e) {
            if constexpr (HD != E * WARP) {
                if (!active) {
                    q[g][e] = 0.0f;
                    continue;
                }
            }
            q[g][e] = qp[e];
        }
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
#pragma unroll
            for (unsigned e = 0; e < E; ++e) acc[w][g][e] = 0.0f;
            m[w][g] = -CUDART_INF_F;
            l[w][g] = 0.0f;
        }
    }
    const size_t col = static_cast<size_t>(kvh) * HD + lane * E;
    for (unsigned p0 = lo; p0 < hi; p0 += S) {
        AttnRow<E, KM> kh[S];
        AttnRow<E, VM> vh[S];
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
            if constexpr (HD != E * WARP) {
                if (!active) {
                    kh[w] = {};
                    vh[w] = {};
                    continue;
                }
            }
            const unsigned p = p0 + w < hi ? p0 + w : lo;
            const size_t at = static_cast<size_t>(attn_slot(a, p)) * kv_dim + col;
            kh[w].load(a.k_cache, a.k_scale, at);
            vh[w].load(a.v_cache, a.v_scale, at);
        }
        float s[S][G];
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
#pragma unroll
            for (unsigned g = 0; g < G; ++g) {
                float d = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < E / 2; ++e) {
                    const float2 k = kh[w].pair(e);
                    d = fmaf(q[g][2 * e], k.x, d);
                    d = fmaf(q[g][2 * e + 1], k.y, d);
                }
                s[w][g] = d;
            }
        }
#pragma unroll
        for (unsigned w = 0; w < S; ++w)
#pragma unroll
            for (unsigned g = 0; g < G; ++g) s[w][g] = warp_sum(s[w][g]) * a.scale;
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
            if (p0 + w >= hi) break;
            if (!attn_kept(a, t, p0 + w)) continue;
#pragma unroll
            for (unsigned g = 0; g < G; ++g) {
                const float m_new = fmaxf(m[w][g], s[w][g]);
                const float keep = expf(m[w][g] - m_new), wt = expf(s[w][g] - m_new);
                l[w][g] = fmaf(l[w][g], keep, wt);
#pragma unroll
                for (unsigned e = 0; e < E / 2; ++e) {
                    const float2 v = vh[w].pair(e);
                    acc[w][g][2 * e] = fmaf(acc[w][g][2 * e], keep, wt * v.x);
                    acc[w][g][2 * e + 1] = fmaf(acc[w][g][2 * e + 1], keep, wt * v.y);
                }
                m[w][g] = m_new;
            }
        }
    }

    if constexpr (HD != E * WARP) {
        if (!active) return;
    }
#pragma unroll
    for (unsigned g = 0; g < G; ++g) {
        float mx = m[0][g];
#pragma unroll
        for (unsigned w = 1; w < S; ++w) mx = fmaxf(mx, m[w][g]);
        const size_t th = static_cast<size_t>(t) * a.n_head + h0 + g;
        float* out = a.partial + (th * a.max_chunks + c) * (HD + 2);
        float o[E] = {}, sum = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < S; ++w) {
            if (m[w][g] == -CUDART_INF_F) continue;
            const float f = expf(m[w][g] - mx);
            sum = fmaf(l[w][g], f, sum);
#pragma unroll
            for (unsigned e = 0; e < E; ++e) o[e] = fmaf(acc[w][g][e], f, o[e]);
        }
#pragma unroll
        for (unsigned e = 0; e < E; ++e) out[2 + lane * E + e] = o[e];
        if (lane == 0) {
            out[0] = mx;
            out[1] = sum;
        }
    }
}

// Active lanes own E consecutive elements of a head. A block takes
// G query heads of one KV group, so each key and value is read once for all
// of them, and each of its warps the chunks warp + ATTN_WARPS * y,
// warp + ATTN_WARPS * (y + gridDim.y), ...; every head's arithmetic is the
// same whatever G and the grid.
template <unsigned E, unsigned HD, unsigned G, unsigned KM, unsigned VM>
__device__ __forceinline__ void attn_chunk_impl(const AttnArgs& a) {
    const unsigned blocks = a.n_head / G;
    const unsigned t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * G;
    const unsigned pos = a.batch[0] + t;
    if (!attn_fits(a, pos)) return;
    const unsigned warp = blockIdx.y * ATTN_WARPS + threadIdx.x / WARP, step = gridDim.y * ATTN_WARPS;
    if (a.chunks) {
        const unsigned* list = a.chunks + static_cast<size_t>(t) * (a.max_chunks + 1);
        for (unsigned c = warp; c < list[0]; c += step) attn_chunk_one<E, HD, G, KM, VM>(a, t, h0, list[1 + c], c);
        return;
    }
    const unsigned first = attn_start(a, pos) / ATTN_CHUNK, last = pos / ATTN_CHUNK;
    for (unsigned c = warp; first + c <= last; c += step) attn_chunk_one<E, HD, G, KM, VM>(a, t, h0, first + c, c);
}

template <unsigned G, unsigned KM, unsigned VM>
__device__ __forceinline__ void attn_chunk_dispatch(const AttnArgs& a) {
    switch (a.head_dim) {
        case 64: attn_chunk_impl<2, 2 * WARP, G, KM, VM>(a); break;
        case 128: attn_chunk_impl<4, 4 * WARP, G, KM, VM>(a); break;
        case 256: attn_chunk_impl<8, 8 * WARP, G, KM, VM>(a); break;
        default: attn_chunk_impl<16, 16 * WARP, G, KM, VM>(a); break;
    }
}

template <unsigned G, unsigned KM, unsigned VM>
__device__ __forceinline__ void attn_chunk_96_dispatch(const AttnArgs& a) {
    attn_chunk_impl<4, 96, G, KM, VM>(a);
}

// grid (tokens * n_head / G, up to max_chunks / ATTN_WARPS), block
// 32 * ATTN_WARPS; G divides the query heads per KV head.
#define ATTN_CHUNK_KERNEL(NAME, G, DISPATCH)                                  \
    extern "C" __global__ void NAME(AttnArgs a) {                             \
        switch (a.k_format * 4 + a.v_format) {                                \
            case 0: DISPATCH<G, 0, 0>(a); break;                              \
            case 1: DISPATCH<G, 0, 1>(a); break;                              \
            case 2: DISPATCH<G, 0, 2>(a); break;                              \
            case 3: DISPATCH<G, 0, 3>(a); break;                              \
            case 4: DISPATCH<G, 1, 0>(a); break;                              \
            case 5: DISPATCH<G, 1, 1>(a); break;                              \
            case 6: DISPATCH<G, 1, 2>(a); break;                              \
            case 7: DISPATCH<G, 1, 3>(a); break;                              \
            case 8: DISPATCH<G, 2, 0>(a); break;                              \
            case 9: DISPATCH<G, 2, 1>(a); break;                              \
            case 10: DISPATCH<G, 2, 2>(a); break;                             \
            case 11: DISPATCH<G, 2, 3>(a); break;                             \
            case 12: DISPATCH<G, 3, 0>(a); break;                             \
            case 13: DISPATCH<G, 3, 1>(a); break;                             \
            case 14: DISPATCH<G, 3, 2>(a); break;                             \
            case 15: DISPATCH<G, 3, 3>(a); break; \
            case 16: DISPATCH<G, 4, 0>(a); break; \
            case 17: DISPATCH<G, 4, 1>(a); break; \
            case 18: DISPATCH<G, 4, 2>(a); break; \
            default: DISPATCH<G, 4, 3>(a); break;                             \
        }                                                                     \
    }

ATTN_CHUNK_KERNEL(attn_chunk_1, 1, attn_chunk_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_2, 2, attn_chunk_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_96_1, 1, attn_chunk_96_dispatch)
ATTN_CHUNK_KERNEL(attn_chunk_96_2, 2, attn_chunk_96_dispatch)

// grid tokens, block WARP: the chunks each token attends to, those holding a
// position it keeps, in order. Chunks without one would leave the combine
// nothing but exact zeros to add, so skipping them changes no bit.
extern "C" __global__ void attn_live_chunks(AttnArgs a) {
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const unsigned pos = a.batch[0] + t, last = pos / ATTN_CHUNK;
    unsigned* list = a.chunks + static_cast<size_t>(t) * (a.max_chunks + 1);
    unsigned count = 0;
    for (unsigned c0 = 0; c0 <= last; c0 += WARP) {
        const unsigned c = c0 + lane;
        bool live = false;
        if (c <= last) {
            const unsigned hi = min(c * ATTN_CHUNK + ATTN_CHUNK, pos + 1);
            for (unsigned p = c * ATTN_CHUNK; p < hi && !live; p += a.keep_ratio) live = attn_kept(a, t, p);
        }
        const unsigned votes = __ballot_sync(FULL_MASK, live);
        const unsigned at = count + __popc(votes & ((1u << lane) - 1));
        if (live && at < a.max_chunks) list[1 + at] = c;
        count += __popc(votes);
    }
    if (lane == 0) list[0] = min(count, a.max_chunks);
}

constexpr unsigned ATTN_COMBINE_THREADS = 64;

// grid (tokens * n_head, head_dim / ATTN_COMBINE_THREADS rounded up for 96), block
// ATTN_COMBINE_THREADS. The chunks are summed in order; their weights are
// staged in shared memory a tile at a time so the loads of the weighted
// values run ahead of the sums.
template <bool TAIL>
__device__ __forceinline__ void attn_combine_impl(const AttnArgs& a) {
    constexpr unsigned T = ATTN_COMBINE_THREADS;
    __shared__ float weights[T], sums[T], maxes[T / WARP];
    const unsigned th = blockIdx.x, t = th / a.n_head, h = th % a.n_head;
    const unsigned hd = a.head_dim, i = blockIdx.y * T + threadIdx.x;
    const unsigned pos = a.batch[0] + t;
    if (!attn_fits(a, pos)) return;
    const unsigned first = attn_start(a, pos) / ATTN_CHUNK;
    const unsigned chunks = a.chunks ? a.chunks[static_cast<size_t>(t) * (a.max_chunks + 1)]
                                     : pos / ATTN_CHUNK - first + 1;
    const float* p = a.partial + static_cast<size_t>(th) * a.max_chunks * (hd + 2);

    float mx = -CUDART_INF_F;
    for (unsigned c = threadIdx.x; c < chunks; c += T) mx = fmaxf(mx, p[c * (hd + 2)]);
#pragma unroll
    for (unsigned o = WARP / 2; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(FULL_MASK, mx, o));
    if (threadIdx.x % WARP == 0) maxes[threadIdx.x / WARP] = mx;
    __syncthreads();
#pragma unroll
    for (unsigned w = 0; w < T / WARP; ++w) mx = fmaxf(mx, maxes[w]);

    float sum = 0.0f, o = 0.0f;
    for (unsigned c0 = 0; c0 < chunks; c0 += T) {
        if (c0 + threadIdx.x < chunks) {
            const float* part = p + (c0 + threadIdx.x) * (hd + 2);
            weights[threadIdx.x] = expf(part[0] - mx);
            sums[threadIdx.x] = part[1];
        }
        __syncthreads();
        if (!TAIL || i < hd) {
            const unsigned n = min(T, chunks - c0);
            const float* values = p + c0 * (hd + 2) + 2 + i;
#pragma unroll 16
            for (unsigned c = 0; c < n; ++c) {
                sum = fmaf(sums[c], weights[c], sum);
                o = fmaf(values[c * (hd + 2)], weights[c], o);
            }
        }
        __syncthreads();
    }
    if constexpr (TAIL) {
        if (i >= hd) return;
    }
    o /= sum;
    const float gate = a.interleaved_gate
                           ? a.q[t * a.q_stride + h * a.q_head_stride + hd + i]
                           : a.head_gate ? a.head_gate[t * a.n_head + h] : CUDART_INF_F;
    a.out.put(static_cast<size_t>(t) * a.n_head * hd + h * hd + i, o * sigmoid(gate));
}

extern "C" __global__ void attn_combine(AttnArgs a) {
    attn_combine_impl<false>(a);
}

extern "C" __global__ void attn_combine_96(AttnArgs a) {
    attn_combine_impl<true>(a);
}

// grid (tokens, kv_dim / blockDim): copies the cache entries of the batch's
// positions from one cache to another of the same slots.
extern "C" __global__ void attn_copy_kv(const unsigned* batch, const __half* k, const __half* v,
                                        __half* k_out, __half* v_out, unsigned kv_dim,
                                        unsigned slots) {
    const unsigned i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    const size_t at = static_cast<size_t>((batch[0] + blockIdx.x) % slots) * kv_dim + i;
    k_out[at] = k[at];
    v_out[at] = v[at];
}
