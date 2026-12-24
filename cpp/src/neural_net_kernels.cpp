// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// NeuralNetwork compute kernels (NEON, Apple Accelerate BLAS, and
// Modal-only x86-64 AVX2), delta evaluation, transposed weights, and TD update.
#include "bgbot/neural_net.h"
#include "bgbot/board.h"
#include "bgbot/encoding.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

// SIMD headers: NEON on Apple Silicon. The AVX2 kernels exist only for the
// Modal rollout image (Linux x86-64, scripts/modal_rollout.py).
#if defined(__x86_64__)
  #include <immintrin.h>
  #define BGBOT_USE_AVX2 1
#elif defined(__aarch64__) || defined(__arm64__)
  #include <arm_neon.h>
  #define BGBOT_USE_NEON 1
#else
  #error "Unsupported architecture: requires ARM64 NEON or x86-64 AVX2"
#endif

// Apple arm64 builds route batched evaluation through Accelerate's BLAS
// (BGBOT_USE_ACCELERATE and ACCELERATE_NEW_LAPACK, set by cpp/CMakeLists.txt;
// see NeuralNetwork::forward_group).
#if defined(BGBOT_USE_ACCELERATE)
  #include <Accelerate/Accelerate.h>
#endif

namespace bgbot {

// ======================== Utility ========================

// Exact scalar sigmoid without ±8 LUT clamping.
// Clamps only at ±88 (float32 exp overflow/underflow boundary) and maps NaN to 0.
static inline float exact_sigmoid(float x) {
    if (!(x == x)) return 0.0f;  // NaN guard -> finite output in [0, 1]
    if (x >= 88.0f) return 1.0f;
    if (x <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// ======================== AVX2 Vectorized Sigmoid ========================
// Based on Cephes polynomial approximation of exp().
// Computes sigmoid(x) = 1/(1+exp(-x)) for 8 floats simultaneously.
// Max error vs std::exp: ~1-2 ULP (better than the LUT approach).
#if defined(BGBOT_USE_AVX2)
static inline __m256 exp256_ps(__m256 x) {
    // Cephes exp polynomial constants
    const __m256 one    = _mm256_set1_ps(1.0f);
    const __m256 half   = _mm256_set1_ps(0.5f);
    const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1     = _mm256_set1_ps(0.693359375f);
    const __m256 c2     = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0     = _mm256_set1_ps(1.9875691500E-4f);
    const __m256 p1     = _mm256_set1_ps(1.3981999507E-3f);
    const __m256 p2     = _mm256_set1_ps(8.3334519073E-3f);
    const __m256 p3     = _mm256_set1_ps(4.1665795894E-2f);
    const __m256 p4     = _mm256_set1_ps(1.6666665459E-1f);
    const __m256 p5     = _mm256_set1_ps(5.0000001201E-1f);

    // Clamp input
    x = _mm256_min_ps(x, exp_hi);
    x = _mm256_max_ps(x, exp_lo);

    // exp(x) = 2^n * exp(f) where f = x - n*ln(2) and n = floor(x/ln(2) + 0.5)
    __m256 fx = _mm256_fmadd_ps(x, log2e, half);
    fx = _mm256_floor_ps(fx);

    // Reduce: x = x - fx * ln(2) (two-step for precision)
    __m256 tmp = _mm256_mul_ps(fx, c1);
    __m256 z   = _mm256_mul_ps(fx, c2);
    x = _mm256_sub_ps(x, tmp);
    x = _mm256_sub_ps(x, z);
    z = _mm256_mul_ps(x, x);

    // Horner polynomial evaluation: exp(f) ≈ 1 + f + f²*(p5 + f*(p4 + f*(p3 + f*(p2 + f*(p1 + f*p0)))))
    __m256 y = _mm256_fmadd_ps(p0, x, p1);
    y = _mm256_fmadd_ps(y, x, p2);
    y = _mm256_fmadd_ps(y, x, p3);
    y = _mm256_fmadd_ps(y, x, p4);
    y = _mm256_fmadd_ps(y, x, p5);
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, one);

    // Scale by 2^n: convert n to integer, shift into exponent bits
    __m256i imm0 = _mm256_cvttps_epi32(fx);
    imm0 = _mm256_add_epi32(imm0, _mm256_set1_epi32(0x7f));
    imm0 = _mm256_slli_epi32(imm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(imm0);

    return _mm256_mul_ps(y, pow2n);
}

static inline __m256 sigmoid256_ps(__m256 x) {
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    __m256 neg_x = _mm256_sub_ps(zero, x);
    __m256 exp_neg_x = exp256_ps(neg_x);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp_neg_x));
}

static inline void sigmoid_inplace(float* v, size_t n) {
    size_t i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(v + i, sigmoid256_ps(_mm256_loadu_ps(v + i)));
    for (; i < n; ++i) v[i] = exact_sigmoid(v[i]);
}
#endif

// ======================== NEON Vectorized Sigmoid ========================
// The same Cephes exp() as exp256_ps above, 4 lanes wide. Used for the hidden
// layer across all arm64 forward paths so single-board forward() matches
// Accelerate forward_group() (and x86-64 AVX2 sigmoid256_ps) without LUT clamp
// drift between VR mean and single-board evaluations.
#if defined(BGBOT_USE_NEON)
static inline float32x4_t exp_neon_ps(float32x4_t x) {
    x = vminq_f32(x, vdupq_n_f32(88.3762626647949f));
    x = vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f));

    // exp(x) = 2^n * exp(f), n = floor(x/ln2 + 0.5), f = x - n*ln2 (two-step)
    float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.44269504088896341f));
    fx = vrndmq_f32(fx);
    x = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    x = vfmsq_f32(x, fx, vdupq_n_f32(-2.12194440e-4f));
    const float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, x);
    y = vfmaq_f32(x, y, z);
    y = vaddq_f32(y, vdupq_n_f32(1.0f));

    int32x4_t n = vcvtq_s32_f32(fx);
    n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(0x7f)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(n));
}

static inline void sigmoid_inplace(float* v, size_t n) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        const float32x4_t e = exp_neon_ps(vnegq_f32(vld1q_f32(v + i)));
        vst1q_f32(v + i, vdivq_f32(one, vaddq_f32(one, e)));
    }
    for (; i < n; ++i) v[i] = 1.0f / (1.0f + std::exp(-v[i]));
}
#endif

// ======================== Shared kernel steps ========================

// The vector operations the steps below need, by the same names on both
// architectures.
#if defined(BGBOT_USE_AVX2)
using Vec = __m256;
static constexpr int VEC_WIDTH = 8;
static inline Vec vec_load(const float* p) { return _mm256_loadu_ps(p); }
static inline void vec_store(float* p, Vec v) { _mm256_storeu_ps(p, v); }
static inline Vec vec_set(float x) { return _mm256_set1_ps(x); }
static inline Vec vec_add_product(Vec sum, Vec a, Vec b) { return _mm256_fmadd_ps(a, b, sum); }
static inline float vec_sum(Vec v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#else
using Vec = float32x4_t;
static constexpr int VEC_WIDTH = 4;
static inline Vec vec_load(const float* p) { return vld1q_f32(p); }
static inline void vec_store(float* p, Vec v) { vst1q_f32(p, v); }
static inline Vec vec_set(float x) { return vdupq_n_f32(x); }
static inline Vec vec_add_product(Vec sum, Vec a, Vec b) { return vfmaq_f32(sum, a, b); }
static inline float vec_sum(Vec v) { return vaddvq_f32(v); }
#endif

// Storage for n values: on the stack up to N, else on the heap. The values
// start uninitialized. N covers every shipped architecture.
template <typename T, int N>
class SmallBuffer {
public:
    explicit SmallBuffer(int n) {
        if (n > N) {
            heap_.resize(n);
            data_ = heap_.data();
        }
    }
    SmallBuffer(const SmallBuffer&) = delete;
    SmallBuffer& operator=(const SmallBuffer&) = delete;
    T* data() { return data_; }

private:
    T stack_[N];
    std::vector<T> heap_;
    T* data_ = stack_;
};
using HiddenBuffer = SmallBuffer<float, 512>;

// Adds values[k] times column indices[k] of the transposed hidden weights to
// the hidden sums, in order.
static inline void add_columns(float* hiddens, int nh, const float* weights_T,
                               const int* indices, const float* values, int n)
{
    int k = 0;
    // Four columns per pass, so the sums are loaded and stored once for four
    // inputs. Two vectors at a time is measurably faster than one.
    for (; k + 3 < n; k += 4) {
        const float* w0 = weights_T + indices[k] * nh;
        const float* w1 = weights_T + indices[k + 1] * nh;
        const float* w2 = weights_T + indices[k + 2] * nh;
        const float* w3 = weights_T + indices[k + 3] * nh;
        const Vec v0 = vec_set(values[k]);
        const Vec v1 = vec_set(values[k + 1]);
        const Vec v2 = vec_set(values[k + 2]);
        const Vec v3 = vec_set(values[k + 3]);
        const auto updated = [=](int h) {
            Vec sum = vec_load(hiddens + h);
            sum = vec_add_product(sum, v0, vec_load(w0 + h));
            sum = vec_add_product(sum, v1, vec_load(w1 + h));
            sum = vec_add_product(sum, v2, vec_load(w2 + h));
            return vec_add_product(sum, v3, vec_load(w3 + h));
        };
        int h = 0;
        for (; h + 2 * VEC_WIDTH <= nh; h += 2 * VEC_WIDTH) {
            const Vec first = updated(h);
            const Vec second = updated(h + VEC_WIDTH);
            vec_store(hiddens + h, first);
            vec_store(hiddens + h + VEC_WIDTH, second);
        }
        for (; h + VEC_WIDTH <= nh; h += VEC_WIDTH) vec_store(hiddens + h, updated(h));
        for (; h < nh; ++h) {
            hiddens[h] += values[k] * w0[h];
            hiddens[h] += values[k + 1] * w1[h];
            hiddens[h] += values[k + 2] * w2[h];
            hiddens[h] += values[k + 3] * w3[h];
        }
    }
    for (; k < n; ++k) {
        const float* w = weights_T + indices[k] * nh;
        const Vec v = vec_set(values[k]);
        const auto updated = [=](int h) {
            return vec_add_product(vec_load(hiddens + h), v, vec_load(w + h));
        };
        int h = 0;
        for (; h + 2 * VEC_WIDTH <= nh; h += 2 * VEC_WIDTH) {
            const Vec first = updated(h);
            const Vec second = updated(h + VEC_WIDTH);
            vec_store(hiddens + h, first);
            vec_store(hiddens + h + VEC_WIDTH, second);
        }
        for (; h + VEC_WIDTH <= nh; h += VEC_WIDTH) vec_store(hiddens + h, updated(h));
        for (; h < nh; ++h) hiddens[h] += values[k] * w[h];
    }
}

// Hidden sums of an input vector: the biases plus the columns of its non-zero
// inputs (about a quarter of them). Never inlined: GCC's inlined copy in
// forward() ran 30-50% slower.
[[gnu::noinline]] static void compute_hidden_sums(float* hiddens, const float* biases, int nh,
                                                  const float* weights_T, const float* inputs,
                                                  int ni)
{
    std::memcpy(hiddens, biases, static_cast<size_t>(nh) * sizeof(float));
    SmallBuffer<int, 256> index_buffer(ni);
    SmallBuffer<float, 256> value_buffer(ni);
    int* indices = index_buffer.data();
    float* values = value_buffer.data();
    int n = 0;
    // Without a branch, because which inputs are zero is hard to predict.
    for (int i = 0; i < ni; ++i) {
        indices[n] = i;
        values[n] = inputs[i];
        n += inputs[i] != 0.0f;
    }
    add_columns(hiddens, nh, weights_T, indices, values, n);
}

static inline std::array<float, NN_OUTPUTS> output_layer(
    const float* hiddens, const float* output_weights, int nh)
{
    const int hid_stride = nh + 1;
    const float* w0 = &output_weights[0 * hid_stride];
    const float* w1 = &output_weights[1 * hid_stride];
    const float* w2 = &output_weights[2 * hid_stride];
    const float* w3 = &output_weights[3 * hid_stride];
    const float* w4 = &output_weights[4 * hid_stride];

    Vec s0 = vec_set(0.0f);
    Vec s1 = s0;
    Vec s2 = s0;
    Vec s3 = s0;
    Vec s4 = s0;
    int h = 0;
    for (; h + VEC_WIDTH <= nh; h += VEC_WIDTH) {
        const Vec z = vec_load(hiddens + h);
        s0 = vec_add_product(s0, vec_load(w0 + h), z);
        s1 = vec_add_product(s1, vec_load(w1 + h), z);
        s2 = vec_add_product(s2, vec_load(w2 + h), z);
        s3 = vec_add_product(s3, vec_load(w3 + h), z);
        s4 = vec_add_product(s4, vec_load(w4 + h), z);
    }
    float o0 = w0[nh] + vec_sum(s0);
    float o1 = w1[nh] + vec_sum(s1);
    float o2 = w2[nh] + vec_sum(s2);
    float o3 = w3[nh] + vec_sum(s3);
    float o4 = w4[nh] + vec_sum(s4);
    for (; h < nh; ++h) {
        const float z = hiddens[h];
        o0 += w0[h] * z;
        o1 += w1[h] * z;
        o2 += w2[h] * z;
        o3 += w3[h] * z;
        o4 += w4[h] * z;
    }
    return {exact_sigmoid(o0), exact_sigmoid(o1), exact_sigmoid(o2),
            exact_sigmoid(o3), exact_sigmoid(o4)};
}

// Turns hidden sums into hidden values in place and evaluates the output layer.
static inline std::array<float, NN_OUTPUTS> finish_forward(
    float* hiddens, const float* output_weights, int nh)
{
    sigmoid_inplace(hiddens, static_cast<size_t>(nh));
    return output_layer(hiddens, output_weights, nh);
}

// ======================== NeuralNetwork ========================

NeuralNetwork::NeuralNetwork(int n_hidden, int n_inputs, float eps, uint32_t seed)
    : n_hidden_(n_hidden), n_inputs_(n_inputs)
{
    if (n_hidden <= 0) {
        throw std::invalid_argument("n_hidden must be positive");
    }
    if (n_inputs <= 0) {
        throw std::invalid_argument("n_inputs must be positive");
    }
    hidden_weights_.resize(static_cast<size_t>(n_hidden_) * (n_inputs_ + 1));
    output_weights_.resize(static_cast<size_t>(NN_OUTPUTS) * (n_hidden_ + 1));

    cached_inputs_.resize(n_inputs_);
    cached_hiddens_.resize(n_hidden_ + 1);
    cached_hprods_.resize(n_hidden_);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, eps);

    for (auto& w : hidden_weights_) w = dist(rng);
    for (auto& w : output_weights_) w = dist(rng);
}

// ======================== Forward pass (const) ========================

std::array<float, NN_OUTPUTS> NeuralNetwork::forward(const float* inputs) const {
    ensure_transposed_weights();
    HiddenBuffer hiddens(n_hidden_);
    compute_hidden_sums(hiddens.data(), hidden_biases_.data(), n_hidden_,
                        hidden_weights_T_.data(), inputs, n_inputs_);
    return finish_forward(hiddens.data(), output_weights_.data(), n_hidden_);
}

// ======================== Batch forward (const) ========================

void NeuralNetwork::forward_batch(
    const float* inputs_array,
    std::array<float, NN_OUTPUTS>* outputs_array,
    int count) const
{
#if defined(BGBOT_USE_ACCELERATE)
    if (count >= 4) {
        forward_group(inputs_array, count, outputs_array);
        return;
    }
#endif
    for (int b = 0; b < count; ++b) {
        outputs_array[b] = forward(inputs_array + static_cast<size_t>(b) * n_inputs_);
    }
}

// ======================== Incremental (delta) evaluation ========================

void NeuralNetwork::save_hidden_base(const float* inputs, float* saved_base, float* saved_inputs) const {
    ensure_transposed_weights();
    std::memcpy(saved_inputs, inputs, n_inputs_ * sizeof(float));
    compute_hidden_sums(saved_base, hidden_biases_.data(), n_hidden_,
                        hidden_weights_T_.data(), inputs, n_inputs_);
}

std::array<float, NN_OUTPUTS> NeuralNetwork::forward_save_base(
    const float* inputs, float* saved_base, float* saved_inputs) const
{
    save_hidden_base(inputs, saved_base, saved_inputs);
    HiddenBuffer hiddens(n_hidden_);
    std::memcpy(hiddens.data(), saved_base, static_cast<size_t>(n_hidden_) * sizeof(float));
    return finish_forward(hiddens.data(), output_weights_.data(), n_hidden_);
}

std::array<float, NN_OUTPUTS> NeuralNetwork::forward_from_base(
    const float* inputs, const float* saved_base, const float* saved_inputs) const
{
    const int ni = n_inputs_;

    // Collect changed inputs into a compact list.
    // In backgammon, a move typically changes 4-12 of 196/244 inputs.
    int delta_indices[INPUT_DELTA_LIMIT];
    float delta_vals[INPUT_DELTA_LIMIT];
    int n_deltas = 0;

    int i = 0;
#if defined(BGBOT_USE_AVX2)
    for (; i + 7 < ni && n_deltas < INPUT_DELTA_LIMIT; i += 8) {
        const __m256 current = _mm256_loadu_ps(inputs + i);
        const __m256 previous = _mm256_loadu_ps(saved_inputs + i);
        const __m256 delta = _mm256_sub_ps(current, previous);
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(delta, _mm256_setzero_ps(), _CMP_NEQ_UQ));
        while (mask && n_deltas < INPUT_DELTA_LIMIT) {
            const int lane = __builtin_ctz(mask);
            delta_indices[n_deltas] = i + lane;
            delta_vals[n_deltas++] = inputs[i + lane] - saved_inputs[i + lane];
            mask &= mask - 1;
        }
    }
#endif
    for (; i < ni && n_deltas < INPUT_DELTA_LIMIT; ++i) {
        const float d = inputs[i] - saved_inputs[i];
        if (d != 0.0f) {
            delta_indices[n_deltas] = i;
            delta_vals[n_deltas++] = d;
        }
    }

    // The sparse list may have filled before the last changed input. Use
    // the complete input vector for such widely separated candidates.
    if (n_deltas == INPUT_DELTA_LIMIT) return forward(inputs);

    return forward_with_deltas(saved_base, delta_indices, delta_vals, n_deltas);
}

std::array<float, NN_OUTPUTS> NeuralNetwork::forward_board_from_base(
    const Board& board, const Board& base, const float* saved_hidden, const float* saved_inputs) const {
    const bool tesauro = n_inputs_ == TESAURO_INPUTS;
    if (!tesauro && n_inputs_ != EXTENDED_CONTACT_INPUTS)
        throw std::invalid_argument("Board inference requires Tesauro or extended contact inputs");
    int indices[INPUT_DELTA_LIMIT];
    float values[INPUT_DELTA_LIMIT];
    const int count = board_input_deltas(board, base, saved_inputs, tesauro, indices, values);
    if (count == INPUT_DELTA_LIMIT) {
        if (tesauro) return forward(compute_tesauro_inputs(board).data());
        return forward(compute_extended_contact_inputs(board).data());
    }
    return forward_with_deltas(saved_hidden, indices, values, count);
}

std::array<float, NN_OUTPUTS> NeuralNetwork::forward_with_deltas(
    const float* saved_base, const int* delta_indices, const float* delta_vals, int n_deltas) const
{
    ensure_transposed_weights();
    HiddenBuffer hiddens(n_hidden_);
    std::memcpy(hiddens.data(), saved_base, static_cast<size_t>(n_hidden_) * sizeof(float));
    add_columns(hiddens.data(), n_hidden_, hidden_weights_T_.data(),
                delta_indices, delta_vals, n_deltas);
    return finish_forward(hiddens.data(), output_weights_.data(), n_hidden_);
}

// ======================== Group evaluation ========================

#if defined(BGBOT_USE_ACCELERATE)

// Dense path: H = sigmoid(X · W_hᵀ + b_h), O = sigmoid(H · W_oᵀ + b_o), each
// layer one cblas_sgemm. Accelerate runs these on the CPU's matrix unit, which
// beats the sparse column-sum kernels even though ~77% of the inputs are zero.
void NeuralNetwork::forward_group(const float* inputs, int count,
                                  std::array<float, NN_OUTPUTS>* outputs) const
{
    if (count <= 0) return;
    if (count == 1) {
        outputs[0] = forward(inputs);
        return;
    }
    const int nh = n_hidden_;
    const int ni = n_inputs_;

    // Gate Accelerate SME/AMX GEMM at count >= 4; for tiny batches (m = 2, 3),
    // NEON delta evaluation avoids streaming-mode entry/exit overhead.
    if (count < 4) {
        thread_local std::vector<float> saved_base, saved_inputs;
        if (static_cast<int>(saved_base.size()) < nh) saved_base.resize(nh);
        if (static_cast<int>(saved_inputs.size()) < ni) saved_inputs.resize(ni);
        outputs[0] = forward_save_base(inputs, saved_base.data(), saved_inputs.data());
        for (int b = 1; b < count; ++b) {
            outputs[b] = forward_from_base(inputs + static_cast<size_t>(b) * ni,
                                           saved_base.data(), saved_inputs.data());
        }
        return;
    }

    ensure_transposed_weights();

    thread_local std::vector<float> hidden;
    hidden.resize(static_cast<size_t>(count) * nh);

    // Hidden layer: seed every row with the biases, then accumulate X · W_hᵀ
    // (hidden_weights_T_ is W_hᵀ, [ni x nh] row-major).
    for (int b = 0; b < count; ++b) {
        std::memcpy(&hidden[static_cast<size_t>(b) * nh], hidden_biases_.data(),
                    nh * sizeof(float));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                count, nh, ni,
                1.0f, inputs, ni,
                hidden_weights_T_.data(), nh,
                1.0f, hidden.data(), nh);
    sigmoid_inplace(hidden.data(), hidden.size());

    // Output layer (N = 5): direct NEON dot products avoid a second cblas_sgemm
    // SME/AMX dispatch for a 5-column matrix and match single-board forward().
    for (int b = 0; b < count; ++b) {
        outputs[b] = output_layer(&hidden[static_cast<size_t>(b) * nh],
                                  output_weights_.data(), nh);
    }
}

#else

void NeuralNetwork::forward_group(const float* inputs, int count,
                                  std::array<float, NN_OUTPUTS>* outputs) const
{
    if (count <= 0) return;
    if (count == 1) {
        outputs[0] = forward(inputs);
        return;
    }
    const int ni = n_inputs_;
    thread_local std::vector<float> saved_base, saved_inputs;
    if (static_cast<int>(saved_base.size()) < n_hidden_) saved_base.resize(n_hidden_);
    if (static_cast<int>(saved_inputs.size()) < ni) saved_inputs.resize(ni);

    outputs[0] = forward_save_base(inputs, saved_base.data(), saved_inputs.data());
    for (int b = 1; b < count; ++b) {
        outputs[b] = forward_from_base(inputs + static_cast<size_t>(b) * ni,
                                       saved_base.data(), saved_inputs.data());
    }
}

#endif

void evaluate_board_group(const NeuralNetwork& nn, bool purerace,
                          const std::vector<Board>& boards, const int* idx, int n,
                          std::array<float, NN_OUTPUTS>* outputs)
{
    if (n <= 0) return;
    const int ni = nn.n_inputs();
    const int slot_width = purerace ? TESAURO_INPUTS : EXTENDED_CONTACT_INPUTS;
    thread_local std::vector<float> encoded;
    encoded.resize(static_cast<size_t>(n) * ni);
    if (purerace) {
        auto inp0 = compute_tesauro_inputs(boards[idx[0]]);
        std::copy_n(inp0.data(), ni, encoded.data());
    } else {
        auto inp0 = compute_extended_contact_inputs(boards[idx[0]]);
        std::copy_n(inp0.data(), ni, encoded.data());
    }
    if (ni == slot_width) {
        const Board& base = boards[idx[0]];
        for (int j = 1; j < n; ++j) {
            encode_board_from_base(boards[idx[j]], base, encoded.data(), purerace,
                                   &encoded[static_cast<size_t>(j) * ni]);
        }
    } else {
        for (int j = 1; j < n; ++j) {
            float* row = &encoded[static_cast<size_t>(j) * ni];
            if (purerace) {
                auto inp = compute_tesauro_inputs(boards[idx[j]]);
                std::copy_n(inp.data(), ni, row);
            } else {
                auto inp = compute_extended_contact_inputs(boards[idx[j]]);
                std::copy_n(inp.data(), ni, row);
            }
        }
    }
    nn.forward_group(encoded.data(), n, outputs);
}

// ======================== Transposed Weights ========================

void NeuralNetwork::build_transposed_weights() const {
    const int nh = n_hidden_;
    const int ni = n_inputs_;
    const int inp_stride = ni + 1;

    hidden_weights_T_.resize(ni * nh);
    for (int i = 0; i < ni; ++i) {
        for (int h = 0; h < nh; ++h) {
            hidden_weights_T_[i * nh + h] = hidden_weights_[h * inp_stride + i];
        }
    }

    // Cache bias vector (contiguous) for fast memcpy initialization
    hidden_biases_.resize(nh);
    for (int h = 0; h < nh; ++h) {
        hidden_biases_[h] = hidden_weights_[h * inp_stride + ni];
    }
}

// ======================== Forward with gradient caching ========================

std::array<float, NN_OUTPUTS> NeuralNetwork::forward_with_gradients(const float* inputs) {
    const int nh = n_hidden_;
    const int ni = n_inputs_;
    const int inp_stride = ni + 1;
    const int hid_stride = nh + 1;

    std::copy(inputs, inputs + ni, cached_inputs_.begin());

    for (int h = 0; h < nh; ++h) {
        const float* w = &hidden_weights_[h * inp_stride];
        float sum = w[ni];
        for (int i = 0; i < ni; ++i) {
            sum += w[i] * inputs[i];
        }
        cached_hiddens_[h] = exact_sigmoid(sum);
    }
    cached_hiddens_[nh] = 1.0f;

    for (int o = 0; o < NN_OUTPUTS; ++o) {
        const float* w = &output_weights_[o * hid_stride];
        float sum = w[nh];
        for (int h = 0; h < nh; ++h) {
            sum += w[h] * cached_hiddens_[h];
        }
        cached_outputs_[o] = exact_sigmoid(sum);
    }

    for (int o = 0; o < NN_OUTPUTS; ++o) {
        cached_prods_[o] = cached_outputs_[o] * (1.0f - cached_outputs_[o]);
    }
    for (int h = 0; h < nh; ++h) {
        cached_hprods_[h] = cached_hiddens_[h] * (1.0f - cached_hiddens_[h]);
    }

    return cached_outputs_;
}

// ======================== TD weight update ========================

void NeuralNetwork::td_update(
    const std::array<float, NN_OUTPUTS>& targets, float alpha)
{
    const int nh = n_hidden_;
    const int ni = n_inputs_;

    std::array<float, NN_OUTPUTS> delta_prod;
    for (int o = 0; o < NN_OUTPUTS; ++o) {
        delta_prod[o] = (targets[o] - cached_outputs_[o]) * cached_prods_[o];
    }

    // Step 1: Compute bp_error using PRE-update output weights
    HiddenBuffer bp_error_buffer(nh);
    float* bp_error = bp_error_buffer.data();

    const int hid_stride = nh + 1;
    for (int h = 0; h < nh; ++h) {
        float sum = 0.0f;
        for (int o = 0; o < NN_OUTPUTS; ++o) {
            sum += delta_prod[o] * output_weights_[o * hid_stride + h];
        }
        bp_error[h] = sum;
    }

    // Step 2: Update output weights
    for (int o = 0; o < NN_OUTPUTS; ++o) {
        float scale = alpha * delta_prod[o];
        float* w = &output_weights_[o * hid_stride];
        for (int h = 0; h <= nh; ++h) {
            w[h] += scale * cached_hiddens_[h];
        }
    }

    // Step 3: Update hidden weights
    const int inp_stride = ni + 1;
    for (int h = 0; h < nh; ++h) {
        float scale = alpha * bp_error[h] * cached_hprods_[h];
        if (scale == 0.0f) continue;
        float* w = &hidden_weights_[h * inp_stride];
        for (int i = 0; i < ni; ++i) {
            w[i] += scale * cached_inputs_[i];
        }
        w[ni] += scale;
    }

    // Mark transposed weight cache as stale — will be rebuilt on next forward().
    transposed_weights_valid_ = false;
}


bool accelerate_enabled() noexcept {
#if defined(BGBOT_USE_ACCELERATE)
    return true;
#else
    return false;
#endif
}

} // namespace bgbot
