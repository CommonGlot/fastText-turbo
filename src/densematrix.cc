/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "densematrix.h"

#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include "utils.h"
#include "vector.h"

#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define FT_PREFETCH_LINE(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define FT_PREFETCH_LINE(p) ((void)(p))
#endif
#else
#define FT_PREFETCH_LINE(p) __builtin_prefetch(p)
#endif

/* The 8-lane sums of multiplyVectorFast(s) on x86. -DFT_EXACT gives the exact loop there too (for ablations). */
#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && !defined(FT_EXACT)
#define FT_X86_LANES 1
#else
#define FT_X86_LANES 0
#endif

#if defined(__AVX512F__) || defined(__AVX__) || defined(__SSE__)
#include <immintrin.h>
#endif

namespace fasttext {

DenseMatrix::DenseMatrix() : DenseMatrix(0, 0) {}

// Zero-initialized like fastText's std::vector storage: uniform() fills only the blocks of its threads (a tenth of
// the matrix each), and AlignedVector does not clear its memory.
DenseMatrix::DenseMatrix(int64_t m, int64_t n) : Matrix(m, n), data_(m * n) {
  std::fill(data_.begin(), data_.end(), 0.0);
}

DenseMatrix::DenseMatrix(DenseMatrix&& other) noexcept
    : Matrix(other.m_, other.n_), data_(std::move(other.data_)) {}

DenseMatrix::DenseMatrix(int64_t m, int64_t n, real* dataPtr)
    : Matrix(m, n), data_(dataPtr, dataPtr + (m * n)) {}

void DenseMatrix::zero() {
  std::fill(data_.begin(), data_.end(), 0.0);
}

void DenseMatrix::uniformThread(real a, int block, int32_t seed) {
  std::minstd_rand rng(block + seed);
  std::uniform_real_distribution<> uniform(-a, a);
  int64_t blockSize = (m_ * n_) / 10;
  for (int64_t i = blockSize * block;
       i < (m_ * n_) && i < blockSize * (block + 1);
       i++) {
    data_[i] = uniform(rng);
  }
}

void DenseMatrix::uniform(real a, unsigned int thread, int32_t seed) {
  if (thread > 1) {
    std::vector<std::thread> threads;
    for (int i = 0; i < thread; i++) {
      threads.push_back(std::thread([=]() { uniformThread(a, i, seed); }));
    }
    for (int32_t i = 0; i < threads.size(); i++) {
      threads[i].join();
    }
  } else {
    // webassembly can't instantiate `std::thread`
    uniformThread(a, 0, seed);
  }
}

void DenseMatrix::multiplyRow(const Vector& nums, int64_t ib, int64_t ie) {
  if (ie == -1) {
    ie = m_;
  }
  assert(ie <= nums.size());
  for (auto i = ib; i < ie; i++) {
    real n = nums[i - ib];
    if (n != 0) {
      for (auto j = 0; j < n_; j++) {
        at(i, j) *= n;
      }
    }
  }
}

void DenseMatrix::divideRow(const Vector& denoms, int64_t ib, int64_t ie) {
  if (ie == -1) {
    ie = m_;
  }
  assert(ie <= denoms.size());
  for (auto i = ib; i < ie; i++) {
    real n = denoms[i - ib];
    if (n != 0) {
      for (auto j = 0; j < n_; j++) {
        at(i, j) /= n;
      }
    }
  }
}

real DenseMatrix::l2NormRow(int64_t i) const {
  auto norm = 0.0;
  for (auto j = 0; j < n_; j++) {
    norm += at(i, j) * at(i, j);
  }
  if (std::isnan(norm)) {
    throw EncounteredNaNError();
  }
  return std::sqrt(norm);
}

void DenseMatrix::l2NormRow(Vector& norms) const {
  assert(norms.size() == m_);
  for (auto i = 0; i < m_; i++) {
    norms[i] = l2NormRow(i);
  }
}

real DenseMatrix::dotRow(const Vector& vec, int64_t i) const {
  assert(i >= 0);
  assert(i < m_);
  assert(vec.size() == n_);
  real d = 0.0;
  for (int64_t j = 0; j < n_; j++) {
    d += at(i, j) * vec[j];
  }
  if (std::isnan(d)) {
    throw EncounteredNaNError();
  }
  return d;
}

void DenseMatrix::multiplyVector(Vector& out, const Vector& vec) const {
#if defined(__clang__)
  // dotRow's sum is not fused into FMA instructions; do the same here so
  // the results stay identical (clang would otherwise fuse this loop).
#pragma clang fp contract(off)
#endif
  assert(out.size() == m_);
  assert(vec.size() == n_);
  // Eight rows per pass: each element of vec is loaded once for eight rows and
  // the eight sums are independent, so they overlap in the pipeline. Every
  // row is summed in the same order as dotRow, so the results are identical.
  constexpr int64_t kRows = 8;
  const real* v = vec.data();
  real* o = out.data();
  int64_t i = 0;
  for (; i + kRows <= m_; i += kRows) {
    const real* row = data_.data() + i * n_;
    real d[kRows] = {};
    for (int64_t j = 0; j < n_; j++) {
      const real x = v[j];
      for (int64_t r = 0; r < kRows; r++) {
        d[r] += row[r * n_ + j] * x;
      }
    }
    for (int64_t r = 0; r < kRows; r++) {
      o[i + r] = d[r];
    }
  }
  for (; i < m_; i++) {
    const real* row = data_.data() + i * n_;
    real d = 0.0;
    for (int64_t j = 0; j < n_; j++) {
      d += row[j] * v[j];
    }
    o[i] = d;
  }
  for (int64_t k = 0; k < m_; k++) {
    if (std::isnan(o[k])) {
      throw EncounteredNaNError();
    }
  }
}

void DenseMatrix::multiplyVectorFast(Vector& out, const Vector& vec) const {
#if FT_X86_LANES
  // x86: every dot product uses eight partial sums, which the compiler turns
  // into SIMD (SSE/AVX) operations, for eight rows per pass. The sums are
  // added in a different order than in dotRow, so scores differ from it by
  // float rounding only. (On ARM the exact multiplyVector is as fast.)
  assert(out.size() == m_);
  assert(vec.size() == n_);
  constexpr int64_t kRows = 8;
  constexpr int64_t kLanes = 8;
  const real* v = vec.data();
  real* o = out.data();
  const int64_t nv = n_ - n_ % kLanes;
  int64_t i = 0;
  for (; i + kRows <= m_; i += kRows) {
    const real* row = data_.data() + i * n_;
    real partial[kRows][kLanes] = {};
    for (int64_t j = 0; j < nv; j += kLanes) {
      for (int64_t r = 0; r < kRows; r++) {
        for (int64_t l = 0; l < kLanes; l++) {
          partial[r][l] += row[r * n_ + j + l] * v[j + l];
        }
      }
    }
    for (int64_t r = 0; r < kRows; r++) {
      real d = 0.0;
      for (int64_t l = 0; l < kLanes; l++) {
        d += partial[r][l];
      }
      for (int64_t j = nv; j < n_; j++) {
        d += row[r * n_ + j] * v[j];
      }
      o[i + r] = d;
    }
  }
  for (; i < m_; i++) {
    const real* row = data_.data() + i * n_;
    real partial[kLanes] = {};
    int64_t j = 0;
    for (; j < nv; j += kLanes) {
      for (int64_t l = 0; l < kLanes; l++) {
        partial[l] += row[j + l] * v[j + l];
      }
    }
    real d = 0.0;
    for (int64_t l = 0; l < kLanes; l++) {
      d += partial[l];
    }
    for (; j < n_; j++) {
      d += row[j] * v[j];
    }
    o[i] = d;
  }
  for (int64_t k = 0; k < m_; k++) {
    if (std::isnan(o[k])) {
      throw EncounteredNaNError();
    }
  }
#else
  multiplyVector(out, vec);
#endif
}

void DenseMatrix::multiplyVectorsFast(
    real* out,
    const real* vecs,
    int64_t nvecs) const {
#if defined(__clang__)
  // Same as multiplyVector: no fused multiply-add, so results stay identical.
#pragma clang fp contract(off)
#endif
  // Each block of eight rows is read once for all the vectors (it stays in
  // the cache), instead of once per vector. Every dot product is summed in
  // the same order as in multiplyVectorFast on this platform, so the scores
  // are identical to calling it for each vector.
  constexpr int64_t kRows = 8;
  const int64_t m = m_, n = n_;
  int64_t i = 0;
#if FT_X86_LANES
  constexpr int64_t kLanes = 8;
  const int64_t nv = n - n % kLanes;
  for (; i + kRows <= m; i += kRows) {
    const real* row = data_.data() + i * n;
    for (int64_t b = 0; b < nvecs; b++) {
      const real* v = vecs + b * n;
      real partial[kRows][kLanes] = {};
      for (int64_t j = 0; j < nv; j += kLanes) {
        for (int64_t r = 0; r < kRows; r++) {
          for (int64_t l = 0; l < kLanes; l++) {
            partial[r][l] += row[r * n + j + l] * v[j + l];
          }
        }
      }
      for (int64_t r = 0; r < kRows; r++) {
        real d = 0.0;
        for (int64_t l = 0; l < kLanes; l++) {
          d += partial[r][l];
        }
        for (int64_t j = nv; j < n; j++) {
          d += row[r * n + j] * v[j];
        }
        out[b * m + i + r] = d;
      }
    }
  }
  for (; i < m; i++) {
    const real* row = data_.data() + i * n;
    for (int64_t b = 0; b < nvecs; b++) {
      const real* v = vecs + b * n;
      real partial[kLanes] = {};
      int64_t j = 0;
      for (; j < nv; j += kLanes) {
        for (int64_t l = 0; l < kLanes; l++) {
          partial[l] += row[j + l] * v[j + l];
        }
      }
      real d = 0.0;
      for (int64_t l = 0; l < kLanes; l++) {
        d += partial[l];
      }
      for (; j < n; j++) {
        d += row[j] * v[j];
      }
      out[b * m + i] = d;
    }
  }
#else
  for (; i + kRows <= m; i += kRows) {
    const real* row = data_.data() + i * n;
    for (int64_t b = 0; b < nvecs; b++) {
      const real* v = vecs + b * n;
      real d[kRows] = {};
      for (int64_t j = 0; j < n; j++) {
        const real x = v[j];
        for (int64_t r = 0; r < kRows; r++) {
          d[r] += row[r * n + j] * x;
        }
      }
      for (int64_t r = 0; r < kRows; r++) {
        out[b * m + i + r] = d[r];
      }
    }
  }
  for (; i < m; i++) {
    const real* row = data_.data() + i * n;
    for (int64_t b = 0; b < nvecs; b++) {
      const real* v = vecs + b * n;
      real d = 0.0;
      for (int64_t j = 0; j < n; j++) {
        d += row[j] * v[j];
      }
      out[b * m + i] = d;
    }
  }
#endif
  for (int64_t k = 0; k < nvecs * m; k++) {
    if (std::isnan(out[k])) {
      throw EncounteredNaNError();
    }
  }
}

void DenseMatrix::addVectorToRow(const Vector& vec, int64_t i, real a) {
  assert(i >= 0);
  assert(i < m_);
  assert(vec.size() == n_);
  for (int64_t j = 0; j < n_; j++) {
    data_[i * n_ + j] += a * vec[j];
  }
}

void DenseMatrix::addRowToVector(Vector& x, int32_t i) const {
  assert(i >= 0);
  assert(i < this->size(0));
  assert(x.size() == this->size(1));
  for (int64_t j = 0; j < n_; j++) {
    x[j] += at(i, j);
  }
}

void DenseMatrix::addRowToVector(Vector& x, int32_t i, real a) const {
  assert(i >= 0);
  assert(i < this->size(0));
  assert(x.size() == this->size(1));
  for (int64_t j = 0; j < n_; j++) {
    x[j] += a * at(i, j);
  }
}

/* Abstract over AVX512F, AVX, and SSE intrinsics, using the one available on this machine. */
#if defined(__AVX512F__)
using Register = __m512;
inline Register Add(Register first, Register second) { return _mm512_add_ps(first, second); }
inline Register Set1(float to) { return _mm512_set1_ps(to); }
inline Register Multiply(Register first, Register second) { return _mm512_mul_ps(first, second); }
inline Register LoadU(const float* p) { return _mm512_loadu_ps(p); }
inline void StoreU(float* p, Register r) { _mm512_storeu_ps(p, r); }
#elif defined(__AVX__)
using Register = __m256;
inline Register Add(Register first, Register second) { return _mm256_add_ps(first, second); }
inline Register Set1(float to) { return _mm256_set1_ps(to); }
inline Register Multiply(Register first, Register second) { return _mm256_mul_ps(first, second); }
inline Register LoadU(const float* p) { return _mm256_loadu_ps(p); }
inline void StoreU(float* p, Register r) { _mm256_storeu_ps(p, r); }
#elif defined(__SSE__)
using Register = __m128;
inline Register Add(Register first, Register second) { return _mm_add_ps(first, second); }
inline Register Set1(float to) { return _mm_set1_ps(to); }
inline Register Multiply(Register first, Register second) { return _mm_mul_ps(first, second); }
inline Register LoadU(const float* p) { return _mm_loadu_ps(p); }
inline void StoreU(float* p, Register r) { _mm_storeu_ps(p, r); }
#endif

/* Rows of a line are scattered over a large matrix, so most of them miss the cache. Each averaging loop asks for
 * the row kPrefetch rows ahead while it adds the current one (the sums do not change). */
#ifndef FT_PREFETCH
#define FT_PREFETCH 8
#endif
constexpr size_t kPrefetch = FT_PREFETCH;
inline void prefetchSpan(const real* p, int64_t n) {
  for (int64_t k = 0; k < n; k += 64 / sizeof(real)) {
    FT_PREFETCH_LINE(p + k);
  }
  FT_PREFETCH_LINE(p + n - 1);  // the last line, when the row does not start on a line
}

/* Faster routine for averaging rows of a matrix on x86.
 * The idea here is to keep the accumulators in registers if possible. */
#if defined(__AVX512F__) || defined(__AVX__) || defined(__SSE__)
template <unsigned Cols> void averageRowsFast(Vector& x, const std::vector<int32_t>& rows, const DenseMatrix &matrix) {
  // Columns must be a multiple of how many floats fit in a register.
  static_assert(Cols % (sizeof(Register) / 4) == 0);
  constexpr unsigned RegisterCount = Cols / (sizeof(Register) / 4);
  // These should be aligned by aligned.h
  assert(reinterpret_cast<uintptr_t>(x.data()) % sizeof(Register) == 0);
  assert(reinterpret_cast<uintptr_t>(matrix.data()) % sizeof(Register) == 0);

  // Guard against empty list of rows with default NaN behavior.
  if (rows.empty()) {
    x.zero();
    x.mul(1.0 / rows.size());
    return;
  }

  // Copy the first row to accumulation registers.
  Register accum[RegisterCount];
  auto row = rows.cbegin();
  const Register *base = reinterpret_cast<const Register*>(matrix.data() + matrix.cols() * *row);
  for (unsigned i = 0; i < RegisterCount; ++i) {
    accum[i] = base[i];
  }
  // Add the rows after the first.
  for (++row; row != rows.cend(); ++row) {
    if (kPrefetch && rows.cend() - row > int64_t(kPrefetch)) {
      prefetchSpan(matrix.data() + matrix.cols() * row[kPrefetch], Cols);
    }
    base = reinterpret_cast<const Register*>(matrix.data() + matrix.cols() * *row);
    for (unsigned i = 0; i < RegisterCount; ++i) {
      accum[i] = Add(accum[i], base[i]);
    }
  }
  // Multiply by (1.0 / rows.size()) and write to x.
  Register mul = Set1(1.0 / rows.size());
  for (unsigned i = 0; i < RegisterCount; ++i) {
    reinterpret_cast<Register*>(x.data())[i] = Multiply(accum[i], mul);
  }
}
#endif

#if defined(__AVX512F__) || defined(__AVX__) || defined(__SSE__)
/* averageRowsFast for any number of columns: the columns are taken in blocks of
 * Regs registers, and each block keeps its accumulators in registers while all
 * rows are added. Rows are added in the same order as in addRowToVector, so the
 * result is the same. Loads are unaligned: when the width is not a multiple of
 * the register width, rows do not start on register boundaries. */
template <unsigned Regs>
void averageBlock(real* out, const std::vector<int32_t>& rows, const real* data, int64_t cols, int64_t off, real mul) {
  constexpr int64_t W = sizeof(Register) / 4;
  Register accum[Regs];
  const real* base = data + cols * rows[0] + off;
  for (unsigned i = 0; i < Regs; ++i) {
    accum[i] = LoadU(base + i * W);
  }
  for (size_t r = 1; r < rows.size(); ++r) {
    if (kPrefetch && r + kPrefetch < rows.size()) {
      prefetchSpan(data + cols * rows[r + kPrefetch] + off, Regs * W);
    }
    base = data + cols * rows[r] + off;
    for (unsigned i = 0; i < Regs; ++i) {
      accum[i] = Add(accum[i], LoadU(base + i * W));
    }
  }
  const Register m = Set1(mul);
  for (unsigned i = 0; i < Regs; ++i) {
    StoreU(out + off + i * W, Multiply(accum[i], m));
  }
}

/* The last columns in one pass over the rows: Regs registers and a tail of fewer than one register's floats. */
template <unsigned Regs>
void averageBlockTail(real* out, const std::vector<int32_t>& rows, const real* data, int64_t cols, int64_t off,
                      real mul, int64_t tail) {
  constexpr int64_t W = sizeof(Register) / 4;
  Register accum[Regs > 0 ? Regs : 1];
  real t[W];
  const real* base = data + cols * rows[0] + off;
  for (unsigned i = 0; i < Regs; ++i) {
    accum[i] = LoadU(base + i * W);
  }
  for (int64_t k = 0; k < tail; ++k) {
    t[k] = base[Regs * W + k];
  }
  for (size_t r = 1; r < rows.size(); ++r) {
    if (kPrefetch && r + kPrefetch < rows.size()) {
      prefetchSpan(data + cols * rows[r + kPrefetch] + off, Regs * W + tail);
    }
    base = data + cols * rows[r] + off;
    for (unsigned i = 0; i < Regs; ++i) {
      accum[i] = Add(accum[i], LoadU(base + i * W));
    }
    for (int64_t k = 0; k < tail; ++k) {
      t[k] += base[Regs * W + k];
    }
  }
  const Register m = Set1(mul);
  for (unsigned i = 0; i < Regs; ++i) {
    StoreU(out + off + i * W, Multiply(accum[i], m));
  }
  for (int64_t k = 0; k < tail; ++k) {
    out[off + Regs * W + k] = t[k] * mul;
  }
}

/* Rows averaged with as few passes over the row list as the registers allow: every pass reads each row again,
 * and the rows of a long document do not stay in the cache. Columns go in blocks of 8 registers until at most
 * kOnePass registers are left, which take one more pass with the tail (d = 100 on AVX: one pass, where blocks of
 * 8 and 1 registers and single columns took nine). Each column adds the rows in the order of addRowToVector. */
constexpr int64_t kOnePass = 13;

void averageRowsBlocked(Vector& x, const std::vector<int32_t>& rows, const DenseMatrix& matrix) {
  if (rows.empty()) {
    x.zero();
    x.mul(1.0 / rows.size());
    return;
  }
  constexpr int64_t W = sizeof(Register) / 4;
  const int64_t cols = matrix.cols();
  const real* data = matrix.data();
  real* out = x.data();
  const real mul = 1.0 / rows.size();
  int64_t off = 0;
  for (; cols - off > kOnePass * W; off += 8 * W) {
    averageBlock<8>(out, rows, data, cols, off, mul);
  }
  const int64_t tail = (cols - off) % W;
  switch ((cols - off) / W) {
#define FT_TAIL(n) case n: averageBlockTail<n>(out, rows, data, cols, off, mul, tail); break;
    FT_TAIL(0) FT_TAIL(1) FT_TAIL(2) FT_TAIL(3) FT_TAIL(4) FT_TAIL(5) FT_TAIL(6)
    FT_TAIL(7) FT_TAIL(8) FT_TAIL(9) FT_TAIL(10) FT_TAIL(11) FT_TAIL(12) FT_TAIL(13)
#undef FT_TAIL
  }
}
#endif

#if !(defined(__AVX512F__) || defined(__AVX__) || defined(__SSE__))
/* Portable version of averageRowsFast: a fixed-size local accumulator that
 * the compiler can keep in vector registers (e.g. NEON on ARM). */
template <unsigned Cols> void averageRowsFast(Vector& x, const std::vector<int32_t>& rows, const DenseMatrix &matrix) {
  if (rows.empty()) {
    x.zero();
    x.mul(1.0 / rows.size());
    return;
  }
  real accum[Cols];
  const real* base = matrix.data() + matrix.cols() * rows[0];
  for (unsigned i = 0; i < Cols; ++i) {
    accum[i] = base[i];
  }
  for (size_t r = 1; r < rows.size(); ++r) {
    if (kPrefetch && r + kPrefetch < rows.size()) {
      prefetchSpan(matrix.data() + matrix.cols() * rows[r + kPrefetch], Cols);
    }
    base = matrix.data() + matrix.cols() * rows[r];
    for (unsigned i = 0; i < Cols; ++i) {
      accum[i] += base[i];
    }
  }
  const real mul = 1.0 / rows.size();
  for (unsigned i = 0; i < Cols; ++i) {
    x[i] = accum[i] * mul;
  }
}
#endif

void DenseMatrix::averageRowsToVector(Vector& x, const std::vector<int32_t>& rows) const {
  switch (cols()) {
    case 512:
      // Maximum number that can fit all in registers on AVX512F.
      averageRowsFast<512>(x, rows, *this);
      return;
    case 256:
      averageRowsFast<256>(x, rows, *this);
      return;
    case 96:
      // GlotLID v4 uses dimension 96.
      averageRowsFast<96>(x, rows, *this);
      return;
    case 64:
      averageRowsFast<64>(x, rows, *this);
      return;
    case 32:
      averageRowsFast<32>(x, rows, *this);
      return;
    case 128:
      averageRowsFast<128>(x, rows, *this);
      return;
    case 16:
      averageRowsFast<16>(x, rows, *this);
      return;
  }
#if defined(__AVX512F__) || defined(__AVX__) || defined(__SSE__)
  // Measured on x86 (dimensions 10 to 768): the blocked version is faster from
  // two registers wide up to about 320 columns; wider rows need many passes
  // over the row list and are faster accumulated in memory as below.
  if (cols() >= 2 * int64_t(sizeof(Register) / 4) && cols() <= 320) {
    averageRowsBlocked(x, rows, *this);
    return;
  }
#endif
  x.zero();
  for (size_t r = 0; r < rows.size(); ++r) {
    if (kPrefetch && r + kPrefetch < rows.size()) {
      prefetchSpan(data() + cols() * rows[r + kPrefetch], cols());
    }
    addRowToVector(x, rows[r]);
  }
  x.mul(1.0 / rows.size());
}

void DenseMatrix::save(std::ostream& out) const {
  out.write((char*)&m_, sizeof(int64_t));
  out.write((char*)&n_, sizeof(int64_t));
  out.write((char*)data_.data(), m_ * n_ * sizeof(real));
}

void DenseMatrix::load(std::istream& in) {
  in.read((char*)&m_, sizeof(int64_t));
  in.read((char*)&n_, sizeof(int64_t));
  data_ = intgemm::AlignedVector<real>(m_ * n_);
  in.read((char*)data_.data(), m_ * n_ * sizeof(real));
}

void DenseMatrix::dump(std::ostream& out) const {
  out << m_ << " " << n_ << std::endl;
  for (int64_t i = 0; i < m_; i++) {
    for (int64_t j = 0; j < n_; j++) {
      if (j > 0) {
        out << " ";
      }
      out << at(i, j);
    }
    out << std::endl;
  }
};

} // namespace fasttext
