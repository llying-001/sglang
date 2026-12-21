// Multi-block exact top-512 of QSA decode score rows.
//
// The selection of aiter's stable one-block radix kernel: the 512 largest scores of
// each row, ties at the 512th score broken toward the smallest indices, written in
// ascending index order with -1 padding; rows of length <= 512 write 0..length-1.
//
// Pass 1: every block owns kChunk elements of a row. All blocks of a row take the
// same strided sample of it and choose a bound with ~kTargetCandidates scores at or
// above it; each block writes its chunk's scores at or above the bound, in index
// order, to its own segment. Pass 2: one block per row selects from the concatenated
// segments, which hold every score at or above the bound and therefore the whole
// answer whenever they number >= 512; with fewer than 512 or more than kCapacity
// candidates it selects from the whole row. Two launches, not a last-block handoff:
// on gfx1250 the agent-scope fence such a handoff needs costs every block far more
// than a second launch.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace qsa_topk {

constexpr int kTopK = 512;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunk = 2048;
constexpr int kPerThread = kChunk / kThreads;
constexpr int kSamples = 2048;
constexpr int kSamplesPerThread = kSamples / kThreads;
constexpr int kCapacity = 4096;
constexpr int kCapPerThread = kCapacity / kThreads;
constexpr int kTargetCandidates = 1536;
constexpr int kMaxBlocks = 64;
// Expanded output: each block is kRatio tokens; kRatio - 1 tail tokens follow.
constexpr int kRatio = 4;
constexpr int kTokenWidth = kTopK * kRatio + kRatio - 1;

struct Params {
  const float* logits;
  const int32_t* lengths;
  int32_t* out;
  int32_t* tokens;
  const int32_t* positions;
  const int32_t* seq_lens;
  int32_t* seg_counts;
  int32_t* seg_index;
  int64_t logits_stride;
  int32_t max_blocks;
};

struct Shared {
  int32_t warp[kWarps + 1];
  // One histogram per wave: scores of a row share their top key bits, so the bins
  // of one histogram would serialize every wave's atomics.
  int32_t hist[kWarps][256];
  uint32_t prefix;
  int32_t remaining;
  int32_t greater;
  int32_t seg_offset[kMaxBlocks + 1];
  uint32_t keys[kCapacity];
  int32_t index[kCapacity];
};

// Larger score -> larger key.
SGL_DEVICE uint32_t order_key(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

SGL_DEVICE int block_exclusive_sum(int v, Shared& s, int& total) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int incl = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int n = __shfl_up(incl, d, 32);
    if (lane >= d) incl += n;
  }
  if (lane == 31) s.warp[warp] = incl;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int w = threadIdx.x < kWarps ? s.warp[threadIdx.x] : 0;
    int wi = w;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int n = __shfl_up(wi, d, 32);
      if (lane >= d) wi += n;
    }
    if (threadIdx.x < kWarps) s.warp[threadIdx.x] = wi - w;
    if (threadIdx.x == kWarps - 1) s.warp[kWarps] = wi;
  }
  __syncthreads();
  const int excl = s.warp[warp] + incl - v;
  total = s.warp[kWarps];
  __syncthreads();
  return excl;
}

// The k-th largest key's top 8 * kPasses bits (low bits zero) among key_at(0..count),
// k <= count, and the number of keys whose top bits are above it. kWaveSelect: wave 0
// sums the per-wave histograms and finds the digit alone (two block barriers a pass
// instead of six).
template <int kPasses, bool kWaveSelect, typename KeyAt>
SGL_DEVICE void radix_select(KeyAt key_at, int count, int k, Shared& s, uint32_t& kth, int& greater) {
  uint32_t prefix = 0;
  int remaining = k;
  int above = 0;
  int32_t* hist = s.hist[threadIdx.x >> 5];
  if constexpr (kWaveSelect) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s.hist[w][threadIdx.x] = 0;
    __syncthreads();
  }
#pragma unroll 1
  for (int pass = 0; pass < kPasses; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t high = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
    if constexpr (!kWaveSelect) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) s.hist[w][threadIdx.x] = 0;
      __syncthreads();
    }
    for (int i = threadIdx.x; i < count; i += kThreads) {
      const uint32_t key = key_at(i);
      if ((key & high) == prefix) atomicAdd(&hist[(key >> shift) & 0xFF], 1);
    }
    __syncthreads();
    if constexpr (kWaveSelect) {
      if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int cnt[8];
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int bin = 255 - (lane * 8 + j);
          int c = 0;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) {
            c += s.hist[w][bin];
            s.hist[w][bin] = 0;
          }
          cnt[j] = c;
          sum += c;
        }
        int incl = sum;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int n = __shfl_up(incl, d, 32);
          if (lane >= d) incl += n;
        }
        int run = incl - sum;
        if (run < remaining && incl >= remaining) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (run < remaining && run + cnt[j] >= remaining) {
              s.prefix = prefix | (static_cast<uint32_t>(255 - (lane * 8 + j)) << shift);
              s.remaining = remaining - run;
              s.greater = above + run;
            }
            run += cnt[j];
          }
        }
      }
    } else {
      const int bin = 255 - threadIdx.x;
      int c = 0;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) c += s.hist[w][bin];
      int total;
      const int excl = block_exclusive_sum(c, s, total);
      if (excl < remaining && excl + c >= remaining) {
        s.prefix = prefix | (static_cast<uint32_t>(bin) << shift);
        s.remaining = remaining - excl;
        s.greater = above + excl;
      }
    }
    __syncthreads();
    prefix = s.prefix;
    remaining = s.remaining;
    above = s.greater;
  }
  kth = prefix;
  greater = above;
}

// Emits, in index order, the keys above kth and the first `need` keys equal to it.
template <int kItems, typename KeyAt, typename IndexAt, typename Emit>
SGL_DEVICE void ordered_select(
    KeyAt key_at, IndexAt index_at, int count, uint32_t kth, int need, Emit emit, Shared& s) {
  int tie_base = 0;
  int out_base = 0;
#pragma unroll 1
  for (int tile = 0; tile < count; tile += kThreads * kItems) {
    const int beg = tile + threadIdx.x * kItems;
    uint32_t key[kItems];
    int ties = 0;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      key[j] = beg + j < count ? key_at(beg + j) : 0u;
      ties += (beg + j < count && key[j] == kth);
    }
    int tie_total;
    const int tie_rank = tie_base + block_exclusive_sum(ties, s, tie_total);
    int sel = 0;
    int rank = tie_rank;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      if (beg + j < count) {
        if (key[j] > kth) {
          ++sel;
        } else if (key[j] == kth) {
          sel += rank < need;
          ++rank;
        }
      }
    }
    int sel_total;
    int pos = out_base + block_exclusive_sum(sel, s, sel_total);
    rank = tie_rank;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      if (beg + j < count) {
        bool take = key[j] > kth;
        if (key[j] == kth) {
          take = rank < need;
          ++rank;
        }
        if (take) emit(pos++, index_at(beg + j));
      }
    }
    tie_base += tie_total;
    out_base += sel_total;
  }
}

// The expansion's tail: the visible tokens of the query's open compression group,
// right after the expanded blocks (expand_qsa_block_indices).
SGL_DEVICE int32_t tail_token(int t, int position, int seq_len) {
  const int visible = position + 1;
  const int start = visible / kRatio * kRatio;
  const int token = start + t;
  return t < visible - start && token < seq_len ? token : -1;
}

// Writes rows of length <= kTopK completely (0..n-1, or their expansion).
template <bool kExpand>
SGL_DEVICE void write_short_row(const Params& p, int row, int n, int32_t* out) {
  if constexpr (kExpand) {
    const int seq_len = p.seq_lens[row];
    const int position = p.positions[row];
    const int valid = max(n, 0) * kRatio;
    for (int c = threadIdx.x; c < kTokenWidth; c += kThreads) {
      int32_t v = -1;
      if (c < valid) {
        v = c < seq_len ? c : -1;
      } else if (c < valid + kRatio - 1) {
        v = tail_token(c - valid, position, seq_len);
      }
      out[c] = v;
    }
  } else {
    for (int i = threadIdx.x; i < kTopK; i += kThreads) out[i] = i < n ? i : -1;
  }
}

template <bool kExpand>
SGL_DEVICE int32_t* row_output(const Params& p, int row) {
  return kExpand ? p.tokens + static_cast<int64_t>(row) * kTokenWidth : p.out + static_cast<int64_t>(row) * kTopK;
}

// Pass 1, grid (max_blocks, rows): each block writes its chunk's scores at or above
// the row's sampled bound to its segment, in index order. Short rows are finished here.
template <bool kWaveSelect, bool kExpand>
__global__ void __launch_bounds__(kThreads) topk512_filter_kernel(const Params p) {
  __shared__ Shared s;
  const int row = blockIdx.y;
  const int b = blockIdx.x;
  const int n = p.lengths[row];
  if (n <= kTopK) {
    if (b == 0) write_short_row<kExpand>(p, row, n, row_output<kExpand>(p, row));
    return;
  }
  const int nblocks = (n + kChunk - 1) / kChunk;
  if (b >= nblocks) return;
  const float* x = p.logits + static_cast<int64_t>(row) * p.logits_stride;

  const int base = b * kChunk + threadIdx.x * kPerThread;
  uint32_t key[kPerThread];
  if (base + kPerThread <= n) {
#pragma unroll
    for (int j = 0; j < kPerThread; j += 4) {
      const float4 v = *reinterpret_cast<const float4*>(x + base + j);
      key[j] = order_key(v.x);
      key[j + 1] = order_key(v.y);
      key[j + 2] = order_key(v.z);
      key[j + 3] = order_key(v.w);
    }
  } else {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) key[j] = base + j < n ? order_key(x[base + j]) : 0u;
  }

  // Bound: the 16-bit prefix of the r-th largest of kSamples strided scores, with r
  // chosen for ~kTargetCandidates scores at or above it. Rows that fit the capacity
  // keep every score.
  uint32_t bound = 0;
  if (n > kCapacity) {
#pragma unroll
    for (int j = 0; j < kSamplesPerThread; ++j) {
      const int i = threadIdx.x + j * kThreads;
      s.keys[i] = order_key(x[static_cast<int64_t>(i) * n / kSamples]);
    }
    __syncthreads();
    const int r = static_cast<int>(
        (static_cast<int64_t>(kTargetCandidates) * kSamples + n - 1) / n);
    int unused;
    radix_select<2, kWaveSelect>([&](int i) { return s.keys[i]; }, kSamples, r, s, bound, unused);
  }

  int count = 0;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) count += (base + j < n && key[j] >= bound);
  int total;
  int off = block_exclusive_sum(count, s, total);
  int32_t* seg = p.seg_index + (static_cast<int64_t>(row) * p.max_blocks + b) * kChunk;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    if (base + j < n && key[j] >= bound) seg[off++] = base + j;
  }
  if (threadIdx.x == 0) p.seg_counts[row * p.max_blocks + b] = total;
}

// Pass 2, one block per row: the exact selection among the row's candidates (or the
// whole row when the bound gave fewer than kTopK or more than kCapacity), emitted in
// index order.
template <bool kWaveSelect, bool kExpand>
__global__ void __launch_bounds__(kThreads) topk512_select_kernel(const Params p) {
  __shared__ Shared s;
  const int row = blockIdx.x;
  const int n = p.lengths[row];
  if (n <= kTopK) return;
  const int nblocks = (n + kChunk - 1) / kChunk;
  const float* x = p.logits + static_cast<int64_t>(row) * p.logits_stride;
  int32_t* out = row_output<kExpand>(p, row);
  {
    const int c = threadIdx.x < nblocks ? p.seg_counts[row * p.max_blocks + threadIdx.x] : 0;
    int all;
    const int start = block_exclusive_sum(c, s, all);
    if (threadIdx.x <= nblocks) s.seg_offset[threadIdx.x] = start;
  }
  __syncthreads();
  const int candidates = s.seg_offset[nblocks];
  const int seq_len = kExpand ? p.seq_lens[row] : 0;
  auto emit = [&](int pos, int idx) {
    if constexpr (kExpand) {
#pragma unroll
      for (int o = 0; o < kRatio; ++o) {
        const int token = idx * kRatio + o;
        out[pos * kRatio + o] = token < seq_len ? token : -1;
      }
    } else {
      out[pos] = idx;
    }
  };
  uint32_t kth;
  int greater;
  if (candidates >= kTopK && candidates <= kCapacity) {
    const int32_t* segs = p.seg_index + static_cast<int64_t>(row) * p.max_blocks * kChunk;
    int idx[kCapPerThread];
#pragma unroll
    for (int j = 0; j < kCapPerThread; ++j) {
      const int i = threadIdx.x + j * kThreads;
      idx[j] = 0;
      if (i < candidates) {
        int lo = 0;
        int hi = nblocks;
        while (hi - lo > 1) {
          const int mid = (lo + hi) >> 1;
          if (s.seg_offset[mid] <= i) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        idx[j] = segs[lo * kChunk + (i - s.seg_offset[lo])];
      }
    }
#pragma unroll
    for (int j = 0; j < kCapPerThread; ++j) {
      const int i = threadIdx.x + j * kThreads;
      if (i < candidates) {
        s.index[i] = idx[j];
        s.keys[i] = order_key(x[idx[j]]);
      }
    }
    __syncthreads();
    radix_select<4, kWaveSelect>([&](int i) { return s.keys[i]; }, candidates, kTopK, s, kth, greater);
    ordered_select<kCapPerThread>(
        [&](int i) { return s.keys[i]; },
        [&](int i) { return s.index[i]; },
        candidates,
        kth,
        kTopK - greater,
        emit,
        s);
  } else {
    radix_select<4, kWaveSelect>([&](int i) { return order_key(x[i]); }, n, kTopK, s, kth, greater);
    ordered_select<kPerThread>(
        [&](int i) { return order_key(x[i]); }, [](int i) { return i; }, n, kth, kTopK - greater, emit, s);
  }
  if constexpr (kExpand) {
    if (threadIdx.x < kRatio - 1) {
      out[kTopK * kRatio + threadIdx.x] = tail_token(threadIdx.x, p.positions[row], seq_len);
    }
  }
}

}  // namespace qsa_topk

namespace qsa_topk {

inline void launch(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView seg_counts,
    tvm::ffi::TensorView seg_index,
    int64_t variant,
    Params params,
    bool expand) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto width = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({rows, width}).with_strides({-1, 1}).with_dtype<fp32_t>().with_device(device).verify(logits);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(lengths);
  auto max_blocks = SymbolicSize{"max_blocks"};
  TensorMatcher({rows, max_blocks}).with_dtype<int32_t>().with_device(device).verify(seg_counts);
  auto seg_width = SymbolicSize{"seg_width"};
  TensorMatcher({rows, seg_width}).with_dtype<int32_t>().with_device(device).verify(seg_index);

  const int64_t num_rows = rows.unwrap();
  const int64_t blocks = max_blocks.unwrap();
  CHECK_HOST(num_rows > 0) << "qsa_topk512_multiblock: no rows";
  CHECK_HOST(blocks <= kMaxBlocks && blocks * kChunk >= width.unwrap())
      << "qsa_topk512_multiblock: row width " << width.unwrap() << " needs <= " << kMaxBlocks << " blocks";
  CHECK_HOST(seg_width.unwrap() == blocks * kChunk) << "qsa_topk512_multiblock: segment width";

  params.logits = static_cast<const float*>(logits.data_ptr());
  params.lengths = static_cast<const int32_t*>(lengths.data_ptr());
  params.seg_counts = static_cast<int32_t*>(seg_counts.data_ptr());
  params.seg_index = static_cast<int32_t*>(seg_index.data_ptr());
  params.logits_stride = logits.stride(0);
  params.max_blocks = static_cast<int32_t>(blocks);
  const bool wave = variant != 2;
  const auto filter = expand ? (wave ? topk512_filter_kernel<true, true> : topk512_filter_kernel<false, true>)
                             : (wave ? topk512_filter_kernel<true, false> : topk512_filter_kernel<false, false>);
  const auto select = expand ? (wave ? topk512_select_kernel<true, true> : topk512_select_kernel<false, true>)
                             : (wave ? topk512_select_kernel<true, false> : topk512_select_kernel<false, false>);
  LaunchKernel(
      dim3(static_cast<uint32_t>(blocks), static_cast<uint32_t>(num_rows)),
      dim3(kThreads),
      device.unwrap())(filter, params);
  LaunchKernel(dim3(static_cast<uint32_t>(num_rows)), dim3(kThreads), device.unwrap())(select, params);
}

}  // namespace qsa_topk

// Top-512 column indices per row ([rows, 512]).
void qsa_topk512_multiblock(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView seg_counts,
    tvm::ffi::TensorView seg_index,
    int64_t variant) {
  using namespace host;
  using namespace qsa_topk;
  auto rows = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(out);
  Params params{};
  params.out = static_cast<int32_t*>(out.data_ptr());
  launch(logits, lengths, seg_counts, seg_index, variant, params, false);
}

// The same selection written as expand_qsa_block_indices writes it: [rows, 2051]
// logical token indices (each block's 4 tokens below the row's sequence length,
// then the open group's visible tail, -1 elsewhere).
void qsa_topk512_expand_multiblock(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView tokens,
    tvm::ffi::TensorView seg_counts,
    tvm::ffi::TensorView seg_index,
    int64_t variant) {
  using namespace host;
  using namespace qsa_topk;
  auto rows = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({rows, kTokenWidth}).with_dtype<int32_t>().with_device(device).verify(tokens);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(positions);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(seq_lens);
  Params params{};
  params.tokens = static_cast<int32_t*>(tokens.data_ptr());
  params.positions = static_cast<const int32_t*>(positions.data_ptr());
  params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
  launch(logits, lengths, seg_counts, seg_index, variant, params, true);
}

}  // namespace sglang
