// Copyright (C) 2026 Garrett Brown
// SPDX-License-Identifier: GPL-3.0-or-later

#include "OrbFeatures.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

namespace ORB_SLAM3::CudaOrb
{
namespace
{
// One descriptor has 256 comparisons, each sampling two image locations
constexpr int BITS = 256;
constexpr int BYTES = BITS / 8;

struct Level
{
  size_t offset;
  int width;
  int height;
};

struct Sample
{
  int center;
  int stride;
  float cosine;
  float sine;
};

// The same circular 31-pixel patch and row widths used by IC_Angle
constexpr int RADIUS = 15;

struct Patch
{
  int halfWidths[RADIUS + 1];
};

__global__ void Moments(const unsigned char* image, const int2* centers, Patch patch, int2* moments)
{
  // Each warp covers one patch, with a lane per column
  const int key = blockIdx.x;
  const int x = static_cast<int>(threadIdx.x) - RADIUS;
  const int2 center = centers[key];
  int horizontal = 0;
  int vertical = 0;
  for (int y = -RADIUS; y <= RADIUS; ++y)
  {
    if (abs(x) <= patch.halfWidths[abs(y)])
    {
      const int intensity = image[center.x + y * center.y + x];
      horizontal += x * intensity;
      vertical += y * intensity;
    }
  }
  for (int step = warpSize / 2; step > 0; step /= 2)
  {
    horizontal += __shfl_down_sync(0xffffffff, horizontal, step);
    vertical += __shfl_down_sync(0xffffffff, vertical, step);
  }
  if (threadIdx.x == 0)
    moments[key] = make_int2(horizontal, vertical);
}

// Reflect without duplicating the edge, as in OpenCV BORDER_REFLECT_101
__device__ int Reflect(int index, int size)
{
  return index < 0 ? -index : (index >= size ? 2 * size - 2 - index : index);
}

template<bool horizontal, typename Input, typename Output>
__global__ void Blur(const Input* input, Output* output, int width, int height)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  // OpenCV's 8-bit Gaussian kernel for size 7 and sigma 2 sums to 256.
  // Preserve the horizontal sum and round only after both passes.
  constexpr int weights[] = {18, 34, 48, 56, 48, 34, 18};
  int sum = 0;
#pragma unroll
  for (int i = -3; i <= 3; ++i)
  {
    const int col = horizontal ? Reflect(x + i, width) : x;
    const int row = horizontal ? y : Reflect(y + i, height);
    sum += weights[i + 3] * input[row * width + col];
  }
  output[y * width + x] = horizontal ? sum : (sum + 32768) >> 16;
}

__device__ unsigned char Read(const unsigned char* image, Sample key, int2 point)
{
  // Match the rotation and nearest-even rounding in computeOrbDescriptor
  const float x = __fmaf_rn(point.x, key.cosine, -__fmul_rn(point.y, key.sine));
  const float y = __fmaf_rn(point.x, key.sine, __fmul_rn(point.y, key.cosine));
  return image[key.center + __float2int_rn(y) * key.stride + __float2int_rn(x)];
}

__global__ void Compare(const unsigned char* image,
                        const Sample* samples,
                        const int2* pattern,
                        unsigned int* output)
{
  // Each block emits one descriptor, packed as eight warp ballots
  const Sample key = samples[blockIdx.x];
  const int bit = threadIdx.x;
  const auto left = Read(image, key, pattern[bit * 2]);
  const auto right = Read(image, key, pattern[bit * 2 + 1]);
  const unsigned int word = __ballot_sync(0xffffffff, left < right);
  if (bit % warpSize == 0)
    output[(blockIdx.x * BITS + bit) / warpSize] = word;
}

// FAST-9 tests a ring of sixteen samples at radius three. A qualifying
// arc includes at least one member of every diametrically opposed pair.
__device__ int Score(const unsigned char* p, int stride, int threshold)
{
  const int center = *p;
  if ((abs(p[-3] - center) <= threshold && abs(p[3] - center) <= threshold) ||
      (abs(p[-3 * stride] - center) <= threshold && abs(p[3 * stride] - center) <= threshold))
    return 0;
  const int ring[] = {3 * stride,  3 * stride + 1,  2 * stride + 2,  stride + 3,
                      3,           3 - stride,      2 - 2 * stride,  1 - 3 * stride,
                      -3 * stride, -3 * stride - 1, -2 * stride - 2, -stride - 3,
                      -3,          stride - 3,      2 * stride - 2,  3 * stride - 1};
  unsigned int light = 0;
  unsigned int dark = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i)
  {
    const int delta = p[ring[i]] - center;
    light |= (delta > threshold) << i;
    dark |= (delta < -threshold) << i;
  }
  // Duplicate the ring to find runs that cross its starting point
  auto runs = [](unsigned int mask)
  {
    mask |= mask << 16;
    unsigned int pairs = mask & (mask >> 1);
    unsigned int fours = pairs & (pairs >> 2);
    return fours & (fours >> 4) & (mask >> 8) & 0xffff;
  };
  unsigned int starts = runs(light) | runs(dark);
  int score = 0;
  while (starts)
  {
    const int start = __ffs(starts) - 1;
    starts &= starts - 1;
    int contrast = 255;
    for (int i = 0; i < 9; ++i)
      contrast = min(contrast, abs(p[ring[(start + i) % 16]] - center));
    score = max(score, contrast - 1);
  }
  return score;
}

struct Cell
{
  int level;
  int x;
  int y;
  int width;
  int height;
  int stride;
  int offset;
};

// With floor(width / 35) cells the widest case is a single 69-pixel cell
constexpr int MAX_SIDE = 70;

__global__ void FindCorners(const unsigned char* image,
                            const Cell* cells,
                            int threshold,
                            int initial,
                            unsigned int* count,
                            unsigned long long* corners)
{
  const Cell cell = cells[blockIdx.x];
  __shared__ unsigned char scores[MAX_SIDE * MAX_SIDE];
  const int area = cell.width * cell.height;
  for (int i = threadIdx.x; i < area; i += blockDim.x)
  {
    const int pixel = cell.offset + i / cell.width * cell.stride + i % cell.width;
    scores[i] = Score(image + pixel, cell.stride, threshold);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < area; i += blockDim.x)
  {
    const int score = scores[i];
    if (!score)
      continue;

    // Strict nonmaximum suppression is local to this cell's valid interior
    const int x = i % cell.width;
    const int y = i / cell.width;
    bool keep = true;
    for (int row = max(0, y - 1); row <= min(cell.height - 1, y + 1); ++row)
    {
      for (int col = max(0, x - 1); col <= min(cell.width - 1, x + 1); ++col)
      {
        const int j = row * cell.width + col;
        if (i != j && scores[j] >= score)
          keep = false;
      }
    }
    if (keep)
    {
      // Sort by cell, strong before weak, then raster position and score
      const unsigned long long index = blockIdx.x;
      corners[atomicAdd(count, 1)] = (index << 32) |
                                     (static_cast<unsigned int>(score < initial) << 24) |
                                     (y << 16) | (x << 8) | score;
    }
  }
}

void Check(cudaError_t status)
{
  if (status != cudaSuccess)
    throw status;
}

template<typename T>
struct Buffer
{
  T* device = nullptr;
  T* host = nullptr;
  size_t capacity = 0;

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { Release(); }

  void Release()
  {
    if (device)
      cudaFree(device);
    if (host)
      cudaFreeHost(host);
    host = nullptr;
    device = nullptr;
    capacity = 0;
  }

  void Reserve(size_t count, bool staging = false)
  {
    if (count <= capacity)
      return;
    Release();
    Check(cudaMalloc(&device, count * sizeof(T)));
    if (staging)
      Check(cudaMallocHost(&host, count * sizeof(T)));
    capacity = count;
  }
};

struct Workspace
{
  cudaStream_t stream = nullptr;
  cudaEvent_t done = nullptr;
  bool disabled = false;
  bool prepared = false;
  std::vector<Level> levels;
  Buffer<Cell> cells;
  Buffer<unsigned int> count;
  Buffer<unsigned long long> corners;
  Buffer<unsigned long long> sorted;
  Buffer<unsigned char> scratch;
  Buffer<unsigned char> image;
  Buffer<unsigned short> temporary;
  Buffer<unsigned char> blurred;
  Buffer<int2> centers;
  Buffer<int2> moments;
  Buffer<int2> pairs;
  Buffer<Sample> samples;
  Buffer<unsigned char> descriptors;

  ~Workspace()
  {
    if (stream)
    {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
    if (done)
      cudaEventDestroy(done);
  }

  void Wait()
  {
    Check(cudaEventRecord(done, stream));
    Check(cudaEventSynchronize(done));
  }

  void Detect(int border,
              int cellSize,
              int initial,
              int minimum,
              std::vector<std::vector<cv::KeyPoint>>& keys)
  {
    // FAST ignores a three-pixel margin within every overlapping cell
    constexpr int radius = 3;
    std::vector<Cell> grid;
    size_t maxCorners = 0;
    for (size_t i = 0; i < levels.size(); ++i)
    {
      const auto& level = levels[i];
      const int width = level.width - 2 * border;
      const int height = level.height - 2 * border;
      const int nx = width / cellSize;
      const int ny = height / cellSize;
      if (!nx || !ny)
        continue;
      const int dx = (width + nx - 1) / nx;
      const int dy = (height + ny - 1) / ny;
      for (int row = 0; row < ny; ++row)
      {
        for (int col = 0; col < nx; ++col)
        {
          const int x = col * dx + radius;
          const int y = row * dy + radius;
          const int widthHere = std::min(dx, width - radius - x);
          const int heightHere = std::min(dy, height - radius - y);
          if (widthHere <= 0 || heightHere <= 0)
            continue;
          const int offset = level.offset + (border + y) * level.width + border + x;
          // At most one strict maximum can occur in any 2x2 tile
          maxCorners += ((widthHere + 1) / 2) * ((heightHere + 1) / 2);
          grid.push_back({static_cast<int>(i), x, y, widthHere, heightHere, level.width, offset});
        }
      }
    }
    if (grid.empty())
      return;
    cells.Reserve(grid.size(), true);
    count.Reserve(1, true);
    corners.Reserve(maxCorners);
    sorted.Reserve(maxCorners, true);
    std::copy(grid.begin(), grid.end(), cells.host);
    Check(cudaMemsetAsync(count.device, 0, sizeof(unsigned int), stream));
    Check(cudaMemcpyAsync(cells.device, cells.host, grid.size() * sizeof(Cell),
                          cudaMemcpyHostToDevice, stream));
    FindCorners<<<grid.size(), 256, 0, stream>>>(image.device, cells.device, minimum, initial,
                                                 count.device, corners.device);
    Check(cudaGetLastError());
    Check(cudaMemcpyAsync(count.host, count.device, sizeof(unsigned int), cudaMemcpyDeviceToHost,
                          stream));
    Wait();
    const unsigned int size = *count.host;
    if (!size)
      return;

    // Restore deterministic cell and raster order before octree selection
    size_t bytes = 0;
    Check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, corners.device, sorted.device, size, 0, 64,
                                         stream));
    // Grow the sorting workspace in 64 KiB steps as corner counts vary
    scratch.Reserve((bytes + 65535) & ~size_t{65535});
    Check(cub::DeviceRadixSort::SortKeys(scratch.device, bytes, corners.device, sorted.device, size,
                                         0, 64, stream));
    Check(cudaMemcpyAsync(sorted.host, sorted.device, size * sizeof(*sorted.host),
                          cudaMemcpyDeviceToHost, stream));
    Wait();

    // A cell with any strong corner never needs the lower threshold
    int strongCell = -1;
    for (unsigned int i = 0; i < size; ++i)
    {
      const auto hit = sorted.host[i];
      const int cell = hit >> 32;
      if (!(hit & (1 << 24)))
        strongCell = cell;
      else if (strongCell == cell)
        continue;
      const auto& c = grid[cell];
      keys[c.level].emplace_back(c.x + ((hit >> 8) & 255), c.y + ((hit >> 16) & 255), 7.f, -1.f,
                                 hit & 255);
    }
  }

  void Disable(cudaError_t error)
  {
    disabled = true;
    if (stream)
      cudaStreamSynchronize(stream);
    cudaGetLastError();
    std::fprintf(stderr, "ORB CUDA failed (%s), using CPU feature extraction\n",
                 cudaGetErrorString(error));
  }
};

// Monocular tracking reuses a thread. Stereo workers must never share buffers.
thread_local Workspace workspace;

// Allocate keypoint storage in chunks to absorb small frame-to-frame changes
size_t FeatureCapacity(size_t count)
{
  return (count + 1023) & ~size_t{1023};
}
} // namespace

bool Prepare(const std::vector<cv::Mat>& pyramid,
             int border,
             int cellSize,
             int initial,
             int minimum,
             std::vector<std::vector<cv::KeyPoint>>& keys)
{
  auto& w = workspace;
  w.prepared = false;
  if (w.disabled || cellSize <= 0 || cellSize > MAX_SIDE / 2 || minimum > initial || minimum < 0 ||
      initial > 255)
    return false;
  try
  {
    if (!w.stream)
    {
      Check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
      Check(cudaEventCreateWithFlags(&w.done, cudaEventBlockingSync | cudaEventDisableTiming));
      w.pairs.Reserve(2 * BITS, true);
    }
    else
      Check(cudaStreamSynchronize(w.stream));

    size_t pixels = 0;
    w.levels.clear();
    for (const auto& mat : pyramid)
    {
      w.levels.push_back({pixels, mat.cols, mat.rows});
      pixels += mat.total();
    }
    w.image.Reserve(pixels, true);
    w.temporary.Reserve(pixels);
    w.blurred.Reserve(pixels);

    // Copy only active pixels from padded ROIs into a single pinned upload
    for (size_t i = 0; i < pyramid.size(); ++i)
    {
      const auto& mat = pyramid[i];
      mat.copyTo(cv::Mat(mat.rows, mat.cols, CV_8U, w.image.host + w.levels[i].offset));
    }
    Check(cudaMemcpyAsync(w.image.device, w.image.host, pixels, cudaMemcpyHostToDevice, w.stream));
    w.Detect(border, cellSize, initial, minimum, keys);
    for (const auto& level : w.levels)
    {
      const dim3 block(32, 8);
      const dim3 grid((level.width + block.x - 1) / block.x,
                      (level.height + block.y - 1) / block.y);
      auto* src = w.image.device + level.offset;
      auto* tmp = w.temporary.device + level.offset;
      Blur<true><<<grid, block, 0, w.stream>>>(src, tmp, level.width, level.height);
      Blur<false><<<grid, block, 0, w.stream>>>(tmp, w.blurred.device + level.offset, level.width,
                                                level.height);
    }
    Check(cudaGetLastError());
    w.prepared = true;
    return true;
  }
  catch (cudaError_t error)
  {
    w.Disable(error);
    return false;
  }
}

bool Orient(std::vector<std::vector<cv::KeyPoint>>& keys, const std::vector<int>& halfWidths)
{
  auto& w = workspace;
  size_t count = 0;
  for (const auto& level : keys)
    count += level.size();
  if (count == 0)
    return true;
  if (halfWidths.size() != RADIUS + 1)
  {
    w.prepared = false;
    return false;
  }
  try
  {
    Patch patch;
    std::copy(halfWidths.begin(), halfWidths.end(), patch.halfWidths);
    w.centers.Reserve(FeatureCapacity(count), true);
    w.moments.Reserve(FeatureCapacity(count), true);
    auto* center = w.centers.host;
    for (size_t i = 0; i < keys.size(); ++i)
    {
      const auto& level = w.levels[i];
      for (const auto& key : keys[i])
      {
        const int pixel = level.offset + cvRound(key.pt.y) * level.width + cvRound(key.pt.x);
        *center++ = make_int2(pixel, level.width);
      }
    }
    const size_t bytes = count * sizeof(int2);
    Check(
        cudaMemcpyAsync(w.centers.device, w.centers.host, bytes, cudaMemcpyHostToDevice, w.stream));
    Moments<<<count, 32, 0, w.stream>>>(w.image.device, w.centers.device, patch, w.moments.device);
    Check(cudaGetLastError());
    Check(
        cudaMemcpyAsync(w.moments.host, w.moments.device, bytes, cudaMemcpyDeviceToHost, w.stream));
    w.Wait();

    // Keep OpenCV's angle approximation to preserve rotated sampling locations
    const auto* moment = w.moments.host;
    for (auto& level : keys)
    {
      for (auto& key : level)
      {
        key.angle = cv::fastAtan2(moment->y, moment->x);
        ++moment;
      }
    }
    return true;
  }
  catch (cudaError_t error)
  {
    w.Disable(error);
    return false;
  }
}

cv::Mat Describe(const std::vector<std::vector<cv::KeyPoint>>& keys,
                 const std::vector<cv::Point>& pattern,
                 int count)
{
  if (count == 0 || !workspace.prepared || workspace.disabled || pattern.size() != 2 * BITS)
    return {};
  auto& w = workspace;
  try
  {
    const size_t capacity = FeatureCapacity(count);
    w.samples.Reserve(capacity, true);
    w.descriptors.Reserve(capacity * BYTES, true);
    for (int i = 0; i < 2 * BITS; ++i)
      w.pairs.host[i] = make_int2(pattern[i].x, pattern[i].y);

    Sample* sample = w.samples.host;
    for (size_t i = 0; i < keys.size(); ++i)
    {
      const auto& level = w.levels[i];
      for (const auto& key : keys[i])
      {
        const float angle = key.angle * static_cast<float>(CV_PI / 180);
        const int center = level.offset + cvRound(key.pt.y) * level.width + cvRound(key.pt.x);
        *sample++ = {center, level.width, std::cos(angle), std::sin(angle)};
      }
    }
    Check(cudaMemcpyAsync(w.pairs.device, w.pairs.host, 2 * BITS * sizeof(int2),
                          cudaMemcpyHostToDevice, w.stream));
    Check(cudaMemcpyAsync(w.samples.device, w.samples.host, count * sizeof(Sample),
                          cudaMemcpyHostToDevice, w.stream));
    Compare<<<count, BITS, 0, w.stream>>>(w.blurred.device, w.samples.device, w.pairs.device,
                                          reinterpret_cast<unsigned int*>(w.descriptors.device));
    Check(cudaGetLastError());
    Check(cudaMemcpyAsync(w.descriptors.host, w.descriptors.device, count * BYTES,
                          cudaMemcpyDeviceToHost, w.stream));
    w.Wait();
    static std::once_flag logged;
    std::call_once(
        logged,
        [count]()
        {
          std::fprintf(stderr,
                       "ORB CUDA completed FAST, patch moments, Gaussian blur and %d descriptors\n",
                       count);
        });
    return cv::Mat(count, BYTES, CV_8U, w.descriptors.host);
  }
  catch (cudaError_t error)
  {
    w.Disable(error);
    return {};
  }
}
} // namespace ORB_SLAM3::CudaOrb
