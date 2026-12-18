// Copyright (C) 2026 Garrett Brown
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace ORB_SLAM3::CudaOrb
{
// Return FAST candidates and begin filtering this grayscale pyramid
bool Prepare(const std::vector<cv::Mat>& pyramid,
             int border,
             int cellSize,
             int initial,
             int minimum,
             std::vector<std::vector<cv::KeyPoint>>& keys);

// Compute circular patch moments and update the selected keypoint angles
bool Orient(std::vector<std::vector<cv::KeyPoint>>& keys, const std::vector<int>& halfWidths);

// Complete a prepared frame. Rows follow pyramid and keypoint order.
// The view lasts until the next frame on this thread. Empty means use CPU.
cv::Mat Describe(const std::vector<std::vector<cv::KeyPoint>>& keys,
                 const std::vector<cv::Point>& pattern,
                 int count);
} // namespace ORB_SLAM3::CudaOrb
