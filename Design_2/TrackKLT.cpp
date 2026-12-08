/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "TrackKLT.h"

#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdint.h>
#include <string.h>
#include <mutex>
#include <algorithm>

#include "Grider_FAST.h"
#include "Grider_GRID.h"
#include "cam/CamBase.h"
#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "utils/opencv_lambda_body.h"
#include "utils/print.h"

using namespace ov_core;

// =========================================================================
// Encapsulated FPGA Hardware State (Internal to TrackKLT.cpp)
// =========================================================================
namespace {
static bool g_fpga_ready = false;
static int g_mem_fd = -1;
static int g_udma_fd = -1;
static int g_sync_dev = -1;
static int g_sync_cpu = -1;
static uint8_t *g_shared_mem = nullptr;
static volatile uint32_t *g_axi = nullptr;
static uint64_t g_phys_in = 0;
static std::mutex g_fpga_mutex;

static constexpr int FPGA_W = 480;
static constexpr int FPGA_H = 320;
static constexpr size_t FPGA_FRAME_BYTES = FPGA_W * FPGA_H;
static constexpr size_t FPGA_TOTAL_BYTES = FPGA_FRAME_BYTES * 2;
static constexpr int FPGA_THRESH = 900; // Calibrated HCD threshold
static constexpr int FPGA_K = 2621;      // k = 0.04 in Q0.16 format
} // namespace

TrackKLT::TrackKLT(std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras, int numfeats, int numaruco, bool stereo,
                   HistogramMethod histmethod, int fast_threshold, int gridx, int gridy, int minpxdist)
    : TrackBase(cameras, numfeats, numaruco, stereo, histmethod), threshold(fast_threshold), grid_x(gridx), grid_y(gridy),
      min_px_dist(minpxdist) {
  init_fpga();
}

TrackKLT::~TrackKLT() {
  close_fpga();
}

void TrackKLT::init_fpga() {
  std::lock_guard<std::mutex> lock(g_fpga_mutex);
  if (g_fpga_ready) return;

  // 1. Read physical address dynamically from udmabuf0 sysfs
  FILE *f_addr = fopen("/sys/class/u-dma-buf/udmabuf0/phys_addr", "r");
  if (!f_addr || fscanf(f_addr, "%lx", &g_phys_in) != 1) {
    PRINT_WARNING(YELLOW "[OpenVINS-FPGA] Cannot read udmabuf0 phys_addr. CPU fallback active.\n" RESET);
    if (f_addr) fclose(f_addr);
    return;
  }
  fclose(f_addr);

  // 2. Configure u-dma-buf cache sync parameters (CRITICAL: prevents syncing 0 bytes)
  FILE *f_sz = fopen("/sys/class/u-dma-buf/udmabuf0/sync_size", "w");
  if (f_sz) { fprintf(f_sz, "%zu\n", FPGA_TOTAL_BYTES); fclose(f_sz); }
  FILE *f_dir = fopen("/sys/class/u-dma-buf/udmabuf0/sync_direction", "w");
  if (f_dir) { fprintf(f_dir, "3\n"); fclose(f_dir); } // 3 = DMA_BIDIRECTIONAL
  FILE *f_off = fopen("/sys/class/u-dma-buf/udmabuf0/sync_offset", "w");
  if (f_off) { fprintf(f_off, "0\n"); fclose(f_off); }

  // 3. Open udmabuf0 for DMA memory
  g_udma_fd = open("/dev/udmabuf0", O_RDWR);
  if (g_udma_fd < 0) {
    PRINT_WARNING(YELLOW "[OpenVINS-FPGA] Failed to open /dev/udmabuf0. CPU fallback active.\n" RESET);
    return;
  }
  g_shared_mem = (uint8_t *)mmap(NULL, FPGA_TOTAL_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, g_udma_fd, 0);
  if (g_shared_mem == MAP_FAILED) {
    close(g_udma_fd); g_udma_fd = -1; g_shared_mem = nullptr;
    return;
  }

  // 4. Open /dev/mem for AXI control registers
  g_mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (g_mem_fd < 0) {
    PRINT_WARNING(YELLOW "[OpenVINS-FPGA] Failed to open /dev/mem (run with sudo). CPU fallback active.\n" RESET);
    munmap(g_shared_mem, FPGA_TOTAL_BYTES); g_shared_mem = nullptr;
    close(g_udma_fd); g_udma_fd = -1;
    return;
  }
  g_axi = (volatile uint32_t *)mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, g_mem_fd, 0xB0000000);
  if (g_axi == MAP_FAILED) {
    close(g_mem_fd); g_mem_fd = -1; g_axi = nullptr;
    munmap(g_shared_mem, FPGA_TOTAL_BYTES); g_shared_mem = nullptr;
    close(g_udma_fd); g_udma_fd = -1;
    return;
  }

  g_sync_dev = open("/sys/class/u-dma-buf/udmabuf0/sync_for_device", O_WRONLY);
  g_sync_cpu = open("/sys/class/u-dma-buf/udmabuf0/sync_for_cpu", O_WRONLY);

  // 5. Initial AXI Configuration
  uint64_t phys_out = g_phys_in + FPGA_FRAME_BYTES;
  g_axi[0x10 / 4] = (uint32_t)(g_phys_in & 0xFFFFFFFF);
  g_axi[0x14 / 4] = (uint32_t)((g_phys_in >> 32) & 0xFFFFFFFF);
  g_axi[0x1C / 4] = (uint32_t)(phys_out & 0xFFFFFFFF);
  g_axi[0x20 / 4] = (uint32_t)((phys_out >> 32) & 0xFFFFFFFF);
  g_axi[0x28 / 4] = FPGA_H;
  g_axi[0x30 / 4] = FPGA_W;
  g_axi[0x38 / 4] = FPGA_THRESH;
  g_axi[0x40 / 4] = FPGA_K;

  g_fpga_ready = true;
  PRINT_INFO(GREEN "[OpenVINS-FPGA] Harris Corner Detector Accelerator ready at 0xB0000000!\n" RESET);
}

void TrackKLT::close_fpga() {
  std::lock_guard<std::mutex> lock(g_fpga_mutex);
  if (g_sync_dev >= 0) { close(g_sync_dev); g_sync_dev = -1; }
  if (g_sync_cpu >= 0) { close(g_sync_cpu); g_sync_cpu = -1; }
  if (g_axi && g_axi != MAP_FAILED) { munmap((void *)g_axi, 0x10000); g_axi = nullptr; }
  if (g_mem_fd >= 0) { close(g_mem_fd); g_mem_fd = -1; }
  if (g_shared_mem && g_shared_mem != MAP_FAILED) { munmap(g_shared_mem, FPGA_TOTAL_BYTES); g_shared_mem = nullptr; }
  if (g_udma_fd >= 0) { close(g_udma_fd); g_udma_fd = -1; }
  g_fpga_ready = false;
}

void TrackKLT::detect_fpga(const cv::Mat &img, std::vector<cv::KeyPoint> &pts_ext) {
  pts_ext.clear();
  if (!g_fpga_ready || img.empty()) return;

  std::lock_guard<std::mutex> lock(g_fpga_mutex);

  // 1. Convert to grayscale and resize to FPGA resolution (480x320)
  cv::Mat gray;
  if (img.channels() == 3) {
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = img;
  }

  cv::Mat img_fpga;
  if (gray.cols != FPGA_W || gray.rows != FPGA_H) {
    cv::resize(gray, img_fpga, cv::Size(FPGA_W, FPGA_H));
  } else {
    img_fpga = gray;
  }

  if (!img_fpga.isContinuous()) {
    img_fpga = img_fpga.clone();
  }

  // 2. Transfer frame into DMA buffer and clear output memory
  memcpy(g_shared_mem, img_fpga.data, FPGA_FRAME_BYTES);
  memset(g_shared_mem + FPGA_FRAME_BYTES, 0, FPGA_FRAME_BYTES);

  // 3. Flush CPU cache to DDR for FPGA
  if (g_sync_dev >= 0) {
    lseek(g_sync_dev, 0, SEEK_SET);
    ssize_t s = write(g_sync_dev, "1", 1);
    (void)s;
  }

  // 4. Assert physical parameters
  uint64_t phys_out = g_phys_in + FPGA_FRAME_BYTES;
  g_axi[0x10 / 4] = (uint32_t)(g_phys_in & 0xFFFFFFFF);
  g_axi[0x14 / 4] = (uint32_t)((g_phys_in >> 32) & 0xFFFFFFFF);
  g_axi[0x1C / 4] = (uint32_t)(phys_out & 0xFFFFFFFF);
  g_axi[0x20 / 4] = (uint32_t)((phys_out >> 32) & 0xFFFFFFFF);
  g_axi[0x28 / 4] = FPGA_H;
  g_axi[0x30 / 4] = FPGA_W;
  g_axi[0x38 / 4] = FPGA_THRESH;
  g_axi[0x40 / 4] = FPGA_K;

  // 5. Trigger hardware execution
  auto t_hw_start = std::chrono::high_resolution_clock::now();
  g_axi[0x00 / 4] = 0x01; // AP_START

  // 100 MHz PL clock takes ~21 ms for 2,094,983 cycles; allow 40 ms headroom
  bool hw_success = false;
  while (true) {
    if (g_axi[0x00 / 4] & 0x02) { // ap_done is high
      hw_success = true;
      break;
    }
    auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - t_hw_start).count();
    if (elapsed_us > 40000) { // 40 ms timeout
      break;
    }
    asm volatile("yield"); // Non-blocking CPU pipeline hint (no context switch)
  }
  g_axi[0x00 / 4] = 0x00;

  if (!hw_success) {
    PRINT_ERROR(RED "[OpenVINS-FPGA] Timeout (>40ms)! AXI status: 0x%X\n" RESET, g_axi[0x00 / 4]);
    return; // Fallback to CPU FAST cleanly without stalling
  }

  auto t_hw_end = std::chrono::high_resolution_clock::now();
  double hw_latency_ms = std::chrono::duration<double, std::milli>(t_hw_end - t_hw_start).count();

  // 6. Invalidate CPU cache to read FPGA results from DDR
  if (g_sync_cpu >= 0) {
    lseek(g_sync_cpu, 0, SEEK_SET);
    ssize_t s = write(g_sync_cpu, "1", 1);
    (void)s;
  }

  // 7. Centroid extraction via connected components across the FULL frame
  cv::Mat mask_fpga(FPGA_H, FPGA_W, CV_8UC1, g_shared_mem + FPGA_FRAME_BYTES);
  cv::Mat binary_mask = (mask_fpga > 0);
  cv::Mat labels, stats, centroids;
  int n_labels = cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids, 8);

  float scale_u = static_cast<float>(gray.cols) / static_cast<float>(FPGA_W);
  float scale_v = static_cast<float>(gray.rows) / static_cast<float>(FPGA_H);

  std::vector<cv::KeyPoint> candidates;
  candidates.reserve(n_labels);
  for (int i = 1; i < n_labels; i++) {
    float cx = static_cast<float>(centroids.at<double>(i, 0)) * scale_u;
    float cy = static_cast<float>(centroids.at<double>(i, 1)) * scale_v;
    if (cx < 10.0f || cx >= gray.cols - 10.0f || cy < 10.0f || cy >= gray.rows - 10.0f) {
      continue;
    }
    int area = stats.at<int>(i, cv::CC_STAT_AREA);
    candidates.emplace_back(cx, cy, 1.0f, -1.0f, static_cast<float>(area));
  }

  // Keep up to 800 strongest corners distributed across the whole image
  if (candidates.size() > 800) {
    std::nth_element(candidates.begin(), candidates.begin() + 800, candidates.end(),
                     [](const cv::KeyPoint &a, const cv::KeyPoint &b) { return a.response > b.response; });
    candidates.resize(800);
  }
  pts_ext = std::move(candidates);

  // Refine quantized 480x320 centroids to sub-pixel accuracy on native 752x480 image
  if (!pts_ext.empty()) {
    std::vector<cv::Point2f> pts_2f;
    cv::KeyPoint::convert(pts_ext, pts_2f);
    cv::cornerSubPix(gray, pts_2f, cv::Size(5, 5), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 10, 0.01));
    for (size_t k = 0; k < pts_ext.size(); k++) {
      pts_ext[k].pt = pts_2f[k];
    }
  }

  // 8. Console log confirmation
  printf(GREEN "[OpenVINS-FPGA] Frame processed on FPGA! Extracted %zu corners in %.2f ms\n" RESET,
         pts_ext.size(), hw_latency_ms);
  fflush(stdout);
}

void TrackKLT::feed_new_camera(const CameraData &message) {
  if (message.sensor_ids.empty() || message.sensor_ids.size() != message.images.size() || message.images.size() != message.masks.size()) {
    PRINT_ERROR(RED "[ERROR]: MESSAGE DATA SIZES DO NOT MATCH OR EMPTY!!!\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  rT1 = boost::posix_time::microsec_clock::local_time();
  size_t num_images = message.images.size();
  for (size_t msg_id = 0; msg_id < num_images; msg_id++) {
    size_t cam_id = message.sensor_ids.at(msg_id);
    std::lock_guard<std::mutex> lck(mtx_feeds.at(cam_id));

    cv::Mat img;
    if (histogram_method == HistogramMethod::HISTOGRAM) {
      cv::equalizeHist(message.images.at(msg_id), img);
    } else if (histogram_method == HistogramMethod::CLAHE) {
      double eq_clip_limit = 10.0;
      cv::Size eq_win_size = cv::Size(8, 8);
      cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(eq_clip_limit, eq_win_size);
      clahe->apply(message.images.at(msg_id), img);
    } else {
      img = message.images.at(msg_id);
    }

    std::vector<cv::Mat> imgpyr;
    cv::buildOpticalFlowPyramid(img, imgpyr, win_size, pyr_levels);

    img_curr[cam_id] = img;
    img_pyramid_curr[cam_id] = imgpyr;
  }

  if (num_images == 1) {
    feed_monocular(message, 0);
  } else if (num_images == 2 && use_stereo) {
    feed_stereo(message, 0, 1);
  } else if (!use_stereo) {
    parallel_for_(cv::Range(0, (int)num_images), LambdaBody([&](const cv::Range &range) {
      for (int i = range.start; i < range.end; i++) {
        feed_monocular(message, i);
      }
    }));
  } else {
    PRINT_ERROR(RED "[ERROR]: invalid number of images passed %zu\n", num_images);
    std::exit(EXIT_FAILURE);
