// SPDX-License-Identifier: GPL-2.0-or-later
// NVIDIA DLSS Frame Generation (DLSS-G) and Reflex via NVIDIA Streamline (renderer v2).
// Dynamically loads sl.interposer.dll when present and enabled; completely inactive otherwise.
#pragma once

#include <array>
#include <cstdint>
#include "common/types.h"
#include "iss_temporal_math.h"
#include "video_core/renderer_vulkan/vk_common.h"

typedef struct VmaAllocator_T* VmaAllocator;

namespace Vulkan::DlssFg {

struct MarkerCaptureInfo {
    vk::Image depth_image{};
    vk::Format depth_format{vk::Format::eUndefined};
    vk::Image motion_image{};
    vk::Image hudless_image{};
    u32 render_width = 0;
    u32 render_height = 0;
    u32 output_width = 0;
    u32 output_height = 0;
    u32 frame_id = 0;
    bool depth_inverted = false;
    bool reset = false;
    float jitter[2] = {};
    float near_z = 0.1f;
    float far_z = 1.0e7f;
    float fov_y = 1.0f;
    IssTemporal::Mat4 reproject{};
};

/// Called in CreateInstance (windowed instance only) before vkCreateInstance.
/// If DLSS-G is enabled and sl.interposer.dll loads + initializes, returns its vkGetInstanceProcAddr.
PFN_vkGetInstanceProcAddr InitBeforeInstance();

/// True if sl.interposer.dll is loaded and slInit succeeded for this process.
bool Loaded();

/// True if DLSS-G is supported and ready to generate frames on the current device.
bool Usable();

/// True if DLSS-G was active on the most recent presented frame.
bool ActiveNow();

/// Called after Vulkan device creation and VMA allocator initialization.
void OnDeviceCreated(vk::Instance instance, vk::PhysicalDevice physical, vk::Device device,
                     VmaAllocator allocator);

/// Called after swapchain creation/recreation to size internal per-frame slots.
void OnSwapchainReady(u32 image_count);

/// Called before VMA allocator / device / instance destruction.
void ReleaseSwapchainSlots();
void Shutdown();

/// Called inside IssTemporal::Upscaler::Impl::Resolve on draw_scheduler's command buffer.
/// Copies depth (General), motion (General), and hudless output (TransferSrcOptimal) into the
/// pending capture slot and transitions depth back to General.
void CaptureOnMarker(vk::CommandBuffer cmdbuf, const MarkerCaptureInfo& info);

/// Called in Presenter::PrepareFrame on draw_scheduler after GetRenderFrame() returned `frame_id`.
/// Acquires a FrameToken, runs Reflex sleep + simulation/render markers, binds the latest marker
/// capture (if any and not splash) to `frame_id`, and sets Streamline common constants.
void BeginFrame(u32 frame_id, bool is_splash, void*& out_token, bool& out_fg_valid);

/// Called in Presenter::PrepareFrame right after draw_scheduler.Flush().
void AfterRenderSubmit(void* token);

/// Called in Presenter::Present on present_scheduler's command buffer before flush/present.
void BeforePresent(vk::CommandBuffer cmdbuf, u32 frame_id, void*& io_token, bool fg_valid,
                   bool is_reusing_frame, bool is_game_frame, vk::Extent2D sc_extent,
                   vk::Format sc_format, s32 dst_x, s32 dst_y, s32 dst_w, s32 dst_h,
                   vk::Image post_image = {}, u32 post_width = 0, u32 post_height = 0,
                   bool is_hdr = false);

/// Wrap swapchain.Present() with Reflex present markers using the frame's token.
void MarkPresentStart(void* token);
void MarkPresentEnd(void* token);

} // namespace Vulkan::DlssFg
