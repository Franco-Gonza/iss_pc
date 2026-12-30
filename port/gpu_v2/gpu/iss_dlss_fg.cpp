// SPDX-License-Identifier: GPL-2.0-or-later
#include "iss_dlss_fg.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common/logging/log.h"
#include "src/iss_temporal.h"
#include "tlg_settings.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vk_mem_alloc.h>

#include <sl.h>
#include <sl_consts.h>
#include <sl_core_api.h>
#include <sl_dlss_g.h>
#include <sl_pcl.h>
#include <sl_reflex.h>
#endif

namespace Vulkan::DlssFg {

#ifdef _WIN32

namespace {

constexpr wchar_t InterposerName[] = L"sl.interposer.dll";
constexpr uint32_t kViewportId = 0;

struct SlotImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    u32 width = 0;
    u32 height = 0;
    vk::Format format = vk::Format::eUndefined;
};

struct FgSlot {
    bool valid = false;
    MarkerCaptureInfo meta{};
    IssTemporal::Mat4 view_proj{};
    IssTemporal::Mat4 proj{};
    float aspect = 16.0f / 9.0f;
    bool have_camera = false;

    SlotImage depth{};
    SlotImage motion{};
    SlotImage hudless{};
    SlotImage hudless_sc{};
};

struct State {
    std::mutex mutex;
    bool init_attempted = false;
    bool loaded = false;
    bool usable = false;
    bool active_now = false;
    bool reflex_configured = false;

    HMODULE module = nullptr;
    PFN_vkGetInstanceProcAddr vk_get_instance_proc_addr = nullptr;

    PFun_slInit* slInit = nullptr;
    PFun_slShutdown* slShutdown = nullptr;
    PFun_slIsFeatureSupported* slIsFeatureSupported = nullptr;
    PFun_slGetFeatureRequirements* slGetFeatureRequirements = nullptr;
    PFun_slGetFeatureFunction* slGetFeatureFunction = nullptr;
    PFun_slGetNewFrameToken* slGetNewFrameToken = nullptr;
    PFun_slSetConstants* slSetConstants = nullptr;
    PFun_slSetTagForFrame* slSetTagForFrame = nullptr;

    PFun_slDLSSGSetOptions* slDLSSGSetOptions = nullptr;
    PFun_slDLSSGGetState* slDLSSGGetState = nullptr;
    PFun_slReflexSetOptions* slReflexSetOptions = nullptr;
    PFun_slReflexSleep* slReflexSleep = nullptr;
    PFun_slPCLSetMarker* slPCLSetMarker = nullptr;

    vk::Instance vk_instance{};
    vk::PhysicalDevice vk_physical{};
    vk::Device vk_device{};
    VmaAllocator allocator = nullptr;

    std::wstring plugin_dir;
    std::wstring exe_dir;
    std::wstring log_dir;

    std::vector<FgSlot> pool;
    std::vector<int> frame_slot_idx;
    int pending_idx = -1;
    size_t pool_cursor = 0;
    bool need_fg_reset = true;
    std::string problem;
};

State& GetState() {
    static State state;
    return state;
}

std::filesystem::path ExecutableDirectory() {
    std::wstring path(MAX_PATH, L'\0');
    path.resize(GetModuleFileNameW(nullptr, path.data(), DWORD(path.size())));
    return std::filesystem::path{path}.parent_path();
}

std::vector<std::filesystem::path> SearchFolders() {
    std::vector<std::filesystem::path> folders;
    if (const std::string& chosen = TlgSettings::Get().dlss_dll_dir; !chosen.empty()) {
        folders.emplace_back(std::filesystem::u8path(chosen));
    }
    if (const char* user = std::getenv("TLG_GPU_USER_DIR"); user && user[0]) {
        folders.emplace_back(std::filesystem::path{user} / "dlss");
    }
    folders.push_back(ExecutableDirectory());
    return folders;
}

std::filesystem::path FindInterposer() {
    for (const auto& folder : SearchFolders()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(folder / InterposerName, ec)) {
            return folder / InterposerName;
        }
    }
    return {};
}

void SlLogCallback(sl::LogType type, const char* msg) {
    if (!msg) {
        return;
    }
    switch (type) {
    case sl::LogType::eError:
        LOG_ERROR(Render_Vulkan, "Streamline: {}", msg);
        break;
    case sl::LogType::eWarn:
        LOG_WARNING(Render_Vulkan, "Streamline: {}", msg);
        break;
    default:
        LOG_INFO(Render_Vulkan, "Streamline: {}", msg);
        break;
    }
}

void SetProblem(State& s, const char* msg) {
    s.problem = msg ? msg : "";
    static std::string kept;
    kept = s.problem;
    TlgSettings::Get().dlss_fg_supported = false;
    TlgSettings::Get().dlss_fg_problem = kept.empty() ? nullptr : kept.c_str();
}

void DestroySlotImage(State& s, SlotImage& img) {
    if (img.view && s.vk_device) {
        s.vk_device.destroyImageView(vk::ImageView{img.view});
        img.view = VK_NULL_HANDLE;
    }
    if (img.image && s.allocator) {
        vmaDestroyImage(s.allocator, img.image, img.allocation);
        img.image = VK_NULL_HANDLE;
        img.allocation = VK_NULL_HANDLE;
    }
    img.width = 0;
    img.height = 0;
    img.format = vk::Format::eUndefined;
}

void DestroySlot(State& s, FgSlot& slot) {
    DestroySlotImage(s, slot.depth);
    DestroySlotImage(s, slot.motion);
    DestroySlotImage(s, slot.hudless);
    DestroySlotImage(s, slot.hudless_sc);
    slot.valid = false;
}

bool HasStencilAspect(vk::Format format) {
    return format == vk::Format::eD32SfloatS8Uint || format == vk::Format::eD24UnormS8Uint ||
           format == vk::Format::eD16UnormS8Uint;
}

bool EnsureSlotImage(State& s, SlotImage& img, u32 width, u32 height, vk::Format format,
                     vk::ImageUsageFlags usage, vk::ImageAspectFlags view_aspect,
                     bool mutable_format = false) {
    if (img.image && img.width == width && img.height == height && img.format == format) {
        return true;
    }
    DestroySlotImage(s, img);
    if (!s.allocator || !s.vk_device || width == 0 || height == 0 ||
        format == vk::Format::eUndefined) {
        return false;
    }
    const vk::ImageCreateInfo ci{
        .flags = mutable_format ? vk::ImageCreateFlagBits::eMutableFormat
                                : vk::ImageCreateFlags{},
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = usage,
        .initialLayout = vk::ImageLayout::eUndefined,
    };
    const VmaAllocationCreateInfo ai{
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    const VkImageCreateInfo raw_ci = static_cast<VkImageCreateInfo>(ci);
    VkImage raw_img = VK_NULL_HANDLE;
    if (vmaCreateImage(s.allocator, &raw_ci, &ai, &raw_img, &img.allocation, nullptr) !=
        VK_SUCCESS) {
        return false;
    }
    img.image = raw_img;
    const vk::ImageViewCreateInfo vci{
        .image = vk::Image{raw_img},
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {view_aspect, 0, 1, 0, 1},
    };
    auto [vres, view] = s.vk_device.createImageView(vci);
    if (vres != vk::Result::eSuccess) {
        DestroySlotImage(s, img);
        return false;
    }
    img.view = static_cast<VkImageView>(view);
    img.width = width;
    img.height = height;
    img.format = format;
    return true;
}

void RecordBarrier(vk::CommandBuffer cmd, vk::Image image, vk::ImageAspectFlags aspect,
                   vk::ImageLayout old_layout, vk::PipelineStageFlags2 src_stage,
                   vk::AccessFlags2 src_access, vk::ImageLayout new_layout,
                   vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access) {
    const vk::ImageMemoryBarrier2 b{
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .image = image,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    cmd.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b});
}

void CopyMat4(sl::float4x4& dst, const IssTemporal::Mat4& src) {
    std::memcpy(&dst[0].x, src.data(), sizeof(float) * 16);
}

void FillCameraConstants(sl::Constants& c, const FgSlot& slot) {
    const u32 rw = slot.meta.render_width;
    const u32 rh = slot.meta.render_height;
    c.jitterOffset = {slot.meta.jitter[0], slot.meta.jitter[1]};
    c.mvecScale = {rw ? 1.0f / static_cast<float>(rw) : 1.0f,
                   rh ? 1.0f / static_cast<float>(rh) : 1.0f};
    c.cameraNear = slot.meta.near_z > 0.0f ? slot.meta.near_z : 0.1f;
    c.cameraFar = slot.meta.far_z > c.cameraNear ? slot.meta.far_z : 1.0e5f;
    c.cameraFOV = slot.meta.fov_y > 0.0f ? slot.meta.fov_y : 1.0f;
    c.cameraAspectRatio =
        slot.aspect > 0.01f ? slot.aspect
                            : (rh ? static_cast<float>(rw) / static_cast<float>(rh) : 16.0f / 9.0f);
    c.depthInverted = slot.meta.depth_inverted ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.reset = slot.meta.reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;

    CopyMat4(c.clipToPrevClip, slot.meta.reproject);
    std::array<double, 16> repr_d{}, inv_repr_d{};
    for (int i = 0; i < 16; ++i) {
        repr_d[i] = slot.meta.reproject[i];
    }
    if (IssTemporal::Invert(repr_d, inv_repr_d)) {
        IssTemporal::Mat4 inv_repr_f{};
        for (int i = 0; i < 16; ++i) {
            inv_repr_f[i] = static_cast<float>(inv_repr_d[i]);
        }
        CopyMat4(c.prevClipToClip, inv_repr_f);
    }

    bool camera_basis_ok = false;
    if (slot.have_camera) {
        std::array<double, 16> proj_d{}, inv_proj_d{};
        for (int i = 0; i < 16; ++i) {
            proj_d[i] = slot.proj[i];
        }
        if (IssTemporal::Invert(proj_d, inv_proj_d)) {
            CopyMat4(c.cameraViewToClip, slot.proj);
            IssTemporal::Mat4 inv_proj_f{};
            for (int i = 0; i < 16; ++i) {
                inv_proj_f[i] = static_cast<float>(inv_proj_d[i]);
            }
            CopyMat4(c.clipToCameraView, inv_proj_f);

            // view = inv(proj) * view_proj (column-vector convention: m[col*4 + row])
            double view[16]{};
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    double sum = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        sum += inv_proj_d[k * 4 + row] * static_cast<double>(slot.view_proj[col * 4 + k]);
                    }
                    view[col * 4 + row] = sum;
                }
            }
            // Orthonormalize camera basis from world-to-view upper 3x3.
            auto normalize3 = [](double& x, double& y, double& z) -> bool {
                const double len = std::sqrt(x * x + y * y + z * z);
                if (!(len > 1e-6)) {
                    return false;
                }
                x /= len;
                y /= len;
                z /= len;
                return true;
            };
            double rx = view[0 * 4 + 0], ry = view[1 * 4 + 0], rz = view[2 * 4 + 0];
            double ux = view[0 * 4 + 1], uy = view[1 * 4 + 1], uz = view[2 * 4 + 1];
            double fx = -view[0 * 4 + 2], fy = -view[1 * 4 + 2], fz = -view[2 * 4 + 2];
            if (normalize3(rx, ry, rz) && normalize3(fx, fy, fz)) {
                // Re-orthogonalize up = forward x right (or keep view row1 orthogonal to r, f).
                const double dot_rf = rx * fx + ry * fy + rz * fz;
                fx -= dot_rf * rx;
                fy -= dot_rf * ry;
                fz -= dot_rf * rz;
                if (normalize3(fx, fy, fz)) {
                    const double cx = fy * rz - fz * ry;
                    const double cy = fz * rx - fx * rz;
                    const double cz = fx * ry - fy * rx;
                    if (cx * ux + cy * uy + cz * uz < 0.0) {
                        ux = -cx;
                        uy = -cy;
                        uz = -cz;
                    } else {
                        ux = cx;
                        uy = cy;
                        uz = cz;
                    }
                    if (normalize3(ux, uy, uz)) {
                        const double tx = view[3 * 4 + 0];
                        const double ty = view[3 * 4 + 1];
                        const double tz = view[3 * 4 + 2];
                        c.cameraRight = {float(rx), float(ry), float(rz)};
                        c.cameraUp = {float(ux), float(uy), float(uz)};
                        c.cameraFwd = {float(fx), float(fy), float(fz)};
                        // Camera world position: -R^T * t
                        c.cameraPos = {
                            float(-(view[0 * 4 + 0] * tx + view[0 * 4 + 1] * ty + view[0 * 4 + 2] * tz)),
                            float(-(view[1 * 4 + 0] * tx + view[1 * 4 + 1] * ty + view[1 * 4 + 2] * tz)),
                            float(-(view[2 * 4 + 0] * tx + view[2 * 4 + 1] * ty + view[2 * 4 + 2] * tz)),
                        };
                        camera_basis_ok = true;
                    }
                }
            }
        }
    }
    if (!camera_basis_ok) {
        c.cameraViewToClip[0] = {1, 0, 0, 0};
        c.cameraViewToClip[1] = {0, 1, 0, 0};
        c.cameraViewToClip[2] = {0, 0, 1, 0};
        c.cameraViewToClip[3] = {0, 0, 0, 1};
        c.clipToCameraView = c.cameraViewToClip;
        c.cameraRight = {1.0f, 0.0f, 0.0f};
        c.cameraUp = {0.0f, 1.0f, 0.0f};
        c.cameraFwd = {0.0f, 0.0f, 1.0f};
        c.cameraPos = {0.0f, 0.0f, 0.0f};
    }
}

sl::Resource MakeVkTexResource(const SlotImage& img, VkImageLayout layout,
                               vk::ImageUsageFlags usage, bool has_stencil = false) {
    sl::Resource r{sl::ResourceType::eTex2d, static_cast<void*>(img.image), nullptr,
                   static_cast<void*>(img.view), static_cast<uint32_t>(layout)};
    r.width = img.width;
    r.height = img.height;
    r.nativeFormat = static_cast<uint32_t>(img.format);
    r.mipLevels = 1;
    r.arrayLayers = 1;
    r.usage = static_cast<uint32_t>(usage);
    (void)has_stencil;
    return r;
}

} // namespace

PFN_vkGetInstanceProcAddr InitBeforeInstance() {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (s.init_attempted) {
        return s.loaded ? s.vk_get_instance_proc_addr : nullptr;
    }
    s.init_attempted = true;

    const bool wanted = TlgSettings::Get().dlss_fg.load();
    if (!wanted) {
        return nullptr;
    }

    const auto interposer = FindInterposer();
    if (interposer.empty()) {
        SetProblem(s, "sl.interposer.dll not found (place Streamline DLLs in user/dlss)");
        LOG_WARNING(Render_Vulkan, "DLSS-G: sl.interposer.dll not found in DLSS search folders");
        return nullptr;
    }

    s.plugin_dir = interposer.parent_path().wstring();
    s.exe_dir = ExecutableDirectory().wstring();
    s.log_dir = (interposer.parent_path() / "sl_logs").wstring();
    std::error_code ec;
    std::filesystem::create_directories(interposer.parent_path() / "sl_logs", ec);

    // Ensure dependent DLLs (sl.common.dll, sl.dlss_g.dll, sl.reflex.dll, etc.) resolve from plugin_dir.
    SetDllDirectoryW(s.plugin_dir.c_str());
    s.module = LoadLibraryW(interposer.c_str());
    SetDllDirectoryW(nullptr);
    if (!s.module) {
        SetProblem(s, "Could not load sl.interposer.dll");
        LOG_WARNING(Render_Vulkan, "DLSS-G: LoadLibrary(sl.interposer.dll) failed (err {})",
                    GetLastError());
        return nullptr;
    }

    auto load_fn = [&](auto& out, const char* name) {
        out = reinterpret_cast<std::remove_reference_t<decltype(out)>>(
            GetProcAddress(s.module, name));
        return out != nullptr;
    };
    if (!load_fn(s.vk_get_instance_proc_addr, "vkGetInstanceProcAddr") ||
        !load_fn(s.slInit, "slInit") || !load_fn(s.slShutdown, "slShutdown") ||
        !load_fn(s.slIsFeatureSupported, "slIsFeatureSupported") ||
        !load_fn(s.slGetFeatureRequirements, "slGetFeatureRequirements") ||
        !load_fn(s.slGetFeatureFunction, "slGetFeatureFunction") ||
        !load_fn(s.slGetNewFrameToken, "slGetNewFrameToken") ||
        !load_fn(s.slSetConstants, "slSetConstants") ||
        !load_fn(s.slSetTagForFrame, "slSetTagForFrame")) {
        SetProblem(s, "sl.interposer.dll is missing required Streamline exports");
        LOG_WARNING(Render_Vulkan, "DLSS-G: sl.interposer.dll missing required exports");
        FreeLibrary(s.module);
        s.module = nullptr;
        return nullptr;
    }

    const wchar_t* plugin_paths[] = {s.plugin_dir.c_str(), s.exe_dir.c_str()};
    const sl::Feature features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};

    sl::Preferences pref{};
    pref.showConsole = false;
    const char* dbg = std::getenv("TLG_DLSS_FG_DEBUG");
    pref.logLevel = (dbg && dbg[0] == '1') ? sl::LogLevel::eVerbose : sl::LogLevel::eDefault;
    pref.pathsToPlugins = plugin_paths;
    pref.numPathsToPlugins = 2;
    pref.pathToLogsAndData = s.log_dir.c_str();
    pref.logMessageCallback = SlLogCallback;
    pref.flags = sl::PreferenceFlags::eDisableCLStateTracking |
                 sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    pref.featuresToLoad = features;
    pref.numFeaturesToLoad = 3;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "1.0.0";
    pref.projectId = "42359704-c9f3-4806-9fb5-d469000fdb8a";
    pref.renderAPI = sl::RenderAPI::eVulkan;

    const sl::Result res = s.slInit(pref, sl::kSDKVersion);
    if (SL_FAILED(r, res)) {
        SetProblem(s, "Streamline slInit failed (check sl_logs or driver version)");
        LOG_WARNING(Render_Vulkan, "DLSS-G: slInit failed ({})", static_cast<int>(res));
        FreeLibrary(s.module);
        s.module = nullptr;
        return nullptr;
    }

    s.loaded = true;
    LOG_INFO(Render_Vulkan, "DLSS-G: Streamline initialized from {}", interposer.string());
    return s.vk_get_instance_proc_addr;
}

bool Loaded() {
    auto& s = GetState();
    return s.loaded;
}

bool Usable() {
    auto& s = GetState();
    return s.loaded && s.usable;
}

bool ActiveNow() {
    auto& s = GetState();
    return s.loaded && s.usable && s.active_now;
}

void OnDeviceCreated(vk::Instance instance, vk::PhysicalDevice physical, vk::Device device,
                     VmaAllocator allocator) {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded) {
        return;
    }
    s.vk_instance = instance;
    s.vk_physical = physical;
    s.vk_device = device;
    s.allocator = allocator;

    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = static_cast<void*>(static_cast<VkPhysicalDevice>(physical));
    const sl::Result sup = s.slIsFeatureSupported(sl::kFeatureDLSS_G, adapter);
    if (SL_FAILED(r, sup)) {
        switch (sup) {
        case sl::Result::eErrorOSOutOfDate:
            SetProblem(s, "Windows 10 2004+ / HAGS required for DLSS Frame Generation");
            break;
        case sl::Result::eErrorDriverOutOfDate:
            SetProblem(s, "Update NVIDIA GPU driver for DLSS Frame Generation");
            break;
        case sl::Result::eErrorNoSupportedAdapterFound:
            SetProblem(s, "DLSS Frame Generation requires an NVIDIA GeForce RTX 40+ GPU");
            break;
        default:
            SetProblem(s, "DLSS Frame Generation unavailable (enable Hardware-accelerated GPU Scheduling in Windows)");
            break;
        }
        LOG_WARNING(Render_Vulkan, "DLSS-G: not supported on this adapter (slResult={})",
                    static_cast<int>(sup));
        return;
    }

    auto resolve_feat = [&](sl::Feature feat, auto& fn, const char* name) {
        void* ptr = nullptr;
        const sl::Result r = s.slGetFeatureFunction(feat, name, ptr);
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(ptr);
        return r == sl::Result::eOk && fn != nullptr;
    };

    if (!resolve_feat(sl::kFeatureDLSS_G, s.slDLSSGSetOptions, "slDLSSGSetOptions") ||
        !resolve_feat(sl::kFeatureDLSS_G, s.slDLSSGGetState, "slDLSSGGetState") ||
        !resolve_feat(sl::kFeatureReflex, s.slReflexSetOptions, "slReflexSetOptions") ||
        !resolve_feat(sl::kFeatureReflex, s.slReflexSleep, "slReflexSleep") ||
        !resolve_feat(sl::kFeaturePCL, s.slPCLSetMarker, "slPCLSetMarker")) {
        SetProblem(s, "Streamline DLSS-G/Reflex plugins missing (copy sl.dlss_g.dll, sl.reflex.dll, sl.pcl.dll, nvngx_dlssg.dll)");
        LOG_WARNING(Render_Vulkan, "DLSS-G: failed to resolve feature functions from Streamline plugins");
        return;
    }

    sl::ReflexOptions ropts{};
    ropts.mode = sl::ReflexMode::eLowLatency;
    if (s.slReflexSetOptions(ropts) == sl::Result::eOk) {
        s.reflex_configured = true;
    }

    s.usable = true;
    TlgSettings::Get().dlss_fg_supported = true;
    TlgSettings::Get().dlss_fg_problem = nullptr;
    LOG_INFO(Render_Vulkan, "DLSS-G: NVIDIA Streamline Frame Generation + Reflex ready");
}

void OnSwapchainReady(u32 image_count) {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded) {
        return;
    }
    for (auto& slot : s.pool) {
        DestroySlot(s, slot);
    }
    s.pool.clear();
    s.pool.resize(std::max<u32>(image_count + 4, 6));
    s.frame_slot_idx.assign(image_count, -1);
    s.pending_idx = -1;
    s.pool_cursor = 0;
    s.need_fg_reset = true;
}

void ReleaseSwapchainSlots() {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    for (auto& slot : s.pool) {
        DestroySlot(s, slot);
    }
    s.pool.clear();
    s.frame_slot_idx.clear();
    s.pending_idx = -1;
    s.pool_cursor = 0;
    s.need_fg_reset = true;
}

void Shutdown() {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded) {
        return;
    }
    for (auto& slot : s.pool) {
        DestroySlot(s, slot);
    }
    s.pool.clear();
    s.frame_slot_idx.clear();
    s.pending_idx = -1;
    s.pool_cursor = 0;
    s.need_fg_reset = true;

    if (s.slShutdown) {
        s.slShutdown();
    }
    s.usable = false;
    s.active_now = false;
    s.loaded = false;
    TlgSettings::Get().dlss_fg_active.store(false, std::memory_order_relaxed);
    TlgSettings::Get().dlss_fg_fps_mult.store(1.0f, std::memory_order_relaxed);
    s.vk_instance = VK_NULL_HANDLE;
    s.vk_physical = VK_NULL_HANDLE;
    s.vk_device = VK_NULL_HANDLE;
    s.allocator = nullptr;
}

void CaptureOnMarker(vk::CommandBuffer cmdbuf, const MarkerCaptureInfo& info) {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded || !s.usable || !TlgSettings::Get().dlss_fg.load(std::memory_order_relaxed)) {
        return;
    }
    if (!info.depth_image || !info.motion_image || !info.hudless_image ||
        info.render_width == 0 || info.render_height == 0 || info.output_width == 0 ||
        info.output_height == 0 || s.pool.empty()) {
        return;
    }

    int write_idx = -1;
    const size_t pool_sz = s.pool.size();
    for (size_t off = 0; off < pool_sz; ++off) {
        const size_t cand = (s.pool_cursor + off) % pool_sz;
        const int ci = static_cast<int>(cand);
        if (ci == s.pending_idx) {
            continue;
        }
        bool in_use = false;
        for (int bound : s.frame_slot_idx) {
            if (bound == ci) {
                in_use = true;
                break;
            }
        }
        if (!in_use) {
            write_idx = ci;
            s.pool_cursor = (cand + 1) % pool_sz;
            break;
        }
    }
    if (write_idx < 0) {
        write_idx = static_cast<int>(s.pool_cursor);
        s.pool_cursor = (s.pool_cursor + 1) % pool_sz;
    }
    auto& slot = s.pool[static_cast<size_t>(write_idx)];
    const vk::ImageAspectFlags depth_copy_aspect =
        vk::ImageAspectFlagBits::eDepth |
        (HasStencilAspect(info.depth_format) ? vk::ImageAspectFlagBits::eStencil
                                             : vk::ImageAspectFlags{});

    if (!EnsureSlotImage(s, slot.depth, info.render_width, info.render_height, info.depth_format,
                         vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                         vk::ImageAspectFlagBits::eDepth) ||
        !EnsureSlotImage(s, slot.motion, info.render_width, info.render_height,
                         vk::Format::eR16G16Sfloat,
                         vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled |
                             vk::ImageUsageFlagBits::eStorage,
                         vk::ImageAspectFlagBits::eColor) ||
        !EnsureSlotImage(s, slot.hudless, info.output_width, info.output_height,
                         vk::Format::eR16G16B16A16Sfloat,
                         vk::ImageUsageFlagBits::eTransferDst |
                             vk::ImageUsageFlagBits::eTransferSrc |
                             vk::ImageUsageFlagBits::eSampled,
                         vk::ImageAspectFlagBits::eColor)) {
        slot.valid = false;
        return;
    }

    const auto all = vk::PipelineStageFlagBits2::eAllCommands;
    const auto xfer = vk::PipelineStageFlagBits2::eAllTransfer;

    // Copy depth (currently eGeneral -> copy -> back to eGeneral so TextureCache stays consistent).
    RecordBarrier(cmdbuf, info.depth_image, depth_copy_aspect, vk::ImageLayout::eGeneral, all,
                  vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderRead,
                  vk::ImageLayout::eTransferSrcOptimal, xfer, vk::AccessFlagBits2::eTransferRead);
    RecordBarrier(cmdbuf, vk::Image{slot.depth.image}, depth_copy_aspect,
                  vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite);
    const vk::ImageCopy depth_copy{
        .srcSubresource = {depth_copy_aspect, 0, 0, 1},
        .dstSubresource = {depth_copy_aspect, 0, 0, 1},
        .extent = {info.render_width, info.render_height, 1},
    };
    cmdbuf.copyImage(info.depth_image, vk::ImageLayout::eTransferSrcOptimal,
                     vk::Image{slot.depth.image}, vk::ImageLayout::eTransferDstOptimal, depth_copy);
    RecordBarrier(cmdbuf, info.depth_image, depth_copy_aspect, vk::ImageLayout::eTransferSrcOptimal,
                  xfer, vk::AccessFlagBits2::eTransferRead, vk::ImageLayout::eGeneral, all,
                  vk::AccessFlagBits2::eShaderRead);
    RecordBarrier(cmdbuf, vk::Image{slot.depth.image}, depth_copy_aspect,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite,
                  vk::ImageLayout::eGeneral, all, vk::AccessFlagBits2::eShaderRead);

    // Copy motion vectors (currently eGeneral -> copy -> back to eGeneral).
    RecordBarrier(cmdbuf, info.motion_image, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eGeneral, all, vk::AccessFlagBits2::eShaderRead,
                  vk::ImageLayout::eTransferSrcOptimal, xfer, vk::AccessFlagBits2::eTransferRead);
    RecordBarrier(cmdbuf, vk::Image{slot.motion.image}, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite);
    const vk::ImageCopy motion_copy{
        .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .extent = {info.render_width, info.render_height, 1},
    };
    cmdbuf.copyImage(info.motion_image, vk::ImageLayout::eTransferSrcOptimal,
                     vk::Image{slot.motion.image}, vk::ImageLayout::eTransferDstOptimal,
                     motion_copy);
    RecordBarrier(cmdbuf, info.motion_image, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eTransferSrcOptimal, xfer, vk::AccessFlagBits2::eTransferRead,
                  vk::ImageLayout::eGeneral, all, vk::AccessFlagBits2::eShaderRead);
    RecordBarrier(cmdbuf, vk::Image{slot.motion.image}, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite,
                  vk::ImageLayout::eGeneral, all, vk::AccessFlagBits2::eShaderRead);

    // Copy HUD-less upscaler output (currently eTransferSrcOptimal -> copy -> stays eTransferSrcOptimal).
    RecordBarrier(cmdbuf, vk::Image{slot.hudless.image}, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite);
    const vk::ImageCopy hudless_copy{
        .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .extent = {info.output_width, info.output_height, 1},
    };
    cmdbuf.copyImage(info.hudless_image, vk::ImageLayout::eTransferSrcOptimal,
                     vk::Image{slot.hudless.image}, vk::ImageLayout::eTransferDstOptimal,
                     hudless_copy);
    RecordBarrier(cmdbuf, vk::Image{slot.hudless.image}, vk::ImageAspectFlagBits::eColor,
                  vk::ImageLayout::eTransferDstOptimal, xfer, vk::AccessFlagBits2::eTransferWrite,
                  vk::ImageLayout::eTransferSrcOptimal, xfer, vk::AccessFlagBits2::eTransferRead);

    slot.meta = info;
    slot.have_camera = false;
    IssTemporalFrame cam_frame{};
    if (iss_temporal_get_frame(info.frame_id, &cam_frame)) {
        std::memcpy(slot.proj.data(), cam_frame.camera.proj, sizeof(float) * 16);
        std::memcpy(slot.view_proj.data(), cam_frame.camera.m470, sizeof(float) * 16);
        slot.aspect = cam_frame.camera.aspect;
        slot.have_camera = true;
    }
    slot.valid = true;
    s.pending_idx = write_idx;
}

void BeginFrame(u32 frame_id, bool is_splash, void*& out_token, bool& out_fg_valid) {
    out_token = nullptr;
    out_fg_valid = false;
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded || !s.usable) {
        return;
    }

    sl::FrameToken* token = nullptr;
    if (s.slGetNewFrameToken(token, nullptr) != sl::Result::eOk || !token) {
        return;
    }
    out_token = token;

    s.slReflexSleep(*token);
    s.slPCLSetMarker(sl::PCLMarker::eSimulationStart, *token);
    s.slPCLSetMarker(sl::PCLMarker::eSimulationEnd, *token);
    s.slPCLSetMarker(sl::PCLMarker::eRenderSubmitStart, *token);

    if (is_splash || s.pending_idx < 0 || frame_id >= s.frame_slot_idx.size()) {
        s.pending_idx = -1;
        return;
    }

    const int bound = s.pending_idx;
    s.pending_idx = -1;
    auto& slot = s.pool[static_cast<size_t>(bound)];
    if (!slot.valid) {
        return;
    }
    s.frame_slot_idx[frame_id] = bound;

    sl::Constants consts{};
    FillCameraConstants(consts, slot);
    if (s.need_fg_reset) {
        consts.reset = sl::Boolean::eTrue;
        s.need_fg_reset = false;
    }
    s.slSetConstants(consts, *token, sl::ViewportHandle{kViewportId});
    out_fg_valid = true;
}

void AfterRenderSubmit(void* token) {
    auto& s = GetState();
    if (!s.loaded || !s.usable || !token || !s.slPCLSetMarker) {
        return;
    }
    s.slPCLSetMarker(sl::PCLMarker::eRenderSubmitEnd, *static_cast<sl::FrameToken*>(token));
}

void BeforePresent(vk::CommandBuffer cmdbuf, u32 frame_id, void*& io_token, bool fg_valid,
                   bool is_reusing_frame, bool is_game_frame, vk::Extent2D sc_extent,
                   vk::Format sc_format, s32 dst_x, s32 dst_y, s32 dst_w, s32 dst_h,
                   vk::Image post_image, u32 post_width, u32 post_height, bool is_hdr) {
    auto& s = GetState();
    std::lock_guard lock{s.mutex};
    if (!s.loaded || !s.usable) {
        return;
    }

    sl::FrameToken* token = static_cast<sl::FrameToken*>(io_token);
    if (!token || is_reusing_frame) {
        token = nullptr;
        if (s.slGetNewFrameToken(token, nullptr) != sl::Result::eOk || !token) {
            return;
        }
        io_token = token;
        sl::Constants dummy{};
        dummy.reset = is_game_frame ? sl::Boolean::eFalse : sl::Boolean::eTrue;
        dummy.mvecScale = {1.0f, 1.0f};
        dummy.cameraNear = 0.1f;
        dummy.cameraFar = 1.0e5f;
        dummy.cameraFOV = 1.0f;
        dummy.cameraAspectRatio = 16.0f / 9.0f;
        dummy.depthInverted = sl::Boolean::eTrue;
        dummy.cameraMotionIncluded = sl::Boolean::eTrue;
        dummy.motionVectors3D = sl::Boolean::eFalse;
        dummy.cameraRight = {1, 0, 0};
        dummy.cameraUp = {0, 1, 0};
        dummy.cameraFwd = {0, 0, 1};
        dummy.cameraPos = {0, 0, 0};
        s.slSetConstants(dummy, *token, sl::ViewportHandle{kViewportId});
    }

    const int bound_idx =
        frame_id < s.frame_slot_idx.size() ? s.frame_slot_idx[frame_id] : -1;
    const bool want_fg = !is_reusing_frame && is_game_frame && fg_valid &&
                         TlgSettings::Get().dlss_fg.load(std::memory_order_relaxed) &&
                         bound_idx >= 0 && static_cast<size_t>(bound_idx) < s.pool.size() &&
                         s.pool[static_cast<size_t>(bound_idx)].valid &&
                         sc_extent.width > 0 && sc_extent.height > 0 && dst_w > 0 && dst_h > 0;

    if (want_fg) {
        auto& slot = s.pool[static_cast<size_t>(bound_idx)];
        if (!EnsureSlotImage(s, slot.hudless_sc, sc_extent.width, sc_extent.height, sc_format,
                             vk::ImageUsageFlagBits::eTransferDst |
                                 vk::ImageUsageFlagBits::eTransferSrc |
                                 vk::ImageUsageFlagBits::eSampled,
                             vk::ImageAspectFlagBits::eColor, true)) {
            s.active_now = false;
            return;
        }

        const auto all = vk::PipelineStageFlagBits2::eAllCommands;
        const auto xfer = vk::PipelineStageFlagBits2::eAllTransfer;
        RecordBarrier(cmdbuf, vk::Image{slot.hudless_sc.image}, vk::ImageAspectFlagBits::eColor,
                      vk::ImageLayout::eUndefined, all, vk::AccessFlagBits2::eNone,
                      vk::ImageLayout::eTransferDstOptimal, xfer,
                      vk::AccessFlagBits2::eTransferWrite);
        if (dst_x > 0 || dst_y > 0 || u32(dst_w) < sc_extent.width ||
            u32(dst_h) < sc_extent.height) {
            const vk::ClearColorValue black{std::array{0.0f, 0.0f, 0.0f, 1.0f}};
            const vk::ImageSubresourceRange range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
            cmdbuf.clearColorImage(vk::Image{slot.hudless_sc.image},
                                   vk::ImageLayout::eTransferDstOptimal, black, range);
            RecordBarrier(cmdbuf, vk::Image{slot.hudless_sc.image}, vk::ImageAspectFlagBits::eColor,
                          vk::ImageLayout::eTransferDstOptimal, xfer,
                          vk::AccessFlagBits2::eTransferWrite,
                          vk::ImageLayout::eTransferDstOptimal, xfer,
                          vk::AccessFlagBits2::eTransferWrite);
        }

        const bool use_post_image = is_hdr && post_image && post_width > 0 && post_height > 0;
        if (use_post_image) {
            RecordBarrier(cmdbuf, post_image, vk::ImageAspectFlagBits::eColor,
                          vk::ImageLayout::eShaderReadOnlyOptimal, all,
                          vk::AccessFlagBits2::eShaderRead, vk::ImageLayout::eTransferSrcOptimal,
                          xfer, vk::AccessFlagBits2::eTransferRead);
        }
        const vk::ImageBlit blit{
            .srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .srcOffsets = std::array<vk::Offset3D, 2>{
                vk::Offset3D{0, 0, 0},
                vk::Offset3D{s32(use_post_image ? post_width : slot.meta.output_width),
                             s32(use_post_image ? post_height : slot.meta.output_height), 1},
            },
            .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .dstOffsets = std::array<vk::Offset3D, 2>{
                vk::Offset3D{dst_x, dst_y, 0},
                vk::Offset3D{dst_x + dst_w, dst_y + dst_h, 1},
            },
        };
        cmdbuf.blitImage(use_post_image ? post_image : vk::Image{slot.hudless.image},
                         vk::ImageLayout::eTransferSrcOptimal,
                         vk::Image{slot.hudless_sc.image}, vk::ImageLayout::eTransferDstOptimal,
                         blit, vk::Filter::eLinear);
        if (use_post_image) {
            RecordBarrier(cmdbuf, post_image, vk::ImageAspectFlagBits::eColor,
                          vk::ImageLayout::eTransferSrcOptimal, xfer,
                          vk::AccessFlagBits2::eTransferRead,
                          vk::ImageLayout::eShaderReadOnlyOptimal, all,
                          vk::AccessFlagBits2::eShaderRead);
        }
        RecordBarrier(cmdbuf, vk::Image{slot.hudless_sc.image}, vk::ImageAspectFlagBits::eColor,
                      vk::ImageLayout::eTransferDstOptimal, xfer,
                      vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eGeneral, all,
                      vk::AccessFlagBits2::eShaderRead);

        sl::Resource depth_res = MakeVkTexResource(
            slot.depth, VK_IMAGE_LAYOUT_GENERAL,
            vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled);
        sl::Resource mvec_res = MakeVkTexResource(
            slot.motion, VK_IMAGE_LAYOUT_GENERAL,
            vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eStorage);
        sl::Resource hudless_res = MakeVkTexResource(
            slot.hudless_sc, VK_IMAGE_LAYOUT_GENERAL,
            vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc |
                vk::ImageUsageFlagBits::eSampled);

        const sl::Extent render_ext{0, 0, slot.meta.render_width, slot.meta.render_height};
        const sl::Extent sc_ext{0, 0, sc_extent.width, sc_extent.height};
        const sl::ResourceTag tags[] = {
            sl::ResourceTag{&depth_res, sl::kBufferTypeDepth,
                            sl::ResourceLifecycle::eValidUntilPresent, &render_ext},
            sl::ResourceTag{&mvec_res, sl::kBufferTypeMotionVectors,
                            sl::ResourceLifecycle::eValidUntilPresent, &render_ext},
            sl::ResourceTag{&hudless_res, sl::kBufferTypeHUDLessColor,
                            sl::ResourceLifecycle::eValidUntilPresent, &sc_ext},
        };
        s.slSetTagForFrame(*token, sl::ViewportHandle{kViewportId}, tags, 3,
                           static_cast<sl::CommandBuffer*>(static_cast<VkCommandBuffer>(cmdbuf)));

        sl::DLSSGOptions opts{};
        opts.mode = sl::DLSSGMode::eOn;
        opts.numFramesToGenerate = 1;
        opts.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
        opts.numBackBuffers = static_cast<uint32_t>(s.frame_slot_idx.size());
        opts.mvecDepthWidth = slot.meta.render_width;
        opts.mvecDepthHeight = slot.meta.render_height;
        opts.colorWidth = sc_extent.width;
        opts.colorHeight = sc_extent.height;
        opts.colorBufferFormat = static_cast<uint32_t>(sc_format);
        opts.mvecBufferFormat = static_cast<uint32_t>(vk::Format::eR16G16Sfloat);
        opts.depthBufferFormat = static_cast<uint32_t>(slot.meta.depth_format);
        opts.hudLessBufferFormat = static_cast<uint32_t>(sc_format);
        const sl::Result opt_res = s.slDLSSGSetOptions(sl::ViewportHandle{kViewportId}, opts);
        if (SL_FAILED(r, opt_res)) {
            LOG_WARNING(Render_Vulkan, "DLSS-G: slDLSSGSetOptions(eOn) failed ({})",
                        static_cast<int>(opt_res));
            s.active_now = false;
        } else {
            s.active_now = true;
        }
        return;
    }

    // Not generating this frame: clear tags and suspend interpolation while retaining resources.
    if (!is_reusing_frame) {
        s.need_fg_reset = true;
    }
    const sl::ResourceTag null_tags[] = {
        sl::ResourceTag{nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent},
        sl::ResourceTag{nullptr, sl::kBufferTypeMotionVectors,
                        sl::ResourceLifecycle::eValidUntilPresent},
        sl::ResourceTag{nullptr, sl::kBufferTypeHUDLessColor,
                        sl::ResourceLifecycle::eValidUntilPresent},
    };
    s.slSetTagForFrame(*token, sl::ViewportHandle{kViewportId}, null_tags, 3, nullptr);
    sl::DLSSGOptions opts{};
    opts.mode = sl::DLSSGMode::eOff;
    opts.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
    s.slDLSSGSetOptions(sl::ViewportHandle{kViewportId}, opts);
    s.active_now = false;
    TlgSettings::Get().dlss_fg_active.store(false, std::memory_order_relaxed);
    TlgSettings::Get().dlss_fg_fps_mult.store(1.0f, std::memory_order_relaxed);
}

void MarkPresentStart(void* token) {
    auto& s = GetState();
    if (s.loaded && s.usable && token && s.slPCLSetMarker) {
        s.slPCLSetMarker(sl::PCLMarker::ePresentStart, *static_cast<sl::FrameToken*>(token));
    }
}

void MarkPresentEnd(void* token) {
    auto& s = GetState();
    auto& settings = TlgSettings::Get();
    if (!s.loaded || !s.usable) {
        settings.dlss_fg_active.store(false, std::memory_order_relaxed);
        settings.dlss_fg_fps_mult.store(1.0f, std::memory_order_relaxed);
        return;
    }
    if (token && s.slPCLSetMarker) {
        s.slPCLSetMarker(sl::PCLMarker::ePresentEnd, *static_cast<sl::FrameToken*>(token));
    }
    if (!s.slDLSSGGetState) {
        return;
    }
    sl::DLSSGState fg_state{};
    if (s.slDLSSGGetState(sl::ViewportHandle{kViewportId}, fg_state, nullptr) != sl::Result::eOk) {
        return;
    }
    if (s.active_now && fg_state.status != sl::DLSSGStatus::eOk) {
        static uint32_t last_warn_status = 0;
        const uint32_t code = static_cast<uint32_t>(fg_state.status);
        if (code != last_warn_status) {
            last_warn_status = code;
            LOG_WARNING(Render_Vulkan, "DLSS-G: state status reported error mask 0x{:x}", code);
        }
    }
    const bool presenting_fg = s.active_now && fg_state.status == sl::DLSSGStatus::eOk &&
                               fg_state.numFramesActuallyPresented > 1;
    settings.dlss_fg_active.store(presenting_fg, std::memory_order_relaxed);
    if (!s.active_now || fg_state.status != sl::DLSSGStatus::eOk) {
        settings.dlss_fg_fps_mult.store(1.0f, std::memory_order_relaxed);
        return;
    }
    if (fg_state.numFramesActuallyPresented >= 1) {
        const float sample_mult =
            static_cast<float>(std::min<uint32_t>(fg_state.numFramesActuallyPresented, 6u));
        const float prev = settings.dlss_fg_fps_mult.load(std::memory_order_relaxed);
        const float next = prev <= 1.0f ? sample_mult : (prev * 0.90f + sample_mult * 0.10f);
        settings.dlss_fg_fps_mult.store(std::max(1.0f, next), std::memory_order_relaxed);
    }
}

#else // Non-Windows stubs

PFN_vkGetInstanceProcAddr InitBeforeInstance() {
    return nullptr;
}
bool Loaded() {
    return false;
}
bool Usable() {
    return false;
}
bool ActiveNow() {
    return false;
}
void OnDeviceCreated(vk::Instance, vk::PhysicalDevice, vk::Device, VmaAllocator) {}
void OnSwapchainReady(u32) {}
void ReleaseSwapchainSlots() {}
void Shutdown() {}
void CaptureOnMarker(vk::CommandBuffer, const MarkerCaptureInfo&) {}
void BeginFrame(u32, bool, void*& out_token, bool& out_fg_valid) {
    out_token = nullptr;
    out_fg_valid = false;
}
void AfterRenderSubmit(void*) {}
void BeforePresent(vk::CommandBuffer, u32, void*&, bool, bool, bool, vk::Extent2D, vk::Format,
                   s32, s32, s32, s32, vk::Image, u32, u32, bool) {}
void MarkPresentStart(void*) {}
void MarkPresentEnd(void*) {}

#endif

} // namespace Vulkan::DlssFg
