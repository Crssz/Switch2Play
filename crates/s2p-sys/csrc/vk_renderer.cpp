#include "vk_renderer.h"
#include "log.h"
#include "version.h"
#include "platform_utils.h"

#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {

struct alignas(16) PipelineCBData {
    uint32_t inSize[2];
    uint32_t outSize[2];
    uint32_t format;
    uint32_t colorRange;
    uint32_t hdrTonemap;
    float    rcasSharpness;
    uint32_t upscaler;
    uint32_t splitCompare;
    float    splitPos;
    uint32_t guidedChroma;
    float    dstRect[4];
    float    debandStrength;
    uint32_t frameIdx;
    float    pad1[2];
};
static_assert(sizeof(PipelineCBData) == 80, "PipelineCBData must be 80 bytes");

struct alignas(16) NeuralCBData {
    uint32_t size[2];
    float    strength;
    float    pad;
};
static_assert(sizeof(NeuralCBData) == 16, "NeuralCBData must be 16 bytes");

struct alignas(16) Cmaa2CBData {
    uint32_t size[2];
    float    edgeThreshold;
    float    localContrast;
};
static_assert(sizeof(Cmaa2CBData) == 16, "Cmaa2CBData must be 16 bytes");

struct alignas(16) TemporalAACBData {
    uint32_t size[2];
    uint32_t flowSize[2];
    float    strength;
    float    sceneCutThr;
    uint32_t hudProtect;
    uint32_t resetHistory;
};
static_assert(sizeof(TemporalAACBData) == 32, "TemporalAACBData must be 32 bytes");

struct alignas(16) FrameGenCBData {
    uint32_t srcSize[2];
    uint32_t dstSize[2];
    uint32_t hasCoarse;
    uint32_t hudProtect;
    float    alpha;
    float    smoothness;
    float    sceneCutThr;
    float    maxFlowPx;
    float    pad[2];
};
static_assert(sizeof(FrameGenCBData) == 48, "FrameGenCBData must be 48 bytes");

uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

bool ReadFileBytes(const std::string& path, std::vector<uint32_t>& outWords) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize size = ifs.tellg();
    if (size <= 0 || (size % 4) != 0) return false;
    ifs.seekg(0, std::ios::beg);
    outWords.resize(static_cast<size_t>(size) / 4);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(outWords.data()), size));
}

VkShaderModule CreateShaderModule(VkDevice dev, const std::string& path) {
    std::vector<uint32_t> code;
    if (!ReadFileBytes(path, code)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &ci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

} // namespace

void VkRenderer::GpuTex::reset(VkDevice dev) {
    if (dev != VK_NULL_HANDLE) {
        if (view != VK_NULL_HANDLE) vkDestroyImageView(dev, view, nullptr);
        if (image != VK_NULL_HANDLE) vkDestroyImage(dev, image, nullptr);
        if (memory != VK_NULL_HANDLE) vkFreeMemory(dev, memory, nullptr);
    }
    view = VK_NULL_HANDLE;
    image = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    layout = VK_IMAGE_LAYOUT_UNDEFINED;
    w = h = 0;
    fmt = VK_FORMAT_UNDEFINED;
}

VkRenderer::VkRenderer() {
    qpcFreq_ = s2p::MonotonicTimeFreq();
}

VkRenderer::~VkRenderer() {
    shutdown();
}

uint32_t VkRenderer::findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physDev_, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VkRenderer::createBuffer(size_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                              VkBuffer& outBuf, VkDeviceMemory& outMem, void** outMapped) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<size_t>(size, 64);
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &outBuf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, outBuf, &req);
    uint32_t typeIdx = findMemoryType(req.memoryTypeBits, props);
    if (typeIdx == UINT32_MAX) {
        vkDestroyBuffer(device_, outBuf, nullptr);
        outBuf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = typeIdx;
    if (vkAllocateMemory(device_, &mai, nullptr, &outMem) != VK_SUCCESS) {
        vkDestroyBuffer(device_, outBuf, nullptr);
        outBuf = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(device_, outBuf, outMem, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, outMem, nullptr);
        vkDestroyBuffer(device_, outBuf, nullptr);
        outMem = VK_NULL_HANDLE;
        outBuf = VK_NULL_HANDLE;
        return false;
    }
    if (outMapped) {
        if (vkMapMemory(device_, outMem, 0, bci.size, 0, outMapped) != VK_SUCCESS) {
            return false;
        }
    }
    return true;
}

bool VkRenderer::createTex(uint32_t w, uint32_t h, VkFormat fmt, bool storage, bool sampled, GpuTex& out) {
    out.reset(device_);

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = { std::max(w, 1u), std::max(h, 1u), 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (sampled) ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (storage) ici.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(device_, &ici, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);
    uint32_t memType = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        out.reset(device_);
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        out.reset(device_);
        return false;
    }
    if (vkBindImageMemory(device_, out.image, out.memory, 0) != VK_SUCCESS) {
        out.reset(device_);
        return false;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device_, &ivci, nullptr, &out.view) != VK_SUCCESS) {
        out.reset(device_);
        return false;
    }

    out.w = ici.extent.width;
    out.h = ici.extent.height;
    out.fmt = fmt;
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

bool VkRenderer::createInstanceAndDevice(SDL_Window* window) {
    Uint32 extCount = 0;
    const char* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&extCount);
    if (!sdlExts || extCount == 0) {
        lastError_ = L"SDL_Vulkan_GetInstanceExtensions failed";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "Switch2Play";
    appInfo.applicationVersion = VK_MAKE_VERSION(s2p::kVersionMajor, s2p::kVersionMinor, s2p::kVersionPatch);
    appInfo.pEngineName = "Switch2Play";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    ici.enabledExtensionCount = extCount;
    ici.ppEnabledExtensionNames = sdlExts;

    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        lastError_ = L"Failed to create Vulkan 1.2 instance";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    if (!SDL_Vulkan_CreateSurface(window, instance_, nullptr, &surface_)) {
        lastError_ = L"SDL_Vulkan_CreateSurface failed";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(instance_, &gpuCount, nullptr);
    if (gpuCount == 0) {
        lastError_ = L"No Vulkan physical devices found";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(instance_, &gpuCount, gpus.data());

    int bestScore = -1;
    uint32_t bestQueue = 0;
    VkPhysicalDevice bestGpu = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties bestProps{};

    for (VkPhysicalDevice dev : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);

        VkPhysicalDeviceFeatures feats{};
        vkGetPhysicalDeviceFeatures(dev, &feats);
        if (!feats.shaderStorageImageWriteWithoutFormat || !feats.shaderStorageImageExtendedFormats) {
            continue;
        }

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, qProps.data());

        uint32_t chosenQ = UINT32_MAX;
        for (uint32_t qi = 0; qi < qCount; ++qi) {
            VkBool32 presentSupport = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(dev, qi, surface_, &presentSupport);
            if ((qProps[qi].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                    (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) && presentSupport) {
                chosenQ = qi;
                break;
            }
        }
        if (chosenQ == UINT32_MAX) continue;

        uint32_t extN = 0;
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &extN, nullptr);
        std::vector<VkExtensionProperties> exts(extN);
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &extN, exts.data());
        bool hasSwap = false, hasPushDesc = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) hasSwap = true;
            if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) hasPushDesc = true;
        }
        if (!hasSwap || !hasPushDesc) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 200;

        if (score > bestScore) {
            bestScore = score;
            bestGpu = dev;
            bestQueue = chosenQ;
            bestProps = props;
        }
    }

    if (bestGpu == VK_NULL_HANDLE) {
        lastError_ = L"No suitable Vulkan GPU found (requires push_descriptor & storageImageWriteWithoutFormat)";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    physDev_ = bestGpu;
    queueFamily_ = bestQueue;
    devProps_ = bestProps;
    stats_.gpuName = s2p::Utf8ToWide(devProps_.deviceName);
    uboAlign_ = std::max<size_t>(devProps_.limits.minUniformBufferOffsetAlignment, 16);

    float qPriority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPriority;

    VkPhysicalDeviceFeatures enabledFeats{};
    enabledFeats.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    enabledFeats.shaderStorageImageExtendedFormats = VK_TRUE;

    const char* devExts[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME
    };

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = devExts;
    dci.pEnabledFeatures = &enabledFeats;

    if (vkCreateDevice(physDev_, &dci, nullptr, &device_) != VK_SUCCESS) {
        lastError_ = L"vkCreateDevice failed";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);
    pfnCmdPushDescriptorSet_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
    if (!pfnCmdPushDescriptorSet_) {
        lastError_ = L"Failed to load vkCmdPushDescriptorSetKHR";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    // Query supported present modes
    uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physDev_, surface_, &pmCount, nullptr);
    supportedPresentModes_.resize(pmCount);
    if (pmCount > 0) {
        vkGetPhysicalDeviceSurfacePresentModesKHR(physDev_, surface_, &pmCount, supportedPresentModes_.data());
    }

    return true;
}

VkPresentModeKHR VkRenderer::choosePresentMode(bool allowTearing, bool vsync) const {
    auto hasMode = [&](VkPresentModeKHR m) {
        return std::find(supportedPresentModes_.begin(), supportedPresentModes_.end(), m) != supportedPresentModes_.end();
    };
    if (vsync) {
        return VK_PRESENT_MODE_FIFO_KHR;
    }
    if (allowTearing && hasMode(VK_PRESENT_MODE_IMMEDIATE_KHR)) {
        return VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    if (hasMode(VK_PRESENT_MODE_MAILBOX_KHR)) {
        return VK_PRESENT_MODE_MAILBOX_KHR;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

bool VkRenderer::createSwapchain(uint32_t width, uint32_t height, VkPresentModeKHR desiredMode) {
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physDev_, surface_, &caps) != VK_SUCCESS) {
        return false;
    }
    if (caps.maxImageExtent.width == 0 || caps.maxImageExtent.height == 0) {
        return false;
    }

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physDev_, surface_, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physDev_, surface_, &fmtCount, fmts.data());

    VkSurfaceFormatKHR chosenFmt = fmts.empty()
        ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}
        : fmts[0];
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFmt = f;
            break;
        }
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFmt = f;
        }
    }
    swapFormat_ = chosenFmt.format;

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    extent.width = std::max(extent.width, 16u);
    extent.height = std::max(extent.height, 16u);
    winW_ = extent.width;
    winH_ = extent.height;
    stats_.winWidth = winW_;
    stats_.winHeight = winH_;

    uint32_t imgCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) {
        imgCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = imgCount;
    sci.imageFormat = chosenFmt.format;
    sci.imageColorSpace = chosenFmt.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)) {
        if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR)
            sci.compositeAlpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
        else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR)
            sci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    }
    sci.presentMode = desiredMode;
    sci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device_, &sci, nullptr, &swapchain_) != VK_SUCCESS) {
        return false;
    }
    activePresentMode_ = desiredMode;

    if (renderPass_ != VK_NULL_HANDLE && renderPassFormat_ != swapFormat_) {
        if (pPresent_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pPresent_, nullptr); pPresent_ = VK_NULL_HANDLE; }
        if (pOverlay_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, pOverlay_, nullptr); pOverlay_ = VK_NULL_HANDLE; }
        vkDestroyRenderPass(device_, renderPass_, nullptr);
        renderPass_ = VK_NULL_HANDLE;
        renderPassFormat_ = VK_FORMAT_UNDEFINED;
    }

    if (renderPass_ == VK_NULL_HANDLE) {
        VkAttachmentDescription att{};
        att.format = swapFormat_;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 1;
        rpci.pAttachments = &att;
        rpci.subpassCount = 1;
        rpci.pSubpasses = &sub;
        rpci.dependencyCount = 1;
        rpci.pDependencies = &dep;
        if (vkCreateRenderPass(device_, &rpci, nullptr, &renderPass_) != VK_SUCCESS) {
            return false;
        }
        renderPassFormat_ = swapFormat_;

        if (!spvDir_.empty() && (pPresent_ == VK_NULL_HANDLE || pOverlay_ == VK_NULL_HANDLE)) {
            if (!createGraphicsPipelines(spvDir_)) {
                return false;
            }
        }
    }

    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &actualCount, nullptr);
    swapImages_.resize(actualCount);
    vkGetSwapchainImagesKHR(device_, swapchain_, &actualCount, swapImages_.data());

    swapViews_.resize(actualCount);
    swapFramebuffers_.resize(actualCount);
    renderFinishedSems_.resize(actualCount);

    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = swapImages_[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = swapFormat_;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.layerCount = 1;
        if (vkCreateImageView(device_, &ivci, nullptr, &swapViews_[i]) != VK_SUCCESS) return false;

        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = renderPass_;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &swapViews_[i];
        fbci.width = winW_;
        fbci.height = winH_;
        fbci.layers = 1;
        if (vkCreateFramebuffer(device_, &fbci, nullptr, &swapFramebuffers_[i]) != VK_SUCCESS) return false;

        VkSemaphoreCreateInfo sciSem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &sciSem, nullptr, &renderFinishedSems_[i]) != VK_SUCCESS) return false;
    }

    return true;
}

void VkRenderer::destroySwapchain() {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto s : renderFinishedSems_) {
        if (s != VK_NULL_HANDLE) vkDestroySemaphore(device_, s, nullptr);
    }
    renderFinishedSems_.clear();
    for (auto fb : swapFramebuffers_) {
        if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(device_, fb, nullptr);
    }
    swapFramebuffers_.clear();
    for (auto v : swapViews_) {
        if (v != VK_NULL_HANDLE) vkDestroyImageView(device_, v, nullptr);
    }
    swapViews_.clear();
    swapImages_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

bool VkRenderer::createComputePipeline(const std::string& spvPath, const char* entryName, VkPipeline& outPipe) {
    VkShaderModule mod = CreateShaderModule(device_, spvPath);
    if (mod == VK_NULL_HANDLE) {
        lastError_ = L"Failed to load SPIR-V shader: " + s2p::Utf8ToWide(spvPath);
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = entryName;
    cpci.layout = pipeLayout_;

    VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &outPipe);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        lastError_ = L"Failed to create compute pipeline: " + s2p::Utf8ToWide(spvPath);
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }
    return true;
}

bool VkRenderer::createGraphicsPipelines(const std::string& spvDir) {
    auto makeGfx = [&](const std::string& vsFile, const char* vsEntry,
                       const std::string& psFile, const char* psEntry,
                       bool alphaBlend, VkPipeline& outPipe) -> bool {
        VkShaderModule vsMod = CreateShaderModule(device_, spvDir + "/" + vsFile);
        VkShaderModule psMod = CreateShaderModule(device_, spvDir + "/" + psFile);
        if (vsMod == VK_NULL_HANDLE || psMod == VK_NULL_HANDLE) {
            if (vsMod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vsMod, nullptr);
            if (psMod != VK_NULL_HANDLE) vkDestroyShaderModule(device_, psMod, nullptr);
            lastError_ = L"Failed to load graphics SPIR-V: " + s2p::Utf8ToWide(vsFile);
            LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
            return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vsMod;
        stages[0].pName = vsEntry;
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = psMod;
        stages[1].pName = psEntry;

        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (alphaBlend) {
            // Cairo ARGB32 outputs premultiplied alpha
            cba.blendEnable = VK_TRUE;
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.colorBlendOp = VK_BLEND_OP_ADD;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.alphaBlendOp = VK_BLEND_OP_ADD;
        }

        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        VkDynamicState dynStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        ds.dynamicStateCount = 2;
        ds.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &ds;
        gpci.layout = pipeLayout_;
        gpci.renderPass = renderPass_;
        gpci.subpass = 0;

        VkResult res = vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &outPipe);
        vkDestroyShaderModule(device_, vsMod, nullptr);
        vkDestroyShaderModule(device_, psMod, nullptr);
        return res == VK_SUCCESS;
    };

    return makeGfx("vs_present.spv", "vs_present", "ps_present.spv", "ps_present", false, pPresent_) &&
           makeGfx("vs_overlay.spv", "vs_overlay", "ps_overlay.spv", "ps_overlay", true, pOverlay_);
}

bool VkRenderer::loadShaders(const std::wstring& shaderDir) {
    std::string spvDir = s2p::WideToUtf8(shaderDir);
    if (!std::filesystem::exists(spvDir + "/cs_convert_input.spv")) {
        if (std::filesystem::exists("shaders_spv/cs_convert_input.spv")) spvDir = "shaders_spv";
        else if (std::filesystem::exists("build/shaders_spv/cs_convert_input.spv")) spvDir = "build/shaders_spv";
    }
    spvDir_ = spvDir;

    auto load = [&](const char* name, VkPipeline& out) {
        return createComputePipeline(spvDir + "/" + name + ".spv", name, out);
    };

    if (!load("cs_convert_input", pConvert_) ||
        !load("cs_deband", pDeband_) ||
        !load("cs_smaa_edges", pSmaaEdges_) ||
        !load("cs_smaa_weights", pSmaaWeights_) ||
        !load("cs_smaa_blend", pSmaaBlend_) ||
        !load("cs_upscale", pUpscale_) ||
        !load("cs_rcas", pRcas_) ||
        !load("cs_cmaa2_edges", pCmaa2Edges_) ||
        !load("cs_cmaa2_blend", pCmaa2Blend_) ||
        !load("cs_temporal_aa", pTemporalAA_)) {
        return false;
    }

    for (int i = 0; i < 7; ++i) {
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "artcnn_pass%d", i);
        if (!load(buf, pArtCnn_[i])) return false;
    }
    if (!load("artcnn_resolve_1x", pArtCnnResolve1x_) ||
        !load("artcnn_upscale_2x", pArtCnnUpscale2x_)) {
        return false;
    }

    for (int i = 0; i < 8; ++i) {
        char nbuf[32]{}, cbuf[32]{};
        std::snprintf(nbuf, sizeof(nbuf), "cnn_nat_pass%d", i);
        std::snprintf(cbuf, sizeof(cbuf), "cnn_crisp_pass%d", i);
        if (!load(nbuf, pNeuralNat_[i]) || !load(cbuf, pNeuralCrisp_[i])) return false;
    }

    if (!load("cs_fg_luma_mip0", pFgLuma0_) ||
        !load("cs_fg_downsample", pFgDownsample_) ||
        !load("cs_fg_flow_level", pFgFlowLevel_) ||
        !load("cs_fg_flow_smooth", pFgFlowSmooth_) ||
        !load("cs_fg_scene_cut", pFgSceneCut_) ||
        !load("cs_fg_interpolate", pFgInterpolate_)) {
        return false;
    }

    return createGraphicsPipelines(spvDir);
}

bool VkRenderer::initialize(SDL_Window* window, uint32_t width, uint32_t height,
                            const std::wstring& shaderDir, const std::wstring& modelsDir) {
    window_ = window;
    winW_ = std::max(width, 64u);
    winH_ = std::max(height, 64u);

    if (!createInstanceAndDevice(window)) return false;

    // Unified DescriptorSetLayout (b0 -> 0, s0..s1 -> 8..9, t0..t7 -> 16..23, u0 -> 32)
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back({0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                        VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    bindings.push_back({8, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                        VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    bindings.push_back({9, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                        VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    for (uint32_t i = 0; i < 8; ++i) {
        bindings.push_back({16 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    }
    bindings.push_back({32, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                        VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    dslci.bindingCount = static_cast<uint32_t>(bindings.size());
    dslci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &descLayout_) != VK_SUCCESS) {
        lastError_ = L"Failed to create Vulkan descriptor set layout";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &descLayout_;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &pipeLayout_) != VK_SUCCESS) {
        lastError_ = L"Failed to create Vulkan pipeline layout";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    // Samplers
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 16.0f;
    if (vkCreateSampler(device_, &sci, nullptr, &linearClamp_) != VK_SUCCESS) return false;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (vkCreateSampler(device_, &sci, nullptr, &pointClamp_) != VK_SUCCESS) return false;

    if (!createSwapchain(winW_, winH_, choosePresentMode(true, false))) {
        lastError_ = L"Failed to create Vulkan swapchain";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    if (!loadShaders(shaderDir)) return false;

    if (!createBuffer(uboSize_, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      uboBuf_, uboMem_, &uboMapped_)) {
        lastError_ = L"Failed to create UBO ring buffer";
        LOGE("%s", s2p::WideToUtf8(lastError_).c_str());
        return false;
    }

    // Command pools & sync
    for (int i = 0; i < kMaxFramesInFlight; ++i) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = queueFamily_;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(device_, &cpci, nullptr, &frames_[i].cmdPool) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = frames_[i].cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &cbai, &frames_[i].cmdBuf) != VK_SUCCESS) return false;

        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device_, &smci, nullptr, &frames_[i].imageAvailable) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(device_, &fci, nullptr, &frames_[i].inFlight) != VK_SUCCESS) return false;
    }

    {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = queueFamily_;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(device_, &cpci, nullptr, &ingestCmdPool_) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = ingestCmdPool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &cbai, &ingestCmdBuf_) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(device_, &fci, nullptr, &ingestFence_) != VK_SUCCESS) return false;
    }

    {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        vkCreateQueryPool(device_, &qpci, nullptr, &tsQueryPool_);
    }

    // Create tiny 1x1 dummy textures and initialize them to SHADER_READ_ONLY_OPTIMAL
    if (!createTex(1, 1, VK_FORMAT_R8_UINT, false, true, dummyR8u_) ||
        !createTex(1, 1, VK_FORMAT_R16_UINT, false, true, dummyR16u_) ||
        !createTex(1, 1, VK_FORMAT_R8G8B8A8_UINT, false, true, dummyRgba8u_) ||
        !createTex(1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, dummyRgba16f_) ||
        !createTex(1, 1, VK_FORMAT_R32_SFLOAT, true, true, fgSceneCutTex_)) {
        return false;
    }

    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(ingestCmdBuf_, &bi);
        prepareRead(ingestCmdBuf_, dummyR8u_);
        prepareRead(ingestCmdBuf_, dummyR16u_);
        prepareRead(ingestCmdBuf_, dummyRgba8u_);
        prepareRead(ingestCmdBuf_, dummyRgba16f_);
        prepareRead(ingestCmdBuf_, fgSceneCutTex_);
        vkEndCommandBuffer(ingestCmdBuf_);

        vkResetFences(device_, 1, &ingestFence_);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ingestCmdBuf_;
        VkResult subRes = vkQueueSubmit(queue_, 1, &si, ingestFence_);
        if (subRes != VK_SUCCESS) {
            LOGE("vkQueueSubmit failed (%d) during init dummy transition", static_cast<int>(subRes));
            if (subRes == VK_ERROR_DEVICE_LOST) deviceLost_ = true;
            lastError_ = L"Vulkan init queue submit failed";
            return false;
        }
        if (!waitFence(ingestFence_, "init dummy transition")) {
            lastError_ = L"Vulkan init fence wait failed";
            return false;
        }
    }

    dmlAi_.initialize(modelsDir);
    stats_.dmlStatus = dmlAi_.statusText();
    return true;
}

void VkRenderer::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        waitDeviceIdle("shutdown");
    }
    dmlAi_.shutdown();

    auto destroyPipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, p, nullptr);
        }
        p = VK_NULL_HANDLE;
    };
    destroyPipe(pConvert_);
    destroyPipe(pDeband_);
    destroyPipe(pCmaa2Edges_);
    destroyPipe(pCmaa2Blend_);
    destroyPipe(pSmaaEdges_);
    destroyPipe(pSmaaWeights_);
    destroyPipe(pSmaaBlend_);
    destroyPipe(pTemporalAA_);
    destroyPipe(pUpscale_);
    destroyPipe(pRcas_);
    for (auto& p : pArtCnn_) destroyPipe(p);
    destroyPipe(pArtCnnResolve1x_);
    destroyPipe(pArtCnnUpscale2x_);
    for (auto& p : pNeuralNat_) destroyPipe(p);
    for (auto& p : pNeuralCrisp_) destroyPipe(p);
    destroyPipe(pFgLuma0_);
    destroyPipe(pFgDownsample_);
    destroyPipe(pFgFlowLevel_);
    destroyPipe(pFgFlowSmooth_);
    destroyPipe(pFgSceneCut_);
    destroyPipe(pFgInterpolate_);
    destroyPipe(pPresent_);
    destroyPipe(pOverlay_);

    auto resetTex = [&](GpuTex& t) { t.reset(device_); };
    resetTex(dummyR8u_);
    resetTex(dummyR16u_);
    resetTex(dummyRgba8u_);
    resetTex(dummyRgba16f_);
    resetTex(overlayTex_);
    resetTex(rawTex_);
    resetTex(rawRgba_);
    resetTex(debandTex_);
    for (auto& t : cnnFeat_) resetTex(t);
    resetTex(cnnOut_);
    resetTex(cmaa2Edges_);
    resetTex(smaaEdges_);
    resetTex(smaaWeights_);
    resetTex(spatial_[0]); resetTex(spatial_[1]);
    resetTex(enhanced_[0]); resetTex(enhanced_[1]);
    resetTex(interpTex_);
    resetTex(artConv0_); resetTex(artConvPing_); resetTex(artConvPong_);
    resetTex(artConv6_); resetTex(art2xTex_);
    for (int i = 0; i < kFgLevels; ++i) {
        resetTex(fgLuma_[0][i]); resetTex(fgLuma_[1][i]);
        resetTex(fgFlow01_[i]); resetTex(fgFlow10_[i]);
    }
    resetTex(fgFlow01Smooth_);
    resetTex(fgFlow10Smooth_);
    resetTex(fgSceneCutTex_);
    resetTex(scaledTex_);
    resetTex(rcasTex_);

    if (device_ != VK_NULL_HANDLE) {
        if (rawStagingBuf_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, rawStagingBuf_, nullptr);
        if (rawStagingMem_ != VK_NULL_HANDLE) vkFreeMemory(device_, rawStagingMem_, nullptr);
        rawStagingBuf_ = VK_NULL_HANDLE; rawStagingMem_ = VK_NULL_HANDLE; rawStagingMapped_ = nullptr;

        if (uboBuf_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, uboBuf_, nullptr);
        if (uboMem_ != VK_NULL_HANDLE) vkFreeMemory(device_, uboMem_, nullptr);
        uboBuf_ = VK_NULL_HANDLE; uboMem_ = VK_NULL_HANDLE; uboMapped_ = nullptr;

        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            if (frames_[i].overlayStaging != VK_NULL_HANDLE) vkDestroyBuffer(device_, frames_[i].overlayStaging, nullptr);
            if (frames_[i].overlayStagingMem != VK_NULL_HANDLE) vkFreeMemory(device_, frames_[i].overlayStagingMem, nullptr);
            if (frames_[i].inFlight != VK_NULL_HANDLE) vkDestroyFence(device_, frames_[i].inFlight, nullptr);
            if (frames_[i].imageAvailable != VK_NULL_HANDLE) vkDestroySemaphore(device_, frames_[i].imageAvailable, nullptr);
            if (frames_[i].cmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(device_, frames_[i].cmdPool, nullptr);
            frames_[i] = {};
        }

        if (ingestFence_ != VK_NULL_HANDLE) vkDestroyFence(device_, ingestFence_, nullptr);
        if (ingestCmdPool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, ingestCmdPool_, nullptr);
        ingestFence_ = VK_NULL_HANDLE; ingestCmdPool_ = VK_NULL_HANDLE; ingestCmdBuf_ = VK_NULL_HANDLE;

        if (tsQueryPool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, tsQueryPool_, nullptr);
        tsQueryPool_ = VK_NULL_HANDLE;

        destroySwapchain();
        if (renderPass_ != VK_NULL_HANDLE) vkDestroyRenderPass(device_, renderPass_, nullptr);
        renderPass_ = VK_NULL_HANDLE;
        renderPassFormat_ = VK_FORMAT_UNDEFINED;

        if (linearClamp_ != VK_NULL_HANDLE) vkDestroySampler(device_, linearClamp_, nullptr);
        if (pointClamp_ != VK_NULL_HANDLE) vkDestroySampler(device_, pointClamp_, nullptr);
        linearClamp_ = VK_NULL_HANDLE; pointClamp_ = VK_NULL_HANDLE;

        if (pipeLayout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, pipeLayout_, nullptr);
        if (descLayout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, descLayout_, nullptr);
        pipeLayout_ = VK_NULL_HANDLE; descLayout_ = VK_NULL_HANDLE;

        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        if (surface_ != VK_NULL_HANDLE) vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void VkRenderer::resize(uint32_t width, uint32_t height) {
    if (width < 16 || height < 16) return;
    if (width != winW_ || height != winH_) {
        winW_ = width;
        winH_ = height;
        pendingResize_ = true;
    }
}

bool VkRenderer::waitFence(VkFence fence, const char* label, uint64_t timeoutNs) {
    if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) return false;
    VkResult res = vkWaitForFences(device_, 1, &fence, VK_TRUE, timeoutNs);
    if (res == VK_SUCCESS) return true;
    if (res == VK_TIMEOUT) {
        LOGW("vkWaitForFences timed out after %llums (%s)",
             static_cast<unsigned long long>(timeoutNs / 1000000ULL), label);
        return false;
    }
    LOGE("vkWaitForFences failed (%d) (%s)", static_cast<int>(res), label);
    if (res == VK_ERROR_DEVICE_LOST) {
        deviceLost_ = true;
        lastError_ = L"Vulkan device lost";
    }
    return false;
}

bool VkRenderer::waitDeviceIdle(const char* label) {
    if (device_ == VK_NULL_HANDLE) return false;
    VkResult res = vkDeviceWaitIdle(device_);
    if (res == VK_SUCCESS) return true;
    LOGE("vkDeviceWaitIdle failed (%d) (%s)", static_cast<int>(res), label);
    if (res == VK_ERROR_DEVICE_LOST) {
        deviceLost_ = true;
        lastError_ = L"Vulkan device lost";
    }
    return false;
}

void VkRenderer::beginUboSlot(int slot) {
    if (slot >= 0 && slot < kMaxFramesInFlight) {
        uboSlotBase_ = static_cast<size_t>(slot) * kUboFrameSlotSize;
        uboSlotLimit_ = uboSlotBase_ + kUboFrameSlotSize;
    } else {
        uboSlotBase_ = kUboIngestSlotOffset;
        uboSlotLimit_ = kUboTotalSize;
    }
    uboOffset_ = uboSlotBase_;
}

uint32_t VkRenderer::pushUbo(const void* data, size_t size) {
    size_t aligned = ((size + uboAlign_ - 1) / uboAlign_) * uboAlign_;
    if (uboOffset_ + aligned > uboSlotLimit_) {
        LOGW("VkRenderer UBO slot exhausted (%zu + %zu > %zu); waiting for device idle",
             uboOffset_ - uboSlotBase_, aligned, uboSlotLimit_ - uboSlotBase_);
        waitDeviceIdle("pushUbo slot exhaustion");
        uboOffset_ = uboSlotBase_;
    }
    uint32_t off = static_cast<uint32_t>(uboOffset_);
    std::memcpy(static_cast<uint8_t*>(uboMapped_) + off, data, size);
    uboOffset_ += aligned;
    return off;
}

void VkRenderer::transitionImage(VkCommandBuffer cmd, GpuTex& tex, VkImageLayout newLayout,
                                 VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                                 VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = tex.layout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = tex.image;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = 1;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
    tex.layout = newLayout;
}

void VkRenderer::prepareRead(VkCommandBuffer cmd, GpuTex& tex, bool forFragment) {
    VkPipelineStageFlags dstStage = forFragment ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (tex.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        return;
    }
    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkAccessFlags srcAcc = 0;
    if (tex.layout == VK_IMAGE_LAYOUT_GENERAL) {
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        srcAcc = VK_ACCESS_SHADER_WRITE_BIT;
    } else if (tex.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        srcAcc = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    transitionImage(cmd, tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    srcStage, dstStage, srcAcc, VK_ACCESS_SHADER_READ_BIT);
}

void VkRenderer::prepareWrite(VkCommandBuffer cmd, GpuTex& tex) {
    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkAccessFlags srcAcc = 0;
    if (tex.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        srcAcc = VK_ACCESS_SHADER_READ_BIT;
    } else if (tex.layout == VK_IMAGE_LAYOUT_GENERAL) {
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        srcAcc = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    } else if (tex.layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        srcAcc = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (tex.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        srcAcc = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    transitionImage(cmd, tex, VK_IMAGE_LAYOUT_GENERAL,
                    srcStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    srcAcc, VK_ACCESS_SHADER_WRITE_BIT);
}

void VkRenderer::copyTex(VkCommandBuffer cmd, GpuTex& src, GpuTex& dst) {
    VkPipelineStageFlags srcStg = (src.layout == VK_IMAGE_LAYOUT_GENERAL)
        ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags srcAcc = (src.layout == VK_IMAGE_LAYOUT_GENERAL) ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_MEMORY_WRITE_BIT;
    if (src.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        transitionImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        srcStg, VK_PIPELINE_STAGE_TRANSFER_BIT, srcAcc, VK_ACCESS_TRANSFER_READ_BIT);
    }
    transitionImage(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT);

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {src.w, src.h, 1};
    vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void VkRenderer::dispatchCompute(VkCommandBuffer cmd, VkPipeline pipe,
                                 uint32_t uboOffset, uint32_t uboSize,
                                 const VkImageView* srvs, uint32_t srvCount,
                                 VkImageView uav,
                                 uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);

    VkDescriptorBufferInfo bufInfo{uboBuf_, uboOffset, uboSize};
    VkDescriptorImageInfo samp0{linearClamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo samp1{pointClamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo srvInfos[8]{};
    VkDescriptorImageInfo uavInfo{VK_NULL_HANDLE, uav, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[12]{};
    uint32_t wc = 0;

    if (uboSize > 0) {
        writes[wc] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[wc].dstBinding = 0;
        writes[wc].descriptorCount = 1;
        writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[wc].pBufferInfo = &bufInfo;
        wc++;
    }

    writes[wc] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[wc].dstBinding = 8;
    writes[wc].descriptorCount = 1;
    writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[wc].pImageInfo = &samp0;
    wc++;

    writes[wc] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[wc].dstBinding = 9;
    writes[wc].descriptorCount = 1;
    writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[wc].pImageInfo = &samp1;
    wc++;

    for (uint32_t i = 0; i < srvCount && i < 8; ++i) {
        srvInfos[i] = {VK_NULL_HANDLE, srvs[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        writes[wc] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[wc].dstBinding = 16 + i;
        writes[wc].descriptorCount = 1;
        writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[wc].pImageInfo = &srvInfos[i];
        wc++;
    }

    if (uav != VK_NULL_HANDLE) {
        writes[wc] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[wc].dstBinding = 32;
        writes[wc].descriptorCount = 1;
        writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[wc].pImageInfo = &uavInfo;
        wc++;
    }

    pfnCmdPushDescriptorSet_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, wc, writes);
    vkCmdDispatch(cmd, gx, gy, gz);
}

bool VkRenderer::ensureInputResources(uint32_t w, uint32_t h, CapturePixelFormat fmt) {
    uint32_t rw = w, rh = h;
    VkFormat rfmt = VK_FORMAT_R8_UINT;
    uint32_t bpp = 1;
    switch (fmt) {
        case CapturePixelFormat::NV12:   rw = w; rh = h + h / 2; rfmt = VK_FORMAT_R8_UINT; bpp = 1; break;
        case CapturePixelFormat::YUY2:   rw = w / 2; rh = h;     rfmt = VK_FORMAT_R8G8B8A8_UINT; bpp = 4; break;
        case CapturePixelFormat::P010:   rw = w; rh = h + h / 2; rfmt = VK_FORMAT_R16_UINT; bpp = 2; break;
        case CapturePixelFormat::BGRA32: rw = w; rh = h;         rfmt = VK_FORMAT_B8G8R8A8_UNORM; bpp = 4; break;
        case CapturePixelFormat::BGR24:  rw = w * 3; rh = h;     rfmt = VK_FORMAT_R8_UINT; bpp = 1; break;
        default: return false;
    }

    size_t neededStaging = static_cast<size_t>(rw) * rh * bpp;
    bool needRawStaging = (neededStaging > rawStagingSize_);
    bool needRawTex = (!rawTex_.image || rawTexW_ != rw || rawTexH_ != rh || rawFormat_ != fmt);
    bool needPipelineTex = (inW_ != w || inH_ != h || !rawRgba_.image);
    if ((needRawStaging && rawStagingBuf_ != VK_NULL_HANDLE) ||
        (needRawTex && rawTex_.image != VK_NULL_HANDLE) ||
        (needPipelineTex && rawRgba_.image != VK_NULL_HANDLE)) {
        if (!waitDeviceIdle("ensureInputResources")) return false;
    }

    if (needRawStaging) {
        if (rawStagingBuf_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, rawStagingBuf_, nullptr);
        if (rawStagingMem_ != VK_NULL_HANDLE) vkFreeMemory(device_, rawStagingMem_, nullptr);
        rawStagingBuf_ = VK_NULL_HANDLE; rawStagingMem_ = VK_NULL_HANDLE; rawStagingMapped_ = nullptr;
        if (!createBuffer(neededStaging, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          rawStagingBuf_, rawStagingMem_, &rawStagingMapped_)) {
            return false;
        }
        rawStagingSize_ = neededStaging;
    }

    if (needRawTex) {
        if (!createTex(rw, rh, rfmt, false, true, rawTex_)) return false;
        rawTexW_ = rw;
        rawTexH_ = rh;
        rawFormat_ = fmt;
    }

    if (!needPipelineTex) {
        return true;
    }

    inW_ = w;
    inH_ = h;
    stats_.inWidth = w;
    stats_.inHeight = h;
    frameCount_ = 0;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    flowFrames_ = 0;
    taaResetPending_ = true;

    artConv0_.reset(device_);
    artConvPing_.reset(device_);
    artConvPong_.reset(device_);
    artConv6_.reset(device_);
    art2xTex_.reset(device_);

    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, rawRgba_)) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, debandTex_)) return false;
    for (int i = 0; i < 7; ++i) {
        if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, cnnFeat_[i])) return false;
    }
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, cnnOut_)) return false;
    if (!createTex(w, h, VK_FORMAT_R16_UINT, true, true, cmaa2Edges_)) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16_SFLOAT, true, true, smaaEdges_)) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, smaaWeights_)) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, spatial_[0])) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, spatial_[1])) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, enhanced_[0])) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, enhanced_[1])) return false;
    if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, interpTex_)) return false;

    uint32_t pw = std::max(w / 2, 16u);
    uint32_t ph = std::max(h / 2, 16u);
    for (int lvl = 0; lvl < kFgLevels; ++lvl) {
        if (!createTex(pw, ph, VK_FORMAT_R16_SFLOAT, true, true, fgLuma_[0][lvl])) return false;
        if (!createTex(pw, ph, VK_FORMAT_R16_SFLOAT, true, true, fgLuma_[1][lvl])) return false;
        if (!createTex(pw, ph, VK_FORMAT_R16G16_SFLOAT, true, true, fgFlow01_[lvl])) return false;
        if (!createTex(pw, ph, VK_FORMAT_R16G16_SFLOAT, true, true, fgFlow10_[lvl])) return false;
        if (lvl == 0) {
            if (!createTex(pw, ph, VK_FORMAT_R16G16_SFLOAT, true, true, fgFlow01Smooth_)) return false;
            if (!createTex(pw, ph, VK_FORMAT_R16G16_SFLOAT, true, true, fgFlow10Smooth_)) return false;
        }
        pw = std::max(pw / 2, 8u);
        ph = std::max(ph / 2, 8u);
    }

    return true;
}

bool VkRenderer::ensureArtCnnResources(uint32_t w, uint32_t h, bool need2xOut) {
    if (!artConv0_.image || artConv6_.w != w || artConv6_.h != h) {
        if (!createTex(w * 2, h * 2, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, artConv0_)) return false;
        if (!createTex(w * 2, h * 2, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, artConvPing_)) return false;
        if (!createTex(w * 2, h * 2, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, artConvPong_)) return false;
        if (!createTex(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, artConv6_)) return false;
    }
    if (need2xOut && (!art2xTex_.image || art2xTex_.w != w * 2 || art2xTex_.h != h * 2)) {
        if (!createTex(w * 2, h * 2, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, art2xTex_)) return false;
    }
    return true;
}

bool VkRenderer::ensureOutputResources(uint32_t outW, uint32_t outH) {
    uint32_t targetW = std::max(outW, 16u);
    uint32_t targetH = std::max(outH, 16u);
    if (outW_ == targetW && outH_ == targetH && scaledTex_.image && rcasTex_.image) {
        return true;
    }
    if (scaledTex_.image != VK_NULL_HANDLE || rcasTex_.image != VK_NULL_HANDLE) {
        if (!waitDeviceIdle("ensureOutputResources")) return false;
    }
    outW_ = targetW;
    outH_ = targetH;
    stats_.outWidth = outW_;
    stats_.outHeight = outH_;
    if (!createTex(outW_, outH_, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, scaledTex_)) return false;
    if (!createTex(outW_, outH_, VK_FORMAT_R16G16B16A16_SFLOAT, true, true, rcasTex_)) return false;
    return true;
}

bool VkRenderer::ensureOverlayResources(uint32_t w, uint32_t h) {
    uint32_t tw = std::max(w, 16u);
    uint32_t th = std::max(h, 16u);
    if (!overlayTex_.image || overlayTex_.w != tw || overlayTex_.h != th) {
        if (overlayTex_.image != VK_NULL_HANDLE) {
            if (!waitDeviceIdle("ensureOverlayResources")) return false;
        }
        if (!createTex(tw, th, VK_FORMAT_B8G8R8A8_UNORM, false, true, overlayTex_)) return false;
    }
    size_t needed = static_cast<size_t>(tw) * th * 4;
    auto& f = frames_[curFrame_];
    if (needed > f.overlayStagingSize) {
        if (f.overlayStaging != VK_NULL_HANDLE) vkDestroyBuffer(device_, f.overlayStaging, nullptr);
        if (f.overlayStagingMem != VK_NULL_HANDLE) vkFreeMemory(device_, f.overlayStagingMem, nullptr);
        f.overlayStaging = VK_NULL_HANDLE; f.overlayStagingMem = VK_NULL_HANDLE; f.overlayStagingMapped = nullptr;
        if (!createBuffer(needed, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          f.overlayStaging, f.overlayStagingMem, &f.overlayStagingMapped)) {
            return false;
        }
        f.overlayStagingSize = needed;
    }
    return true;
}

void VkRenderer::runDeband(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, uint32_t pipeUboOff) {
    prepareRead(cmd, inTex);
    prepareWrite(cmd, outTex);
    VkImageView srvs[] = { inTex.view };
    dispatchCompute(cmd, pDeband_, pipeUboOff, sizeof(PipelineCBData), srvs, 1, outTex.view,
                    DivUp(inW_, 16), DivUp(inH_, 16));
}

void VkRenderer::runNeuralNativeAA(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex,
                                   bool crispModel, float strength) {
    NeuralCBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.strength = strength;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    auto* pipes = crispModel ? pNeuralCrisp_ : pNeuralNat_;
    const uint32_t gx = DivUp(inW_, 8);
    const uint32_t gy = DivUp(inH_, 8);

    for (int i = 0; i < 7; ++i) {
        GpuTex& src = (i == 0) ? inTex : cnnFeat_[i - 1];
        prepareRead(cmd, src);
        prepareWrite(cmd, cnnFeat_[i]);
        VkImageView srvs[] = { src.view };
        dispatchCompute(cmd, pipes[i], uboOff, sizeof(cb), srvs, 1, cnnFeat_[i].view, gx, gy);
    }

    prepareRead(cmd, inTex);
    for (int i = 0; i < 7; ++i) prepareRead(cmd, cnnFeat_[i]);
    prepareWrite(cmd, outTex);
    VkImageView finalSrvs[8] = {
        inTex.view,
        cnnFeat_[0].view, cnnFeat_[1].view, cnnFeat_[2].view,
        cnnFeat_[3].view, cnnFeat_[4].view, cnnFeat_[5].view,
        cnnFeat_[6].view
    };
    dispatchCompute(cmd, pipes[7], uboOff, sizeof(cb), finalSrvs, 8, outTex.view, gx, gy);
}

void VkRenderer::runArtCnnCore(VkCommandBuffer cmd, GpuTex& inTex, float strength) {
    NeuralCBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.strength = strength;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    const uint32_t gx = DivUp(inW_, 8);
    const uint32_t gy = DivUp(inH_, 8);

    prepareRead(cmd, inTex);
    prepareWrite(cmd, artConv0_);
    {
        VkImageView s[] = { inTex.view };
        dispatchCompute(cmd, pArtCnn_[0], uboOff, sizeof(cb), s, 1, artConv0_.view, gx, gy);
    }

    for (int i = 1; i <= 5; ++i) {
        GpuTex& src = (i == 1) ? artConv0_ : ((i % 2 == 0) ? artConvPing_ : artConvPong_);
        GpuTex& dst = (i % 2 == 1) ? artConvPing_ : artConvPong_;
        prepareRead(cmd, src);
        prepareWrite(cmd, dst);
        VkImageView s[] = { src.view };
        dispatchCompute(cmd, pArtCnn_[i], uboOff, sizeof(cb), s, 1, dst.view, gx, gy);
    }

    prepareRead(cmd, artConvPing_);
    prepareRead(cmd, artConv0_);
    prepareWrite(cmd, artConv6_);
    {
        VkImageView s[2] = { artConvPing_.view, artConv0_.view };
        dispatchCompute(cmd, pArtCnn_[6], uboOff, sizeof(cb), s, 2, artConv6_.view, gx, gy);
    }
}

void VkRenderer::runArtCnn1x(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, float strength) {
    if (!ensureArtCnnResources(inW_, inH_, false)) return;
    runArtCnnCore(cmd, inTex, strength);

    NeuralCBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.strength = strength;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    prepareRead(cmd, inTex);
    prepareRead(cmd, artConv6_);
    prepareWrite(cmd, outTex);
    VkImageView s[2] = { inTex.view, artConv6_.view };
    dispatchCompute(cmd, pArtCnnResolve1x_, uboOff, sizeof(cb), s, 2, outTex.view,
                    DivUp(inW_, 16), DivUp(inH_, 16));
}

bool VkRenderer::runArtCnn2x(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& out2x) {
    if (!ensureArtCnnResources(inW_, inH_, true)) return false;
    runArtCnnCore(cmd, inTex, 1.0f);

    NeuralCBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.strength = 1.0f;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    prepareRead(cmd, inTex);
    prepareRead(cmd, artConv6_);
    prepareWrite(cmd, out2x);
    VkImageView s[2] = { inTex.view, artConv6_.view };
    dispatchCompute(cmd, pArtCnnUpscale2x_, uboOff, sizeof(cb), s, 2, out2x.view,
                    DivUp(inW_ * 2, 16), DivUp(inH_ * 2, 16));
    return true;
}

void VkRenderer::runCmaa2(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex) {
    Cmaa2CBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.edgeThreshold = 0.070f;
    cb.localContrast = 0.16f;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    const uint32_t gx = DivUp(inW_, 16);
    const uint32_t gy = DivUp(inH_, 16);

    prepareRead(cmd, inTex);
    prepareWrite(cmd, cmaa2Edges_);
    {
        VkImageView s[] = { inTex.view };
        dispatchCompute(cmd, pCmaa2Edges_, uboOff, sizeof(cb), s, 1, cmaa2Edges_.view, gx, gy);
    }

    prepareRead(cmd, cmaa2Edges_);
    prepareWrite(cmd, outTex);
    {
        VkImageView s[2] = { inTex.view, cmaa2Edges_.view };
        dispatchCompute(cmd, pCmaa2Blend_, uboOff, sizeof(cb), s, 2, outTex.view, gx, gy);
    }
}

void VkRenderer::runSmaa(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, uint32_t pipeUboOff) {
    const uint32_t gx = DivUp(inW_, 16);
    const uint32_t gy = DivUp(inH_, 16);

    prepareRead(cmd, inTex);
    prepareWrite(cmd, smaaEdges_);
    {
        VkImageView s1[] = { inTex.view };
        dispatchCompute(cmd, pSmaaEdges_, pipeUboOff, sizeof(PipelineCBData), s1, 1, smaaEdges_.view, gx, gy);
    }

    prepareRead(cmd, smaaEdges_);
    prepareWrite(cmd, smaaWeights_);
    {
        VkImageView s2[] = { inTex.view, smaaEdges_.view };
        dispatchCompute(cmd, pSmaaWeights_, pipeUboOff, sizeof(PipelineCBData), s2, 2, smaaWeights_.view, gx, gy);
    }

    prepareRead(cmd, smaaWeights_);
    prepareWrite(cmd, outTex);
    {
        VkImageView s3[] = { inTex.view, smaaEdges_.view, smaaWeights_.view };
        dispatchCompute(cmd, pSmaaBlend_, pipeUboOff, sizeof(PipelineCBData), s3, 3, outTex.view, gx, gy);
    }
}

void VkRenderer::runOpticalFlowPyramid(VkCommandBuffer cmd, const AppSettings& settings) {
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    auto pushFg = [&](uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, bool hasCoarse, float maxFlow) {
        FrameGenCBData cb{};
        cb.srcSize[0] = sw; cb.srcSize[1] = sh;
        cb.dstSize[0] = dw; cb.dstSize[1] = dh;
        cb.hasCoarse = hasCoarse ? 1u : 0u;
        cb.hudProtect = settings.fgHudProtect ? 1u : 0u;
        cb.alpha = 0.5f;
        cb.smoothness = settings.fgFlowSmoothness;
        cb.sceneCutThr = settings.fgSceneCutThreshold;
        cb.maxFlowPx = maxFlow;
        return pushUbo(&cb, sizeof(cb));
    };

    prepareRead(cmd, spatial_[curr]);
    prepareWrite(cmd, fgLuma_[curr][0]);
    {
        uint32_t ubo = pushFg(inW_, inH_, fgLuma_[curr][0].w, fgLuma_[curr][0].h, false, 0.0f);
        VkImageView s[] = { spatial_[curr].view };
        dispatchCompute(cmd, pFgLuma0_, ubo, sizeof(FrameGenCBData), s, 1, fgLuma_[curr][0].view,
                        DivUp(fgLuma_[curr][0].w, 16), DivUp(fgLuma_[curr][0].h, 16));
    }

    for (int lvl = 1; lvl < kFgLevels; ++lvl) {
        prepareRead(cmd, fgLuma_[curr][lvl - 1]);
        prepareWrite(cmd, fgLuma_[curr][lvl]);
        uint32_t ubo = pushFg(fgLuma_[curr][lvl - 1].w, fgLuma_[curr][lvl - 1].h,
                              fgLuma_[curr][lvl].w, fgLuma_[curr][lvl].h, false, 0.0f);
        VkImageView ds[] = { fgLuma_[curr][lvl - 1].view };
        dispatchCompute(cmd, pFgDownsample_, ubo, sizeof(FrameGenCBData), ds, 1, fgLuma_[curr][lvl].view,
                        DivUp(fgLuma_[curr][lvl].w, 16), DivUp(fgLuma_[curr][lvl].h, 16));
    }

    flowFrames_++;
    if (flowFrames_ < 2) {
        flowComputedForCurrent_ = false;
        return;
    }

    {
        const int cLvl = kFgLevels - 1;
        prepareRead(cmd, fgLuma_[prev][cLvl]);
        prepareRead(cmd, fgLuma_[curr][cLvl]);
        prepareWrite(cmd, fgSceneCutTex_);
        uint32_t ubo = pushFg(fgLuma_[prev][cLvl].w, fgLuma_[prev][cLvl].h, 1, 1, false, 0.0f);
        VkImageView s[] = { fgLuma_[prev][cLvl].view, fgLuma_[curr][cLvl].view };
        dispatchCompute(cmd, pFgSceneCut_, ubo, sizeof(FrameGenCBData), s, 2, fgSceneCutTex_.view, 1, 1);
    }

    for (int lvl = kFgLevels - 1; lvl >= 0; --lvl) {
        bool hasCoarse = (lvl < kFgLevels - 1);
        uint32_t sw = hasCoarse ? fgFlow01_[lvl + 1].w : fgFlow01_[lvl].w;
        uint32_t sh = hasCoarse ? fgFlow01_[lvl + 1].h : fgFlow01_[lvl].h;
        uint32_t dw = fgFlow01_[lvl].w;
        uint32_t dh = fgFlow01_[lvl].h;
        float maxFlow = static_cast<float>(std::max(dw, dh)) * 0.08f;
        uint32_t ubo = pushFg(sw, sh, dw, dh, hasCoarse, maxFlow);

        prepareRead(cmd, fgLuma_[prev][lvl]);
        prepareRead(cmd, fgLuma_[curr][lvl]);
        if (hasCoarse) {
            prepareRead(cmd, fgFlow01_[lvl + 1]);
            prepareRead(cmd, fgFlow10_[lvl + 1]);
        }

        prepareWrite(cmd, fgFlow01_[lvl]);
        VkImageView sf[3] = {
            fgLuma_[prev][lvl].view,
            fgLuma_[curr][lvl].view,
            hasCoarse ? fgFlow01_[lvl + 1].view : dummyRgba16f_.view
        };
        dispatchCompute(cmd, pFgFlowLevel_, ubo, sizeof(FrameGenCBData), sf, 3, fgFlow01_[lvl].view,
                        DivUp(dw, 16), DivUp(dh, 16));

        prepareWrite(cmd, fgFlow10_[lvl]);
        VkImageView sb[3] = {
            fgLuma_[curr][lvl].view,
            fgLuma_[prev][lvl].view,
            hasCoarse ? fgFlow10_[lvl + 1].view : dummyRgba16f_.view
        };
        dispatchCompute(cmd, pFgFlowLevel_, ubo, sizeof(FrameGenCBData), sb, 3, fgFlow10_[lvl].view,
                        DivUp(dw, 16), DivUp(dh, 16));
    }

    {
        uint32_t fw = fgFlow01_[0].w, fh = fgFlow01_[0].h;
        uint32_t ubo = pushFg(fw, fh, fw, fh, false, 0.0f);

        prepareRead(cmd, fgFlow01_[0]);
        prepareRead(cmd, fgLuma_[prev][0]);
        prepareWrite(cmd, fgFlow01Smooth_);
        VkImageView s0[] = { fgFlow01_[0].view, fgLuma_[prev][0].view };
        dispatchCompute(cmd, pFgFlowSmooth_, ubo, sizeof(FrameGenCBData), s0, 2, fgFlow01Smooth_.view,
                        DivUp(fw, 16), DivUp(fh, 16));

        prepareRead(cmd, fgFlow10_[0]);
        prepareRead(cmd, fgLuma_[curr][0]);
        prepareWrite(cmd, fgFlow10Smooth_);
        VkImageView s1[] = { fgFlow10_[0].view, fgLuma_[curr][0].view };
        dispatchCompute(cmd, pFgFlowSmooth_, ubo, sizeof(FrameGenCBData), s1, 2, fgFlow10Smooth_.view,
                        DivUp(fw, 16), DivUp(fh, 16));
    }

    flowComputedForCurrent_ = true;
}

void VkRenderer::runTemporalAA(VkCommandBuffer cmd, const AppSettings& settings) {
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    TemporalAACBData cb{};
    cb.size[0] = inW_;
    cb.size[1] = inH_;
    cb.flowSize[0] = fgFlow10Smooth_.w;
    cb.flowSize[1] = fgFlow10Smooth_.h;
    cb.strength = settings.taaStrength;
    cb.sceneCutThr = settings.fgSceneCutThreshold;
    cb.hudProtect = settings.fgHudProtect ? 1u : 0u;
    cb.resetHistory = (!flowComputedForCurrent_ || taaResetPending_) ? 1u : 0u;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    prepareRead(cmd, spatial_[curr]);
    prepareRead(cmd, enhanced_[prev]);
    prepareRead(cmd, fgFlow01Smooth_);
    prepareRead(cmd, fgFlow10Smooth_);
    prepareRead(cmd, fgSceneCutTex_);
    prepareRead(cmd, spatial_[prev]);
    prepareWrite(cmd, enhanced_[curr]);

    VkImageView srvs[6] = {
        spatial_[curr].view,
        enhanced_[prev].view,
        fgFlow01Smooth_.view,
        fgFlow10Smooth_.view,
        fgSceneCutTex_.view,
        spatial_[prev].view
    };
    dispatchCompute(cmd, pTemporalAA_, uboOff, sizeof(cb), srvs, 6, enhanced_[curr].view,
                    DivUp(inW_, 16), DivUp(inH_, 16));
    taaResetPending_ = false;
}

void VkRenderer::runFrameGenInterpolate(VkCommandBuffer cmd, const AppSettings& settings) {
    if (!flowComputedForCurrent_ || frameCount_ < 2) {
        fgComputedForCurrent_ = false;
        return;
    }
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    FrameGenCBData cb{};
    cb.srcSize[0] = fgFlow01Smooth_.w;
    cb.srcSize[1] = fgFlow01Smooth_.h;
    cb.dstSize[0] = inW_;
    cb.dstSize[1] = inH_;
    cb.hudProtect = settings.fgHudProtect ? 1u : 0u;
    cb.alpha = 0.5f;
    cb.smoothness = settings.fgFlowSmoothness;
    cb.sceneCutThr = settings.fgSceneCutThreshold;
    uint32_t uboOff = pushUbo(&cb, sizeof(cb));

    prepareRead(cmd, enhanced_[prev]);
    prepareRead(cmd, enhanced_[curr]);
    prepareRead(cmd, fgFlow01Smooth_);
    prepareRead(cmd, fgFlow10Smooth_);
    prepareRead(cmd, fgSceneCutTex_);
    prepareWrite(cmd, interpTex_);

    VkImageView si[] = {
        enhanced_[prev].view,
        enhanced_[curr].view,
        fgFlow01Smooth_.view,
        fgFlow10Smooth_.view,
        fgSceneCutTex_.view
    };
    dispatchCompute(cmd, pFgInterpolate_, uboOff, sizeof(cb), si, 5, interpTex_.view,
                    DivUp(inW_, 16), DivUp(inH_, 16));
    fgComputedForCurrent_ = true;
}

void VkRenderer::ingestCapturedFrame(const CapturedFrame& frame, const AppSettings& settings) {
    if (device_ == VK_NULL_HANDLE || deviceLost_ || frame.data.empty() || frame.width == 0 || frame.height == 0) return;

    if (!waitFence(ingestFence_, "ingestCapturedFrame")) {
        return;
    }
    beginUboSlot(kMaxFramesInFlight);

    if (ingestSubmitted_ && tsQueryPool_ != VK_NULL_HANDLE && tsQueryReady_) {
        uint64_t ts[2]{};
        if (vkGetQueryPoolResults(device_, tsQueryPool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            if (ts[1] > ts[0] && devProps_.limits.timestampPeriod > 0.0f) {
                double ms = static_cast<double>(ts[1] - ts[0]) *
                            static_cast<double>(devProps_.limits.timestampPeriod) / 1e6;
                stats_.gpuTimeMs = (stats_.gpuTimeMs <= 0.001) ? ms : (stats_.gpuTimeMs * 0.85 + ms * 0.15);
            }
        }
        tsQueryReady_ = false;
    }

    if (!ensureInputResources(frame.width, frame.height, frame.format)) return;

    if (lastAaMode_ != settings.aaMode || lastTaaEnabled_ != settings.temporalAAEnabled) {
        taaResetPending_ = true;
        lastAaMode_ = settings.aaMode;
        lastTaaEnabled_ = settings.temporalAAEnabled;
    }

    // Copy raw bytes into staging buffer
    uint32_t bpp = (frame.format == CapturePixelFormat::P010) ? 2 :
                   ((frame.format == CapturePixelFormat::YUY2 || frame.format == CapturePixelFormat::BGRA32) ? 4 : 1);
    uint32_t dstRowBytes = rawTexW_ * bpp;
    uint32_t srcRowBytes = frame.stride;
    uint8_t* dst = static_cast<uint8_t*>(rawStagingMapped_);
    const uint8_t* src = frame.data.data();

    if (srcRowBytes == dstRowBytes && frame.data.size() >= static_cast<size_t>(dstRowBytes) * rawTexH_) {
        std::memcpy(dst, src, static_cast<size_t>(dstRowBytes) * rawTexH_);
    } else {
        uint32_t copyRow = std::min(dstRowBytes, srcRowBytes);
        for (uint32_t y = 0; y < rawTexH_; ++y) {
            size_t off = static_cast<size_t>(y) * srcRowBytes;
            if (off + copyRow <= frame.data.size()) {
                std::memcpy(dst + static_cast<size_t>(y) * dstRowBytes, src + off, copyRow);
            }
        }
    }

    vkResetCommandPool(device_, ingestCmdPool_, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ingestCmdBuf_, &bi);

    if (tsQueryPool_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(ingestCmdBuf_, tsQueryPool_, 0, 2);
        vkCmdWriteTimestamp(ingestCmdBuf_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsQueryPool_, 0);
    }

    // Upload staging -> rawTex_
    transitionImage(ingestCmdBuf_, rawTex_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {rawTexW_, rawTexH_, 1};
    vkCmdCopyBufferToImage(ingestCmdBuf_, rawStagingBuf_, rawTex_.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    prepareRead(ingestCmdBuf_, rawTex_);

    frameIdx_++;
    PipelineCBData pcb{};
    pcb.inSize[0] = inW_;
    pcb.inSize[1] = inH_;
    pcb.outSize[0] = inW_;
    pcb.outSize[1] = inH_;
    pcb.format = static_cast<uint32_t>(frame.format);
    pcb.colorRange = static_cast<uint32_t>(settings.colorRange);
    pcb.hdrTonemap = settings.hdrTonemap ? 1u : 0u;
    pcb.guidedChroma = settings.guidedChroma ? 1u : 0u;
    pcb.debandStrength = settings.debandStrength;
    pcb.frameIdx = frameIdx_;
    uint32_t pipeUbo = pushUbo(&pcb, sizeof(pcb));

    // Convert input -> rawRgba_
    prepareWrite(ingestCmdBuf_, rawRgba_);
    {
        VkImageView srvs[4] = {
            (frame.format == CapturePixelFormat::NV12 || frame.format == CapturePixelFormat::BGR24) ? rawTex_.view : dummyR8u_.view,
            (frame.format == CapturePixelFormat::P010) ? rawTex_.view : dummyR16u_.view,
            (frame.format == CapturePixelFormat::YUY2) ? rawTex_.view : dummyRgba8u_.view,
            (frame.format == CapturePixelFormat::BGRA32) ? rawTex_.view : dummyRgba16f_.view
        };
        dispatchCompute(ingestCmdBuf_, pConvert_, pipeUbo, sizeof(pcb), srvs, 4, rawRgba_.view,
                        DivUp(inW_, 16), DivUp(inH_, 16));
    }

    GpuTex* cleanIn = &rawRgba_;
    if (settings.debandStrength > 0.005f) {
        runDeband(ingestCmdBuf_, rawRgba_, debandTex_, pipeUbo);
        cleanIn = &debandTex_;
    }

    currSlot_ = 1 - currSlot_;
    frameCount_++;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    stats_.hasSignal = true;
    stats_.directMLActive = false;

    switch (settings.aaMode) {
        case AntiAliasMode::Off:
            copyTex(ingestCmdBuf_, *cleanIn, spatial_[currSlot_]);
            break;
        case AntiAliasMode::ArtCNN_SSAA:
        case AntiAliasMode::DirectML_ONNX: // Graceful fallback to ArtCNN on Linux
            runArtCnn1x(ingestCmdBuf_, *cleanIn, spatial_[currSlot_], settings.aiStrength);
            break;
        case AntiAliasMode::ArtCNN_Plus_CMAA2:
            runArtCnn1x(ingestCmdBuf_, *cleanIn, cnnOut_, settings.aiStrength);
            runCmaa2(ingestCmdBuf_, cnnOut_, spatial_[currSlot_]);
            break;
        case AntiAliasMode::CMAA2:
            runCmaa2(ingestCmdBuf_, *cleanIn, spatial_[currSlot_]);
            break;
        case AntiAliasMode::AI_CNN_Natural:
            runNeuralNativeAA(ingestCmdBuf_, *cleanIn, spatial_[currSlot_], false, settings.aiStrength);
            break;
        case AntiAliasMode::AI_CNN_Crisp:
            runNeuralNativeAA(ingestCmdBuf_, *cleanIn, spatial_[currSlot_], true, settings.aiStrength);
            break;
        case AntiAliasMode::AI_CNN_Plus_SMAA:
            runNeuralNativeAA(ingestCmdBuf_, *cleanIn, cnnOut_, false, settings.aiStrength);
            runSmaa(ingestCmdBuf_, cnnOut_, spatial_[currSlot_], pipeUbo);
            break;
        case AntiAliasMode::SMAA_1x:
            runSmaa(ingestCmdBuf_, *cleanIn, spatial_[currSlot_], pipeUbo);
            break;
        default:
            copyTex(ingestCmdBuf_, *cleanIn, spatial_[currSlot_]);
            break;
    }

    const bool wantTaa = settings.temporalAAEnabled && settings.taaStrength > 0.005f;
    if (wantTaa || settings.frameGenEnabled) {
        runOpticalFlowPyramid(ingestCmdBuf_, settings);
    } else {
        flowFrames_ = 0;
    }

    if (wantTaa) {
        runTemporalAA(ingestCmdBuf_, settings);
        stats_.temporalAAActive = flowComputedForCurrent_;
    } else {
        copyTex(ingestCmdBuf_, spatial_[currSlot_], enhanced_[currSlot_]);
        stats_.temporalAAActive = false;
    }

    if (settings.frameGenEnabled) {
        runFrameGenInterpolate(ingestCmdBuf_, settings);
        stats_.frameGenActive = fgComputedForCurrent_;
    } else {
        stats_.frameGenActive = false;
    }

    if (tsQueryPool_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(ingestCmdBuf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, tsQueryPool_, 1);
        tsQueryReady_ = true;
    }

    vkEndCommandBuffer(ingestCmdBuf_);

    vkResetFences(device_, 1, &ingestFence_);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ingestCmdBuf_;
    VkResult subRes = vkQueueSubmit(queue_, 1, &si, ingestFence_);
    if (subRes == VK_SUCCESS) {
        ingestSubmitted_ = true;
    } else {
        LOGE("vkQueueSubmit failed (%d) in ingestCapturedFrame", static_cast<int>(subRes));
        if (subRes == VK_ERROR_DEVICE_LOST) {
            deviceLost_ = true;
            lastError_ = L"Vulkan device lost";
        }
    }
}

void VkRenderer::computeDstRect(const AppSettings& settings, float outRect[4],
                                uint32_t& outW, uint32_t& outH) const {
    if (inW_ == 0 || inH_ == 0 || winW_ == 0 || winH_ == 0) {
        outRect[0] = 0.0f; outRect[1] = 0.0f; outRect[2] = 1.0f; outRect[3] = 1.0f;
        outW = std::max(winW_, 16u);
        outH = std::max(winH_, 16u);
        return;
    }

    float dw = static_cast<float>(winW_);
    float dh = static_cast<float>(winH_);
    float srcAspect = static_cast<float>(inW_) / static_cast<float>(inH_);
    float dstAspect = dw / dh;

    float rw = dw, rh = dh;
    if (settings.scaleLayout == ScaleLayout::Native1to1) {
        rw = std::min(static_cast<float>(inW_), dw);
        rh = std::min(static_cast<float>(inH_), dh);
        if (rw < static_cast<float>(inW_) || rh < static_cast<float>(inH_)) {
            if (dstAspect > srcAspect) { rh = dh; rw = rh * srcAspect; }
            else { rw = dw; rh = rw / srcAspect; }
        }
    } else if (settings.scaleLayout == ScaleLayout::FitAspect) {
        if (dstAspect > srcAspect) {
            rh = dh;
            rw = rh * srcAspect;
        } else {
            rw = dw;
            rh = rw / srcAspect;
        }
    } else {
        rw = dw;
        rh = dh;
    }

    float x0 = (dw - rw) * 0.5f / dw;
    float y0 = (dh - rh) * 0.5f / dh;
    float x1 = x0 + rw / dw;
    float y1 = y0 + rh / dh;

    outRect[0] = x0; outRect[1] = y0; outRect[2] = x1; outRect[3] = y1;
    outW = std::max<uint32_t>(16u, static_cast<uint32_t>(std::round(rw)));
    outH = std::max<uint32_t>(16u, static_cast<uint32_t>(std::round(rh)));
}

bool VkRenderer::renderAndPresent(bool useInterpolated, const AppSettings& settings,
                                  const uint8_t* overlayBgra, uint32_t overlayW, uint32_t overlayH,
                                  bool allowTearing, bool vsync) {
    if (device_ == VK_NULL_HANDLE || deviceLost_) return false;

    VkPresentModeKHR desiredMode = choosePresentMode(allowTearing, vsync);
    if (swapchain_ == VK_NULL_HANDLE || pendingResize_ || desiredMode != activePresentMode_) {
        if (!waitDeviceIdle("swapchain recreate")) return false;
        destroySwapchain();
        if (!createSwapchain(winW_, winH_, desiredMode)) {
            pendingResize_ = true;
            return false;
        }
        pendingResize_ = false;
    }

    FrameSync& f = frames_[curFrame_];
    if (!waitFence(f.inFlight, "renderAndPresent frame fence")) {
        return false;
    }
    beginUboSlot(curFrame_);

    uint32_t imgIdx = 0;
    VkResult acq = vkAcquireNextImageKHR(device_, swapchain_, kAcquireTimeoutNs, f.imageAvailable, VK_NULL_HANDLE, &imgIdx);
    if (acq == VK_TIMEOUT || acq == VK_NOT_READY) {
        LOGW("vkAcquireNextImageKHR timed out (%d); skipping frame", static_cast<int>(acq));
        return false;
    }
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        if (!waitDeviceIdle("swapchain OUT_OF_DATE")) return false;
        destroySwapchain();
        if (!createSwapchain(winW_, winH_, desiredMode)) {
            pendingResize_ = true;
        } else {
            pendingResize_ = false;
        }
        return false;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        LOGE("vkAcquireNextImageKHR failed (%d)", static_cast<int>(acq));
        if (acq == VK_ERROR_DEVICE_LOST) {
            deviceLost_ = true;
            lastError_ = L"Vulkan device lost";
        }
        return false;
    }

    vkResetFences(device_, 1, &f.inFlight);
    vkResetCommandPool(device_, f.cmdPool, 0);

    VkCommandBuffer cmd = f.cmdBuf;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    bool hasFrame = (frameCount_ > 0 && enhanced_[currSlot_].image != VK_NULL_HANDLE);
    GpuTex* finalTex = nullptr;
    uint32_t presentUboOff = 0;

    if (hasFrame) {
        float dstRect[4]{};
        uint32_t targetW = inW_, targetH = inH_;
        computeDstRect(settings, dstRect, targetW, targetH);
        if (ensureOutputResources(targetW, targetH)) {
            GpuTex* srcTex = (useInterpolated && fgComputedForCurrent_) ? &interpTex_ : &enhanced_[currSlot_];
            uint32_t scaleInW = inW_;
            uint32_t scaleInH = inH_;
            uint32_t effectiveUpscaler = static_cast<uint32_t>(settings.upscaler);

            if (inW_ != outW_ || inH_ != outH_) {
                if (settings.upscaler == UpscalerMode::ArtCNN_2x) {
                    if (runArtCnn2x(cmd, *srcTex, art2xTex_)) {
                        srcTex = &art2xTex_;
                        scaleInW = art2xTex_.w;
                        scaleInH = art2xTex_.h;
                        effectiveUpscaler = 1u;
                    } else {
                        effectiveUpscaler = 0u;
                    }
                } else if (settings.upscaler == UpscalerMode::DirectML_2x) {
                    effectiveUpscaler = 0u; // Fallback FSR1 on Linux
                }
            }

            PipelineCBData pcb{};
            pcb.inSize[0] = scaleInW;
            pcb.inSize[1] = scaleInH;
            pcb.outSize[0] = outW_;
            pcb.outSize[1] = outH_;
            pcb.format = static_cast<uint32_t>(rawFormat_);
            pcb.colorRange = static_cast<uint32_t>(settings.colorRange);
            pcb.hdrTonemap = settings.hdrTonemap ? 1u : 0u;
            pcb.rcasSharpness = settings.rcasSharpness;
            pcb.upscaler = effectiveUpscaler;
            pcb.splitCompare = settings.splitCompare ? 1u : 0u;
            pcb.splitPos = settings.splitPos;
            pcb.guidedChroma = settings.guidedChroma ? 1u : 0u;
            std::memcpy(pcb.dstRect, dstRect, sizeof(dstRect));
            pcb.debandStrength = settings.debandStrength;
            pcb.frameIdx = frameIdx_;
            presentUboOff = pushUbo(&pcb, sizeof(pcb));

            GpuTex* postScale = srcTex;
            if (scaleInW != outW_ || scaleInH != outH_) {
                prepareRead(cmd, *srcTex);
                prepareWrite(cmd, scaledTex_);
                VkImageView s[] = { srcTex->view };
                dispatchCompute(cmd, pUpscale_, presentUboOff, sizeof(pcb), s, 1, scaledTex_.view,
                                DivUp(outW_, 16), DivUp(outH_, 16));
                postScale = &scaledTex_;
            }

            finalTex = postScale;
            if (settings.rcasSharpness > 0.005f) {
                prepareRead(cmd, *postScale);
                prepareWrite(cmd, rcasTex_);
                VkImageView s[] = { postScale->view };
                dispatchCompute(cmd, pRcas_, presentUboOff, sizeof(pcb), s, 1, rcasTex_.view,
                                DivUp(outW_, 16), DivUp(outH_, 16));
                finalTex = &rcasTex_;
            }

            prepareRead(cmd, *finalTex, true);
            prepareRead(cmd, rawRgba_, true);
        }
    }

    bool drawOverlay = (overlayBgra != nullptr && overlayW > 0 && overlayH > 0);
    if (drawOverlay && ensureOverlayResources(overlayW, overlayH)) {
        size_t bytes = static_cast<size_t>(overlayW) * overlayH * 4;
        std::memcpy(f.overlayStagingMapped, overlayBgra, bytes);

        VkPipelineStageFlags ovSrcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkAccessFlags ovSrcAccess = 0;
        if (overlayTex_.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            ovSrcStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            ovSrcAccess = VK_ACCESS_SHADER_READ_BIT;
        } else if (overlayTex_.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            ovSrcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ovSrcAccess = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        transitionImage(cmd, overlayTex_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        ovSrcStage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        ovSrcAccess, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {overlayW, overlayH, 1};
        vkCmdCopyBufferToImage(cmd, f.overlayStaging, overlayTex_.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        prepareRead(cmd, overlayTex_, true);
    } else {
        drawOverlay = false;
    }

    VkClearValue clearVal{};
    clearVal.color = {{0.03f, 0.035f, 0.045f, 1.0f}};

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = renderPass_;
    rpbi.framebuffer = swapFramebuffers_[imgIdx];
    rpbi.renderArea = {{0, 0}, {winW_, winH_}};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clearVal;
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    // Flip Y viewport to match DX11 top-down NDC expectation in vs_present / vs_overlay
    VkViewport vp{};
    vp.x = 0.0f;
    vp.y = static_cast<float>(winH_);
    vp.width = static_cast<float>(winW_);
    vp.height = -static_cast<float>(winH_);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);

    VkRect2D scissor{{0, 0}, {winW_, winH_}};
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    if (hasFrame && finalTex) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pPresent_);

        VkDescriptorBufferInfo bufInfo{uboBuf_, presentUboOff, sizeof(PipelineCBData)};
        VkDescriptorImageInfo samp0{linearClamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo samp1{pointClamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo img0{VK_NULL_HANDLE, finalTex->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo img1{VK_NULL_HANDLE, rawRgba_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet writes[5]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[0].pBufferInfo = &bufInfo;
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[1].dstBinding = 8; writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER; writes[1].pImageInfo = &samp0;
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[2].dstBinding = 9; writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER; writes[2].pImageInfo = &samp1;
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[3].dstBinding = 16; writes[3].descriptorCount = 1;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; writes[3].pImageInfo = &img0;
        writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[4].dstBinding = 17; writes[4].descriptorCount = 1;
        writes[4].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; writes[4].pImageInfo = &img1;

        pfnCmdPushDescriptorSet_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout_, 0, 5, writes);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }

    if (drawOverlay) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pOverlay_);

        VkDescriptorImageInfo samp0{linearClamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkDescriptorImageInfo img0{VK_NULL_HANDLE, overlayTex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet writes[2]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[0].dstBinding = 8; writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER; writes[0].pImageInfo = &samp0;
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[1].dstBinding = 16; writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; writes[1].pImageInfo = &img0;

        pfnCmdPushDescriptorSet_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout_, 0, 2, writes);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &f.imageAvailable;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderFinishedSems_[imgIdx];

    VkResult subRes = vkQueueSubmit(queue_, 1, &si, f.inFlight);
    if (subRes != VK_SUCCESS) {
        LOGE("vkQueueSubmit failed (%d) in renderAndPresent", static_cast<int>(subRes));
        if (subRes == VK_ERROR_DEVICE_LOST) {
            deviceLost_ = true;
            lastError_ = L"Vulkan device lost";
        }
        return false;
    }

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderFinishedSems_[imgIdx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &imgIdx;
    VkResult pres = vkQueuePresentKHR(queue_, &pi);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        pendingResize_ = true;
    } else if (pres != VK_SUCCESS) {
        LOGE("vkQueuePresentKHR failed (%d)", static_cast<int>(pres));
        if (pres == VK_ERROR_DEVICE_LOST) {
            deviceLost_ = true;
            lastError_ = L"Vulkan device lost";
        }
    }

    curFrame_ = (curFrame_ + 1) % kMaxFramesInFlight;

    int64_t now = s2p::MonotonicTimeNow();
    if (lastPresentQpc_ != 0) {
        double dt = static_cast<double>(now - lastPresentQpc_) / static_cast<double>(qpcFreq_);
        if (dt > 0.001 && dt < 0.5) {
            smoothedDisplayInterval_ = smoothedDisplayInterval_ * 0.9 + dt * 0.1;
            stats_.displayFps = 1.0 / smoothedDisplayInterval_;
        }
    }
    lastPresentQpc_ = now;
    return true;
}

void VkRenderer::clearSignal() {
    stats_.hasSignal = false;
    stats_.frameGenActive = false;
    stats_.temporalAAActive = false;
    stats_.directMLActive = false;
    stats_.captureFps = 0.0;
    stats_.gpuTimeMs = 0.0;
    frameCount_ = 0;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    flowFrames_ = 0;
    taaResetPending_ = true;
}
