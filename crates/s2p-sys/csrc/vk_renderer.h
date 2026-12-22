#pragma once

#include <vulkan/vulkan.h>
#include <SDL3/SDL.h>

#include <cstdint>
#include <string>
#include <vector>

#include "settings.h"
#include "capture_video.h"
#include "directml_ai.h"
#include "render_stats.h"

class VkRenderer {
public:
    VkRenderer();
    ~VkRenderer();

    bool initialize(SDL_Window* window, uint32_t width, uint32_t height,
                    const std::wstring& shaderDir, const std::wstring& modelsDir);
    void shutdown();
    void resize(uint32_t width, uint32_t height);

    void ingestCapturedFrame(const CapturedFrame& frame, const AppSettings& settings);
    bool renderAndPresent(bool useInterpolated, const AppSettings& settings,
                          const uint8_t* overlayBgra, uint32_t overlayW, uint32_t overlayH,
                          bool allowTearing, bool vsync);

    const std::vector<OnnxModelInfo>& dmlModels() const { return dmlAi_.models(); }
    std::wstring dmlActiveModelLabel() const { return dmlAi_.activeModelLabel(); }
    bool dmlAvailable() const { return dmlAi_.isAvailable(); }
    void refreshDmlModels() { dmlAi_.refreshModelList(); }
    void resetTemporalHistory() { taaResetPending_ = true; }

    const RenderStats& stats() const { return stats_; }
    void setCaptureFps(double fps) { stats_.captureFps = fps; }
    void clearSignal();
    std::wstring lastError() const { return lastError_; }
    bool hasTwoFrames() const { return frameCount_ >= 2; }

private:
    struct GpuTex {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t w = 0;
        uint32_t h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        void reset(VkDevice dev);
    };

    struct FrameSync {
        VkCommandPool cmdPool = VK_NULL_HANDLE;
        VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        VkFence inFlight = VK_NULL_HANDLE;
        VkBuffer overlayStaging = VK_NULL_HANDLE;
        VkDeviceMemory overlayStagingMem = VK_NULL_HANDLE;
        void* overlayStagingMapped = nullptr;
        size_t overlayStagingSize = 0;
    };

    bool createInstanceAndDevice(SDL_Window* window);
    bool createSwapchain(uint32_t width, uint32_t height, VkPresentModeKHR desiredMode);
    void destroySwapchain();
    bool loadShaders(const std::wstring& shaderDir);
    bool createComputePipeline(const std::string& spvPath, const char* entryName, VkPipeline& outPipe);
    bool createGraphicsPipelines(const std::string& spvDir);

    bool createTex(uint32_t w, uint32_t h, VkFormat fmt, bool storage, bool sampled, GpuTex& out);
    bool createBuffer(size_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                      VkBuffer& outBuf, VkDeviceMemory& outMem, void** outMapped = nullptr);
    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const;

    bool ensureInputResources(uint32_t w, uint32_t h, CapturePixelFormat fmt);
    bool ensureArtCnnResources(uint32_t w, uint32_t h, bool need2xOut);
    bool ensureOutputResources(uint32_t outW, uint32_t outH);
    bool ensureOverlayResources(uint32_t w, uint32_t h);

    static constexpr uint64_t kFenceTimeoutNs = 2000000000ULL;
    static constexpr uint64_t kAcquireTimeoutNs = 1000000000ULL;
    bool waitFence(VkFence fence, const char* label, uint64_t timeoutNs = kFenceTimeoutNs);
    bool waitDeviceIdle(const char* label);

    void beginUboSlot(int slot);
    uint32_t pushUbo(const void* data, size_t size);
    void transitionImage(VkCommandBuffer cmd, GpuTex& tex, VkImageLayout newLayout,
                         VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                         VkAccessFlags srcAccess, VkAccessFlags dstAccess);
    void prepareRead(VkCommandBuffer cmd, GpuTex& tex, bool forFragment = false);
    void prepareWrite(VkCommandBuffer cmd, GpuTex& tex);
    void copyTex(VkCommandBuffer cmd, GpuTex& src, GpuTex& dst);
    void dispatchCompute(VkCommandBuffer cmd, VkPipeline pipe,
                         uint32_t uboOffset, uint32_t uboSize,
                         const VkImageView* srvs, uint32_t srvCount,
                         VkImageView uav,
                         uint32_t gx, uint32_t gy, uint32_t gz = 1);

    void runDeband(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, uint32_t pipeUboOff);
    void runNeuralNativeAA(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex,
                           bool crispModel, float strength);
    void runArtCnnCore(VkCommandBuffer cmd, GpuTex& inTex, float strength);
    void runArtCnn1x(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, float strength);
    bool runArtCnn2x(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& out2x);
    void runCmaa2(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex);
    void runSmaa(VkCommandBuffer cmd, GpuTex& inTex, GpuTex& outTex, uint32_t pipeUboOff);
    void runOpticalFlowPyramid(VkCommandBuffer cmd, const AppSettings& settings);
    void runTemporalAA(VkCommandBuffer cmd, const AppSettings& settings);
    void runFrameGenInterpolate(VkCommandBuffer cmd, const AppSettings& settings);
    void computeDstRect(const AppSettings& settings, float outRect[4], uint32_t& outW, uint32_t& outH) const;
    VkPresentModeKHR choosePresentMode(bool allowTearing, bool vsync) const;

    SDL_Window* window_ = nullptr;
    uint32_t winW_ = 1280;
    uint32_t winH_ = 720;
    bool deviceLost_ = false;
    bool pendingResize_ = false;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physDev_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkPhysicalDeviceProperties devProps_{};

    PFN_vkCmdPushDescriptorSetKHR pfnCmdPushDescriptorSet_ = nullptr;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapFormat_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkPresentModeKHR activePresentMode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkPresentModeKHR> supportedPresentModes_;
    std::vector<VkImage> swapImages_;
    std::vector<VkImageView> swapViews_;
    std::vector<VkFramebuffer> swapFramebuffers_;
    std::vector<VkSemaphore> renderFinishedSems_;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkFormat renderPassFormat_ = VK_FORMAT_UNDEFINED;
    std::string spvDir_;

    static constexpr int kMaxFramesInFlight = 2;
    FrameSync frames_[kMaxFramesInFlight]{};
    int curFrame_ = 0;

    VkCommandPool ingestCmdPool_ = VK_NULL_HANDLE;
    VkCommandBuffer ingestCmdBuf_ = VK_NULL_HANDLE;
    VkFence ingestFence_ = VK_NULL_HANDLE;
    bool ingestSubmitted_ = false;

    VkQueryPool tsQueryPool_ = VK_NULL_HANDLE;
    bool tsQueryReady_ = false;

    VkSampler linearClamp_ = VK_NULL_HANDLE;
    VkSampler pointClamp_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;

    // UBO ring buffer partitioned per command slot (frames_[0..1] + ingest)
    VkBuffer uboBuf_ = VK_NULL_HANDLE;
    VkDeviceMemory uboMem_ = VK_NULL_HANDLE;
    void* uboMapped_ = nullptr;
    static constexpr size_t kUboTotalSize = 1024 * 1024;
    static constexpr size_t kUboFrameSlotSize = 256 * 1024;
    static constexpr size_t kUboIngestSlotOffset = kMaxFramesInFlight * kUboFrameSlotSize;
    static constexpr size_t kUboIngestSlotSize = kUboTotalSize - kUboIngestSlotOffset;
    size_t uboSize_ = kUboTotalSize;
    size_t uboSlotBase_ = kUboIngestSlotOffset;
    size_t uboSlotLimit_ = kUboTotalSize;
    size_t uboOffset_ = kUboIngestSlotOffset;
    size_t uboAlign_ = 256;

    // Raw upload staging buffer
    VkBuffer rawStagingBuf_ = VK_NULL_HANDLE;
    VkDeviceMemory rawStagingMem_ = VK_NULL_HANDLE;
    void* rawStagingMapped_ = nullptr;
    size_t rawStagingSize_ = 0;

    // Dummy 1x1 textures for unused descriptor slots
    GpuTex dummyR8u_;
    GpuTex dummyR16u_;
    GpuTex dummyRgba8u_;
    GpuTex dummyRgba16f_;

    // Overlay texture
    GpuTex overlayTex_;

    // Compute Pipelines
    VkPipeline pConvert_ = VK_NULL_HANDLE;
    VkPipeline pDeband_ = VK_NULL_HANDLE;
    VkPipeline pCmaa2Edges_ = VK_NULL_HANDLE;
    VkPipeline pCmaa2Blend_ = VK_NULL_HANDLE;
    VkPipeline pSmaaEdges_ = VK_NULL_HANDLE;
    VkPipeline pSmaaWeights_ = VK_NULL_HANDLE;
    VkPipeline pSmaaBlend_ = VK_NULL_HANDLE;
    VkPipeline pTemporalAA_ = VK_NULL_HANDLE;
    VkPipeline pUpscale_ = VK_NULL_HANDLE;
    VkPipeline pRcas_ = VK_NULL_HANDLE;

    VkPipeline pArtCnn_[7]{};
    VkPipeline pArtCnnResolve1x_ = VK_NULL_HANDLE;
    VkPipeline pArtCnnUpscale2x_ = VK_NULL_HANDLE;

    VkPipeline pNeuralNat_[8]{};
    VkPipeline pNeuralCrisp_[8]{};

    VkPipeline pFgLuma0_ = VK_NULL_HANDLE;
    VkPipeline pFgDownsample_ = VK_NULL_HANDLE;
    VkPipeline pFgFlowLevel_ = VK_NULL_HANDLE;
    VkPipeline pFgFlowSmooth_ = VK_NULL_HANDLE;
    VkPipeline pFgSceneCut_ = VK_NULL_HANDLE;
    VkPipeline pFgInterpolate_ = VK_NULL_HANDLE;

    // Graphics Pipelines
    VkPipeline pPresent_ = VK_NULL_HANDLE;
    VkPipeline pOverlay_ = VK_NULL_HANDLE;

    DirectMLAiEngine dmlAi_;

    // Raw capture texture
    GpuTex rawTex_;
    CapturePixelFormat rawFormat_ = CapturePixelFormat::Unknown;
    uint32_t rawTexW_ = 0, rawTexH_ = 0;

    // Native pipeline textures
    uint32_t inW_ = 0, inH_ = 0;
    GpuTex rawRgba_;
    GpuTex debandTex_;
    GpuTex cnnFeat_[7];
    GpuTex cnnOut_;
    GpuTex cmaa2Edges_;
    GpuTex smaaEdges_;
    GpuTex smaaWeights_;
    GpuTex spatial_[2];
    GpuTex enhanced_[2];
    GpuTex interpTex_;
    int currSlot_ = 0;
    uint64_t frameCount_ = 0;
    uint32_t frameIdx_ = 0;
    bool fgComputedForCurrent_ = false;
    bool flowComputedForCurrent_ = false;
    uint32_t flowFrames_ = 0;
    bool taaResetPending_ = true;
    AntiAliasMode lastAaMode_ = AntiAliasMode::Off;
    bool lastTaaEnabled_ = false;

    // ArtCNN textures
    GpuTex artConv0_;
    GpuTex artConvPing_;
    GpuTex artConvPong_;
    GpuTex artConv6_;
    GpuTex art2xTex_;

    // Optical flow pyramid
    static constexpr int kFgLevels = 4;
    GpuTex fgLuma_[2][kFgLevels];
    GpuTex fgFlow01_[kFgLevels];
    GpuTex fgFlow10_[kFgLevels];
    GpuTex fgFlow01Smooth_;
    GpuTex fgFlow10Smooth_;
    GpuTex fgSceneCutTex_;

    // Output resolution textures
    uint32_t outW_ = 0, outH_ = 0;
    GpuTex scaledTex_;
    GpuTex rcasTex_;

    int64_t qpcFreq_ = 1;
    int64_t lastPresentQpc_ = 0;
    double smoothedDisplayInterval_ = 1.0 / 60.0;

    RenderStats stats_;
    std::wstring lastError_;
};
