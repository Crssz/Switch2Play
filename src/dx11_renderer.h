#pragma once

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>

#include "settings.h"
#include "capture_video.h"
#include "directml_ai.h"

struct RenderStats {
    uint32_t inWidth = 0;
    uint32_t inHeight = 0;
    uint32_t outWidth = 0;
    uint32_t outHeight = 0;
    uint32_t winWidth = 0;
    uint32_t winHeight = 0;
    double captureFps = 0.0;
    double displayFps = 0.0;
    double gpuTimeMs = 0.0;
    bool frameGenActive = false;
    bool temporalAAActive = false;
    bool directMLActive = false;
    bool hasSignal = false;
    std::wstring gpuName;
    std::wstring dmlStatus;
};

class Dx11Renderer {
public:
    Dx11Renderer();
    ~Dx11Renderer();

    bool initialize(HWND hwnd, uint32_t width, uint32_t height,
                    const std::wstring& shaderDir, const std::wstring& modelsDir);
    void shutdown();
    void resize(uint32_t width, uint32_t height);

    // Uploads a newly captured frame and runs Color Convert (+ Guided Chroma + Deband)
    // -> Spatial/Neural AA -> Shared Optical Flow -> Temporal AA -> 2x Frame Gen
    void ingestCapturedFrame(const CapturedFrame& frame, const AppSettings& settings);

    // Renders either the generated intermediate frame (useInterpolated=true) or latest real frame (false),
    // applies Upscaler (FSR1 / ArtCNN 2x / DirectML 2x / Bicubic / Bilinear) + RCAS, presents to backbuffer.
    bool renderToBackbuffer(bool useInterpolated, const AppSettings& settings);
    void present(bool allowTearing, bool vsync);

    // Accessors for Direct2D HUD overlay interop
    ID3D11Device* device() const { return device_.Get(); }
    ID3D11DeviceContext* context() const { return ctx_.Get(); }
    IDXGISwapChain3* swapchain() const { return swapchain_.Get(); }
    ID3D11Texture2D* backbuffer() const { return backbuffer_.Get(); }
    HANDLE frameLatencyWaitableObject() const { return frameLatencyWaitable_; }
    bool tearingSupported() const { return tearingSupported_; }

    // DirectML ONNX AI accessors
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
        Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> uav;
        uint32_t w = 0, h = 0;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
        void reset() { tex.Reset(); srv.Reset(); uav.Reset(); w = h = 0; fmt = DXGI_FORMAT_UNKNOWN; }
    };

    bool compileShaders(const std::wstring& shaderDir);
    bool createBackbufferViews();
    bool ensureInputResources(uint32_t w, uint32_t h, CapturePixelFormat fmt);
    bool ensureArtCnnResources(uint32_t w, uint32_t h, bool need2xOut);
    bool ensureOutputResources(uint32_t outW, uint32_t outH);
    bool createTex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool uav, GpuTex& out);

    void runDeband(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav, float strength);
    void runNeuralNativeAA(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav,
                           bool crispModel, float strength);
    void runArtCnnCore(ID3D11ShaderResourceView* inSrv, float strength);
    void runArtCnn1x(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav, float strength);
    bool runArtCnn2x(ID3D11ShaderResourceView* inSrv, GpuTex& out2x);
    void runCmaa2(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav);
    void runSmaa(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav);
    void runOpticalFlowPyramid(const AppSettings& settings);
    void runTemporalAA(const AppSettings& settings);
    void runFrameGenInterpolate(const AppSettings& settings);
    void computeDstRect(const AppSettings& settings, float outRect[4], uint32_t& outW, uint32_t& outH) const;
    void unbindCompute();

    HWND hwnd_ = nullptr;
    uint32_t winW_ = 1280;
    uint32_t winH_ = 720;
    bool tearingSupported_ = false;
    HANDLE frameLatencyWaitable_ = nullptr;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx_;
    Microsoft::WRL::ComPtr<IDXGISwapChain3> swapchain_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> backbuffer_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> backbufferRtv_;

    Microsoft::WRL::ComPtr<ID3D11SamplerState> linearClamp_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> pointClamp_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> pipelineCb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> neuralCb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cmaa2Cb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> taaCb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> fgCb_;

    // Core Pipeline & Analytical Shaders
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csConvert_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csDeband_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csCmaa2Edges_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csCmaa2Blend_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csSmaaEdges_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csSmaaWeights_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csSmaaBlend_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csTemporalAA_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csUpscale_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csRcas_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader>  vsPresent_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader>   psPresent_;

    // Option 2: MIT ArtCNN C4F16 DN Shaders (7 conv passes + 1x SSAA resolve + 2x SR)
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csArtCnn_[7];
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csArtCnnResolve1x_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csArtCnnUpscale2x_;

    // Anime4K 8-layer Restore CNN Shaders
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csNeuralNat_[8];
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csNeuralCrisp_[8];

    // Optical Flow & Frame Gen Shaders
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgLuma0_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgDownsample_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgFlowLevel_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgFlowSmooth_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgSceneCut_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> csFgInterpolate_;

    // Option 3: DirectML ONNX AI Engine
    DirectMLAiEngine dmlAi_;
    int lastDmlModelIdx_ = -1;

    // Raw upload staging / dynamic texture
    Microsoft::WRL::ComPtr<ID3D11Texture2D> rawTex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> rawSrv_;
    CapturePixelFormat rawFormat_ = CapturePixelFormat::Unknown;
    uint32_t rawTexW_ = 0, rawTexH_ = 0;

    // Native resolution pipeline textures
    uint32_t inW_ = 0, inH_ = 0;
    GpuTex rawRgba_;           // Raw converted RGBA16F (pristine for F4 split compare)
    GpuTex debandTex_;         // Debanded RGBA16F
    GpuTex cnnFeat_[7];        // Anime4K 7 intermediate feature maps
    GpuTex cnnOut_;            // Intermediate spatial neural output (for combos)
    GpuTex cmaa2Edges_;        // CMAA2 4-bit edge mask (R16_UINT)
    GpuTex smaaEdges_;
    GpuTex smaaWeights_;
    GpuTex spatial_[2];        // Ping-pong un-accumulated spatial frames (used for optical flow & HUD check)
    GpuTex enhanced_[2];       // Ping-pong final native frames (post Temporal AA if enabled)
    GpuTex interpTex_;         // Generated intermediate 2x FG frame (native res)
    int currSlot_ = 0;
    uint64_t frameCount_ = 0;
    uint32_t frameIdx_ = 0;
    bool fgComputedForCurrent_ = false;
    bool flowComputedForCurrent_ = false;
    bool taaResetPending_ = true;
    AntiAliasMode lastAaMode_ = AntiAliasMode::Off;
    bool lastTaaEnabled_ = false;

    // ArtCNN C4F16 DN textures (allocated lazily on demand)
    GpuTex artConv0_;          // 2W x 2H RGBA16F (skip connection)
    GpuTex artConvPing_;       // 2W x 2H RGBA16F
    GpuTex artConvPong_;       // 2W x 2H RGBA16F
    GpuTex artConv6_;          // W x H RGBA16F (2x2 sub-pixel luma)
    GpuTex art2xTex_;          // 2W x 2H RGBA16F (only when ArtCNN 2x Upscaler active)

    // Shared 4-level luma pyramid & bidirectional optical flow textures
    static constexpr int kFgLevels = 4;
    GpuTex fgLuma_[2][kFgLevels];
    GpuTex fgFlow01_[kFgLevels];
    GpuTex fgFlow10_[kFgLevels];
    GpuTex fgFlow01Smooth_;
    GpuTex fgFlow10Smooth_;
    GpuTex fgSceneCutTex_;

    // Output resolution textures (after Upscaler + RCAS)
    uint32_t outW_ = 0, outH_ = 0;
    GpuTex scaledTex_;
    GpuTex rcasTex_;

    // GPU timestamp queries (double-buffered to avoid stalls)
    Microsoft::WRL::ComPtr<ID3D11Query> qDisjoint_[2];
    Microsoft::WRL::ComPtr<ID3D11Query> qStart_[2];
    Microsoft::WRL::ComPtr<ID3D11Query> qEnd_[2];
    int queryIdx_ = 0;
    bool queryActive_[2] = {false, false};

    // Display FPS tracking
    int64_t qpcFreq_ = 1;
    int64_t lastPresentQpc_ = 0;
    double smoothedDisplayInterval_ = 1.0 / 60.0;

    RenderStats stats_;
    std::wstring lastError_;
};
