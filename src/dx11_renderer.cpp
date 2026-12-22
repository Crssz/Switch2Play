#include "dx11_renderer.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using Microsoft::WRL::ComPtr;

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

static uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static bool FileNewerOrEqual(const std::wstring& cachePath, const std::wstring& srcPath) {
    WIN32_FILE_ATTRIBUTE_DATA cData{}, sData{};
    if (!GetFileAttributesExW(cachePath.c_str(), GetFileExInfoStandard, &cData)) return false;
    if (!GetFileAttributesExW(srcPath.c_str(), GetFileExInfoStandard, &sData)) return true;
    return CompareFileTime(&cData.ftLastWriteTime, &sData.ftLastWriteTime) >= 0;
}

static bool CompileShaderBlob(const std::wstring& path, const char* entry, const char* target,
                              ComPtr<ID3DBlob>& outBlob, std::wstring& outErr,
                              UINT optFlag = D3DCOMPILE_OPTIMIZATION_LEVEL3) {
    size_t slash = path.find_last_of(L"\\/");
    std::wstring dir = (slash != std::wstring::npos) ? path.substr(0, slash) : L".";
    std::wstring fileName = (slash != std::wstring::npos) ? path.substr(slash + 1) : path;
    size_t dot = fileName.find_last_of(L'.');
    std::wstring stemW = (dot != std::wstring::npos) ? fileName.substr(0, dot) : fileName;
    std::wstring cacheDir = dir + L"\\cache";
    CreateDirectoryW(cacheDir.c_str(), nullptr);

    std::wstring entryW;
    for (const char* p = entry; *p; ++p) entryW.push_back(static_cast<wchar_t>(*p));
    wchar_t optBuf[16]{};
    swprintf_s(optBuf, L"_f%X", optFlag);
    std::wstring cachePath = cacheDir + L"\\" + stemW + L"_" + entryW + optBuf + L".cso";

    if (FileNewerOrEqual(cachePath, path)) {
        if (SUCCEEDED(D3DReadFileToBlob(cachePath.c_str(), &outBlob)) && outBlob && outBlob->GetBufferSize() > 0) {
            return true;
        }
    }

    ComPtr<ID3DBlob> errBlob;
    HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                    entry, target, optFlag, 0, &outBlob, &errBlob);
    if (FAILED(hr)) {
        std::wstring msg = L"Shader compile failed (" + path + L" : " + entryW + L"): ";
        if (errBlob && errBlob->GetBufferPointer()) {
            const char* s = static_cast<const char*>(errBlob->GetBufferPointer());
            size_t len = std::min<size_t>(errBlob->GetBufferSize(), 512);
            for (size_t i = 0; i < len; ++i) msg.push_back(static_cast<wchar_t>(s[i]));
        }
        outErr = msg;
        return false;
    }

    D3DWriteBlobToFile(outBlob.Get(), cachePath.c_str(), TRUE);
    return true;
}

} // namespace

Dx11Renderer::Dx11Renderer() {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    qpcFreq_ = f.QuadPart > 0 ? f.QuadPart : 10000000;
}

Dx11Renderer::~Dx11Renderer() {
    shutdown();
}

bool Dx11Renderer::initialize(HWND hwnd, uint32_t width, uint32_t height,
                              const std::wstring& shaderDir, const std::wstring& modelsDir) {
    hwnd_ = hwnd;
    winW_ = std::max(width, 64u);
    winH_ = std::max(height, 64u);
    stats_.winWidth = winW_;
    stats_.winHeight = winH_;

    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        lastError_ = L"Failed to create DXGI Factory";
        return false;
    }

    BOOL allowTear = FALSE;
    if (SUCCEEDED(factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTear, sizeof(allowTear)))) {
        tearingSupported_ = (allowTear == TRUE);
    }

    // Prefer high-performance discrete GPU (AMD Radeon AI PRO R9700)
    ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) {
        factory->EnumAdapters1(0, &adapter);
    }
    if (adapter) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            stats_.gpuName = desc.Description;
        }
    }

    // BGRA support is required for Direct2D HUD interop
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL flOut{};
    D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };

    HRESULT hr = D3D11CreateDevice(
        adapter.Get(),
        adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
        nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
        &device_, &flOut, &ctx_);
    if (FAILED(hr)) {
        lastError_ = L"Failed to create DirectX 11 device";
        return false;
    }

    DXGI_SWAP_CHAIN_DESC1 scDesc{};
    scDesc.Width = winW_;
    scDesc.Height = winH_;
    scDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    scDesc.SampleDesc.Count = 1;
    scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scDesc.BufferCount = 3;
    scDesc.Scaling = DXGI_SCALING_STRETCH;
    scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    scDesc.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
                   (tearingSupported_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);

    ComPtr<IDXGISwapChain1> sc1;
    hr = factory->CreateSwapChainForHwnd(device_.Get(), hwnd_, &scDesc, nullptr, nullptr, &sc1);
    if (FAILED(hr)) {
        lastError_ = L"Failed to create DXGI Flip-Model swapchain";
        return false;
    }
    factory->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);

    hr = sc1.As(&swapchain_);
    if (FAILED(hr)) {
        lastError_ = L"Failed to query IDXGISwapChain3";
        return false;
    }
    swapchain_->SetMaximumFrameLatency(1);
    frameLatencyWaitable_ = swapchain_->GetFrameLatencyWaitableObject();

    if (!createBackbufferViews()) return false;

    // Samplers
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    device_->CreateSamplerState(&sd, &linearClamp_);
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
    device_->CreateSamplerState(&sd, &pointClamp_);

    // Constant buffers
    auto makeCb = [&](UINT bytes, ComPtr<ID3D11Buffer>& out) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = bytes;
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        return SUCCEEDED(device_->CreateBuffer(&bd, nullptr, &out));
    };
    if (!makeCb(sizeof(PipelineCBData), pipelineCb_) ||
        !makeCb(sizeof(NeuralCBData), neuralCb_) ||
        !makeCb(sizeof(Cmaa2CBData), cmaa2Cb_) ||
        !makeCb(sizeof(TemporalAACBData), taaCb_) ||
        !makeCb(sizeof(FrameGenCBData), fgCb_)) {
        lastError_ = L"Failed to create constant buffers";
        return false;
    }

    // Timestamp queries
    for (int i = 0; i < 2; ++i) {
        D3D11_QUERY_DESC qd{};
        qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
        device_->CreateQuery(&qd, &qDisjoint_[i]);
        qd.Query = D3D11_QUERY_TIMESTAMP;
        device_->CreateQuery(&qd, &qStart_[i]);
        device_->CreateQuery(&qd, &qEnd_[i]);
    }

    if (!compileShaders(shaderDir)) return false;

    // 1x1 scene cut metric texture
    createTex(1, 1, DXGI_FORMAT_R32_FLOAT, true, fgSceneCutTex_);

    // Initialize Option 3: DirectML ONNX AI Engine (graceful if unavailable)
    dmlAi_.initialize(device_.Get(), ctx_.Get(), shaderDir, modelsDir);
    stats_.dmlStatus = dmlAi_.statusText();

    return true;
}

void Dx11Renderer::shutdown() {
    dmlAi_.shutdown();
    if (ctx_) {
        ctx_->ClearState();
        ctx_->Flush();
    }
    if (frameLatencyWaitable_) {
        CloseHandle(frameLatencyWaitable_);
        frameLatencyWaitable_ = nullptr;
    }
    backbufferRtv_.Reset();
    backbuffer_.Reset();
    swapchain_.Reset();
    ctx_.Reset();
    device_.Reset();
}

bool Dx11Renderer::createBackbufferViews() {
    backbufferRtv_.Reset();
    backbuffer_.Reset();
    if (FAILED(swapchain_->GetBuffer(0, IID_PPV_ARGS(&backbuffer_)))) {
        lastError_ = L"Failed to obtain swapchain backbuffer";
        return false;
    }
    if (FAILED(device_->CreateRenderTargetView(backbuffer_.Get(), nullptr, &backbufferRtv_))) {
        lastError_ = L"Failed to create backbuffer RTV";
        return false;
    }
    return true;
}

void Dx11Renderer::resize(uint32_t width, uint32_t height) {
    if (!swapchain_ || width < 16 || height < 16) return;
    if (width == winW_ && height == winH_) return;
    winW_ = width;
    winH_ = height;
    stats_.winWidth = winW_;
    stats_.winHeight = winH_;

    ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    backbufferRtv_.Reset();
    backbuffer_.Reset();

    UINT flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
                 (tearingSupported_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
    if (SUCCEEDED(swapchain_->ResizeBuffers(0, winW_, winH_, DXGI_FORMAT_UNKNOWN, flags))) {
        createBackbufferViews();
    } else {
        createBackbufferViews();
    }
}

bool Dx11Renderer::compileShaders(const std::wstring& shaderDir) {
    const std::wstring pipePath  = shaderDir + L"\\pipeline.hlsl";
    const std::wstring cmaaPath  = shaderDir + L"\\cmaa2.hlsl";
    const std::wstring taaPath   = shaderDir + L"\\temporal_aa.hlsl";
    const std::wstring artPath   = shaderDir + L"\\artcnn_dn.hlsl";
    const std::wstring fgPath    = shaderDir + L"\\framegen.hlsl";
    const std::wstring natPath   = shaderDir + L"\\neural_aa_natural.hlsl";
    const std::wstring crpPath   = shaderDir + L"\\neural_aa_crisp.hlsl";

    auto makeCS = [&](const std::wstring& path, const char* entry, ComPtr<ID3D11ComputeShader>& out,
                      UINT optFlag = D3DCOMPILE_OPTIMIZATION_LEVEL3) {
        ComPtr<ID3DBlob> blob;
        if (!CompileShaderBlob(path, entry, "cs_5_0", blob, lastError_, optFlag)) return false;
        return SUCCEEDED(device_->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &out));
    };

    if (!makeCS(pipePath, "cs_convert_input", csConvert_) ||
        !makeCS(pipePath, "cs_deband", csDeband_) ||
        !makeCS(pipePath, "cs_smaa_edges", csSmaaEdges_) ||
        !makeCS(pipePath, "cs_smaa_weights", csSmaaWeights_) ||
        !makeCS(pipePath, "cs_smaa_blend", csSmaaBlend_) ||
        !makeCS(pipePath, "cs_upscale", csUpscale_) ||
        !makeCS(pipePath, "cs_rcas", csRcas_)) {
        return false;
    }

    // Option 4: CMAA2 Analytical Anti-Aliasing
    if (!makeCS(cmaaPath, "cs_cmaa2_edges", csCmaa2Edges_) ||
        !makeCS(cmaaPath, "cs_cmaa2_blend", csCmaa2Blend_)) {
        return false;
    }

    // Option 1: Temporal Optical-Flow AA
    if (!makeCS(taaPath, "cs_temporal_aa", csTemporalAA_)) {
        return false;
    }

    // Option 2: MIT ArtCNN C4F16 DN (7 conv passes + 1x SSAA resolve + 2x SR)
    // Use O1 for fast first-time compile (cached as .cso for instant subsequent startups)
    for (int i = 0; i < 7; ++i) {
        char eArt[32]{};
        sprintf_s(eArt, "artcnn_pass%d", i);
        if (!makeCS(artPath, eArt, csArtCnn_[i], D3DCOMPILE_OPTIMIZATION_LEVEL1)) return false;
    }
    if (!makeCS(artPath, "artcnn_resolve_1x", csArtCnnResolve1x_) ||
        !makeCS(artPath, "artcnn_upscale_2x", csArtCnnUpscale2x_)) {
        return false;
    }

    {
        ComPtr<ID3DBlob> vsb, psb;
        if (!CompileShaderBlob(pipePath, "vs_present", "vs_5_0", vsb, lastError_)) return false;
        if (!CompileShaderBlob(pipePath, "ps_present", "ps_5_0", psb, lastError_)) return false;
        if (FAILED(device_->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vsPresent_))) return false;
        if (FAILED(device_->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &psPresent_))) return false;
    }

    // Anime4K 8-layer AI Native AA (Natural & Crisp CNNs)
    for (int i = 0; i < 8; ++i) {
        char eNat[32]{}, eCrp[32]{};
        sprintf_s(eNat, "cnn_nat_pass%d", i);
        sprintf_s(eCrp, "cnn_crisp_pass%d", i);
        if (!makeCS(natPath, eNat, csNeuralNat_[i])) return false;
        if (!makeCS(crpPath, eCrp, csNeuralCrisp_[i])) return false;
    }

    // Shared 4-level Optical Flow & 2x Frame Generation shaders
    if (!makeCS(fgPath, "cs_fg_luma_mip0", csFgLuma0_) ||
        !makeCS(fgPath, "cs_fg_downsample", csFgDownsample_) ||
        !makeCS(fgPath, "cs_fg_flow_level", csFgFlowLevel_) ||
        !makeCS(fgPath, "cs_fg_flow_smooth", csFgFlowSmooth_) ||
        !makeCS(fgPath, "cs_fg_scene_cut", csFgSceneCut_) ||
        !makeCS(fgPath, "cs_fg_interpolate", csFgInterpolate_)) {
        return false;
    }

    return true;
}

bool Dx11Renderer::createTex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, bool uav, GpuTex& out) {
    out.reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = std::max(w, 1u);
    td.Height = std::max(h, 1u);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);

    if (FAILED(device_->CreateTexture2D(&td, nullptr, &out.tex))) return false;
    if (FAILED(device_->CreateShaderResourceView(out.tex.Get(), nullptr, &out.srv))) return false;
    if (uav && FAILED(device_->CreateUnorderedAccessView(out.tex.Get(), nullptr, &out.uav))) return false;
    out.w = td.Width;
    out.h = td.Height;
    out.fmt = fmt;
    return true;
}

bool Dx11Renderer::ensureInputResources(uint32_t w, uint32_t h, CapturePixelFormat fmt) {
    uint32_t rw = w, rh = h;
    DXGI_FORMAT rfmt = DXGI_FORMAT_R8_UINT;
    switch (fmt) {
        case CapturePixelFormat::NV12:   rw = w; rh = h + h / 2; rfmt = DXGI_FORMAT_R8_UINT; break;
        case CapturePixelFormat::YUY2:
            if (w < 2 || (w & 1u) != 0) return false;
            rw = w / 2; rh = h; rfmt = DXGI_FORMAT_R8G8B8A8_UINT; break;
        case CapturePixelFormat::P010:   rw = w; rh = h + h / 2; rfmt = DXGI_FORMAT_R16_UINT; break;
        case CapturePixelFormat::BGRA32: rw = w; rh = h;         rfmt = DXGI_FORMAT_B8G8R8A8_UNORM; break;
        case CapturePixelFormat::BGR24:  rw = w * 3; rh = h;     rfmt = DXGI_FORMAT_R8_UINT; break;
        default: return false;
    }

    if (!rawTex_ || rawTexW_ != rw || rawTexH_ != rh || rawFormat_ != fmt) {
        rawTex_.Reset();
        rawSrv_.Reset();
        D3D11_TEXTURE2D_DESC td{};
        td.Width = rw;
        td.Height = rh;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = rfmt;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DYNAMIC;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(device_->CreateTexture2D(&td, nullptr, &rawTex_))) return false;
        if (FAILED(device_->CreateShaderResourceView(rawTex_.Get(), nullptr, &rawSrv_))) return false;
        rawTexW_ = rw;
        rawTexH_ = rh;
        rawFormat_ = fmt;
    }

    if (inW_ == w && inH_ == h && rawRgba_.tex) {
        return true;
    }

    inW_ = w;
    inH_ = h;
    stats_.inWidth = w;
    stats_.inHeight = h;
    frameCount_ = 0;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    taaResetPending_ = true;

    // Reset lazy ArtCNN textures on resolution change
    artConv0_.reset();
    artConvPing_.reset();
    artConvPong_.reset();
    artConv6_.reset();
    art2xTex_.reset();

    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, rawRgba_)) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, debandTex_)) return false;
    for (int i = 0; i < 7; ++i) {
        if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, cnnFeat_[i])) return false;
    }
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, cnnOut_)) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16_UINT, true, cmaa2Edges_)) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16_FLOAT, true, smaaEdges_)) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, smaaWeights_)) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, spatial_[0])) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, spatial_[1])) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, enhanced_[0])) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, enhanced_[1])) return false;
    if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, interpTex_)) return false;

    // 4-level pyramid starting at half resolution (W/2, W/4, W/8, W/16)
    uint32_t pw = std::max(w / 2, 16u);
    uint32_t ph = std::max(h / 2, 16u);
    for (int lvl = 0; lvl < kFgLevels; ++lvl) {
        if (!createTex(pw, ph, DXGI_FORMAT_R16_FLOAT, true, fgLuma_[0][lvl])) return false;
        if (!createTex(pw, ph, DXGI_FORMAT_R16_FLOAT, true, fgLuma_[1][lvl])) return false;
        if (!createTex(pw, ph, DXGI_FORMAT_R16G16_FLOAT, true, fgFlow01_[lvl])) return false;
        if (!createTex(pw, ph, DXGI_FORMAT_R16G16_FLOAT, true, fgFlow10_[lvl])) return false;
        if (lvl == 0) {
            if (!createTex(pw, ph, DXGI_FORMAT_R16G16_FLOAT, true, fgFlow01Smooth_)) return false;
            if (!createTex(pw, ph, DXGI_FORMAT_R16G16_FLOAT, true, fgFlow10Smooth_)) return false;
        }
        pw = std::max(pw / 2, 8u);
        ph = std::max(ph / 2, 8u);
    }

    return true;
}

bool Dx11Renderer::ensureArtCnnResources(uint32_t w, uint32_t h, bool need2xOut) {
    if (!artConv0_.tex || artConv6_.w != w || artConv6_.h != h) {
        if (!createTex(w * 2, h * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, true, artConv0_)) return false;
        if (!createTex(w * 2, h * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, true, artConvPing_)) return false;
        if (!createTex(w * 2, h * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, true, artConvPong_)) return false;
        if (!createTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, true, artConv6_)) return false;
    }
    if (need2xOut && (!art2xTex_.tex || art2xTex_.w != w * 2 || art2xTex_.h != h * 2)) {
        if (!createTex(w * 2, h * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, true, art2xTex_)) return false;
    }
    return true;
}

bool Dx11Renderer::ensureOutputResources(uint32_t outW, uint32_t outH) {
    if (outW_ == outW && outH_ == outH && scaledTex_.tex && rcasTex_.tex) {
        return true;
    }
    outW_ = std::max(outW, 16u);
    outH_ = std::max(outH, 16u);
    stats_.outWidth = outW_;
    stats_.outHeight = outH_;
    if (!createTex(outW_, outH_, DXGI_FORMAT_R16G16B16A16_FLOAT, true, scaledTex_)) return false;
    if (!createTex(outW_, outH_, DXGI_FORMAT_R16G16B16A16_FLOAT, true, rcasTex_)) return false;
    return true;
}

void Dx11Renderer::unbindCompute() {
    ID3D11ShaderResourceView* nullSrvs[8] = {};
    ID3D11UnorderedAccessView* nullUavs[2] = {};
    ctx_->CSSetShaderResources(0, 8, nullSrvs);
    ctx_->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
}

void Dx11Renderer::runDeband(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav, float strength) {
    unbindCompute();
    ID3D11Buffer* cbs[] = { pipelineCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get(), pointClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 2, samps);
    ID3D11ShaderResourceView* srvs[] = { inSrv };
    ID3D11UnorderedAccessView* uavs[] = { outUav };
    ctx_->CSSetShader(csDeband_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 1, srvs);
    ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx_->Dispatch(DivUp(inW_, 16), DivUp(inH_, 16), 1);
    unbindCompute();
    (void)strength;
}

void Dx11Renderer::runNeuralNativeAA(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav,
                                     bool crispModel, float strength) {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(neuralCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        auto* cb = static_cast<NeuralCBData*>(m.pData);
        cb->size[0] = inW_;
        cb->size[1] = inH_;
        cb->strength = strength;
        cb->pad = 0.0f;
        ctx_->Unmap(neuralCb_.Get(), 0);
    }
    ID3D11Buffer* cbs[] = { neuralCb_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);

    auto* shaders = crispModel ? csNeuralCrisp_ : csNeuralNat_;
    const uint32_t gx = DivUp(inW_, 8);
    const uint32_t gy = DivUp(inH_, 8);

    for (int i = 0; i < 7; ++i) {
        unbindCompute();
        ID3D11ShaderResourceView* srvs[] = { (i == 0) ? inSrv : cnnFeat_[i - 1].srv.Get() };
        ID3D11UnorderedAccessView* uavs[] = { cnnFeat_[i].uav.Get() };
        ctx_->CSSetShader(shaders[i].Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, srvs);
        ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }

    unbindCompute();
    ID3D11ShaderResourceView* finalSrvs[8] = {
        inSrv,
        cnnFeat_[0].srv.Get(), cnnFeat_[1].srv.Get(), cnnFeat_[2].srv.Get(),
        cnnFeat_[3].srv.Get(), cnnFeat_[4].srv.Get(), cnnFeat_[5].srv.Get(),
        cnnFeat_[6].srv.Get()
    };
    ID3D11UnorderedAccessView* finalUavs[] = { outUav };
    ctx_->CSSetShader(shaders[7].Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 8, finalSrvs);
    ctx_->CSSetUnorderedAccessViews(0, 1, finalUavs, nullptr);
    ctx_->Dispatch(gx, gy, 1);
    unbindCompute();
}

void Dx11Renderer::runArtCnnCore(ID3D11ShaderResourceView* inSrv, float strength) {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(neuralCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        auto* cb = static_cast<NeuralCBData*>(m.pData);
        cb->size[0] = inW_;
        cb->size[1] = inH_;
        cb->strength = strength;
        cb->pad = 0.0f;
        ctx_->Unmap(neuralCb_.Get(), 0);
    }
    ID3D11Buffer* cbs[] = { neuralCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 1, samps);

    const uint32_t gx = DivUp(inW_, 8);
    const uint32_t gy = DivUp(inH_, 8);

    // Pass 0: RGB Luma -> artConv0_ (kept for residual skip in Pass 6)
    unbindCompute();
    {
        ID3D11ShaderResourceView* s[] = { inSrv };
        ID3D11UnorderedAccessView* u[] = { artConv0_.uav.Get() };
        ctx_->CSSetShader(csArtCnn_[0].Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }

    // Passes 1..5: ping-pong between artConvPing_ and artConvPong_
    // Pass 1: artConv0_ -> artConvPing_
    // Pass 2: artConvPing_ -> artConvPong_
    // Pass 3: artConvPong_ -> artConvPing_
    // Pass 4: artConvPing_ -> artConvPong_
    // Pass 5: artConvPong_ -> artConvPing_
    for (int i = 1; i <= 5; ++i) {
        unbindCompute();
        ID3D11ShaderResourceView* src = (i == 1) ? artConv0_.srv.Get()
                                      : ((i % 2 == 0) ? artConvPing_.srv.Get() : artConvPong_.srv.Get());
        ID3D11UnorderedAccessView* dst = (i % 2 == 1) ? artConvPing_.uav.Get() : artConvPong_.uav.Get();
        ctx_->CSSetShader(csArtCnn_[i].Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, &src);
        ctx_->CSSetUnorderedAccessViews(0, 1, &dst, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }

    // Pass 6: (artConvPing_ [conv5] + artConv0_ [conv0]) -> artConv6_ (W x H, 2x2 sub-pixel luma)
    unbindCompute();
    {
        ID3D11ShaderResourceView* s[2] = { artConvPing_.srv.Get(), artConv0_.srv.Get() };
        ID3D11UnorderedAccessView* u[] = { artConv6_.uav.Get() };
        ctx_->CSSetShader(csArtCnn_[6].Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 2, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }
    unbindCompute();
}

bool Dx11Renderer::runArtCnn1x(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav, float strength) {
    if (!ensureArtCnnResources(inW_, inH_, false)) return false;
    runArtCnnCore(inSrv, strength);

    // Pass 7A: 2x->1x SSAA resolve back to native resolution
    ID3D11Buffer* cbs[] = { neuralCb_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ID3D11ShaderResourceView* s[2] = { inSrv, artConv6_.srv.Get() };
    ID3D11UnorderedAccessView* u[] = { outUav };
    ctx_->CSSetShader(csArtCnnResolve1x_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 2, s);
    ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
    ctx_->Dispatch(DivUp(inW_, 16), DivUp(inH_, 16), 1);
    unbindCompute();
    return true;
}

bool Dx11Renderer::runArtCnn2x(ID3D11ShaderResourceView* inSrv, GpuTex& out2x) {
    if (!ensureArtCnnResources(inW_, inH_, true)) return false;
    runArtCnnCore(inSrv, 1.0f);

    // Pass 7B: Depth-To-Space 2x Luma + Catmull-Rom Chroma -> 2W x 2H RGB
    ID3D11Buffer* cbs[] = { neuralCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 1, samps);
    ID3D11ShaderResourceView* s[2] = { inSrv, artConv6_.srv.Get() };
    ID3D11UnorderedAccessView* u[] = { out2x.uav.Get() };
    ctx_->CSSetShader(csArtCnnUpscale2x_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 2, s);
    ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
    ctx_->Dispatch(DivUp(inW_ * 2, 16), DivUp(inH_ * 2, 16), 1);
    unbindCompute();
    return true;
}

void Dx11Renderer::runCmaa2(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav) {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(cmaa2Cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        auto* cb = static_cast<Cmaa2CBData*>(m.pData);
        cb->size[0] = inW_;
        cb->size[1] = inH_;
        cb->edgeThreshold = 0.070f;
        cb->localContrast = 0.16f;
        ctx_->Unmap(cmaa2Cb_.Get(), 0);
    }
    ID3D11Buffer* cbs[] = { cmaa2Cb_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    const uint32_t gx = DivUp(inW_, 16);
    const uint32_t gy = DivUp(inH_, 16);

    // Pass 1: Perceptual RGB Edge Detection + Local Contrast Adaptation
    unbindCompute();
    {
        ID3D11ShaderResourceView* s[] = { inSrv };
        ID3D11UnorderedAccessView* u[] = { cmaa2Edges_.uav.Get() };
        ctx_->CSSetShader(csCmaa2Edges_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }

    // Pass 2: Z-Shape & Simple-Shape Conservative Blend
    unbindCompute();
    {
        ID3D11ShaderResourceView* s[2] = { inSrv, cmaa2Edges_.srv.Get() };
        ID3D11UnorderedAccessView* u[] = { outUav };
        ctx_->CSSetShader(csCmaa2Blend_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 2, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(gx, gy, 1);
    }
    unbindCompute();
}

void Dx11Renderer::runSmaa(ID3D11ShaderResourceView* inSrv, ID3D11UnorderedAccessView* outUav) {
    const uint32_t gx = DivUp(inW_, 16);
    const uint32_t gy = DivUp(inH_, 16);
    ID3D11Buffer* cbs[] = { pipelineCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get(), pointClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 2, samps);

    unbindCompute();
    ID3D11ShaderResourceView* s1[] = { inSrv };
    ID3D11UnorderedAccessView* u1[] = { smaaEdges_.uav.Get() };
    ctx_->CSSetShader(csSmaaEdges_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 1, s1);
    ctx_->CSSetUnorderedAccessViews(0, 1, u1, nullptr);
    ctx_->Dispatch(gx, gy, 1);

    unbindCompute();
    ID3D11ShaderResourceView* s2[] = { inSrv, smaaEdges_.srv.Get() };
    ID3D11UnorderedAccessView* u2[] = { smaaWeights_.uav.Get() };
    ctx_->CSSetShader(csSmaaWeights_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 2, s2);
    ctx_->CSSetUnorderedAccessViews(0, 1, u2, nullptr);
    ctx_->Dispatch(gx, gy, 1);

    unbindCompute();
    ID3D11ShaderResourceView* s3[] = { inSrv, smaaEdges_.srv.Get(), smaaWeights_.srv.Get() };
    ID3D11UnorderedAccessView* u3[] = { outUav };
    ctx_->CSSetShader(csSmaaBlend_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 3, s3);
    ctx_->CSSetUnorderedAccessViews(0, 1, u3, nullptr);
    ctx_->Dispatch(gx, gy, 1);
    unbindCompute();
}

void Dx11Renderer::runOpticalFlowPyramid(const AppSettings& settings) {
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    auto updateFgCb = [&](uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, bool hasCoarse, float maxFlow) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx_->Map(fgCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            auto* cb = static_cast<FrameGenCBData*>(m.pData);
            cb->srcSize[0] = sw; cb->srcSize[1] = sh;
            cb->dstSize[0] = dw; cb->dstSize[1] = dh;
            cb->hasCoarse = hasCoarse ? 1u : 0u;
            cb->hudProtect = settings.fgHudProtect ? 1u : 0u;
            cb->alpha = 0.5f;
            cb->smoothness = settings.fgFlowSmoothness;
            cb->sceneCutThr = settings.fgSceneCutThreshold;
            cb->maxFlowPx = maxFlow;
            cb->pad[0] = cb->pad[1] = 0.0f;
            ctx_->Unmap(fgCb_.Get(), 0);
        }
        ID3D11Buffer* cbs[] = { fgCb_.Get() };
        ctx_->CSSetConstantBuffers(0, 1, cbs);
    };

    ID3D11SamplerState* samps[] = { linearClamp_.Get() };
    ctx_->CSSetSamplers(0, 1, samps);

    // 1. Build 4-level luma pyramid from clean un-accumulated spatial_[curr]
    {
        unbindCompute();
        updateFgCb(inW_, inH_, fgLuma_[curr][0].w, fgLuma_[curr][0].h, false, 0.0f);
        ID3D11ShaderResourceView* s[] = { spatial_[curr].srv.Get() };
        ID3D11UnorderedAccessView* u[] = { fgLuma_[curr][0].uav.Get() };
        ctx_->CSSetShader(csFgLuma0_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(DivUp(fgLuma_[curr][0].w, 16), DivUp(fgLuma_[curr][0].h, 16), 1);

        ctx_->CSSetShader(csFgDownsample_.Get(), nullptr, 0);
        for (int lvl = 1; lvl < kFgLevels; ++lvl) {
            unbindCompute();
            updateFgCb(fgLuma_[curr][lvl - 1].w, fgLuma_[curr][lvl - 1].h,
                       fgLuma_[curr][lvl].w, fgLuma_[curr][lvl].h, false, 0.0f);
            ID3D11ShaderResourceView* ds[] = { fgLuma_[curr][lvl - 1].srv.Get() };
            ID3D11UnorderedAccessView* du[] = { fgLuma_[curr][lvl].uav.Get() };
            ctx_->CSSetShaderResources(0, 1, ds);
            ctx_->CSSetUnorderedAccessViews(0, 1, du, nullptr);
            ctx_->Dispatch(DivUp(fgLuma_[curr][lvl].w, 16), DivUp(fgLuma_[curr][lvl].h, 16), 1);
        }
    }

    if (frameCount_ < 2) {
        unbindCompute();
        flowComputedForCurrent_ = false;
        return;
    }

    // 2. Scene cut detection on coarsest mip
    {
        unbindCompute();
        const int cLvl = kFgLevels - 1;
        updateFgCb(fgLuma_[prev][cLvl].w, fgLuma_[prev][cLvl].h, 1, 1, false, 0.0f);
        ID3D11ShaderResourceView* s[] = { fgLuma_[prev][cLvl].srv.Get(), fgLuma_[curr][cLvl].srv.Get() };
        ID3D11UnorderedAccessView* u[] = { fgSceneCutTex_.uav.Get() };
        ctx_->CSSetShader(csFgSceneCut_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 2, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(1, 1, 1);
    }

    // 3. Coarse-to-fine bidirectional optical flow (F0->F1 and F1->F0)
    ctx_->CSSetShader(csFgFlowLevel_.Get(), nullptr, 0);
    for (int lvl = kFgLevels - 1; lvl >= 0; --lvl) {
        bool hasCoarse = (lvl < kFgLevels - 1);
        uint32_t sw = hasCoarse ? fgFlow01_[lvl + 1].w : fgFlow01_[lvl].w;
        uint32_t sh = hasCoarse ? fgFlow01_[lvl + 1].h : fgFlow01_[lvl].h;
        uint32_t dw = fgFlow01_[lvl].w;
        uint32_t dh = fgFlow01_[lvl].h;
        float maxFlow = static_cast<float>(std::max(dw, dh)) * 0.08f;

        unbindCompute();
        updateFgCb(sw, sh, dw, dh, hasCoarse, maxFlow);
        ID3D11ShaderResourceView* sf[] = {
            fgLuma_[prev][lvl].srv.Get(),
            fgLuma_[curr][lvl].srv.Get(),
            hasCoarse ? fgFlow01_[lvl + 1].srv.Get() : nullptr
        };
        ID3D11UnorderedAccessView* uf[] = { fgFlow01_[lvl].uav.Get() };
        ctx_->CSSetShaderResources(0, 3, sf);
        ctx_->CSSetUnorderedAccessViews(0, 1, uf, nullptr);
        ctx_->Dispatch(DivUp(dw, 16), DivUp(dh, 16), 1);

        unbindCompute();
        ID3D11ShaderResourceView* sb[] = {
            fgLuma_[curr][lvl].srv.Get(),
            fgLuma_[prev][lvl].srv.Get(),
            hasCoarse ? fgFlow10_[lvl + 1].srv.Get() : nullptr
        };
        ID3D11UnorderedAccessView* ub[] = { fgFlow10_[lvl].uav.Get() };
        ctx_->CSSetShaderResources(0, 3, sb);
        ctx_->CSSetUnorderedAccessViews(0, 1, ub, nullptr);
        ctx_->Dispatch(DivUp(dw, 16), DivUp(dh, 16), 1);
    }

    // 4. Edge-preserving joint bilateral flow smoothing at finest flow level
    ctx_->CSSetShader(csFgFlowSmooth_.Get(), nullptr, 0);
    {
        uint32_t fw = fgFlow01_[0].w, fh = fgFlow01_[0].h;
        updateFgCb(fw, fh, fw, fh, false, 0.0f);

        unbindCompute();
        ID3D11ShaderResourceView* s0[] = { fgFlow01_[0].srv.Get(), fgLuma_[prev][0].srv.Get() };
        ID3D11UnorderedAccessView* u0[] = { fgFlow01Smooth_.uav.Get() };
        ctx_->CSSetShaderResources(0, 2, s0);
        ctx_->CSSetUnorderedAccessViews(0, 1, u0, nullptr);
        ctx_->Dispatch(DivUp(fw, 16), DivUp(fh, 16), 1);

        unbindCompute();
        ID3D11ShaderResourceView* s1[] = { fgFlow10_[0].srv.Get(), fgLuma_[curr][0].srv.Get() };
        ID3D11UnorderedAccessView* u1[] = { fgFlow10Smooth_.uav.Get() };
        ctx_->CSSetShaderResources(0, 2, s1);
        ctx_->CSSetUnorderedAccessViews(0, 1, u1, nullptr);
        ctx_->Dispatch(DivUp(fw, 16), DivUp(fh, 16), 1);
    }

    unbindCompute();
    flowComputedForCurrent_ = true;
}

void Dx11Renderer::runTemporalAA(const AppSettings& settings) {
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(taaCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        auto* cb = static_cast<TemporalAACBData*>(m.pData);
        cb->size[0] = inW_;
        cb->size[1] = inH_;
        cb->flowSize[0] = fgFlow10Smooth_.w;
        cb->flowSize[1] = fgFlow10Smooth_.h;
        cb->strength = settings.taaStrength;
        cb->sceneCutThr = settings.fgSceneCutThreshold;
        cb->hudProtect = settings.fgHudProtect ? 1u : 0u;
        cb->resetHistory = (!flowComputedForCurrent_ || taaResetPending_) ? 1u : 0u;
        ctx_->Unmap(taaCb_.Get(), 0);
    }

    unbindCompute();
    ID3D11Buffer* cbs[] = { taaCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 1, samps);
    ID3D11ShaderResourceView* srvs[6] = {
        spatial_[curr].srv.Get(),
        enhanced_[prev].srv.Get(),
        fgFlow01Smooth_.srv.Get(),
        fgFlow10Smooth_.srv.Get(),
        fgSceneCutTex_.srv.Get(),
        spatial_[prev].srv.Get()
    };
    ID3D11UnorderedAccessView* uavs[] = { enhanced_[curr].uav.Get() };
    ctx_->CSSetShader(csTemporalAA_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 6, srvs);
    ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx_->Dispatch(DivUp(inW_, 16), DivUp(inH_, 16), 1);
    unbindCompute();
    taaResetPending_ = false;
}

void Dx11Renderer::runFrameGenInterpolate(const AppSettings& settings) {
    if (!flowComputedForCurrent_ || frameCount_ < 2) {
        fgComputedForCurrent_ = false;
        return;
    }
    const int curr = currSlot_;
    const int prev = 1 - currSlot_;

    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx_->Map(fgCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        auto* cb = static_cast<FrameGenCBData*>(m.pData);
        cb->srcSize[0] = fgFlow01Smooth_.w;
        cb->srcSize[1] = fgFlow01Smooth_.h;
        cb->dstSize[0] = inW_;
        cb->dstSize[1] = inH_;
        cb->hasCoarse = 0u;
        cb->hudProtect = settings.fgHudProtect ? 1u : 0u;
        cb->alpha = 0.5f;
        cb->smoothness = settings.fgFlowSmoothness;
        cb->sceneCutThr = settings.fgSceneCutThreshold;
        cb->maxFlowPx = 0.0f;
        cb->pad[0] = cb->pad[1] = 0.0f;
        ctx_->Unmap(fgCb_.Get(), 0);
    }

    unbindCompute();
    ID3D11Buffer* cbs[] = { fgCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 1, samps);
    ID3D11ShaderResourceView* si[] = {
        enhanced_[prev].srv.Get(),
        enhanced_[curr].srv.Get(),
        fgFlow01Smooth_.srv.Get(),
        fgFlow10Smooth_.srv.Get(),
        fgSceneCutTex_.srv.Get()
    };
    ID3D11UnorderedAccessView* ui[] = { interpTex_.uav.Get() };
    ctx_->CSSetShader(csFgInterpolate_.Get(), nullptr, 0);
    ctx_->CSSetShaderResources(0, 5, si);
    ctx_->CSSetUnorderedAccessViews(0, 1, ui, nullptr);
    ctx_->Dispatch(DivUp(inW_, 16), DivUp(inH_, 16), 1);
    unbindCompute();
    fgComputedForCurrent_ = true;
}

void Dx11Renderer::ingestCapturedFrame(const CapturedFrame& frame, const AppSettings& settings) {
    if (!device_ || !ctx_ || frame.data.empty() || frame.width == 0 || frame.height == 0) return;
    if (!ensureInputResources(frame.width, frame.height, frame.format)) return;

    // Harvest previous GPU timestamp query if ready (non-blocking)
    int prevQ = 1 - queryIdx_;
    if (queryActive_[prevQ]) {
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
        if (ctx_->GetData(qDisjoint_[prevQ].Get(), &disj, sizeof(disj), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
            UINT64 t0 = 0, t1 = 0;
            if (!disj.Disjoint &&
                ctx_->GetData(qStart_[prevQ].Get(), &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                ctx_->GetData(qEnd_[prevQ].Get(), &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
                double ms = static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(disj.Frequency);
                stats_.gpuTimeMs = (stats_.gpuTimeMs <= 0.001) ? ms : (stats_.gpuTimeMs * 0.85 + ms * 0.15);
            }
            queryActive_[prevQ] = false;
        }
    }

    // Begin GPU timing
    bool timingStarted = false;
    if (!queryActive_[queryIdx_]) {
        ctx_->Begin(qDisjoint_[queryIdx_].Get());
        ctx_->End(qStart_[queryIdx_].Get());
        timingStarted = true;
    }

    // Sync DirectML ONNX model selection if user changed it
    bool needDml = (settings.aaMode == AntiAliasMode::DirectML_ONNX) ||
                   (settings.upscaler == UpscalerMode::DirectML_2x);
    if (needDml && dmlAi_.isAvailable() && lastDmlModelIdx_ != settings.onnxModelIndex) {
        dmlAi_.loadModel(settings.onnxModelIndex);
        lastDmlModelIdx_ = settings.onnxModelIndex;
        stats_.dmlStatus = dmlAi_.statusText();
        taaResetPending_ = true;
    }

    if (lastAaMode_ != settings.aaMode || lastTaaEnabled_ != settings.temporalAAEnabled) {
        taaResetPending_ = true;
        lastAaMode_ = settings.aaMode;
        lastTaaEnabled_ = settings.temporalAAEnabled;
    }

    // 1. Upload raw captured bytes into dynamic texture
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(ctx_->Map(rawTex_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        uint32_t rowBytes = frame.stride;
        uint32_t rows = rawTexH_;
        uint32_t copyRowBytes = std::min<uint32_t>(rowBytes, mapped.RowPitch);
        const uint8_t* src = frame.data.data();
        uint8_t* dst = static_cast<uint8_t*>(mapped.pData);
        if (mapped.RowPitch == rowBytes && frame.data.size() >= (size_t)rowBytes * rows) {
            std::memcpy(dst, src, (size_t)rowBytes * rows);
        } else {
            for (uint32_t y = 0; y < rows; ++y) {
                size_t offset = (size_t)y * rowBytes;
                if (offset + copyRowBytes <= frame.data.size()) {
                    std::memcpy(dst + (size_t)y * mapped.RowPitch, src + offset, copyRowBytes);
                }
            }
        }
        ctx_->Unmap(rawTex_.Get(), 0);
    }

    // 2. Color space conversion (+ Option 4 Luma-Guided Chroma Upsampling) -> rawRgba_
    frameIdx_++;
    {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx_->Map(pipelineCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            auto* cb = static_cast<PipelineCBData*>(m.pData);
            std::memset(cb, 0, sizeof(*cb));
            cb->inSize[0] = inW_;
            cb->inSize[1] = inH_;
            cb->outSize[0] = inW_;
            cb->outSize[1] = inH_;
            cb->format = static_cast<uint32_t>(frame.format);
            cb->colorRange = static_cast<uint32_t>(settings.colorRange);
            cb->hdrTonemap = settings.hdrTonemap ? 1u : 0u;
            cb->guidedChroma = settings.guidedChroma ? 1u : 0u;
            cb->debandStrength = settings.debandStrength;
            cb->frameIdx = frameIdx_;
            ctx_->Unmap(pipelineCb_.Get(), 0);
        }

        unbindCompute();
        ID3D11Buffer* cbs[] = { pipelineCb_.Get() };
        ctx_->CSSetConstantBuffers(0, 1, cbs);
        ID3D11ShaderResourceView* srvs[4] = {};
        if (frame.format == CapturePixelFormat::NV12 || frame.format == CapturePixelFormat::BGR24) srvs[0] = rawSrv_.Get();
        else if (frame.format == CapturePixelFormat::P010)   srvs[1] = rawSrv_.Get();
        else if (frame.format == CapturePixelFormat::YUY2)   srvs[2] = rawSrv_.Get();
        else if (frame.format == CapturePixelFormat::BGRA32) srvs[3] = rawSrv_.Get();

        ID3D11UnorderedAccessView* uavs[] = { rawRgba_.uav.Get() };
        ctx_->CSSetShader(csConvert_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 4, srvs);
        ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx_->Dispatch(DivUp(inW_, 16), DivUp(inH_, 16), 1);
        unbindCompute();
    }

    // 2b. Option 4: Edge-Preserving Multi-Ring Debanding (keeps rawRgba_ untouched for F4 compare!)
    GpuTex* cleanIn = &rawRgba_;
    if (settings.debandStrength > 0.005f) {
        runDeband(rawRgba_.srv.Get(), debandTex_.uav.Get(), settings.debandStrength);
        cleanIn = &debandTex_;
    }

    // Advance ping-pong history slot
    currSlot_ = 1 - currSlot_;
    frameCount_++;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    stats_.hasSignal = true;
    stats_.directMLActive = false;

    // 3. Spatial / Neural Native AA Stage -> spatial_[currSlot_]
    switch (settings.aaMode) {
        case AntiAliasMode::Off:
            ctx_->CopyResource(spatial_[currSlot_].tex.Get(), cleanIn->tex.Get());
            break;
        case AntiAliasMode::ArtCNN_SSAA:
            if (!runArtCnn1x(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get(), settings.aiStrength)) {
                ctx_->CopyResource(spatial_[currSlot_].tex.Get(), cleanIn->tex.Get());
            }
            break;
        case AntiAliasMode::ArtCNN_Plus_CMAA2:
            if (runArtCnn1x(cleanIn->srv.Get(), cnnOut_.uav.Get(), settings.aiStrength)) {
                runCmaa2(cnnOut_.srv.Get(), spatial_[currSlot_].uav.Get());
            } else {
                runCmaa2(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get());
            }
            break;
        case AntiAliasMode::DirectML_ONNX: {
            uint32_t dw = 0, dh = 0;
            ID3D11ShaderResourceView* dmlSrv = dmlAi_.run(cleanIn->tex.Get(), inW_, inH_,
                                                          settings.aiStrength, true, dw, dh);
            if (dmlSrv && dw == inW_ && dh == inH_) {
                ComPtr<ID3D11Resource> res;
                dmlSrv->GetResource(&res);
                ctx_->CopyResource(spatial_[currSlot_].tex.Get(), res.Get());
                stats_.directMLActive = true;
            } else {
                // Graceful fallback to ArtCNN SSAA if DirectML model failed / missing
                if (!runArtCnn1x(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get(), settings.aiStrength)) {
                    ctx_->CopyResource(spatial_[currSlot_].tex.Get(), cleanIn->tex.Get());
                }
            }
            stats_.dmlStatus = dmlAi_.statusText();
            break;
        }
        case AntiAliasMode::CMAA2:
            runCmaa2(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get());
            break;
        case AntiAliasMode::AI_CNN_Natural:
            runNeuralNativeAA(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get(), false, settings.aiStrength);
            break;
        case AntiAliasMode::AI_CNN_Crisp:
            runNeuralNativeAA(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get(), true, settings.aiStrength);
            break;
        case AntiAliasMode::AI_CNN_Plus_SMAA:
            runNeuralNativeAA(cleanIn->srv.Get(), cnnOut_.uav.Get(), false, settings.aiStrength);
            runSmaa(cnnOut_.srv.Get(), spatial_[currSlot_].uav.Get());
            break;
        case AntiAliasMode::SMAA_1x:
            runSmaa(cleanIn->srv.Get(), spatial_[currSlot_].uav.Get());
            break;
        default:
            ctx_->CopyResource(spatial_[currSlot_].tex.Get(), cleanIn->tex.Get());
            break;
    }

    // 4. Shared Bidirectional Optical Flow Pyramid (computed ONCE for both Temporal AA & 2x FG!)
    const bool wantTaa = settings.temporalAAEnabled && settings.taaStrength > 0.005f;
    if (wantTaa || settings.frameGenEnabled) {
        runOpticalFlowPyramid(settings);
    }

    // 5. Option 1: Temporal Optical-Flow AA (YCoCg Variance Clipping) -> enhanced_[currSlot_]
    if (wantTaa) {
        runTemporalAA(settings);
        stats_.temporalAAActive = flowComputedForCurrent_;
    } else {
        ctx_->CopyResource(enhanced_[currSlot_].tex.Get(), spatial_[currSlot_].tex.Get());
        stats_.temporalAAActive = false;
    }

    // 6. 2x Frame Generation Midpoint Synthesis (reusing the exact same optical flow!)
    if (settings.frameGenEnabled) {
        runFrameGenInterpolate(settings);
        stats_.frameGenActive = fgComputedForCurrent_;
    } else {
        stats_.frameGenActive = false;
    }

    if (timingStarted) {
        ctx_->End(qEnd_[queryIdx_].Get());
        ctx_->End(qDisjoint_[queryIdx_].Get());
        queryActive_[queryIdx_] = true;
        queryIdx_ = 1 - queryIdx_;
    }
}

void Dx11Renderer::computeDstRect(const AppSettings& settings, float outRect[4],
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

bool Dx11Renderer::renderToBackbuffer(bool useInterpolated, const AppSettings& settings) {
    if (!device_ || !ctx_) return false;
    if (!backbufferRtv_ && (!swapchain_ || !createBackbufferViews())) return false;

    const float clearColor[4] = { 0.03f, 0.035f, 0.045f, 1.0f };
    ctx_->ClearRenderTargetView(backbufferRtv_.Get(), clearColor);

    if (frameCount_ == 0 || !enhanced_[currSlot_].srv) {
        return true;
    }

    float dstRect[4]{};
    uint32_t targetW = inW_, targetH = inH_;
    computeDstRect(settings, dstRect, targetW, targetH);
    if (!ensureOutputResources(targetW, targetH)) return false;

    GpuTex& srcGpuTex = (useInterpolated && fgComputedForCurrent_) ? interpTex_ : enhanced_[currSlot_];
    ID3D11ShaderResourceView* srcSrv = srcGpuTex.srv.Get();
    uint32_t scaleInW = inW_;
    uint32_t scaleInH = inH_;
    uint32_t effectiveUpscaler = static_cast<uint32_t>(settings.upscaler);

    // 1. Optional Neural 2x Super-Resolution Stage (Option 2: ArtCNN 2x / Option 3: DirectML 2x)
    if (inW_ != outW_ || inH_ != outH_) {
        if (settings.upscaler == UpscalerMode::ArtCNN_2x) {
            if (runArtCnn2x(srcSrv, art2xTex_)) {
                srcSrv = art2xTex_.srv.Get();
                scaleInW = art2xTex_.w;
                scaleInH = art2xTex_.h;
                effectiveUpscaler = 1u; // Clean Catmull-Rom fit from 2x SR -> display target
            } else {
                effectiveUpscaler = 0u; // Fallback FSR1
            }
        } else if (settings.upscaler == UpscalerMode::DirectML_2x && dmlAi_.isAvailable()) {
            if (lastDmlModelIdx_ != settings.onnxModelIndex) {
                dmlAi_.loadModel(settings.onnxModelIndex);
                lastDmlModelIdx_ = settings.onnxModelIndex;
                stats_.dmlStatus = dmlAi_.statusText();
            }
            uint32_t dmlW = 0, dmlH = 0;
            ID3D11ShaderResourceView* dmlSrv = dmlAi_.run(srcGpuTex.tex.Get(), inW_, inH_,
                                                          1.0f, false, dmlW, dmlH);
            if (dmlSrv && dmlW > 0 && dmlH > 0) {
                srcSrv = dmlSrv;
                scaleInW = dmlW;
                scaleInH = dmlH;
                effectiveUpscaler = 1u; // Catmull-Rom fit from DirectML SR -> display target
                stats_.directMLActive = true;
            } else {
                effectiveUpscaler = 0u;
            }
            stats_.dmlStatus = dmlAi_.statusText();
        }
    }

    // Update Pipeline CB
    {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx_->Map(pipelineCb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
            auto* cb = static_cast<PipelineCBData*>(m.pData);
            cb->inSize[0] = scaleInW;
            cb->inSize[1] = scaleInH;
            cb->outSize[0] = outW_;
            cb->outSize[1] = outH_;
            cb->format = static_cast<uint32_t>(rawFormat_);
            cb->colorRange = static_cast<uint32_t>(settings.colorRange);
            cb->hdrTonemap = settings.hdrTonemap ? 1u : 0u;
            cb->rcasSharpness = settings.rcasSharpness;
            cb->upscaler = effectiveUpscaler;
            cb->splitCompare = settings.splitCompare ? 1u : 0u;
            cb->splitPos = settings.splitPos;
            cb->guidedChroma = settings.guidedChroma ? 1u : 0u;
            std::memcpy(cb->dstRect, dstRect, sizeof(dstRect));
            cb->debandStrength = settings.debandStrength;
            cb->frameIdx = frameIdx_;
            cb->pad1[0] = cb->pad1[1] = 0.0f;
            ctx_->Unmap(pipelineCb_.Get(), 0);
        }
    }

    ID3D11Buffer* cbs[] = { pipelineCb_.Get() };
    ID3D11SamplerState* samps[] = { linearClamp_.Get(), pointClamp_.Get() };
    ctx_->CSSetConstantBuffers(0, 1, cbs);
    ctx_->CSSetSamplers(0, 2, samps);

    // 2. Final Display Scaling (bypassed cleanly if exact 1:1 match — e.g. 1080p -> 2x SR -> 4K!)
    ID3D11ShaderResourceView* postScaleSrv = srcSrv;
    if (scaleInW != outW_ || scaleInH != outH_) {
        unbindCompute();
        ID3D11ShaderResourceView* s[] = { srcSrv };
        ID3D11UnorderedAccessView* u[] = { scaledTex_.uav.Get() };
        ctx_->CSSetShader(csUpscale_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(DivUp(outW_, 16), DivUp(outH_, 16), 1);
        postScaleSrv = scaledTex_.srv.Get();
    }

    // 3. AMD FidelityFX RCAS Sharpening
    ID3D11ShaderResourceView* finalSrv = postScaleSrv;
    if (settings.rcasSharpness > 0.005f) {
        unbindCompute();
        ID3D11ShaderResourceView* s[] = { postScaleSrv };
        ID3D11UnorderedAccessView* u[] = { rcasTex_.uav.Get() };
        ctx_->CSSetShader(csRcas_.Get(), nullptr, 0);
        ctx_->CSSetShaderResources(0, 1, s);
        ctx_->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx_->Dispatch(DivUp(outW_, 16), DivUp(outH_, 16), 1);
        finalSrv = rcasTex_.srv.Get();
    }
    unbindCompute();

    // 4. Draw fullscreen triangle to backbuffer
    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<float>(winW_);
    vp.Height = static_cast<float>(winH_);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    ctx_->RSSetViewports(1, &vp);

    ID3D11RenderTargetView* rtvs[] = { backbufferRtv_.Get() };
    ctx_->OMSetRenderTargets(1, rtvs, nullptr);
    ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_->IASetInputLayout(nullptr);
    ctx_->VSSetShader(vsPresent_.Get(), nullptr, 0);
    ctx_->PSSetShader(psPresent_.Get(), nullptr, 0);
    ctx_->PSSetConstantBuffers(0, 1, cbs);
    ctx_->PSSetSamplers(0, 2, samps);
    ID3D11ShaderResourceView* psSrvs[] = { finalSrv, rawRgba_.srv.Get() };
    ctx_->PSSetShaderResources(0, 2, psSrvs);
    ctx_->Draw(3, 0);

    ID3D11ShaderResourceView* nullPs[2] = {};
    ctx_->PSSetShaderResources(0, 2, nullPs);
    ctx_->OMSetRenderTargets(0, nullptr, nullptr);

    return true;
}

void Dx11Renderer::clearSignal() {
    stats_.hasSignal = false;
    stats_.frameGenActive = false;
    stats_.temporalAAActive = false;
    stats_.directMLActive = false;
    stats_.captureFps = 0.0;
    stats_.gpuTimeMs = 0.0;
    frameCount_ = 0;
    fgComputedForCurrent_ = false;
    flowComputedForCurrent_ = false;
    taaResetPending_ = true;
}

void Dx11Renderer::present(bool allowTearing, bool vsync) {
    if (!swapchain_) return;
    UINT syncInterval = vsync ? 1 : 0;
    UINT flags = (!vsync && allowTearing && tearingSupported_) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    swapchain_->Present(syncInterval, flags);

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (lastPresentQpc_ != 0) {
        double dt = static_cast<double>(now.QuadPart - lastPresentQpc_) / static_cast<double>(qpcFreq_);
        if (dt > 0.001 && dt < 0.5) {
            smoothedDisplayInterval_ = smoothedDisplayInterval_ * 0.9 + dt * 0.1;
            stats_.displayFps = 1.0 / smoothedDisplayInterval_;
        }
    }
    lastPresentQpc_ = now.QuadPart;
}
