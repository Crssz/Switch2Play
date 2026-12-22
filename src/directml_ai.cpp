#include "directml_ai.h"

#include <d3dcompiler.h>
#include <DirectML.h>
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>

using Microsoft::WRL::ComPtr;

namespace {

struct InteropCBData {
    uint32_t inSize[2];
    uint32_t modelOutSize[2];
    uint32_t dstTexSize[2];
    uint32_t channels;
    uint32_t scale;
    float    strength;
    uint32_t resolve1x;
    float    pad[2];
};
static_assert(sizeof(InteropCBData) == 48, "InteropCBData must be 48 bytes (12 DWORDs)");

static inline uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static bool CompileD3D12CS(const std::wstring& path, const char* entry, ComPtr<ID3DBlob>& outBlob) {
    ComPtr<ID3DBlob> err;
    UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL2;
    HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                    entry, "cs_5_0", flags, 0, &outBlob, &err);
    return SUCCEEDED(hr);
}

static D3D12_RESOURCE_BARRIER TransitionBarrier(ID3D12Resource* res,
                                                D3D12_RESOURCE_STATES before,
                                                D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

static D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    return b;
}

} // namespace

struct DirectMLAiEngine::Impl {
    ComPtr<IDMLDevice> dmlDev;
    const OrtDmlApi* dmlApi = nullptr;
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo dmlMemInfo{nullptr};
    struct IoBindingData {
        std::unique_ptr<Ort::IoBinding> ioBinding;
        Ort::Value inTensor{nullptr};
        Ort::Value outTensor{nullptr};
        void* inDmlAlloc = nullptr;
        void* outDmlAlloc = nullptr;
    };
    IoBindingData io[2];

    std::string inputName;
    std::string outputName;
    ONNXTensorElementDataType elemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
};

DirectMLAiEngine::DirectMLAiEngine() : impl_(std::make_unique<Impl>()) {}

DirectMLAiEngine::~DirectMLAiEngine() {
    shutdown();
}

bool DirectMLAiEngine::waitGpuIdle() {
    if (!cmdQueue_ || !fence12_ || !fenceEvent_) return false;
    ++fenceVal_;
    if (FAILED(cmdQueue_->Signal(fence12_.Get(), fenceVal_))) {
        return false;
    }
    if (fence12_->GetCompletedValue() < fenceVal_) {
        if (FAILED(fence12_->SetEventOnCompletion(fenceVal_, fenceEvent_))) {
            return false;
        }
        if (WaitForSingleObject(fenceEvent_, 5000) != WAIT_OBJECT_0) {
            return false;
        }
    }
    return true;
}

void DirectMLAiEngine::releaseIoSlot(int slot) {
    if (slot < 0 || slot > 1) return;
    if (!waitGpuIdle() && cmdQueue_ && fence12_ && fenceEvent_) {
        statusText_ = L"DirectML GPU wait timeout during release";
    }
    if (impl_) {
        auto& b = impl_->io[slot];
        b.ioBinding.reset();
        b.inTensor = Ort::Value{nullptr};
        b.outTensor = Ort::Value{nullptr};
        if (impl_->dmlApi) {
            if (b.inDmlAlloc) {
                impl_->dmlApi->FreeGPUAllocation(b.inDmlAlloc);
                b.inDmlAlloc = nullptr;
            }
            if (b.outDmlAlloc) {
                impl_->dmlApi->FreeGPUAllocation(b.outDmlAlloc);
                b.outDmlAlloc = nullptr;
            }
        }
    }
    auto& s = ioSlots_[slot];
    s.outSharedSrv11.Reset();
    s.outSharedTex11.Reset();
    s.inSharedTex11.Reset();
    s.inSharedTex12.Reset();
    s.outSharedTex12.Reset();
    s.inDmlBuf12.Reset();
    s.outDmlBuf12.Reset();
    s.inW = s.inH = s.outW = s.outH = 0;
}

void DirectMLAiEngine::releaseIoResources() {
    if (!waitGpuIdle() && cmdQueue_ && fence12_ && fenceEvent_) {
        statusText_ = L"DirectML GPU wait timeout during release";
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (impl_) {
            auto& b = impl_->io[slot];
            b.ioBinding.reset();
            b.inTensor = Ort::Value{nullptr};
            b.outTensor = Ort::Value{nullptr};
            if (impl_->dmlApi) {
                if (b.inDmlAlloc) {
                    impl_->dmlApi->FreeGPUAllocation(b.inDmlAlloc);
                    b.inDmlAlloc = nullptr;
                }
                if (b.outDmlAlloc) {
                    impl_->dmlApi->FreeGPUAllocation(b.outDmlAlloc);
                    b.outDmlAlloc = nullptr;
                }
            }
        }
        auto& s = ioSlots_[slot];
        s.outSharedSrv11.Reset();
        s.outSharedTex11.Reset();
        s.inSharedTex11.Reset();
        s.inSharedTex12.Reset();
        s.outSharedTex12.Reset();
        s.inDmlBuf12.Reset();
        s.outDmlBuf12.Reset();
        s.inW = s.inH = s.outW = s.outH = 0;
    }
}

void DirectMLAiEngine::shutdown() {
    releaseIoResources();
    if (impl_) {
        impl_->session.reset();
        impl_->dmlMemInfo = Ort::MemoryInfo{nullptr};
        impl_->env.reset();
        impl_->dmlDev.Reset();
        impl_->dmlApi = nullptr;
    }
    psoTexToNchw_.Reset();
    psoNchwToTex_.Reset();
    rootSig_.Reset();
    srvUavHeap_.Reset();
    cmdListPre_.Reset();
    cmdListPost_.Reset();
    allocPre_.Reset();
    allocPost_.Reset();
    fence12_.Reset();
    fence11_.Reset();
    cmdQueue_.Reset();
    d3d12Dev_.Reset();
    d3d11Ctx4_.Reset();
    d3d11Dev5_.Reset();
    d3d11Dev1_.Reset();
    if (fenceEvent_) {
        CloseHandle(fenceEvent_);
        fenceEvent_ = nullptr;
    }
    initialized_ = false;
    modelLoaded_ = false;
}

bool DirectMLAiEngine::initialize(ID3D11Device* d3d11Dev, ID3D11DeviceContext* d3d11Ctx,
                                  const std::wstring& shaderDir, const std::wstring& modelsDir) {
    shutdown();
    shaderDir_ = shaderDir;
    modelsDir_ = modelsDir;

    if (!d3d11Dev || !d3d11Ctx) return false;
    if (FAILED(d3d11Dev->QueryInterface(IID_PPV_ARGS(&d3d11Dev1_))) ||
        FAILED(d3d11Dev->QueryInterface(IID_PPV_ARGS(&d3d11Dev5_))) ||
        FAILED(d3d11Ctx->QueryInterface(IID_PPV_ARGS(&d3d11Ctx4_)))) {
        statusText_ = L"DX11.4 Fence interop unavailable";
        return false;
    }

    // Match the exact DXGI adapter used by DX11
    ComPtr<IDXGIDevice> dxgiDev;
    ComPtr<IDXGIAdapter> adapter11;
    DXGI_ADAPTER_DESC desc11{};
    if (FAILED(d3d11Dev->QueryInterface(IID_PPV_ARGS(&dxgiDev))) ||
        FAILED(dxgiDev->GetAdapter(&adapter11)) ||
        FAILED(adapter11->GetDesc(&desc11))) {
        statusText_ = L"Failed to query DX11 adapter";
        return false;
    }

    ComPtr<IDXGIFactory4> factory4;
    ComPtr<IDXGIAdapter1> adapter12;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory4))) ||
        FAILED(factory4->EnumAdapterByLuid(desc11.AdapterLuid, IID_PPV_ARGS(&adapter12)))) {
        statusText_ = L"Failed to match DX12 adapter";
        return false;
    }

    if (FAILED(D3D12CreateDevice(adapter12.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d12Dev_)))) {
        statusText_ = L"DX12 device creation failed";
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (FAILED(d3d12Dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&cmdQueue_)))) {
        statusText_ = L"DX12 queue creation failed";
        return false;
    }

    if (FAILED(d3d12Dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocPre_))) ||
        FAILED(d3d12Dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocPost_))) ||
        FAILED(d3d12Dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocPre_.Get(), nullptr, IID_PPV_ARGS(&cmdListPre_))) ||
        FAILED(d3d12Dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocPost_.Get(), nullptr, IID_PPV_ARGS(&cmdListPost_)))) {
        statusText_ = L"DX12 command list creation failed";
        return false;
    }
    cmdListPre_->Close();
    cmdListPost_->Close();

    // Shared Fence between DX11 & DX12
    if (FAILED(d3d12Dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence12_)))) {
        statusText_ = L"DX12 shared fence failed";
        return false;
    }
    HANDLE hFence = nullptr;
    if (FAILED(d3d12Dev_->CreateSharedHandle(fence12_.Get(), nullptr, GENERIC_ALL, nullptr, &hFence))) {
        statusText_ = L"DX12 shared fence handle failed";
        return false;
    }
    HRESULT hrFence11 = d3d11Dev5_->OpenSharedFence(hFence, IID_PPV_ARGS(&fence11_));
    CloseHandle(hFence);
    if (FAILED(hrFence11)) {
        statusText_ = L"DX11 OpenSharedFence failed";
        return false;
    }
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) {
        statusText_ = L"CreateEventW failed";
        return false;
    }

    // DirectML Device
    if (FAILED(DMLCreateDevice(d3d12Dev_.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&impl_->dmlDev)))) {
        statusText_ = L"DirectML device creation failed";
        return false;
    }

    // ONNX Runtime Environment & DML API
    try {
        impl_->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "Switch2PlayDML");
        const OrtApi& ortApi = Ort::GetApi();
        OrtStatus* st = ortApi.GetExecutionProviderApi("DML", ORT_API_VERSION,
                                                       reinterpret_cast<const void**>(&impl_->dmlApi));
        if (st) {
            ortApi.ReleaseStatus(st);
            statusText_ = L"ONNX Runtime DML API unavailable";
            return false;
        }
        impl_->dmlMemInfo = Ort::MemoryInfo("DML", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
    } catch (...) {
        statusText_ = L"ONNX Runtime init exception";
        return false;
    }

    // Build DX12 Root Signature for interop compute shaders
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 2;
    srvRange.BaseShaderRegister = 0;
    srvRange.OffsetInDescriptorsFromTableStart = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
    uavRange.BaseShaderRegister = 0;
    uavRange.OffsetInDescriptorsFromTableStart = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = sizeof(InteropCBData) / 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srvRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uavRange;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_STATIC_SAMPLER_DESC samp{};
    samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.ShaderRegister = 0;
    samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3;
    rsd.pParameters = params;
    rsd.NumStaticSamplers = 1;
    rsd.pStaticSamplers = &samp;

    ComPtr<ID3DBlob> sigBlob, errBlob;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)) ||
        FAILED(d3d12Dev_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                              IID_PPV_ARGS(&rootSig_)))) {
        statusText_ = L"DX12 root signature failed";
        return false;
    }

    // Compile DX12 interop shaders
    const std::wstring interopHlsl = shaderDir_ + L"\\dml_interop.hlsl";
    ComPtr<ID3DBlob> csIn, csOut;
    if (!CompileD3D12CS(interopHlsl, "cs_tex_to_nchw", csIn) ||
        !CompileD3D12CS(interopHlsl, "cs_nchw_to_tex", csOut)) {
        statusText_ = L"Failed to compile dml_interop.hlsl";
        return false;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rootSig_.Get();
    pd.CS = { csIn->GetBufferPointer(), csIn->GetBufferSize() };
    if (FAILED(d3d12Dev_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoTexToNchw_)))) {
        statusText_ = L"DX12 PSO TexToNchw failed";
        return false;
    }
    pd.CS = { csOut->GetBufferPointer(), csOut->GetBufferSize() };
    if (FAILED(d3d12Dev_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoNchwToTex_)))) {
        statusText_ = L"DX12 PSO NchwToTex failed";
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 8; // 4 descriptors per IO slot (0 = scale/2x, 1 = 1x/SSAA resolve)
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(d3d12Dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srvUavHeap_)))) {
        statusText_ = L"DX12 descriptor heap failed";
        return false;
    }
    descSize_ = d3d12Dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    initialized_ = true;
    refreshModelList();
    statusText_ = models_.empty() ? L"No .onnx models in models/" : L"DirectML Ready";
    return true;
}

void DirectMLAiEngine::refreshModelList() {
    models_.clear();
    std::error_code ec;
    if (modelsDir_.empty() || !std::filesystem::exists(modelsDir_, ec)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(modelsDir_, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        auto p = entry.path();
        std::wstring ext = p.extension().wstring();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
        if (ext == L".onnx") {
            OnnxModelInfo info;
            info.filename = p.filename().wstring();
            info.fullPath = p.wstring();
            info.displayName = p.stem().wstring();
            models_.push_back(std::move(info));
        }
    }
    std::sort(models_.begin(), models_.end(), [](const OnnxModelInfo& a, const OnnxModelInfo& b) {
        return a.filename < b.filename;
    });
}

std::wstring DirectMLAiEngine::activeModelLabel() const {
    if (activeModelIdx_ >= 0 && activeModelIdx_ < static_cast<int>(models_.size())) {
        return models_[activeModelIdx_].displayName;
    }
    if (!models_.empty()) {
        return models_[0].displayName;
    }
    return L"(No .onnx in models/)";
}

bool DirectMLAiEngine::loadModel(int index) {
    if (!initialized_) return false;
    if (models_.empty()) {
        refreshModelList();
        if (models_.empty()) {
            statusText_ = L"Drop .onnx models into models/";
            return false;
        }
    }
    if (index < 0 || index >= static_cast<int>(models_.size())) index = 0;
    if (modelLoaded_ && activeModelIdx_ == index && impl_->session) {
        return true;
    }

    releaseIoResources();
    impl_->session.reset();
    modelLoaded_ = false;
    activeModelIdx_ = index;

    try {
        Ort::SessionOptions opts;
        opts.SetExecutionMode(ORT_SEQUENTIAL);
        opts.DisableMemPattern();
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        OrtStatus* st = impl_->dmlApi->SessionOptionsAppendExecutionProvider_DML1(
            opts, impl_->dmlDev.Get(), cmdQueue_.Get());
        if (st) {
            Ort::GetApi().ReleaseStatus(st);
            statusText_ = L"DirectML EP attach failed";
            return false;
        }

        impl_->session = std::make_unique<Ort::Session>(*impl_->env, models_[index].fullPath.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        auto inName = impl_->session->GetInputNameAllocated(0, alloc);
        auto outName = impl_->session->GetOutputNameAllocated(0, alloc);
        impl_->inputName = inName.get();
        impl_->outputName = outName.get();

        auto inTypeInfo = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        impl_->elemType = inTypeInfo.GetElementType();
        if (impl_->elemType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
            impl_->elemType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            impl_->session.reset();
            statusText_ = L"Unsupported ONNX element type (need FP16/FP32)";
            return false;
        }
        modelIsFp16_ = (impl_->elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        auto inShape = inTypeInfo.GetShape();
        if (inShape.size() == 4 && inShape[1] > 0) {
            if (inShape[1] != 1 && inShape[1] != 3) {
                impl_->session.reset();
                statusText_ = L"Unsupported ONNX channel count (need 1 or 3)";
                return false;
            }
            modelChannels_ = static_cast<uint32_t>(inShape[1]);
        } else {
            modelChannels_ = 3u;
        }

        // Determine output scale (1x, 2x, 4x): prefer static shape metadata before dummy probe
        modelScale_ = 1u;
        auto outTypeInfo = impl_->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        auto staticOutShape = outTypeInfo.GetShape();
        const bool hasStaticSpatial =
            (inShape.size() == 4 && inShape[2] > 0 && inShape[3] > 0 &&
             staticOutShape.size() == 4 && staticOutShape[2] > 0 && staticOutShape[3] >= inShape[3]);
        if (hasStaticSpatial) {
            uint32_t s = static_cast<uint32_t>(staticOutShape[3] / inShape[3]);
            if (s == 1u || s == 2u || s == 4u) modelScale_ = s;
        } else {
            // Probe exact output scale (1x vs 2x vs 4x) using a tiny 16x16 dummy run on CPU memory
            const int64_t probeW = 16, probeH = 16;
            std::array<int64_t, 4> pShape = { 1, static_cast<int64_t>(modelChannels_), probeH, probeW };
            size_t elemBytes = modelIsFp16_ ? 2 : 4;
            std::vector<uint8_t> dummyData(static_cast<size_t>(modelChannels_ * probeW * probeH) * elemBytes, 0);
            Ort::MemoryInfo cpuMem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value pIn = Ort::Value::CreateTensor(cpuMem, dummyData.data(), dummyData.size(),
                                                      pShape.data(), pShape.size(), impl_->elemType);
            const char* inNames[] = { impl_->inputName.c_str() };
            const char* outNames[] = { impl_->outputName.c_str() };
            auto outs = impl_->session->Run(Ort::RunOptions{nullptr}, inNames, &pIn, 1, outNames, 1);
            if (!outs.empty()) {
                auto outShape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
                if (outShape.size() == 4 && outShape[3] >= probeW) {
                    uint32_t s = static_cast<uint32_t>(outShape[3] / probeW);
                    if (s == 1u || s == 2u || s == 4u) modelScale_ = s;
                }
            }
        }

        modelLoaded_ = true;
        wchar_t buf[160]{};
        swprintf_s(buf, L"DML Ready: %s (%ux %s %s)",
                   models_[index].displayName.c_str(),
                   modelScale_,
                   modelChannels_ == 1u ? L"Y" : L"RGB",
                   modelIsFp16_ ? L"FP16" : L"FP32");
        statusText_ = buf;
        return true;
    } catch (const std::exception&) {
        impl_->session.reset();
        modelLoaded_ = false;
        statusText_ = L"Failed to load ONNX model";
        return false;
    }
}

bool DirectMLAiEngine::ensureBuffers(uint32_t inW, uint32_t inH, bool resolveTo1x, int slot) {
    if (!initialized_ || !modelLoaded_ || !impl_->session) return false;
    if (slot < 0 || slot > 1) return false;
    uint32_t dstW = resolveTo1x ? inW : (inW * modelScale_);
    uint32_t dstH = resolveTo1x ? inH : (inH * modelScale_);

    auto& ioSlot = ioSlots_[slot];
    auto& ioBind = impl_->io[slot];

    if (ioSlot.inW == inW && ioSlot.inH == inH && ioSlot.outW == dstW && ioSlot.outH == dstH &&
        ioSlot.resolve1x == resolveTo1x && ioSlot.inSharedTex11 && ioSlot.outSharedSrv11 && ioBind.ioBinding) {
        return true;
    }

    releaseIoSlot(slot);

    D3D12_HEAP_PROPERTIES defaultHeap{};
    defaultHeap.Type = D3D12_HEAP_TYPE_DEFAULT;

    // 1 & 2. Shared DX11 <-> DX12 Input & Output Textures (created in DX11 with NT handle, opened in DX12)
    auto makeSharedTex = [&](uint32_t tw, uint32_t th, bool needSrv11,
                             ComPtr<ID3D11Texture2D>& out11,
                             ComPtr<ID3D11ShaderResourceView>& outSrv11,
                             ComPtr<ID3D12Resource>& out12,
                             const wchar_t* tag) -> bool {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = tw;
        td.Height = th;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET;
        td.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

        HRESULT hr = d3d11Dev1_->CreateTexture2D(&td, nullptr, &out11);
        if (FAILED(hr)) {
            wchar_t eb[96]; swprintf_s(eb, L"DML err: tex11 %s hr=0x%08X", tag, (unsigned)hr); statusText_ = eb;
            return false;
        }
        if (needSrv11) {
            hr = d3d11Dev1_->CreateShaderResourceView(out11.Get(), nullptr, &outSrv11);
            if (FAILED(hr)) {
                wchar_t eb[96]; swprintf_s(eb, L"DML err: srv11 %s hr=0x%08X", tag, (unsigned)hr); statusText_ = eb;
                return false;
            }
        }
        ComPtr<IDXGIResource1> dxgiRes;
        hr = out11.As(&dxgiRes);
        if (FAILED(hr)) {
            statusText_ = L"DML err: IDXGIResource1";
            return false;
        }
        HANDLE hShared = nullptr;
        hr = dxgiRes->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &hShared);
        if (FAILED(hr)) {
            wchar_t eb[96]; swprintf_s(eb, L"DML err: CreateSharedHandle %s hr=0x%08X", tag, (unsigned)hr); statusText_ = eb;
            return false;
        }
        hr = d3d12Dev_->OpenSharedHandle(hShared, IID_PPV_ARGS(&out12));
        CloseHandle(hShared);
        if (FAILED(hr)) {
            wchar_t eb[96]; swprintf_s(eb, L"DML err: OpenSharedHandle12 %s hr=0x%08X", tag, (unsigned)hr); statusText_ = eb;
            return false;
        }
        return true;
    };

    ComPtr<ID3D11ShaderResourceView> unusedInSrv;
    if (!makeSharedTex(inW, inH, false, ioSlot.inSharedTex11, unusedInSrv, ioSlot.inSharedTex12, L"in") ||
        !makeSharedTex(dstW, dstH, true, ioSlot.outSharedTex11, ioSlot.outSharedSrv11, ioSlot.outSharedTex12, L"out")) {
        releaseIoSlot(slot);
        return false;
    }

    // 3. DirectML NCHW Tensor Buffers (input & output)
    const uint32_t modelOutW = inW * modelScale_;
    const uint32_t modelOutH = inH * modelScale_;
    const uint64_t elemBytes = modelIsFp16_ ? 2ull : 4ull;
    const uint64_t inElems = static_cast<uint64_t>(modelChannels_) * inW * inH;
    const uint64_t outElems = static_cast<uint64_t>(modelChannels_) * modelOutW * modelOutH;
    const uint64_t inBytes = ((inElems * elemBytes) + 255ull) & ~255ull;
    const uint64_t outBytes = ((outElems * elemBytes) + 255ull) & ~255ull;

    auto makeBuf = [&](uint64_t bytes, ComPtr<ID3D12Resource>& outBuf) {
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = bytes;
        bd.Height = 1;
        bd.DepthOrArraySize = 1;
        bd.MipLevels = 1;
        bd.Format = DXGI_FORMAT_UNKNOWN;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return SUCCEEDED(d3d12Dev_->CreateCommittedResource(
            &defaultHeap, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            nullptr, IID_PPV_ARGS(&outBuf)));
    };

    if (!makeBuf(inBytes, ioSlot.inDmlBuf12) || !makeBuf(outBytes, ioSlot.outDmlBuf12)) {
        releaseIoSlot(slot);
        statusText_ = L"DML err: makeBuf";
        return false;
    }

    // 4. Populate DX12 Descriptor Heap for this slot (base = slot * 4):
    // [+0] SRV inSharedTex12, [+1] SRV outDmlBuf12, [+2] UAV inDmlBuf12, [+3] UAV outSharedTex12
    const DXGI_FORMAT bufFmt = modelIsFp16_ ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R32_FLOAT;
    const uint32_t descBase = static_cast<uint32_t>(slot * 4);
    D3D12_CPU_DESCRIPTOR_HANDLE cpuBase = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();

    {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        d3d12Dev_->CreateShaderResourceView(ioSlot.inSharedTex12.Get(), &d, { cpuBase.ptr + (descBase + 0) * descSize_ });
    }
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = bufFmt;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.FirstElement = 0;
        d.Buffer.NumElements = static_cast<UINT>(outElems);
        d.Buffer.StructureByteStride = 0;
        d3d12Dev_->CreateShaderResourceView(ioSlot.outDmlBuf12.Get(), &d, { cpuBase.ptr + (descBase + 1) * descSize_ });
    }
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = bufFmt;
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.FirstElement = 0;
        d.Buffer.NumElements = static_cast<UINT>(inElems);
        d.Buffer.StructureByteStride = 0;
        d3d12Dev_->CreateUnorderedAccessView(ioSlot.inDmlBuf12.Get(), nullptr, &d, { cpuBase.ptr + (descBase + 2) * descSize_ });
    }
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        d3d12Dev_->CreateUnorderedAccessView(ioSlot.outSharedTex12.Get(), nullptr, &d, { cpuBase.ptr + (descBase + 3) * descSize_ });
    }

    // 5. Bind DirectML GPU Tensor Allocations via Ort::IoBinding (zero-copy!)
    try {
        OrtStatus* s1 = impl_->dmlApi->CreateGPUAllocationFromD3DResource(ioSlot.inDmlBuf12.Get(), &ioBind.inDmlAlloc);
        if (s1) {
            std::string msg = Ort::GetApi().GetErrorMessage(s1);
            Ort::GetApi().ReleaseStatus(s1);
            releaseIoSlot(slot);
            statusText_ = L"DML err alloc in: " + std::wstring(msg.begin(), msg.end());
            return false;
        }
        OrtStatus* s2 = impl_->dmlApi->CreateGPUAllocationFromD3DResource(ioSlot.outDmlBuf12.Get(), &ioBind.outDmlAlloc);
        if (s2) {
            std::string msg = Ort::GetApi().GetErrorMessage(s2);
            Ort::GetApi().ReleaseStatus(s2);
            releaseIoSlot(slot);
            statusText_ = L"DML err alloc out: " + std::wstring(msg.begin(), msg.end());
            return false;
        }

        std::array<int64_t, 4> inShape = { 1, static_cast<int64_t>(modelChannels_), inH, inW };
        std::array<int64_t, 4> outShape = { 1, static_cast<int64_t>(modelChannels_), modelOutH, modelOutW };

        ioBind.inTensor = Ort::Value::CreateTensor(
            impl_->dmlMemInfo, ioBind.inDmlAlloc, static_cast<size_t>(inElems * elemBytes),
            inShape.data(), inShape.size(), impl_->elemType);
        ioBind.outTensor = Ort::Value::CreateTensor(
            impl_->dmlMemInfo, ioBind.outDmlAlloc, static_cast<size_t>(outElems * elemBytes),
            outShape.data(), outShape.size(), impl_->elemType);

        ioBind.ioBinding = std::make_unique<Ort::IoBinding>(*impl_->session);
        ioBind.ioBinding->BindInput(impl_->inputName.c_str(), ioBind.inTensor);
        ioBind.ioBinding->BindOutput(impl_->outputName.c_str(), ioBind.outTensor);
    } catch (const std::exception& e) {
        releaseIoSlot(slot);
        std::string msg = e.what();
        statusText_ = L"DirectML IoBinding: " + std::wstring(msg.begin(), msg.end());
        return false;
    }

    ioSlot.inW = inW;
    ioSlot.inH = inH;
    ioSlot.outW = dstW;
    ioSlot.outH = dstH;
    ioSlot.resolve1x = resolveTo1x;
    return true;
}

ID3D11ShaderResourceView* DirectMLAiEngine::run(ID3D11Texture2D* srcTex11,
                                                uint32_t inW, uint32_t inH,
                                                float strength, bool resolveTo1x,
                                                uint32_t& outW, uint32_t& outH) {
    if (!initialized_ || !srcTex11 || inW == 0 || inH == 0) return nullptr;
    if (!modelLoaded_) {
        if (!loadModel(activeModelIdx_ >= 0 ? activeModelIdx_ : 0)) {
            return nullptr;
        }
    }
    const int slot = resolveTo1x ? 1 : 0;
    if (!ensureBuffers(inW, inH, resolveTo1x, slot)) {
        return nullptr;
    }
    auto& ioSlot = ioSlots_[slot];
    auto& ioBind = impl_->io[slot];
    const uint32_t descBase = static_cast<uint32_t>(slot * 4);

    // Ensure previous frame's DX12 allocators have completed before resetting them
    if (fenceVal_ > 0 && fence12_->GetCompletedValue() < fenceVal_) {
        if (FAILED(fence12_->SetEventOnCompletion(fenceVal_, fenceEvent_)) ||
            WaitForSingleObject(fenceEvent_, 2000) != WAIT_OBJECT_0) {
            statusText_ = L"DirectML GPU wait timeout";
            return nullptr;
        }
    }

    // 1. DX11 -> DX12 handoff (GPU copy + shared fence signal)
    d3d11Ctx4_->CopyResource(ioSlot.inSharedTex11.Get(), srcTex11);
    const uint64_t dx11DoneVal = ++fenceVal_;
    d3d11Ctx4_->Signal(fence11_.Get(), dx11DoneVal);
    d3d11Ctx4_->Flush();

    cmdQueue_->Wait(fence12_.Get(), dx11DoneVal);

    const uint32_t modelOutW = inW * modelScale_;
    const uint32_t modelOutH = inH * modelScale_;

    InteropCBData cb{};
    cb.inSize[0] = inW; cb.inSize[1] = inH;
    cb.modelOutSize[0] = modelOutW; cb.modelOutSize[1] = modelOutH;
    cb.dstTexSize[0] = ioSlot.outW; cb.dstTexSize[1] = ioSlot.outH;
    cb.channels = modelChannels_;
    cb.scale = modelScale_;
    cb.strength = strength;
    cb.resolve1x = resolveTo1x ? 1u : 0u;

    D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = srvUavHeap_->GetGPUDescriptorHandleForHeapStart();
    ID3D12DescriptorHeap* heaps[] = { srvUavHeap_.Get() };

    // 2. DX12 Pre-Pass: Shared RGBA16F Texture -> NCHW DirectML Tensor Buffer
    allocPre_->Reset();
    cmdListPre_->Reset(allocPre_.Get(), psoTexToNchw_.Get());
    cmdListPre_->SetComputeRootSignature(rootSig_.Get());
    cmdListPre_->SetDescriptorHeaps(1, heaps);
    cmdListPre_->SetComputeRoot32BitConstants(0, sizeof(InteropCBData) / 4, &cb, 0);
    cmdListPre_->SetComputeRootDescriptorTable(1, { gpuBase.ptr + (descBase + 0) * descSize_ });
    cmdListPre_->SetComputeRootDescriptorTable(2, { gpuBase.ptr + (descBase + 2) * descSize_ });

    D3D12_RESOURCE_BARRIER bIn = TransitionBarrier(ioSlot.inSharedTex12.Get(),
                                                   D3D12_RESOURCE_STATE_COMMON,
                                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    cmdListPre_->ResourceBarrier(1, &bIn);
    cmdListPre_->Dispatch(DivUp(inW, 16), DivUp(inH, 16), 1);

    D3D12_RESOURCE_BARRIER bPreEnd = UavBarrier(ioSlot.inDmlBuf12.Get());
    cmdListPre_->ResourceBarrier(1, &bPreEnd);
    cmdListPre_->Close();

    ID3D12CommandList* preLists[] = { cmdListPre_.Get() };
    cmdQueue_->ExecuteCommandLists(1, preLists);

    // 3. DirectML ONNX Runtime GPU Inference (runs directly on cmdQueue_!)
    try {
        impl_->session->Run(Ort::RunOptions{nullptr}, *ioBind.ioBinding);
    } catch (const std::exception& e) {
        std::string msg = e.what();
        statusText_ = L"DirectML Run: " + std::wstring(msg.begin(), msg.end());
        releaseIoSlot(slot);
        return nullptr;
    }

    // 4. DX12 Post-Pass: NCHW DirectML Output Buffer -> Shared RGBA16F Texture
    allocPost_->Reset();
    cmdListPost_->Reset(allocPost_.Get(), psoNchwToTex_.Get());
    cmdListPost_->SetComputeRootSignature(rootSig_.Get());
    cmdListPost_->SetDescriptorHeaps(1, heaps);
    cmdListPost_->SetComputeRoot32BitConstants(0, sizeof(InteropCBData) / 4, &cb, 0);
    cmdListPost_->SetComputeRootDescriptorTable(1, { gpuBase.ptr + (descBase + 0) * descSize_ });
    cmdListPost_->SetComputeRootDescriptorTable(2, { gpuBase.ptr + (descBase + 3) * descSize_ });

    D3D12_RESOURCE_BARRIER postBegin[3] = {
        UavBarrier(ioSlot.outDmlBuf12.Get()),
        TransitionBarrier(ioSlot.outDmlBuf12.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        TransitionBarrier(ioSlot.outSharedTex12.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    };
    cmdListPost_->ResourceBarrier(3, postBegin);
    cmdListPost_->Dispatch(DivUp(ioSlot.outW, 16), DivUp(ioSlot.outH, 16), 1);

    D3D12_RESOURCE_BARRIER postEnd[3] = {
        TransitionBarrier(ioSlot.outSharedTex12.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
        TransitionBarrier(ioSlot.outDmlBuf12.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        TransitionBarrier(ioSlot.inSharedTex12.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
    };
    cmdListPost_->ResourceBarrier(3, postEnd);
    cmdListPost_->Close();

    ID3D12CommandList* postLists[] = { cmdListPost_.Get() };
    cmdQueue_->ExecuteCommandLists(1, postLists);

    // 5. DX12 -> DX11 handoff (GPU fence signal & DX11 GPU wait)
    const uint64_t dx12DoneVal = ++fenceVal_;
    cmdQueue_->Signal(fence12_.Get(), dx12DoneVal);
    d3d11Ctx4_->Wait(fence11_.Get(), dx12DoneVal);

    outW = ioSlot.outW;
    outH = ioSlot.outH;
    return ioSlot.outSharedSrv11.Get();
}
