#pragma once

#ifdef _WIN32
#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct OnnxModelInfo {
    std::wstring filename;   // e.g. L"ArtCNN_C4F32_DN.onnx"
    std::wstring fullPath;
    std::wstring displayName;
};

class DirectMLAiEngine {
public:
    DirectMLAiEngine();
    ~DirectMLAiEngine();

#ifdef _WIN32
    bool initialize(ID3D11Device* d3d11Dev, ID3D11DeviceContext* d3d11Ctx,
                    const std::wstring& shaderDir, const std::wstring& modelsDir);
#else
    bool initialize(const std::wstring& modelsDir);
#endif
    void shutdown();

    void refreshModelList();
    const std::vector<OnnxModelInfo>& models() const { return models_; }
    int activeModelIndex() const { return activeModelIdx_; }
    std::wstring activeModelLabel() const;
    std::wstring statusText() const { return statusText_; }

    bool loadModel(int index);
    bool isAvailable() const { return initialized_; }
    bool isModelLoaded() const { return modelLoaded_; }
    uint32_t modelScale() const { return modelScale_; }
    uint32_t modelChannels() const { return modelChannels_; }
    bool modelIsFp16() const { return modelIsFp16_; }

#ifdef _WIN32
    // Runs zero-copy GPU inference on srcTex11 (inW x inH, RGBA16F).
    // If resolveTo1x is true, output texture is (inW x inH) (performing 2x->1x SSAA if model is 2x).
    // If resolveTo1x is false, output texture is (inW*scale x inH*scale).
    // Returns the DX11 SRV of the output texture (or nullptr on error).
    ID3D11ShaderResourceView* run(ID3D11Texture2D* srcTex11,
                                  uint32_t inW, uint32_t inH,
                                  float strength, bool resolveTo1x,
                                  uint32_t& outW, uint32_t& outH);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

#ifdef _WIN32
    bool ensureBuffers(uint32_t inW, uint32_t inH, bool resolveTo1x, int slot);
    bool waitGpuIdle();
    void releaseIoSlot(int slot);
    void releaseIoResources();
#endif

    std::wstring shaderDir_;
    std::wstring modelsDir_;
    std::vector<OnnxModelInfo> models_;
    int activeModelIdx_ = -1;

    bool initialized_ = false;
    bool modelLoaded_ = false;
    uint32_t modelScale_ = 1;
    uint32_t modelChannels_ = 3;
    bool modelIsFp16_ = false;
    std::wstring statusText_;

#ifdef _WIN32
    // DX11 interop interfaces
    Microsoft::WRL::ComPtr<ID3D11Device1> d3d11Dev1_;
    Microsoft::WRL::ComPtr<ID3D11Device5> d3d11Dev5_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> d3d11Ctx4_;
    Microsoft::WRL::ComPtr<ID3D11Fence> fence11_;

    // DX12 + DirectML core
    Microsoft::WRL::ComPtr<ID3D12Device> d3d12Dev_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> cmdQueue_;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocPre_;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocPost_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmdListPre_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmdListPost_;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence12_;
    HANDLE fenceEvent_ = nullptr;
    uint64_t fenceVal_ = 0;

    // DX12 compute interop pipeline
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoTexToNchw_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoNchwToTex_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srvUavHeap_;
    uint32_t descSize_ = 0;

    // Per-mode (0 = scale/2x output, 1 = 1x/SSAA resolve) shared textures & DirectML tensor buffers
    struct IoSlot {
        uint32_t inW = 0, inH = 0;
        uint32_t outW = 0, outH = 0;
        bool resolve1x = true;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> inSharedTex11;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> outSharedTex11;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> outSharedSrv11;
        Microsoft::WRL::ComPtr<ID3D12Resource> inSharedTex12;
        Microsoft::WRL::ComPtr<ID3D12Resource> outSharedTex12;
        Microsoft::WRL::ComPtr<ID3D12Resource> inDmlBuf12;
        Microsoft::WRL::ComPtr<ID3D12Resource> outDmlBuf12;
    };
    IoSlot ioSlots_[2];
#endif
};
