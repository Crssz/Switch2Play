#include "directml_ai.h"
#include "platform_utils.h"

#include <algorithm>
#include <filesystem>

struct DirectMLAiEngine::Impl {};

DirectMLAiEngine::DirectMLAiEngine() = default;

DirectMLAiEngine::~DirectMLAiEngine() {
    shutdown();
}

bool DirectMLAiEngine::initialize(const std::wstring& modelsDir) {
    modelsDir_ = modelsDir;
    initialized_ = false;
    modelLoaded_ = false;
    refreshModelList();
    statusText_ = L"DirectML (Windows only)";
    return false;
}

void DirectMLAiEngine::shutdown() {
    modelLoaded_ = false;
    initialized_ = false;
}

void DirectMLAiEngine::refreshModelList() {
    models_.clear();
    if (modelsDir_.empty()) return;

    std::error_code ec;
    std::filesystem::path dir(s2p::WideToUtf8(modelsDir_));
    if (!std::filesystem::exists(dir, ec)) return;

    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        auto ext = entry.path().extension().string();
        for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext != ".onnx") continue;

        OnnxModelInfo mi;
        mi.filename = s2p::Utf8ToWide(entry.path().filename().string());
        mi.fullPath = s2p::Utf8ToWide(entry.path().string());
        mi.displayName = s2p::Utf8ToWide(entry.path().stem().string());
        models_.push_back(std::move(mi));
    }

    std::sort(models_.begin(), models_.end(), [](const OnnxModelInfo& a, const OnnxModelInfo& b) {
        return a.filename < b.filename;
    });
}

std::wstring DirectMLAiEngine::activeModelLabel() const {
    if (activeModelIdx_ >= 0 && activeModelIdx_ < static_cast<int>(models_.size())) {
        return models_[activeModelIdx_].displayName;
    }
    return L"None";
}

bool DirectMLAiEngine::loadModel(int index) {
    if (index >= 0 && index < static_cast<int>(models_.size())) {
        activeModelIdx_ = index;
    }
    modelLoaded_ = false;
    statusText_ = L"DirectML (Windows only)";
    return false;
}
