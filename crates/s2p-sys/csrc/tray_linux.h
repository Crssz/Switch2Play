#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct sd_bus;
struct sd_bus_slot;

enum class TrayAction {
    ToggleShowHide,
    ToggleFullscreen,
    ToggleAutoDetect,
    ToggleAutoFs,
    ToggleAutoStandby,
    ToggleStartWithOs,
    RefreshDevices,
    ResetUsb,
    Exit,
};

struct TrayMenuState {
    bool inTray = false;
    bool fullscreen = false;
    bool autoDetect = true;
    bool autoFs = true;
    bool autoStandby = true;
    bool startWithOs = false;
    std::string tooltip = "Switch2Play — Watching for HDMI signal";

    bool operator==(const TrayMenuState& o) const = default;
};

class LinuxTray {
public:
    LinuxTray() = default;
    ~LinuxTray();

    LinuxTray(const LinuxTray&) = delete;
    LinuxTray& operator=(const LinuxTray&) = delete;

    bool init(const uint32_t* argbPixels, int width, int height,
              std::function<void(TrayAction)> onAction);
    void shutdown();

    void poll();
    void updateState(const TrayMenuState& state);
    bool isAvailable() const { return available_; }

private:
    friend struct TrayBusCallbacks;

    void registerWithWatcher();

    sd_bus* bus_ = nullptr;
    sd_bus_slot* sniSlot_ = nullptr;
    sd_bus_slot* menuSlot_ = nullptr;
    sd_bus_slot* watchSlot_ = nullptr;
    sd_bus_slot* regCallSlot_ = nullptr;

    std::string serviceName_;
    std::vector<uint8_t> iconBytes_;
    int iconW_ = 0;
    int iconH_ = 0;

    TrayMenuState state_{};
    uint32_t revision_ = 1;
    bool available_ = false;
    std::function<void(TrayAction)> onAction_;
};
