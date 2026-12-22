#include "tray_linux.h"
#include "log.h"

#include <systemd/sd-bus.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>

namespace {

enum MenuItemId : int32_t {
    ID_ROOT = 0,
    ID_SHOW_HIDE = 1,
    ID_FULLSCREEN = 2,
    ID_SEP_1 = 3,
    ID_AUTO_DETECT = 4,
    ID_AUTO_FS = 5,
    ID_AUTO_STANDBY = 6,
    ID_START_OS = 7,
    ID_SEP_2 = 8,
    ID_REFRESH = 9,
    ID_RESET_USB = 11,
    ID_EXIT = 10,
};

const char* kSniPath = "/StatusNotifierItem";
const char* kMenuPath = "/MenuBar";
const char* kSniIface = "org.kde.StatusNotifierItem";
const char* kMenuIface = "com.canonical.dbusmenu";
const char* kWatcherBus = "org.kde.StatusNotifierWatcher";
const char* kWatcherPath = "/StatusNotifierWatcher";

struct MenuItemDesc {
    int32_t id;
    const char* label;
    bool isSeparator;
    bool isCheck;
    bool checked;
    bool enabled;
};

std::vector<MenuItemDesc> BuildMenuItems(const TrayMenuState& st) {
    return {
        { ID_SHOW_HIDE,    st.inTray ? "Show Switch2Play" : "Hide to Tray (Standby)", false, false, false, true },
        { ID_FULLSCREEN,   "Fullscreen",                                              false, true,  st.fullscreen && !st.inTray, true },
        { ID_SEP_1,        "",                                                        true,  false, false, true },
        { ID_AUTO_DETECT,  "Auto-Detect Picture Signal",                              false, true,  st.autoDetect, true },
        { ID_AUTO_FS,      "Auto-Open Fullscreen on Signal",                          false, true,  st.autoFs, st.autoDetect },
        { ID_AUTO_STANDBY, "Auto-Standby on Signal Loss",                             false, true,  st.autoStandby, st.autoDetect },
        { ID_START_OS,     "Start on Login (Tray Standby)",                           false, true,  st.startWithOs, true },
        { ID_SEP_2,        "",                                                        true,  false, false, true },
        { ID_REFRESH,      "Refresh Capture Device",                                  false, false, false, true },
        { ID_RESET_USB,    "Reset Capture USB (Fix Wedged Link)",                     false, false, false, true },
        { ID_EXIT,         "Exit Switch2Play",                                        false, false, false, true },
    };
}

int AppendDictString(sd_bus_message* m, const char* k, const char* v) {
    int r = sd_bus_message_open_container(m, 'e', "sv");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 's', k);
    if (r < 0) return r;
    r = sd_bus_message_open_container(m, 'v', "s");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 's', v);
    if (r < 0) return r;
    r = sd_bus_message_close_container(m);
    if (r < 0) return r;
    return sd_bus_message_close_container(m);
}

int AppendDictBool(sd_bus_message* m, const char* k, int b) {
    int r = sd_bus_message_open_container(m, 'e', "sv");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 's', k);
    if (r < 0) return r;
    r = sd_bus_message_open_container(m, 'v', "b");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 'b', &b);
    if (r < 0) return r;
    r = sd_bus_message_close_container(m);
    if (r < 0) return r;
    return sd_bus_message_close_container(m);
}

int AppendDictInt32(sd_bus_message* m, const char* k, int32_t v) {
    int r = sd_bus_message_open_container(m, 'e', "sv");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 's', k);
    if (r < 0) return r;
    r = sd_bus_message_open_container(m, 'v', "i");
    if (r < 0) return r;
    r = sd_bus_message_append_basic(m, 'i', &v);
    if (r < 0) return r;
    r = sd_bus_message_close_container(m);
    if (r < 0) return r;
    return sd_bus_message_close_container(m);
}

int AppendItemProps(sd_bus_message* m, const MenuItemDesc& item) {
    int r = sd_bus_message_open_container(m, 'a', "{sv}");
    if (r < 0) return r;
    if (item.isSeparator) {
        r = AppendDictString(m, "type", "separator");
        if (r < 0) return r;
    } else {
        r = AppendDictString(m, "label", item.label);
        if (r < 0) return r;
        if (!item.enabled) {
            r = AppendDictBool(m, "enabled", 0);
            if (r < 0) return r;
        }
        if (item.isCheck) {
            r = AppendDictString(m, "toggle-type", "checkmark");
            if (r < 0) return r;
            r = AppendDictInt32(m, "toggle-state", item.checked ? 1 : 0);
            if (r < 0) return r;
        }
    }
    return sd_bus_message_close_container(m);
}

int AppendPixmapArray(sd_bus_message* m, int w, int h, const std::vector<uint8_t>& bytes) {
    int r = sd_bus_message_open_container(m, 'a', "(iiay)");
    if (r < 0) return r;
    if (w > 0 && h > 0 && !bytes.empty()) {
        r = sd_bus_message_open_container(m, 'r', "iiay");
        if (r < 0) return r;
        int32_t iw = w, ih = h;
        r = sd_bus_message_append_basic(m, 'i', &iw);
        if (r < 0) return r;
        r = sd_bus_message_append_basic(m, 'i', &ih);
        if (r < 0) return r;
        r = sd_bus_message_append_array(m, 'y', bytes.data(), bytes.size());
        if (r < 0) return r;
        r = sd_bus_message_close_container(m);
        if (r < 0) return r;
    }
    return sd_bus_message_close_container(m);
}

} // namespace

struct TrayBusCallbacks {
    static int PropString(sd_bus*, const char*, const char*, const char* prop,
                          sd_bus_message* reply, void*, sd_bus_error*) {
        const char* val = "";
        if (std::strcmp(prop, "Category") == 0) val = "ApplicationStatus";
        else if (std::strcmp(prop, "Id") == 0) val = "switch2play";
        else if (std::strcmp(prop, "Title") == 0) val = "Switch2Play";
        else if (std::strcmp(prop, "Status") == 0) val = "Active";
        else if (std::strcmp(prop, "IconName") == 0) val = "";
        else if (std::strcmp(prop, "TextDirection") == 0) val = "ltr";
        return sd_bus_message_append_basic(reply, 's', val);
    }

    static int PropMenuStatus(sd_bus*, const char*, const char*, const char*,
                              sd_bus_message* reply, void*, sd_bus_error*) {
        return sd_bus_message_append_basic(reply, 's', "normal");
    }

    static int PropMenuVersion(sd_bus*, const char*, const char*, const char*,
                               sd_bus_message* reply, void*, sd_bus_error*) {
        uint32_t ver = 3;
        return sd_bus_message_append_basic(reply, 'u', &ver);
    }

    static int PropIconThemePath(sd_bus*, const char*, const char*, const char*,
                                 sd_bus_message* reply, void*, sd_bus_error*) {
        int r = sd_bus_message_open_container(reply, 'a', "s");
        if (r < 0) return r;
        return sd_bus_message_close_container(reply);
    }

    static int PropItemIsMenu(sd_bus*, const char*, const char*, const char*,
                              sd_bus_message* reply, void*, sd_bus_error*) {
        int val = 0;
        return sd_bus_message_append_basic(reply, 'b', &val);
    }

    static int PropMenuPath(sd_bus*, const char*, const char*, const char*,
                            sd_bus_message* reply, void*, sd_bus_error*) {
        return sd_bus_message_append_basic(reply, 'o', kMenuPath);
    }

    static int PropIconPixmap(sd_bus*, const char*, const char*, const char*,
                              sd_bus_message* reply, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        return AppendPixmapArray(reply, self->iconW_, self->iconH_, self->iconBytes_);
    }

    static int PropToolTip(sd_bus*, const char*, const char*, const char*,
                           sd_bus_message* reply, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        int r = sd_bus_message_open_container(reply, 'r', "sa(iiay)ss");
        if (r < 0) return r;
        r = sd_bus_message_append_basic(reply, 's', "");
        if (r < 0) return r;
        r = AppendPixmapArray(reply, 0, 0, self->iconBytes_);
        if (r < 0) return r;
        r = sd_bus_message_append_basic(reply, 's', "Switch2Play");
        if (r < 0) return r;
        r = sd_bus_message_append_basic(reply, 's', self->state_.tooltip.c_str());
        if (r < 0) return r;
        return sd_bus_message_close_container(reply);
    }

    static int SniActivate(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        if (self->onAction_) self->onAction_(TrayAction::ToggleShowHide);
        return sd_bus_reply_method_return(m, "");
    }

    static int SniNoop(sd_bus_message* m, void*, sd_bus_error*) {
        return sd_bus_reply_method_return(m, "");
    }

    static void DispatchMenuId(LinuxTray* self, int32_t id, const char* eventType) {
        if (!self->onAction_ || !eventType || std::strcmp(eventType, "clicked") != 0) return;
        switch (id) {
            case ID_SHOW_HIDE:    self->onAction_(TrayAction::ToggleShowHide); break;
            case ID_FULLSCREEN:   self->onAction_(TrayAction::ToggleFullscreen); break;
            case ID_AUTO_DETECT:  self->onAction_(TrayAction::ToggleAutoDetect); break;
            case ID_AUTO_FS:      self->onAction_(TrayAction::ToggleAutoFs); break;
            case ID_AUTO_STANDBY: self->onAction_(TrayAction::ToggleAutoStandby); break;
            case ID_START_OS:     self->onAction_(TrayAction::ToggleStartWithOs); break;
            case ID_REFRESH:      self->onAction_(TrayAction::RefreshDevices); break;
            case ID_RESET_USB:    self->onAction_(TrayAction::ResetUsb); break;
            case ID_EXIT:         self->onAction_(TrayAction::Exit); break;
            default: break;
        }
    }

    static int MenuGetLayout(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        int32_t parentId = 0, depth = 0;
        int r = sd_bus_message_read(m, "ii", &parentId, &depth);
        if (r < 0) return r;
        r = sd_bus_message_skip(m, "as");
        if (r < 0) return r;

        sd_bus_message* reply = nullptr;
        r = sd_bus_message_new_method_return(m, &reply);
        if (r < 0) return r;

        r = sd_bus_message_append_basic(reply, 'u', &self->revision_);
        if (r < 0) { sd_bus_message_unref(reply); return r; }

        auto items = BuildMenuItems(self->state_);

        r = sd_bus_message_open_container(reply, 'r', "ia{sv}av");
        if (r < 0) { sd_bus_message_unref(reply); return r; }

        if (parentId == ID_ROOT) {
            int32_t rootId = ID_ROOT;
            sd_bus_message_append_basic(reply, 'i', &rootId);
            sd_bus_message_open_container(reply, 'a', "{sv}");
            AppendDictString(reply, "children-display", "submenu");
            sd_bus_message_close_container(reply);

            sd_bus_message_open_container(reply, 'a', "v");
            if (depth != 0) {
                for (const auto& it : items) {
                    sd_bus_message_open_container(reply, 'v', "(ia{sv}av)");
                    sd_bus_message_open_container(reply, 'r', "ia{sv}av");
                    sd_bus_message_append_basic(reply, 'i', &it.id);
                    AppendItemProps(reply, it);
                    sd_bus_message_open_container(reply, 'a', "v");
                    sd_bus_message_close_container(reply);
                    sd_bus_message_close_container(reply);
                    sd_bus_message_close_container(reply);
                }
            }
            sd_bus_message_close_container(reply);
        } else {
            const MenuItemDesc* found = nullptr;
            for (const auto& it : items) {
                if (it.id == parentId) { found = &it; break; }
            }
            int32_t nid = found ? found->id : parentId;
            sd_bus_message_append_basic(reply, 'i', &nid);
            if (found) AppendItemProps(reply, *found);
            else {
                sd_bus_message_open_container(reply, 'a', "{sv}");
                sd_bus_message_close_container(reply);
            }
            sd_bus_message_open_container(reply, 'a', "v");
            sd_bus_message_close_container(reply);
        }

        sd_bus_message_close_container(reply);
        r = sd_bus_send(sd_bus_message_get_bus(m), reply, nullptr);
        sd_bus_message_unref(reply);
        return r;
    }

    static int MenuGetGroupProperties(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        std::vector<int32_t> ids;
        int r = sd_bus_message_enter_container(m, 'a', "i");
        if (r < 0) return r;
        int32_t id = 0;
        while ((r = sd_bus_message_read_basic(m, 'i', &id)) > 0) ids.push_back(id);
        if (r < 0) return r;
        sd_bus_message_exit_container(m);
        sd_bus_message_skip(m, "as");

        sd_bus_message* reply = nullptr;
        r = sd_bus_message_new_method_return(m, &reply);
        if (r < 0) return r;

        auto items = BuildMenuItems(self->state_);
        sd_bus_message_open_container(reply, 'a', "(ia{sv})");
        for (int32_t reqId : ids) {
            for (const auto& it : items) {
                if (it.id == reqId) {
                    sd_bus_message_open_container(reply, 'r', "ia{sv}");
                    sd_bus_message_append_basic(reply, 'i', &it.id);
                    AppendItemProps(reply, it);
                    sd_bus_message_close_container(reply);
                    break;
                }
            }
        }
        sd_bus_message_close_container(reply);
        r = sd_bus_send(sd_bus_message_get_bus(m), reply, nullptr);
        sd_bus_message_unref(reply);
        return r;
    }

    static int MenuGetProperty(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        int32_t id = 0;
        const char* name = "";
        int r = sd_bus_message_read(m, "is", &id, &name);
        if (r < 0) return r;

        auto items = BuildMenuItems(self->state_);
        const MenuItemDesc* found = nullptr;
        for (const auto& it : items) {
            if (it.id == id) { found = &it; break; }
        }

        sd_bus_message* reply = nullptr;
        r = sd_bus_message_new_method_return(m, &reply);
        if (r < 0) return r;

        if (found && std::strcmp(name, "label") == 0) {
            sd_bus_message_open_container(reply, 'v', "s");
            sd_bus_message_append_basic(reply, 's', found->label);
            sd_bus_message_close_container(reply);
        } else if (found && std::strcmp(name, "enabled") == 0) {
            int b = found->enabled ? 1 : 0;
            sd_bus_message_open_container(reply, 'v', "b");
            sd_bus_message_append_basic(reply, 'b', &b);
            sd_bus_message_close_container(reply);
        } else if (found && std::strcmp(name, "toggle-state") == 0) {
            int32_t ts = found->checked ? 1 : 0;
            sd_bus_message_open_container(reply, 'v', "i");
            sd_bus_message_append_basic(reply, 'i', &ts);
            sd_bus_message_close_container(reply);
        } else {
            sd_bus_message_open_container(reply, 'v', "s");
            sd_bus_message_append_basic(reply, 's', "");
            sd_bus_message_close_container(reply);
        }
        r = sd_bus_send(sd_bus_message_get_bus(m), reply, nullptr);
        sd_bus_message_unref(reply);
        return r;
    }

    static int MenuEvent(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        int32_t id = 0;
        const char* ev = "";
        uint32_t ts = 0;
        int r = sd_bus_message_read(m, "is", &id, &ev);
        if (r < 0) return r;
        sd_bus_message_skip(m, "v");
        sd_bus_message_read(m, "u", &ts);
        DispatchMenuId(self, id, ev);
        return sd_bus_reply_method_return(m, "");
    }

    static int MenuEventGroup(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        int r = sd_bus_message_enter_container(m, 'a', "(isvu)");
        if (r < 0) return r;
        while ((r = sd_bus_message_enter_container(m, 'r', "isvu")) > 0) {
            int32_t id = 0;
            const char* ev = "";
            uint32_t ts = 0;
            sd_bus_message_read(m, "is", &id, &ev);
            sd_bus_message_skip(m, "v");
            sd_bus_message_read(m, "u", &ts);
            sd_bus_message_exit_container(m);
            DispatchMenuId(self, id, ev);
        }
        sd_bus_message_exit_container(m);

        sd_bus_message* reply = nullptr;
        r = sd_bus_message_new_method_return(m, &reply);
        if (r < 0) return r;
        sd_bus_message_open_container(reply, 'a', "i");
        sd_bus_message_close_container(reply);
        r = sd_bus_send(sd_bus_message_get_bus(m), reply, nullptr);
        sd_bus_message_unref(reply);
        return r;
    }

    static int MenuAboutToShow(sd_bus_message* m, void*, sd_bus_error*) {
        int needUpdate = 0;
        return sd_bus_reply_method_return(m, "b", needUpdate);
    }

    static int MenuAboutToShowGroup(sd_bus_message* m, void*, sd_bus_error*) {
        sd_bus_message* reply = nullptr;
        int r = sd_bus_message_new_method_return(m, &reply);
        if (r < 0) return r;
        sd_bus_message_open_container(reply, 'a', "i");
        sd_bus_message_close_container(reply);
        sd_bus_message_open_container(reply, 'a', "i");
        sd_bus_message_close_container(reply);
        r = sd_bus_send(sd_bus_message_get_bus(m), reply, nullptr);
        sd_bus_message_unref(reply);
        return r;
    }

    static int RegisterReply(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        self->regCallSlot_ = sd_bus_slot_unref(self->regCallSlot_);
        if (!sd_bus_message_is_method_error(m, nullptr)) {
            self->available_ = true;
        }
        return 0;
    }

    static int NameOwnerChanged(sd_bus_message* m, void* userdata, sd_bus_error*) {
        auto* self = static_cast<LinuxTray*>(userdata);
        const char* name = nullptr;
        const char* oldOwner = nullptr;
        const char* newOwner = nullptr;
        if (sd_bus_message_read(m, "sss", &name, &oldOwner, &newOwner) >= 0 && name) {
            if (std::strcmp(name, kWatcherBus) == 0) {
                if (newOwner && newOwner[0]) {
                    self->registerWithWatcher();
                } else {
                    self->available_ = false;
                }
            }
        }
        return 0;
    }
};

static const sd_bus_vtable kSniVtable[] = {
    SD_BUS_VTABLE_START(0),
    SD_BUS_PROPERTY("Category",   "s",        TrayBusCallbacks::PropString,     0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("Id",         "s",        TrayBusCallbacks::PropString,     0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("Title",      "s",        TrayBusCallbacks::PropString,     0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("Status",     "s",        TrayBusCallbacks::PropString,     0, 0),
    SD_BUS_PROPERTY("IconName",   "s",        TrayBusCallbacks::PropString,     0, 0),
    SD_BUS_PROPERTY("IconPixmap", "a(iiay)",  TrayBusCallbacks::PropIconPixmap, 0, 0),
    SD_BUS_PROPERTY("ToolTip",    "(sa(iiay)ss)", TrayBusCallbacks::PropToolTip, 0, 0),
    SD_BUS_PROPERTY("Menu",       "o",        TrayBusCallbacks::PropMenuPath,   0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("ItemIsMenu", "b",        TrayBusCallbacks::PropItemIsMenu, 0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_METHOD("ContextMenu",       "ii", "", TrayBusCallbacks::SniNoop,     SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("Activate",          "ii", "", TrayBusCallbacks::SniActivate, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("SecondaryActivate", "ii", "", TrayBusCallbacks::SniActivate, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("Scroll",            "is", "", TrayBusCallbacks::SniNoop,     SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_SIGNAL("NewTitle",   "", 0),
    SD_BUS_SIGNAL("NewIcon",    "", 0),
    SD_BUS_SIGNAL("NewToolTip", "", 0),
    SD_BUS_SIGNAL("NewStatus",  "s", 0),
    SD_BUS_VTABLE_END
};

static const sd_bus_vtable kMenuVtable[] = {
    SD_BUS_VTABLE_START(0),
    SD_BUS_PROPERTY("Version",       "u",  TrayBusCallbacks::PropMenuVersion,   0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("TextDirection", "s",  TrayBusCallbacks::PropString,        0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_PROPERTY("Status",        "s",  TrayBusCallbacks::PropMenuStatus,    0, 0),
    SD_BUS_PROPERTY("IconThemePath", "as", TrayBusCallbacks::PropIconThemePath, 0, SD_BUS_VTABLE_PROPERTY_CONST),
    SD_BUS_METHOD("GetLayout",          "iias",     "u(ia{sv}av)", TrayBusCallbacks::MenuGetLayout,          SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("GetGroupProperties", "aias",     "a(ia{sv})",   TrayBusCallbacks::MenuGetGroupProperties, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("GetProperty",        "is",       "v",           TrayBusCallbacks::MenuGetProperty,        SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("Event",              "isvu",     "",            TrayBusCallbacks::MenuEvent,              SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("EventGroup",         "a(isvu)",  "ai",          TrayBusCallbacks::MenuEventGroup,         SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("AboutToShow",        "i",        "b",           TrayBusCallbacks::MenuAboutToShow,        SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("AboutToShowGroup",   "ai",       "aiai",        TrayBusCallbacks::MenuAboutToShowGroup,   SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_SIGNAL("LayoutUpdated",           "ui",               0),
    SD_BUS_SIGNAL("ItemsPropertiesUpdated",  "a(ia{sv})a(ias)",  0),
    SD_BUS_VTABLE_END
};

LinuxTray::~LinuxTray() {
    shutdown();
}

bool LinuxTray::init(const uint32_t* argbPixels, int width, int height,
                     std::function<void(TrayAction)> onAction) {
    shutdown();
    onAction_ = std::move(onAction);

    if (argbPixels && width > 0 && height > 0) {
        iconW_ = width;
        iconH_ = height;
        iconBytes_.resize(static_cast<size_t>(width) * height * 4);
        for (int i = 0; i < width * height; ++i) {
            uint32_t px = argbPixels[i];
            // Network byte order ARGB32: [A, R, G, B]
            iconBytes_[i * 4 + 0] = static_cast<uint8_t>((px >> 24) & 0xFF);
            iconBytes_[i * 4 + 1] = static_cast<uint8_t>((px >> 16) & 0xFF);
            iconBytes_[i * 4 + 2] = static_cast<uint8_t>((px >> 8)  & 0xFF);
            iconBytes_[i * 4 + 3] = static_cast<uint8_t>(px & 0xFF);
        }
    }

    if (sd_bus_open_user(&bus_) < 0 || !bus_) {
        LOGW("LinuxTray: sd_bus_open_user failed; continuing without tray icon");
        bus_ = nullptr;
        return false;
    }
    // Cap synchronous D-Bus calls (e.g. RequestName / ReleaseName) so a hung
    // session bus cannot freeze startup or shutdown for the 25s default timeout.
    sd_bus_set_method_call_timeout(bus_, 1500000ULL);

    char nameBuf[96]{};
    std::snprintf(nameBuf, sizeof(nameBuf), "org.kde.StatusNotifierItem-%d-1", static_cast<int>(getpid()));
    serviceName_ = nameBuf;

    if (sd_bus_add_object_vtable(bus_, &sniSlot_, kSniPath, kSniIface, kSniVtable, this) < 0 ||
        sd_bus_add_object_vtable(bus_, &menuSlot_, kMenuPath, kMenuIface, kMenuVtable, this) < 0 ||
        sd_bus_request_name(bus_, serviceName_.c_str(), 0) < 0) {
        LOGW("LinuxTray: failed to register D-Bus objects/name '%s'", serviceName_.c_str());
        shutdown();
        return false;
    }

    sd_bus_match_signal(
        bus_, &watchSlot_,
        "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "NameOwnerChanged",
        TrayBusCallbacks::NameOwnerChanged, this);

    registerWithWatcher();

    // Give the watcher a brief wall-clock window (up to 50 ms) to reply during startup
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (!available_ && std::chrono::steady_clock::now() < deadline) {
        poll();
        if (available_) break;
        auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (remUs <= 0) break;
        sd_bus_wait(bus_, static_cast<uint64_t>(remUs < 5000 ? remUs : 5000));
    }

    return true;
}

void LinuxTray::registerWithWatcher() {
    if (!bus_) return;
    regCallSlot_ = sd_bus_slot_unref(regCallSlot_);
    sd_bus_call_method_async(
        bus_, &regCallSlot_,
        kWatcherBus, kWatcherPath, kWatcherBus, "RegisterStatusNotifierItem",
        TrayBusCallbacks::RegisterReply, this,
        "s", serviceName_.c_str());
}

void LinuxTray::poll() {
    if (!bus_) return;
    // Bound events processed per frame so a D-Bus flood cannot starve the UI loop.
    for (int i = 0; i < 64 && sd_bus_process(bus_, nullptr) > 0; ++i) {
    }
}

void LinuxTray::updateState(const TrayMenuState& state) {
    if (state_ == state) return;
    bool tipChanged = (state_.tooltip != state.tooltip);
    state_ = state;
    revision_++;

    if (!bus_ || !available_) return;
    if (tipChanged) {
        sd_bus_emit_signal(bus_, kSniPath, kSniIface, "NewToolTip", "");
    }
    sd_bus_emit_signal(bus_, kMenuPath, kMenuIface, "LayoutUpdated", "ui", revision_, 0);
}

void LinuxTray::shutdown() {
    available_ = false;
    regCallSlot_ = sd_bus_slot_unref(regCallSlot_);
    watchSlot_ = sd_bus_slot_unref(watchSlot_);
    menuSlot_ = sd_bus_slot_unref(menuSlot_);
    sniSlot_ = sd_bus_slot_unref(sniSlot_);
    if (bus_) {
        if (!serviceName_.empty()) {
            sd_bus_release_name(bus_, serviceName_.c_str());
        }
        sd_bus_flush_close_unref(bus_);
        bus_ = nullptr;
    }
}
