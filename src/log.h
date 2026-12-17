#pragma once

// Lightweight crash-investigation logging for Switch2Play.
//
// - Writes timestamped lines to <exeDir>/Switch2Play.log (override: $S2P_LOG_FILE).
// - Level filter via $S2P_LOG = debug|info|warn|error|off (default: info).
// - Keeps the last 512 lines in a lock-free ring buffer.
// - installCrashHandlers() (called from init()) dumps signal/exception context,
//   the ring buffer and a native stack trace to <exeDir>/Switch2Play.crash.log
//   before re-raising, so core dumps / default behavior still happen.

namespace s2p::log {

enum class Level : int { Debug = 0, Info = 1, Warn = 2, Error = 3, Off = 4 };

// Opens the log file, applies the level filter and installs crash handlers.
void init();

void setLevel(Level lvl);
Level level();
const char* levelName(Level lvl);

void write(Level lvl, const char* file, int line, const char* fmt, ...);

} // namespace s2p::log

namespace s2p::log::detail {

inline const char* baseName(const char* path) {
    const char* slash = path;
    for (; *path; ++path) {
        if (*path == '/' || *path == '\\') slash = path + 1;
    }
    return slash;
}

} // namespace s2p::log::detail

#define S2P_LOG_WRITE(lvl, ...) \
    ::s2p::log::write((lvl), ::s2p::log::detail::baseName(__FILE__), __LINE__, __VA_ARGS__)

#define LOGD(...) S2P_LOG_WRITE(::s2p::log::Level::Debug, __VA_ARGS__)
#define LOGI(...) S2P_LOG_WRITE(::s2p::log::Level::Info, __VA_ARGS__)
#define LOGW(...) S2P_LOG_WRITE(::s2p::log::Level::Warn, __VA_ARGS__)
#define LOGE(...) S2P_LOG_WRITE(::s2p::log::Level::Error, __VA_ARGS__)