#include "log.h"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <dbghelp.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <climits>
#include <algorithm>
#else
#include <csignal>
#include <execinfo.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace s2p::log {
namespace {

constexpr int kRingSlots = 512;          // power of two
constexpr int kRingSlotBytes = 480;
constexpr long long kMaxLogBytes = 8LL * 1024 * 1024;

struct RingSlot {
    char data[kRingSlotBytes];
    std::atomic<uint16_t> len{0};
};

RingSlot gRing[kRingSlots];
std::atomic<uint32_t> gRingNext{0};     // monotonically increasing write index
std::atomic<uint32_t> gRingCount{0};    // valid slots in ring (<= kRingSlots)
std::mutex gMutex;
Level gLevel = Level::Info;
int gLogFd = -1;
int gCrashFd = -1;

const char* levelTag(Level lvl) {
    switch (lvl) {
        case Level::Debug: return "DEBUG";
        case Level::Info:  return "INFO ";
        case Level::Warn:  return "WARN ";
        case Level::Error: return "ERROR";
        default:           return "OFF  ";
    }
}

// ---- platform helpers ----------------------------------------------------

int currentTid() {
#ifdef _WIN32
    return static_cast<int>(GetCurrentThreadId());
#else
    return static_cast<int>(syscall(SYS_gettid));
#endif
}

void formatTimestamp(char out[32]) {
#ifdef _WIN32
    SYSTEMTIME st{};
    GetLocalTime(&st);
    snprintf(out, 32, "%04d-%02d-%02d %02d:%02d:%02d.%03d",
             st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
#else
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm tm{};
    localtime_r(&ts.tv_sec, &tm);
    strftime(out, 24, "%Y-%m-%d %H:%M:%S", &tm);
    snprintf(out + 19, 13, ".%03d", static_cast<int>(ts.tv_nsec / 1000000));
#endif
}

std::string exeDirectory() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring p(buf);
    size_t slash = p.find_last_of(L"\\/");
    if (slash != std::wstring::npos) p.resize(slash);
    char utf8[MAX_PATH * 4]{};
    WideCharToMultiByte(CP_UTF8, 0, p.c_str(), static_cast<int>(p.size()), utf8, sizeof(utf8), nullptr, nullptr);
    return utf8;
#else
    char buf[4096]{};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = '\0';
    std::string p(buf);
    size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) p.resize(slash);
    return p;
#endif
}

void writeAll(int fd, const char* data, size_t len) {
    while (len > 0) {
#ifdef _WIN32
        unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(len, static_cast<size_t>(INT_MAX)));
        int w = _write(fd, data, chunk);
#else
        ssize_t w = ::write(fd, data, len);
#endif
        if (w <= 0) break;
        data += w;
        len -= static_cast<size_t>(w);
    }
}

template <size_t N>
void writeLiteral(int fd, const char (&lit)[N]) {
    writeAll(fd, lit, N - 1);
}

void dumpRingTo(int fd) {
    uint32_t next = gRingNext.load(std::memory_order_acquire);
    uint32_t n = gRingCount.load(std::memory_order_acquire);
    if (n > static_cast<uint32_t>(kRingSlots)) n = kRingSlots;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t idx = (next - n + i) & (kRingSlots - 1);
        uint16_t len = gRing[idx].len.load(std::memory_order_acquire);
        if (len > 0) writeAll(fd, gRing[idx].data, len);
    }
}

// ---- crash handlers ------------------------------------------------------

#ifndef _WIN32

void appendStr(char* buf, size_t cap, size_t& pos, const char* s) {
    while (*s && pos < cap) buf[pos++] = *s++;
}

void appendUInt(char* buf, size_t cap, size_t& pos, uint64_t v, unsigned base) {
    static const char kDigits[] = "0123456789abcdef";
    char tmp[32];
    size_t n = 0;
    do {
        tmp[n++] = kDigits[v % base];
        v /= base;
    } while (v != 0 && n < sizeof(tmp));
    while (n > 0 && pos < cap) buf[pos++] = tmp[--n];
}

void appendInt(char* buf, size_t cap, size_t& pos, int v) {
    if (v < 0) {
        if (pos < cap) buf[pos++] = '-';
        appendUInt(buf, cap, pos, static_cast<uint64_t>(-(static_cast<int64_t>(v))), 10);
    } else {
        appendUInt(buf, cap, pos, static_cast<uint64_t>(v), 10);
    }
}

void appendPtr(char* buf, size_t cap, size_t& pos, const void* p) {
    appendStr(buf, cap, pos, "0x");
    appendUInt(buf, cap, pos, static_cast<uintptr_t>(reinterpret_cast<uintptr_t>(p)), 16);
}

void crashSignalHandler(int sig, siginfo_t* si, void*) {
    if (gCrashFd < 0) {
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    const char* name = "?";
    switch (sig) {
        case SIGSEGV: name = "SIGSEGV"; break;
        case SIGBUS:  name = "SIGBUS"; break;
        case SIGABRT: name = "SIGABRT"; break;
        case SIGFPE:  name = "SIGFPE"; break;
        case SIGILL:  name = "SIGILL"; break;
        default: break;
    }
    char hdr[256];
    size_t n = 0;
    appendStr(hdr, sizeof(hdr), n, "\n=== CRASH: signal ");
    appendInt(hdr, sizeof(hdr), n, sig);
    appendStr(hdr, sizeof(hdr), n, " (");
    appendStr(hdr, sizeof(hdr), n, name);
    appendStr(hdr, sizeof(hdr), n, "), si_addr=");
    appendPtr(hdr, sizeof(hdr), n, si ? si->si_addr : nullptr);
    appendStr(hdr, sizeof(hdr), n, ", tid=");
    appendInt(hdr, sizeof(hdr), n, currentTid());
    appendStr(hdr, sizeof(hdr), n, " ===\n");
    writeAll(gCrashFd, hdr, n);
    dumpRingTo(gCrashFd);
    void* frames[64];
    int depth = backtrace(frames, 64);
    backtrace_symbols_fd(frames, depth, gCrashFd);
    writeLiteral(gCrashFd, "=== end crash report ===\n\n");
    signal(sig, SIG_DFL);
    raise(sig);
}

void installCrashHandlers() {
    static char altStack[128 * 1024];
    stack_t ss{};
    ss.ss_sp = altStack;
    ss.ss_size = sizeof(altStack);
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = crashSignalHandler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    for (int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL}) {
        sigaction(sig, &sa, nullptr);
    }
}

#else

LONG WINAPI unhandledExceptionFilter(EXCEPTION_POINTERS* ep) {
    if (gCrashFd < 0) return EXCEPTION_CONTINUE_SEARCH;
    char hdr[320];
    int n = snprintf(hdr, sizeof(hdr),
                     "\n=== CRASH: exception 0x%08lX at %p, flags=0x%08lX, tid=%d ===\n",
                     ep->ExceptionRecord->ExceptionCode,
                     ep->ExceptionRecord->ExceptionAddress,
                     ep->ExceptionRecord->ExceptionFlags,
                     currentTid());
    writeAll(gCrashFd, hdr, static_cast<size_t>(n));
    dumpRingTo(gCrashFd);

    static bool symInit = false;
    if (!symInit) {
        SymInitialize(GetCurrentProcess(), nullptr, FALSE);
        symInit = true;
    }
    void* frames[64];
    USHORT depth = CaptureStackBackTrace(0, 64, frames, nullptr);
    for (USHORT i = 0; i < depth; ++i) {
        char line[512];
        DWORD64 addr = reinterpret_cast<DWORD64>(frames[i]);
        alignas(SYMBOL_INFO) char symBuf[sizeof(SYMBOL_INFO) + 200 * sizeof(WCHAR)] {};
        SYMBOL_INFO* siSym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
        siSym->SizeOfStruct = sizeof(SYMBOL_INFO);
        siSym->MaxNameLen = 200;
        DWORD64 offset = 0;
        if (SymFromAddr(GetCurrentProcess(), addr, &offset, siSym)) {
            snprintf(line, sizeof(line), "  [%02u] %s+0x%llX (%p)\n", i, siSym->Name, offset, frames[i]);
        } else {
            snprintf(line, sizeof(line), "  [%02u] %p\n", i, frames[i]);
        }
        writeAll(gCrashFd, line, static_cast<size_t>(strlen(line)));
    }
    writeLiteral(gCrashFd, "=== end crash report ===\n\n");
    return EXCEPTION_CONTINUE_SEARCH;
}

void terminateHandler() {
    if (gCrashFd >= 0) {
        writeLiteral(gCrashFd, "\n=== CRASH: uncaught C++ exception (std::terminate) ===\n");
        dumpRingTo(gCrashFd);
        writeLiteral(gCrashFd, "=== end crash report ===\n\n");
    }
    abort();
}

void installCrashHandlers() {
    SetUnhandledExceptionFilter(unhandledExceptionFilter);
    std::set_terminate(terminateHandler);
}

#endif

} // namespace

// ---- public API ----------------------------------------------------------

void setLevel(Level lvl) { gLevel = lvl; }
Level level() { return gLevel; }
const char* levelName(Level lvl) { return levelTag(lvl); }

void init() {
    std::string dir = exeDirectory();
    const char* envFile = std::getenv("S2P_LOG_FILE");
    std::string logPath = (envFile && envFile[0]) ? envFile : dir + "/Switch2Play.log";
    std::string crashPath = dir + "/Switch2Play.crash.log";

    const char* envLevel = std::getenv("S2P_LOG");
    if (envLevel && envLevel[0]) {
#ifdef _WIN32
        if (!_stricmp(envLevel, "debug")) gLevel = Level::Debug;
        else if (!_stricmp(envLevel, "info")) gLevel = Level::Info;
        else if (!_stricmp(envLevel, "warn")) gLevel = Level::Warn;
        else if (!_stricmp(envLevel, "error")) gLevel = Level::Error;
        else if (!_stricmp(envLevel, "off")) gLevel = Level::Off;
#else
        if (!strcasecmp(envLevel, "debug")) gLevel = Level::Debug;
        else if (!strcasecmp(envLevel, "info")) gLevel = Level::Info;
        else if (!strcasecmp(envLevel, "warn")) gLevel = Level::Warn;
        else if (!strcasecmp(envLevel, "error")) gLevel = Level::Error;
        else if (!strcasecmp(envLevel, "off")) gLevel = Level::Off;
#endif
    }

#ifdef _WIN32
    auto toWide = [](const std::string& s) {
        std::wstring w(s.size(), L'\0');
        if (!s.empty()) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
        return w;
    };
    std::wstring wLogPath = toWide(logPath);
    std::wstring wCrashPath = toWide(crashPath);
    struct _stat64 st{};
    if (_wstat64(wLogPath.c_str(), &st) == 0 && st.st_size > kMaxLogBytes) {
        std::wstring wRot = wLogPath + L".1";
        _wremove(wRot.c_str());
        _wrename(wLogPath.c_str(), wRot.c_str());
    }
    gLogFd = _wopen(wLogPath.c_str(), _O_WRONLY | _O_CREAT | _O_APPEND, _S_IREAD | _S_IWRITE);
    gCrashFd = _wopen(wCrashPath.c_str(), _O_WRONLY | _O_CREAT | _O_APPEND, _S_IREAD | _S_IWRITE);
#else
    // Rotate an oversized log so long-running sessions don't grow it forever.
    struct stat st{};
    if (stat(logPath.c_str(), &st) == 0 && st.st_size > kMaxLogBytes) {
        std::remove((logPath + ".1").c_str());
        std::rename(logPath.c_str(), (logPath + ".1").c_str());
    }
    gLogFd = ::open(logPath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    gCrashFd = ::open(crashPath.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
#endif

    installCrashHandlers();

    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "\n=== Switch2Play log started (level=%s, file=%s) ===\n",
                     levelTag(gLevel), logPath.c_str());
    if (gLogFd >= 0) writeAll(gLogFd, hdr, static_cast<size_t>(n));
}

void write(Level lvl, const char* file, int line, const char* fmt, ...) {
    if (static_cast<int>(lvl) < static_cast<int>(gLevel)) return;

    char msg[kRingSlotBytes - 96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    char ts[32];
    formatTimestamp(ts);
    char lineBuf[kRingSlotBytes];
    int n = snprintf(lineBuf, sizeof(lineBuf), "%s | %s | tid %d | %s:%d | %s\n",
                     ts, levelTag(lvl), currentTid(), file, line, msg);
    if (n <= 0) return;
    if (n >= kRingSlotBytes) n = kRingSlotBytes - 1;

    std::lock_guard<std::mutex> lock(gMutex);
    if (gLogFd >= 0) writeAll(gLogFd, lineBuf, static_cast<size_t>(n));

    uint32_t next = gRingNext.load(std::memory_order_relaxed);
    uint32_t idx = next & (kRingSlots - 1);
    gRing[idx].len.store(0, std::memory_order_release);
    memcpy(gRing[idx].data, lineBuf, static_cast<size_t>(n));
    gRing[idx].len.store(static_cast<uint16_t>(n), std::memory_order_release);
    gRingNext.store(next + 1, std::memory_order_release);
    uint32_t c = gRingCount.load(std::memory_order_relaxed);
    if (c < static_cast<uint32_t>(kRingSlots)) gRingCount.store(c + 1, std::memory_order_release);
}

} // namespace s2p::log