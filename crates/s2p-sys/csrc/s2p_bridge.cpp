#include "s2p_bridge.h"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <string>
#include <vector>

#define main s2p_unused_cpp_main
#include "main_linux.cpp"
#undef main

extern "C" {

int s2p_bridge_version_tag(void) {
    return 200;
}

int s2p_bridge_try_lock(const char* lock_path) {
    if (!lock_path || !lock_path[0]) {
        return -1;
    }
    int fd = ::open(lock_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        return -1;
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

void s2p_bridge_unlock(int fd) {
    if (fd >= 0) {
        ::flock(fd, LOCK_UN);
        ::close(fd);
    }
}

int s2p_bridge_run(int argc, const char* const* argv, const char* version_str) {
    const char* ver = (version_str && version_str[0]) ? version_str : s2p::kFullVersion;

    s2p::log::init();
    LOGI("Switch2Play v%s starting (pid=%d, Rust 2.0 host)", ver, static_cast<int>(::getpid()));

    std::vector<std::string> storage;
    std::vector<char*> argv_mut;
    if (argc > 0 && argv != nullptr) {
        storage.reserve(static_cast<size_t>(argc));
        argv_mut.reserve(static_cast<size_t>(argc) + 1);
        for (int i = 0; i < argc; ++i) {
            storage.emplace_back(argv[i] ? argv[i] : "");
            argv_mut.push_back(storage.back().data());
        }
        argv_mut.push_back(nullptr);
    }

    int code = 1;
    {
        Switch2PlayApp app;
        int pass_argc = static_cast<int>(storage.size());
        char** pass_argv = argv_mut.empty() ? nullptr : argv_mut.data();
        if (app.init(pass_argc, pass_argv)) {
            code = app.run();
        }
    }
    return code;
}

} // extern "C"
