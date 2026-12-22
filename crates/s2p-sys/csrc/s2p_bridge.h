#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/** Returns 200 for Rust-to-C++ link/smoke tests. */
int s2p_bridge_version_tag(void);

/**
 * Attempts to open and exclusively flock(LOCK_EX | LOCK_NB) `lock_path`.
 * Returns a file descriptor >= 0 on success, or -1 if already locked / error.
 */
int s2p_bridge_try_lock(const char* lock_path);

/** Releases the lock and closes the file descriptor returned by s2p_bridge_try_lock. */
void s2p_bridge_unlock(int fd);

/**
 * Launches the native Linux Switch2PlayApp (SDL3 + Vulkan + V4L2 + PulseAudio
 * + Cairo/Pango + sd-bus tray) with the provided CLI arguments and version string.
 */
int s2p_bridge_run(int argc, const char* const* argv, const char* version_str);

#ifdef __cplusplus
}
#endif
