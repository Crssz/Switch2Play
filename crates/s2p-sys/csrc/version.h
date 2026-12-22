#pragma once

#ifndef S2P_VERSION_MAJOR
#define S2P_VERSION_MAJOR 1
#endif
#ifndef S2P_VERSION_MINOR
#define S2P_VERSION_MINOR 1
#endif
#ifndef S2P_VERSION_PATCH
#define S2P_VERSION_PATCH 0
#endif
#ifndef S2P_VERSION_STR
#define S2P_VERSION_STR "1.1.0"
#endif
#ifndef S2P_GIT_HASH
#define S2P_GIT_HASH "unknown"
#endif
#ifndef S2P_BUILD_DATE
#define S2P_BUILD_DATE "unknown"
#endif

namespace s2p {

inline constexpr int kVersionMajor = S2P_VERSION_MAJOR;
inline constexpr int kVersionMinor = S2P_VERSION_MINOR;
inline constexpr int kVersionPatch = S2P_VERSION_PATCH;
inline constexpr const char* kVersionStr = S2P_VERSION_STR;
inline constexpr const char* kGitHash = S2P_GIT_HASH;
inline constexpr const char* kBuildDate = S2P_BUILD_DATE;
inline constexpr const char* kFullVersion =
    S2P_VERSION_STR " (" S2P_GIT_HASH ", " S2P_BUILD_DATE ")";

} // namespace s2p
