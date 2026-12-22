//! Build and version metadata injected by `build.rs`.

/// Semantic version from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Short git commit hash (with `-dirty` suffix when the working tree has changes).
pub const GIT_HASH: &str = env!("S2P_GIT_HASH");

/// UTC build date (`YYYY-MM-DD`).
pub const BUILD_DATE: &str = env!("S2P_BUILD_DATE");

/// Returns the formatted version string for CLI and logs.
pub fn full_version() -> String {
    format!("Switch2Play {} ({}, {})", VERSION, GIT_HASH, BUILD_DATE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_fields_are_non_empty() {
        assert!(!VERSION.is_empty());
        assert!(VERSION.starts_with("2.0.0"));
        assert!(!GIT_HASH.is_empty());
        assert!(!BUILD_DATE.is_empty());
    }

    #[test]
    fn full_version_contains_components() {
        let s = full_version();
        assert!(s.contains("Switch2Play"));
        assert!(s.contains(VERSION));
        assert!(s.contains(GIT_HASH));
        assert!(s.contains(BUILD_DATE));
    }
}
