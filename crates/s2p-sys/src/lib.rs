//! Safe Rust FFI wrappers around the native Linux Switch2Play runtime bridge.

use std::ffi::{c_char, c_int, CString};

extern "C" {
    fn s2p_bridge_version_tag() -> c_int;
    fn s2p_bridge_try_lock(lock_path: *const c_char) -> c_int;
    fn s2p_bridge_unlock(fd: c_int);
    fn s2p_bridge_run(argc: c_int, argv: *const *const c_char, version_str: *const c_char) -> c_int;
}

/// Exclusive single-instance lock held via `flock(LOCK_EX | LOCK_NB)`.
/// Automatically unlocks and closes the underlying file descriptor on drop.
#[derive(Debug)]
pub struct InstanceLock {
    fd: c_int,
}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: `self.fd` was acquired exclusively from `s2p_bridge_try_lock`
            // and is released exactly once on drop.
            unsafe { s2p_bridge_unlock(self.fd) };
            self.fd = -1;
        }
    }
}

/// Returns the native bridge version tag (`200`) for link/smoke verification.
pub fn bridge_version_tag() -> i32 {
    // SAFETY: `s2p_bridge_version_tag` takes no arguments and returns a constant integer.
    unsafe { s2p_bridge_version_tag() }
}

/// Attempts to acquire an exclusive non-blocking file lock at `path`.
/// Returns `None` if the path is invalid or already locked by another instance.
pub fn try_acquire_instance_lock(path: &str) -> Option<InstanceLock> {
    let c_path = CString::new(path).ok()?;
    // SAFETY: `c_path` is a valid NUL-terminated string for the duration of the call.
    let fd = unsafe { s2p_bridge_try_lock(c_path.as_ptr()) };
    if fd >= 0 {
        Some(InstanceLock { fd })
    } else {
        None
    }
}

/// Runs the native Linux Switch2Play application loop with the given arguments and version label.
pub fn run_native(args: &[String], version: &str) -> i32 {
    let c_version = CString::new(version).unwrap_or_else(|_| CString::new("2.0.0").unwrap());
    let c_args: Vec<CString> = args
        .iter()
        .map(|s| CString::new(s.as_str()).unwrap_or_else(|_| CString::new("").unwrap()))
        .collect();
    let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    // SAFETY: `ptrs` points into live `c_args` strings and `c_version` is valid for the call.
    unsafe { s2p_bridge_run(ptrs.len() as c_int, ptrs.as_ptr(), c_version.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_tag_matches_200() {
        assert_eq!(bridge_version_tag(), 200);
    }

    #[test]
    fn instance_lock_acquires_rejects_duplicate_and_releases() {
        let pid = std::process::id();
        let path = format!("/tmp/s2p_sys_lock_test_{pid}.lock");
        let _ = std::fs::remove_file(&path);

        let lock1 = try_acquire_instance_lock(&path).expect("first lock should succeed");
        assert!(
            try_acquire_instance_lock(&path).is_none(),
            "duplicate lock should be rejected while held"
        );
        drop(lock1);

        let lock2 = try_acquire_instance_lock(&path).expect("re-acquire after drop should succeed");
        drop(lock2);

        let _ = std::fs::remove_file(&path);
    }
}
