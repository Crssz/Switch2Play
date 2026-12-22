use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const PKG_DEPS: &[&str] = &[
    "sdl3",
    "vulkan",
    "cairo",
    "pangocairo",
    "libpulse",
    "libpulse-simple",
    "libsystemd",
];

const CPP_SOURCES: &[&str] = &[
    "log.cpp",
    "settings.cpp",
    "capture_video_linux.cpp",
    "capture_audio_linux.cpp",
    "directml_ai_linux.cpp",
    "vk_renderer.cpp",
    "overlay_ui_linux.cpp",
    "tray_linux.cpp",
];

fn run_pkg_config(flag: &str) -> Vec<String> {
    let mut cmd = Command::new("pkg-config");
    cmd.arg(flag);
    for dep in PKG_DEPS {
        cmd.arg(dep);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run pkg-config {flag}: {e}"));
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        panic!("pkg-config {flag} failed: {stderr}");
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn compile_cpp(
    src: &Path,
    obj: &Path,
    include_dirs: &[PathBuf],
    pkg_cflags: &[String],
    defines: &[String],
) {
    let mut cmd = Command::new("g++");
    cmd.arg("-std=c++20")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-Wno-unused-parameter")
        .arg("-Wno-missing-field-initializers");
    for dir in include_dirs {
        cmd.arg(format!("-I{}", dir.display()));
    }
    for flag in pkg_cflags {
        cmd.arg(flag);
    }
    for def in defines {
        cmd.arg(def);
    }
    cmd.arg("-c").arg(src).arg("-o").arg(obj);

    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke g++ for {}: {e}", src.display()));
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        panic!("g++ failed compiling {}:\n{stderr}", src.display());
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let repo_root = manifest_dir
        .join("../..")
        .canonicalize()
        .expect("failed to resolve repository root");

    let csrc_dir = manifest_dir.join("csrc");
    let vk_inc_dir = repo_root.join("third_party/vulkan/include");

    let mut include_dirs = vec![csrc_dir.clone()];
    if vk_inc_dir.is_dir() {
        include_dirs.push(vk_inc_dir);
    }

    let pkg_cflags = run_pkg_config("--cflags");
    let pkg_libs = run_pkg_config("--libs");

    let defines = vec![
        "-DS2P_VERSION_MAJOR=2".to_string(),
        "-DS2P_VERSION_MINOR=0".to_string(),
        "-DS2P_VERSION_PATCH=0".to_string(),
        "-DS2P_VERSION_STR=\"2.0.0\"".to_string(),
    ];

    println!("cargo:rerun-if-changed={}", csrc_dir.join("s2p_bridge.h").display());
    println!("cargo:rerun-if-changed={}", csrc_dir.join("s2p_bridge.cpp").display());
    println!("cargo:rerun-if-changed={}", csrc_dir.join("main_linux.cpp").display());

    let mut objs = Vec::new();

    let bridge_src = csrc_dir.join("s2p_bridge.cpp");
    let bridge_obj = out_dir.join("s2p_bridge.o");
    compile_cpp(&bridge_src, &bridge_obj, &include_dirs, &pkg_cflags, &defines);
    objs.push(bridge_obj);

    for name in CPP_SOURCES {
        let cpp = csrc_dir.join(name);
        println!("cargo:rerun-if-changed={}", cpp.display());
        let obj = out_dir.join(format!("{}.o", name.trim_end_matches(".cpp")));
        compile_cpp(&cpp, &obj, &include_dirs, &pkg_cflags, &defines);
        objs.push(obj);
    }

    let lib_path = out_dir.join("libs2p_bridge.a");
    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_out = ar.output().expect("failed to invoke ar");
    if !ar_out.status.success() {
        let stderr = String::from_utf8_lossy(&ar_out.stderr);
        panic!("ar failed creating libs2p_bridge.a:\n{stderr}");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=s2p_bridge");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=pthread");

    for flag in pkg_libs {
        if let Some(dir) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(lib) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
