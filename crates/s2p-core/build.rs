use std::process::Command;

fn run_cmd(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn normalize_gregorian_date(raw: &str) -> String {
    let mut parts = raw.split('-');
    let (Some(y_str), Some(m_str), Some(d_str)) = (parts.next(), parts.next(), parts.next()) else {
        return raw.to_string();
    };
    if let Ok(year) = y_str.parse::<i32>() {
        let gregorian_year = if year >= 2400 { year - 543 } else { year };
        return format!("{:04}-{}-{}", gregorian_year, m_str, d_str);
    }
    raw.to_string()
}

fn main() {
    let mut git_hash = run_cmd("git", &["rev-parse", "--short", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());

    if git_hash != "unknown" {
        let dirty = run_cmd("git", &["status", "--porcelain"]).is_some();
        if dirty {
            git_hash.push_str("-dirty");
        }
    }

    let build_date = run_cmd("date", &["-u", "+%Y-%m-%d"])
        .map(|d| normalize_gregorian_date(&d))
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=S2P_GIT_HASH={}", git_hash);
    println!("cargo:rustc-env=S2P_BUILD_DATE={}", build_date);

    // Re-run only when git HEAD changes (if present).
    if std::path::Path::new("../../../.git/HEAD").exists() {
        println!("cargo:rerun-if-changed=../../../.git/HEAD");
    }
}
