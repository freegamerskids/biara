//! The textual LLVM contract the recomp-link pipeline consumes.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::{fs, path::{Path, PathBuf}, process::Command};

use serde_json::Value;

fn build(dir: &Path) -> PathBuf {
    let source = dir.join("contract.c");
    let binary = dir.join("contract");
    fs::write(
        &source,
        r#"
typedef unsigned long u64;
__attribute__((noinline,used)) u64 probe(u64 x) {
    unsigned a, b, c, d;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                     : "a"((unsigned)x), "c"(0u));
    return (u64)a + b + c + d;
}
int main(int argc, char **argv) { return (int)probe((u64)argc); }
"#,
    )
    .unwrap();
    let status = Command::new(env!("BIARA_CLANG"))
        .args(["-O1", "-fno-pie", "-no-pie", "-fno-builtin"])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .status()
        .unwrap();
    assert!(status.success());
    binary
}

fn lift_and_read(dir: &Path, binary: &Path, symbol: &str) -> (Value, String) {
    let database = dir.join(format!("{symbol}.sqlite"));
    let json = Command::new(env!("CARGO_BIN_EXE_biara"))
        .arg("lift")
        .arg(binary)
        .arg(symbol)
        .args(["--emit", "cfg", "--format", "json"])
        .arg("--database")
        .arg(database)
        .output()
        .unwrap();
    assert!(json.status.success());
    let cfg: Value = serde_json::from_slice(&json.stdout).unwrap();
    let ll = dir.join(format!("{symbol}.ll"));
    let output = Command::new(env!("CARGO_BIN_EXE_biara"))
        .arg("lift")
        .arg(binary)
        .arg(symbol)
        .args(["--emit", "llvm", "-O", "2"])
        .arg("-o")
        .arg(&ll)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    (cfg, fs::read_to_string(ll).unwrap())
}

fn llvm_tool(name: &str) -> PathBuf {
    let sibling = Path::new(env!("BIARA_CLANG")).parent().unwrap().join(name);
    if sibling.exists() {
        return sibling;
    }
    let local = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.deps/llvm-23.1.2/bin")
        .join(name);
    if local.exists() {
        return local;
    }
    std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|d| d.join(name))
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("{name} not found"))
}

#[test]
fn llvm_text_matches_the_recomp_link_contract() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("llvm-contract");
    fs::create_dir_all(&dir).unwrap();
    let binary = build(&dir);
    let (cfg, text) = lift_and_read(&dir, &binary, "probe");

    assert!(text.contains("target triple = \"x86_64"), "{text}");
    assert!(text.contains("target datalayout = \""), "{text}");
    assert!(
        text.lines().any(|l| l.starts_with("define void @")
            && l.contains("(ptr")
            && l.contains("%env)")),
        "lifted signature: {text}"
    );
    let has_guest_block = text
        .lines()
        .any(|l| l.trim_end_matches(':').strip_prefix("b_").is_some_and(|h| {
            h.len() >= 4 && h.bytes().all(|b| b.is_ascii_hexdigit())
        }));
    assert!(has_guest_block, "no b_<guest-pc> block: {text}");
    assert!(text.contains("!biara.pc !"), "no pc metadata: {text}");
    assert!(
        text.lines().any(|l| {
            l.starts_with('!')
                && l.contains(" = !{i64 ")
                && l.ends_with('}')
        }),
        "no pc metadata node: {text}"
    );
    assert!(
        text.lines().any(|l| l.starts_with("define void @biara.dispatch(ptr")),
        "dispatch definition: {text}"
    );
    assert!(
        text.lines().any(|l| l.starts_with("define void @biara.run(ptr")),
        "run definition: {text}"
    );
    assert!(
        text.lines().any(|l| l.starts_with("declare") && l.contains("@helper_")),
        "helper declaration: {text}"
    );
    assert!(
        !text.lines().any(|l| l.starts_with("define") && l.contains("@helper_")),
        "helper body leaked: {text}"
    );

    let bc = dir.join("probe.bc");
    for (tool, args) in [
        ("llvm-as", vec![dir.join("probe.ll").display().to_string(), "-o".into(), bc.display().to_string()]),
        ("opt", vec!["-passes=verify".into(), dir.join("probe.ll").display().to_string(), "-o".into(), "/dev/null".into()]),
        ("llc", vec![dir.join("probe.ll").display().to_string(), "-o".into(), dir.join("probe.s").display().to_string()]),
    ] {
        assert!(
            Command::new(llvm_tool(tool)).args(args).status().unwrap().success(),
            "{tool} rejected the contract IR"
        );
    }
    // Keep the CFG report in the test: the lifted root must be the requested
    // exported symbol, not an internal helper.
    assert_eq!(cfg["analysis"]["functions"][0]["name"], "probe");
}
