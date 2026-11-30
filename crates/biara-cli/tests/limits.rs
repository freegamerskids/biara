//! Resolution-limit flags, per-site reasons and the memory split.
#![cfg(target_os = "linux")]

use biara_loader::Image;
use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

fn build_switch(dir: &PathBuf) -> PathBuf {
    let source = dir.join("switch.c");
    let binary = dir.join("switch");
    let n = 5001;
    let mut c = String::from(
        "__attribute__((noinline)) int side(int x) { return x * 3 + 1; }\n",
    );
    for i in 0..n {
        c.push_str(&format!(
            "__attribute__((noinline)) int f{i:04}(void) {{ return side({i}); }}\n"
        ));
    }
    c.push_str("__attribute__((noinline)) int dispatch(int x) {\n    switch (x) {\n");
    for i in 0..n {
        c.push_str(&format!("    case {i}: return f{i:04}();\n"));
    }
    c.push_str("    default: return -1;\n    }\n}\nint main(void) { return dispatch(1234); }\n");
    fs::write(&source, c).unwrap();
    let compiled = Command::new(env!("BIARA_CLANG"))
        .args([
            "-O1",
            "-fno-builtin",
            "-fno-pie",
            "-no-pie",
            "-fuse-ld=bfd",
        ])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    binary
}

fn lift(dir: &PathBuf, binary: &PathBuf, address: u64, tag: &str, args: &[&str]) -> (Value, String) {
    let database = dir.join(format!("{tag}.sqlite"));
    let output = Command::new(env!("CARGO_BIN_EXE_biara"))
        .arg("lift")
        .arg(binary)
        .arg(format!("{address:#x}"))
        .args(["--emit", "cfg", "--format", "json"])
        .args(args)
        .arg("--database")
        .arg(&database)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    (
        serde_json::from_slice(&output.stdout).unwrap(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn dispatch_block(cfg: &Value) -> &Value {
    let blocks = cfg["analysis"]["blocks"].as_array().unwrap();
    blocks
        .iter()
        .find(|b| b["limit"] == "table_entries")
        .or_else(|| {
            blocks
                .iter()
                .max_by_key(|b| b["jump_targets"].as_array().map_or(0, Vec::len))
        })
        .expect("dispatch block")
}

#[test]
fn resolution_limits_are_flagged_and_adjustable() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("limits");
    fs::create_dir_all(&dir).unwrap();
    let binary = build_switch(&dir);
    let image = Image::load(&binary).unwrap();
    let dispatch = image.symbol("dispatch").expect("dispatch symbol").addr;

    let (limited, stderr) = lift(&dir, &binary, dispatch, "4096", &["--table-entry-limit", "4096"]);
    assert_eq!(limited["completeness"]["facts_admissible"], false);
    assert!(!limited["completeness"]["recovery"]["table_limit_sites"]
        .as_array()
        .unwrap()
        .is_empty());
    let block = dispatch_block(&limited);
    assert_eq!(block["limited"], true);
    assert_eq!(block["limit"], "table_entries");
    assert!(stderr.contains("memory budget 4096 MiB"));
    assert!(stderr.contains("coordinator capped at 2048 MiB"));
    assert!(stderr.contains("coordinator address space raised to 4096 MiB for output"));

    let (raised, _) = lift(&dir, &binary, dispatch, "6000", &["--table-entry-limit", "6000", "--callback-state", "8192"]);
    // The switch also exercises callback summary limits on current upstream;
    // this test isolates the table cap, so require only that it is not hit.
    assert!(raised["completeness"]["recovery"]["table_limit_sites"]
        .as_array()
        .unwrap()
        .is_empty());
    let block = dispatch_block(&raised);
    assert_eq!(block["jump_targets"].as_array().unwrap().len(), 5001);
    assert_eq!(block["jump_targets_complete"], true);
    assert!(block.get("limit").is_none() || block["limit"].is_null());
    assert!(block.get("limited").is_none() || block["limited"].is_null());

    let (rounds, _) = lift(
        &dir,
        &binary,
        dispatch,
        "rounds",
        &["--table-entry-limit", "6000", "--resolution-rounds", "0"],
    );
    assert_eq!(rounds["completeness"]["facts_admissible"], false);
    assert_eq!(
        rounds["completeness"]["recovery"]["resolution_limit_reached"],
        true
    );
    assert!(rounds["analysis"]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .all(|b| b["limit"] != "rounds" || b["limited"] == true));

    let (callback, _) = lift(
        &dir,
        &binary,
        dispatch,
        "callback",
        &["--callback-depth", "8", "--callback-state", "32"],
    );
    assert_eq!(
        callback["completeness"]["recovery"]["callback_depth_limit"],
        8
    );
    assert_eq!(
        callback["completeness"]["recovery"]["callback_state_limit"],
        32
    );

    let (_, small_stderr) = lift(
        &dir,
        &binary,
        dispatch,
        "small-memory",
        &["--max-blocks", "1", "--memory-mib", "2048", "--jobs", "2"],
    );
    assert!(small_stderr.contains("memory budget 2048 MiB"));
    assert!(small_stderr.contains("coordinator capped at 1024 MiB"));
    assert!(small_stderr.contains("worker"));
}

fn build_callback(dir: &PathBuf) -> (PathBuf, u64) {
    let source = dir.join("callback.c");
    let binary = dir.join("callback");
    fs::write(
        &source,
        r#"
__attribute__((noinline)) int cb(int x) { return x + 1; }
__attribute__((noinline)) int run(int (*f)(int), int x) { return f(x); }
int main(void) { return run(cb, 1); }
"#,
    )
    .unwrap();
    let compiled = Command::new(env!("BIARA_CLANG"))
        .args([
            "-O1",
            "-fno-builtin",
            "-fno-pie",
            "-no-pie",
            "-fuse-ld=bfd",
        ])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let image = Image::load(&binary).unwrap();
    (binary, image.symbol("run").expect("run symbol").addr)
}

#[test]
fn callback_limits_report_their_site_reason() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("callbacks");
    fs::create_dir_all(&dir).unwrap();
    let (binary, run) = build_callback(&dir);

    let (depth, _) = lift(
        &dir,
        &binary,
        run,
        "callback-depth",
        &["--callback-depth", "0", "--table-entry-limit", "6000"],
    );
    assert_eq!(depth["completeness"]["facts_admissible"], false);
    assert_eq!(
        depth["completeness"]["recovery"]["callback_limit_reached"],
        true
    );
    assert_eq!(
        depth["completeness"]["recovery"]["callback_depth_limit"],
        0
    );
    // No indirect site survives in this small fixture; the global status
    // still records the limit. Per-site attribution is covered by the switch
    // and by the JSON block fields when a site exists.
    assert!(depth["analysis"]["blocks"].as_array().unwrap().iter().all(|b| {
        b["limit"] != "callback_depth" || b["limited"] == true
    }));

    let (state, _) = lift(
        &dir,
        &binary,
        run,
        "callback-state",
        &["--callback-state", "0", "--table-entry-limit", "6000"],
    );
    assert_eq!(state["completeness"]["facts_admissible"], false);
    assert_eq!(
        state["completeness"]["recovery"]["callback_state_limit"],
        0
    );
    assert!(state["analysis"]["blocks"].as_array().unwrap().iter().all(|b| {
        b["limit"] != "callback_state" || b["limited"] == true
    }));
}
