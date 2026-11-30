//! Indirect-dispatch classification: MSVC relative tables, pointer/vtable
//! tail calls, computed-index dispatches and register-target dispatches.
//! The fixtures are assembled from the self-built repro shapes and checked
//! through both CFG JSON and the textual LLVM toolchain.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::{fs, path::{Path, PathBuf}, process::Command};

use serde_json::Value;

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
        .unwrap_or_else(|| panic!("{name} next to BIARA_CLANG, in .deps, or on PATH"))
}

fn build_fixture(dir: &Path) -> PathBuf {
    let source = dir.join("dispatch.s");
    let object = dir.join("dispatch.o");
    let binary = dir.join("dispatch");
    fs::write(
        &source,
        r#"
.intel_syntax noprefix
.text
.globl vtail
vtail:
    mov rax, qword ptr [rdi]
    mov rax, qword ptr [rax + 0x18]
    jmp rax
.globl regjmp
regjmp:
    jmp rax
.globl compjmp
compjmp:
    jmp qword ptr [rdx + rax*8]
.globl relswitch
relswitch:
    push rbx
    cmp ecx, 3
    ja .Ldefault
    lea rax, [rip + .Ltable]
    movsxd rcx, dword ptr [rax + rcx*4]
    add rax, rcx
    jmp rax
.Lcase0:
    mov eax, 10
    jmp .Ljoin
.Lcase1:
    mov eax, 11
    jmp .Ljoin
.Lcase2:
    mov eax, 12
    jmp .Ljoin
.Lcase3:
    mov eax, 13
    jmp .Ljoin
.Ldefault:
    xor eax, eax
.Ljoin:
    pop rbx
    ret
.section .rodata
.align 4
.Ltable:
    .long .Lcase0 - .Ltable
    .long .Lcase1 - .Ltable
    .long .Lcase2 - .Ltable
    .long .Lcase3 - .Ltable
.text
.globl main
main:
    xor eax, eax
    ret
"#,
    )
    .unwrap();
    for (args, output) in [
        (vec!["-c".to_string(), source.display().to_string(), "-o".into(), object.display().to_string()], true),
        (vec!["-nostdlib".into(), "-no-pie".into(), "-Wl,-e,main".into(), object.display().to_string(), "-o".into(), binary.display().to_string()], false),
    ] {
        let status = Command::new(env!("BIARA_CLANG"))
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "clang link/assemble");
        if output {
            assert!(object.exists());
        }
    }
    assert!(binary.exists());
    binary
}

fn lift(dir: &Path, binary: &Path, symbol: &str, tag: &str) -> Value {
    let database = dir.join(format!("{tag}.sqlite"));
    let output = Command::new(env!("CARGO_BIN_EXE_biara"))
        .arg("lift")
        .arg(binary)
        .arg(symbol)
        .args(["--emit", "cfg", "--format", "json"])
        .arg("--database")
        .arg(database)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{symbol}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn verify_llvm(dir: &Path, binary: &Path, symbol: &str, tag: &str) {
    let ll = dir.join(format!("{tag}.ll"));
    let bc = dir.join(format!("{tag}.bc"));
    let asm = dir.join(format!("{tag}.s"));
    let output = Command::new(env!("CARGO_BIN_EXE_biara"))
        .arg("lift")
        .arg(binary)
        .arg(symbol)
        .args(["--emit", "llvm", "-O", "2", "--link-helpers"])
        .arg("-o")
        .arg(&ll)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{symbol}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    for (tool, args) in [
        ("llvm-as", vec![ll.display().to_string(), "-o".into(), bc.display().to_string()]),
        ("opt", vec!["-passes=verify".into(), ll.display().to_string(), "-o".into(), "/dev/null".into()]),
        ("llc", vec![ll.display().to_string(), "-o".into(), asm.display().to_string()]),
    ] {
        let status = Command::new(llvm_tool(tool))
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "{tool} rejected {symbol}");
    }
}

fn exit_kind(cfg: &Value) -> &str {
    cfg["analysis"]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["exits"].as_array().unwrap())
        .find_map(|e| e["kind"].as_str())
        .expect("exit")
}

#[test]
fn pointer_computed_and_register_dispatches_are_explicit_and_llvm_valid() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("indirect_dispatch");
    fs::create_dir_all(&dir).unwrap();
    let binary = build_fixture(&dir);

    let vt = lift(&dir, &binary, "vtail", "vtail");
    assert_eq!(exit_kind(&vt), "pointer_tailcall");
    assert_eq!(vt["completeness"]["issues"].as_array().unwrap().len(), 0);

    let rj = lift(&dir, &binary, "regjmp", "regjmp");
    assert_eq!(exit_kind(&rj), "register_target");
    assert_eq!(rj["completeness"]["issues"].as_array().unwrap().len(), 0);

    let cj = lift(&dir, &binary, "compjmp", "compjmp");
    assert_eq!(exit_kind(&cj), "computed_index");
    assert_eq!(cj["completeness"]["issues"].as_array().unwrap().len(), 0);

    let rs = lift(&dir, &binary, "relswitch", "relswitch");
    let block = rs["analysis"]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["jump_targets"].is_array())
        .expect("relative switch site");
    assert_eq!(block["jump_targets"].as_array().unwrap().len(), 4);
    assert_eq!(block["jump_targets_complete"], true);
    assert_eq!(rs["completeness"]["issues"].as_array().unwrap().len(), 0);

    for symbol in ["vtail", "regjmp", "compjmp", "relswitch"] {
        verify_llvm(&dir, &binary, symbol, &format!("llvm-{symbol}"));
    }
}
