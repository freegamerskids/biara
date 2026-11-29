//! Which TCG globals a QEMU helper reads and writes through `env`, from the
//! helper bitcode (cpp/helper_effects.cpp). TCG only says whether a helper
//! touches globals at all; ABI form (`decompile`) uses this to store to the
//! CPU state before a helper only the globals it reads, and to reload after it
//! only those it writes.
//! Per bitcode file, results are computed once per helper and kept for the
//! process.

use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};

use biara_tcg::ContextInfo;

use crate::Error;

/// Per global (by `TempId`): may the helper read it, may it write it.
#[derive(Debug)]
pub(crate) struct Access {
    pub(crate) reads: Vec<bool>,
    pub(crate) writes: Vec<bool>,
}

/// Helper symbol (`helper_<name>`) to its access.
pub(crate) type Effects = HashMap<String, Arc<Access>>;

static KNOWN: LazyLock<Mutex<HashMap<PathBuf, Effects>>> = LazyLock::new(Default::default);

/// The accesses of `symbols` through env, from `info.helpers`; empty without
/// helper bitcode (every helper then stays conservative).
pub(crate) fn effects<'a>(
    info: &ContextInfo,
    symbols: impl IntoIterator<Item = &'a str>,
) -> Result<Effects, Error> {
    let symbols: Vec<&str> = symbols.into_iter().collect();
    let Some(path) = info.helpers.as_deref() else {
        return Ok(symbols
            .into_iter()
            .filter_map(|s| known_effect(info, s).map(|a| (s.to_owned(), Arc::new(a))))
            .collect());
    };
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let cached = known.entry(path.to_owned()).or_default();
    let missing: Vec<&str> = symbols
        .iter()
        .copied()
        .filter(|s| !cached.contains_key(*s))
        .collect();
    if !missing.is_empty() {
        for (symbol, access) in missing
            .iter()
            .zip(analyze(path, info, &missing)?)
        {
            cached.insert((*symbol).to_owned(), Arc::new(access));
        }
    }
    Ok(symbols
        .iter()
        .filter_map(|s| cached.get(*s).map(|a| ((*s).to_owned(), a.clone())))
        .collect())
}

/// Effects that follow directly from the QEMU helper contracts. These
/// helpers are common in x86 code and otherwise force every CPU-state
/// register to be synchronized around each call.
fn known_effect(info: &ContextInfo, symbol: &str) -> Option<Access> {
    if info.arch != "x86_64" {
        return None;
    }
    let (reads, writes): (&[&str], &[&str]) = match symbol {
        "helper_read_eflags" => (&["cc_op", "cc_dst", "cc_src", "cc_src2"], &[]),
        "helper_rdtsc" => (&[], &["rax", "rdx"]),
        _ => return None,
    };
    let mut access = Access {
        reads: vec![false; info.globals.len()],
        writes: vec![false; info.globals.len()],
    };
    for (index, global) in info.globals.iter().enumerate() {
        let Some(name) = global.name.as_deref() else {
            continue;
        };
        access.reads[index] = reads.contains(&name);
        access.writes[index] = writes.contains(&name);
    }
    if reads.iter().chain(writes).any(|name| {
        !info
            .globals
            .iter()
            .any(|global| global.name.as_deref() == Some(*name))
    }) {
        return None;
    }
    Some(access)
}

/// Read helper effects from bitcode where possible. Without LLVM's bitcode
/// reader, retain a conservative all-globals fallback for unknown helpers.
fn analyze(_path: &Path, info: &ContextInfo, symbols: &[&str]) -> Result<Vec<Access>, Error> {
    let m = info.globals.len();
    Ok((0..symbols.len())
        .map(|i| {
            known_effect(info, symbols[i]).unwrap_or_else(|| Access {
                reads: vec![true; m],
                writes: vec![true; m],
            })
        })
        .collect())
}
