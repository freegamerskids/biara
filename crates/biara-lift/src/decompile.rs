//! C output: the lifted program with the recovered calling conventions
//! enforced, simplified by LLVM, and printed as C with recovered types.
//!
//! 1. `lift` with the ABI analysis (`biara_abi::analyze`).
//! 2. ABI form (cpp/abi_form.cpp): every function `void f(ptr %env)`
//!    becomes `ret f(args...)` over its argument registers and stack
//!    arguments, returning its return registers. Registers are locals, the
//!    stack frame is a local array; direct calls pass arguments, imports and
//!    pointers are called with the convention's argument registers, system
//!    calls go to `biara_syscall`. An indirect call whose targets are all
//!    recovered calls them directly. Otherwise, in executable C
//!    (`prepare_c`), it first tries the lifted functions (`biara_call_at`);
//!    in C for reading (`prepare_c_selected`), it is one call through the
//!    pointer. Established floating-point/vector lanes
//!    become typed ABI parameters/results; untyped or conflicting bit traffic
//!    retains raw words. Helper-visible state remains in `biara_cpu`, with
//!    bit-preserving transfers between that state and typed ABI slots.
//!    `prepare_c` stops here, keeping only the module and compact
//!    summaries (owned strings/scalars); the caller can then drop the
//!    recovery CFG, ABI tables, and libtcg guard.
//! 3. Function-local optimisation (no inlining): registers and frame slots
//!    that never escape become SSA values; flag computations no caller
//!    reads disappear. QEMU helpers that compute one flag from an operation
//!    argument (`ArchSpec::specialized_helpers`) are inlined from the helper
//!    bitcode where that operation is constant by then, so
//!    `helper_cc_compute_nz(x, _, CC_OP_LOGICQ)` reads as `x`.
//!    Jump tables become switches on their index (cpp/index_switches.cpp).
//!    Guest strings and import shapes are recovered from constant guest
//!    memory. `PreparedC::transform` does this; the image may go away
//!    once it returns.
//!    `DecompileOptions` bounds function-pass workers to
//!    `max(1, available_parallelism - 1)`; an explicit request can only lower
//!    that limit. Each worker owns its LLVM context and target machine and
//!    optimizes at most 32 function bodies plus referenced declarations/data.
//!    Inputs and results are exchanged as bitcode; merges follow module order.
//!    The caller computes one job, so it is included in the worker count.
//!    Recovery, ABI conversion, cross-function analyses and output stay serial.
//!    Small functions can be slower in parallel because isolation and merging
//!    add overhead; one worker runs the original pipeline without round trips.
//! 4. C (cpp/cgen.cpp): pointer variables typed by reusable, offset-aware
//!    access layouts shared with `TransformedC::layout_facts`/`type_facts`.
//!    Accessed extents never become declared object bounds; generic callees
//!    do not merge unrelated objects, and incompatible widths remain conflicts.
//!    Frames that escape become structs; loops/branches are conservatively
//!    structured with gotos retained where needed. Scalar/vector bitcasts use
//!    representation-preserving C unions, not numeric casts. Integer-vector
//!    views and lane extraction retain the optimized IR's bit representation.
//!    Layout-derived integer addresses and callback expressions convert to
//!    their inferred pointer types before dereference or invocation.
//!    Integer widths, wraps, effects and unresolved calls remain those of the
//!    recovered program.
//!    Recovered strings with one module reference inline at known text-consuming
//!    imports. Shared strings retain named storage; raw-address uses and imports
//!    that may expose pointer identity are not inlined.
//!    `TransformedC::render` streams to a sink in bounded chunks, retaining
//!    one function body, not the whole source. Dependencies are emitted
//!    before their first function use; section order can differ.
//!    `TransformedC::visit_functions` instead streams one `FunctionPackage`
//!    at a time: body first, referenced support, names, source contributors
//!    and readability metrics. `select_functions` bounds presentation without
//!    deleting executable code. Consumer errors stop delivery; panics never
//!    unwind across the native renderer boundary.
//!    `apply_debug_names` and `apply_debug_objects` accept proven entry-register
//!    bindings and range-valid whole stack objects. Ambiguous bindings and
//!    unsupported locations keep neutral names; source type spellings remain
//!    evidence rather than permission to narrow arithmetic or memory access.
//!
//! The result is plain C (GNU extensions: `__int128`, packed structs,
//! `__builtin_*`) for the host; it is as right as the ABI analysis, and
//! guest memory is host memory at the guest address, as in the lifted IR.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{CStr, CString, c_char, c_void},
};

use biara_abi::FunctionAbi;
use biara_cfg::{Cfg, ExitKind, ReturnConvention};
use biara_tcg::{ContextInfo, TempId, TempKind, Type, call_flags};
use biara_ir_compat::{
    context::Context,
    module::Module,
    passes::PassBuilderOptions,
    targets::TargetMachine,
    values::{AsValueRef, CallSiteValue, InstructionOpcode},
};

use crate::{
    DISPATCH, DebugName, DebugObject, DecompileOptions, Error, RUN, SYSCALL, lower::PC_MD,
};
use biara_proto::{FunctionPackage, annotations::Annotations};

#[repr(C)]
struct Reg {
    home: i64,
    bits: u32,
    name: *const c_char,
    thread: u32,
}

#[repr(C)]
struct Sig {
    func: *mut c_void,
    args: *const u32,
    nargs: u32,
    stack_args: *const i64,
    nstack: u32,
    rets: *const u32,
    nrets: u32,
    below: u64,
    above: u64,
    entry: u64,
    balanced: u32,
    preserved: *const u32,
    npreserved: u32,
    // Per-parameter ABI kinds (`KIND_*` below, length `nargs + nstack`;
    // stack slots carry declared scalar kinds: `I64` default,
    // `I8`/`I16`/`I32`/`BOOL` for declared spilled scalars).
    // Null would mean all-integer, but Rust always passes the array.
    arg_kinds: *const u32,
    // Per-result ABI kinds (`KIND_*`, length `nrets`); always passed.
    ret_kinds: *const u32,
    // Return shape (`RET_*` below).
    ret_class: u32,
    // Hidden-`sret` parameter position (`u32::MAX` unless `RET_MEMORY`).
    sret_param: u32,
}

// ABI value kinds: the native LLVM type a slot lowers to. Must match
// `BIARA_KIND_*` in cpp/abi_form.cpp. `BOOL` is `i1` transport for a
// declared `_Bool`; `I32` marks a declared 32-bit lane whose transport
// narrows the register word bit-exactly at the boundary (so `long` on
// LLP64 vs LP64 keeps its declared width in the IR, not just in the
// attribute).
const KIND_I64: u32 = 1;
const KIND_F32: u32 = 2;
const KIND_F64: u32 = 3;
const KIND_VEC128: u32 = 4;
const KIND_PTR: u32 = 5;
const KIND_SRET: u32 = 6;
const KIND_RAW: u32 = 7;
const KIND_CONFLICT: u32 = 8;
const KIND_I8: u32 = 9;
const KIND_I16: u32 = 10;
const KIND_BOOL: u32 = 11;
const KIND_I32: u32 = 12;
const RET_DIRECT: u32 = 0;
const RET_PAIR: u32 = 1;
const RET_MEMORY: u32 = 2;
const CALL_DIRECT: u32 = 0;
const CALL_IMPORT: u32 = 1;
const CALL_INDIRECT: u32 = 2;
const CALL_SYSCALL: u32 = 3;

#[repr(C)]
struct Call {
    inst: *mut c_void,
    kind: u32,
    import: *const c_char,
    arity: u32,
    ret: u64,
}

const HELPER_READS: u32 = 1;
const HELPER_WRITES: u32 = 2;
const HELPER_PURE: u32 = 4;

#[repr(C)]
struct HelperRole {
    symbol: *const c_char,
    mode: u32,
    listed: u32,
    reads: *const u32,
    nreads: u32,
    writes: *const u32,
    nwrites: u32,
    /// The registers it reads and writes when env itself is its only pointer
    /// argument, from its bitcode (`helper_effects`); null when not known.
    env_reads: *const u32,
    nenv_reads: u32,
    env_writes: *const u32,
    nenv_writes: u32,
}

#[repr(C)]
struct Conv {
    sp: u32,
    pc: u32,
    pop: i64,
    args: *const u32,
    nargs: u32,
    ret: u32,
    sys_args: *const u32,
    nsys: u32,
    sys_ret: u32,
    env_size: u64,
    margin: u64,
    /// Indirect calls to unknown targets first try the lifted functions
    /// (`biara_call_at`); otherwise they only call through the pointer.
    dispatch: u32,
}

#[repr(C)]
pub(crate) struct CField {
    pub(crate) off: i64,
    pub(crate) bytes: u32,
    pub(crate) name: *const c_char,
}

/// Copied data (`R_*_COPY`): address and size in the image, host-linked name.
#[repr(C)]
struct DataSymbol {
    addr: u64,
    size: u64,
    name: *const c_char,
}

/// A guest string literal at a call argument: its address and C-escaped text.
#[repr(C)]
struct GuestStr {
    addr: u64,
    text: *const c_char,
}

/// A called import's declaration: parameter count, which take strings,
/// and whether calls vary in count (then `, ...`).
#[repr(C)]
struct Proto {
    name: *const c_char,
    nargs: u32,
    strmask: u64,
    ellipsis: u32,
}

/// Rendered C statistics: how many constructs printed as placeholders
/// (`/* unsupported ... */`).
pub struct CStats {
    pub unsupported: usize,
}

/// Sink for C output chunks; `render` writes every chunk in order.
type WriteFn = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> i32;

/// Bytes of CPU state before env (`CPUArchState` sits inside `ArchCPU`;
/// lifted code touches the icount and I/O flags just before it).
pub const MARGIN: u64 = 256;

/// Arguments a fixed-arity import takes; `None` for variadic or unknown
/// imports (whose arity is inferred from the registers set at the call).
fn fixed_arity(import: &str) -> Option<u32> {
    Some(match import.split('@').next().unwrap_or(import) {
        "abort" | "exit" | "_exit" | "_Exit" | "quick_exit" | "getchar" | "clock" | "rand"
        | "__stack_chk_fail" | "__fortify_fail" => 0,
        "strlen" | "strdup" | "strndup" | "atoi" | "atol" | "atoll" | "abs" | "labs" | "llabs"
        | "malloc" | "free" | "fclose" | "ftell" | "perror" | "puts" | "putchar" | "getenv"
        | "system" | "unlink" | "close" | "getpid" | "getuid" | "puts_unlocked"
        | "strlen_ifunc" => 1,
        "strcmp" | "strncmp" | "strcasecmp" | "strncasecmp" | "strchr" | "strrchr" | "strstr"
        | "memcmp" | "calloc" | "realloc" | "fopen" | "rename" | "strcmp_ifunc" => 2,
        "memcpy" | "memmove" | "memset" | "memcmp_ifunc" | "fread" | "fwrite" | "fseek"
        | "fseek_ifunc" | "qsort" | "raise" | "kill" | "link" | "mkdir" | "rmdir" | "chdir"
        | "chmod" | "strncpy" | "strncat" | "strcat" | "strcpy" | "strtol" | "strtoul"
        | "strtoll" | "strtoull" | "calloc_ifunc" | "fread_unlocked" | "fwrite_unlocked" => 3,
        "bsearch" | "pread" | "pwrite" | "lseek" => 4,
        "__libc_start_main" => 7,
        _ => return None,
    })
}

/// A called import's shape: most and fewest arguments any call passes.
struct ProtoShape {
    min_args: u32,
    max_args: u32,
}

/// String literals passed to imports: `(address, C-escaped text)` for
/// every constant argument at a string position (`audit::string_args`)
/// that reads as a NUL-terminated printable string, plus every called
/// import's argument shape (for typed declarations). `read` is the same
/// guest-memory reader used for jump tables.
fn guest_strings(
    module: &Module<'_>,
    read: Reader,
    max_len: usize,
    ptr_bits: u32,
) -> (Vec<(u64, CString)>, BTreeMap<String, ProtoShape>) {
    use biara_ir_compat::values::BasicValueEnum;
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut protos: BTreeMap<String, ProtoShape> = BTreeMap::new();
    // A constant address holding a NUL-terminated printable string.
    let mut try_addr = |addr: u64| {
        if addr == 0 || !seen.insert(addr) {
            return;
        }
        let mut buf = vec![0u8; max_len + 1];
        if !read(addr, &mut buf) {
            return;
        }
        let len = buf.iter().position(|&b| b == 0).unwrap_or(max_len + 1);
        if len > max_len {
            return;
        }
        let bytes = &buf[..len];
        if bytes.is_empty()
            || !bytes
                .iter()
                .all(|&b| b == b'\n' || b == b'\t' || (0x20..0x7f).contains(&b))
        {
            return;
        }
        let mut text = String::with_capacity(len);
        for &b in bytes {
            match b {
                b'"' => text.push_str("\\\""),
                b'\\' => text.push_str("\\\\"),
                b'\n' => text.push_str("\\n"),
                b'\t' => text.push_str("\\t"),
                _ => text.push(b as char),
            }
        }
        if text.contains("*/") {
            text = text.replace("*/", "* /");
        }
        if let Ok(c) = CString::new(text) {
            out.push((addr, c));
        }
    };
    for f in module.get_functions() {
        for bb in f.get_basic_blocks() {
            for inst in bb.get_instructions() {
                if inst.get_opcode() != InstructionOpcode::Call {
                    continue;
                }
                let Ok(call) = CallSiteValue::try_from(inst) else {
                    continue;
                };
                let Some(callee) = call.get_called_fn_value() else {
                    continue;
                };
                // Lifted callees have bodies; only imports take guest strings.
                // Helpers take the CPU state through env, not C values.
                if callee.count_basic_blocks() != 0 {
                    continue;
                }
                let raw_name = callee.get_name();
                let raw_name = raw_name.to_str().unwrap_or_default();
                if raw_name.starts_with("helper_") {
                    continue;
                }
                let name = match callee.get_name().to_str() {
                    Ok(n) => n.split('@').next().unwrap_or(n).to_owned(),
                    Err(_) => continue,
                };
                let nargs = call.count_arguments();
                protos
                    .entry(name.clone())
                    .and_modify(|p| {
                        p.min_args = p.min_args.min(nargs);
                        p.max_args = p.max_args.max(nargs);
                    })
                    .or_insert(ProtoShape {
                        min_args: nargs,
                        max_args: nargs,
                    });
                let positions = crate::audit::string_args(&name);
                if positions.is_empty() {
                    continue;
                }
                for &idx in positions {
                    // Call operands are the arguments, then the callee.
                    match inst.get_operand(idx as u32) {
                        Some(biara_ir_compat::values::Operand::Value(BasicValueEnum::IntValue(v))) => {
                            match v.get_zero_extended_constant() {
                                Some(a) => try_addr(a),
                                None => continue,
                            }
                        }
                        _ => continue,
                    };
                }
            }
        }
    }
    // Constants that never reach a call as constants (a default string
    // chosen by a branch, a table of messages): any pointer-width constant
    // operand that reads as a string. Only used strings are emitted, so
    // extras only cost reads.
    let addresses = module.update(|m| {
        let mut addresses = Vec::new();
        for function in &m.module.functions {
            for &id in function.blocks.iter().flat_map(|block| &block.insts) {
                let Some(inst) = function.inst(id) else { continue };
                for operand in biara_ir::operands(inst) {
                    if let Some(biara_ir::Constant::Int { bits, width }) = function.constant(operand)
                        && *width == ptr_bits
                        && let Ok(address) = u64::try_from(*bits)
                    {
                        addresses.push(address);
                    }
                }
            }
        }
        addresses
    });
    for address in addresses {
        try_addr(address);
    }
    (out, protos)
}

type ReadFn = unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize) -> i32;
type Reader<'r> = &'r dyn Fn(u64, &mut [u8]) -> bool;

unsafe extern "C" fn read_cb(ctx: *mut c_void, addr: u64, buf: *mut u8, len: usize) -> i32 {
    let read = unsafe { &*(ctx as *const Reader) };
    read(addr, unsafe { std::slice::from_raw_parts_mut(buf, len) }) as i32
}

/// Compact summaries kept after the recovery CFG/ABI data go away: only
/// owned strings and scalars (`name_of` results, global layouts, banner,
/// data symbols, guest address width). Never a copy of the CFG/TCG.
struct Summaries {
    cpu: Vec<(i64, u32, String)>,
    conv_args: Vec<String>,
    banner: String,
    data: Vec<(u64, u64, String)>,
    fns: Vec<(u64, String)>,
    entries: BTreeMap<u64, String>,
    guest_bits: u32,
    specialize: Option<Specialize>,
}

/// QEMU helpers to inline where their operation argument is constant
/// (`ArchSpec::specialized_helpers`), and the bitcode that defines them.
struct Specialize {
    bitcode: CString,
    symbols: Vec<CString>,
    selectors: Vec<u32>,
}

/// C decompilation after lifting and the ABI form, but before the
/// reader-dependent simplification/rendering. Holds the lifted module
/// plus compact summaries; the caller can drop the recovery CFG, ABI
/// tables, and libtcg guard once this is built.
pub struct PreparedC<'ctx> {
    module: Module<'ctx>,
    summaries: Summaries,
}

/// Owned, reusable analysis evidence shared with C rendering.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TypeFacts {
    pub layouts: crate::layouts::LayoutFacts,
    pub signatures: Vec<crate::signatures::FuncSig>,
}

/// Simplified ABI-form module plus the string/import tables `render`
/// needs; the guest-memory reader is no longer required.
pub struct TransformedC<'ctx> {
    // Native analysis holds LLVM references; drop it before the module.
    layouts: Option<crate::layouts::Handle>,
    layout_debug_dirty: bool,
    module: Module<'ctx>,
    cpu: Vec<(i64, u32, String)>,
    conv_args: Vec<String>,
    banner: String,
    data: Vec<(u64, u64, String)>,
    fns: Vec<(u64, String)>,
    entries: BTreeMap<u64, String>,
    strings: Vec<(u64, String)>,
    protos: Vec<(String, u32, u64, bool)>,
    structs: BTreeMap<String, biara_proto::annotations::StructAnnotation>,
    /// Local renames and comments, applied to each finished package.
    notes: crate::notes::Notes,
}

/// Shared core of [`prepare_c`] and [`prepare_c_selected`]: compute unique
/// names over `entries`, lift with `analysis`, and lower to ABI form, with
/// unknown indirect calls trying the lifted functions when `dispatch`.
/// `entries` selects the functions that get bodies; when `None`, every
/// function of `cfg` is lowered. Callers pass `&cfg.functions.keys()`
/// themselves only via [`prepare_c`]; [`prepare_c_selected`] passes the
/// requested subset plus directly referenced callees/stubs through
/// [`crate::resolution_view`] before/after selection so bodies land lazily
/// while signatures and call dependencies stay intact.
#[allow(clippy::too_many_arguments)]
fn prepare_c_with<'ctx>(
    cx: &'ctx Context,
    machine: &TargetMachine,
    info: &ContextInfo,
    cfg: &Cfg,
    abis: &BTreeMap<u64, FunctionAbi>,
    name_of: &dyn Fn(u64) -> Option<String>,
    banner: &str,
    data: &BTreeMap<u64, (String, u64)>,
    analysis: Option<crate::Analysis<'_>>,
    dispatch: bool,
) -> Result<PreparedC<'ctx>, Error> {
    let spec = cfg.spec(&info.arch)?;
    // Unique names (symbols repeat across static functions): C needs them,
    // and calls are matched to functions by name.
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for &e in cfg.functions.keys() {
        *seen
            .entry(name_of(e).unwrap_or_else(|| format!("sub_{e:x}")))
            .or_default() += 1;
    }
    let names: BTreeMap<u64, String> = cfg
        .functions
        .keys()
        .map(|&e| {
            let n = name_of(e).unwrap_or_else(|| format!("sub_{e:x}"));
            let n = if seen[&n] > 1 {
                format!("{n}_{e:x}")
            } else {
                n
            };
            (e, n)
        })
        .collect();
    let name = |e: u64| names[&e].clone();
    let module = crate::lift_with(
        cx,
        machine,
        info,
        cfg,
        Some(abis),
        &|e| names.get(&e).cloned(),
        "c",
        analysis,
        false,
    )?;

    // Registers: every integer global in env, plus one synthetic lane
    // register per convention FP/vector lane with a real env home (base +
    // index * stride). Lane homes are actual FP state, never placeholder
    // GPRs: `Sig.args` entries for FP lanes name these homes, so entry,
    // call, and return transport reads/writes real lane bytes.
    let env_global = info.env_global;
    let mut reg_ids: Vec<TempId> = Vec::new();
    let mut reg_names: Vec<CString> = Vec::new();
    for (i, g) in info.globals.iter().enumerate() {
        if g.kind == TempKind::Global
            && g.mem_base == Some(env_global)
            && matches!(g.ty, Type::I32 | Type::I64)
        {
            reg_ids.push(i as TempId);
            reg_names.push(CString::new(g.name.as_deref().unwrap_or("reg")).unwrap());
        }
    }
    // Synthetic FP lane homes, appended after the GPRs in lane-table
    // order (args then results, deduplicated by home). Each lane home is
    // `home = base + index * stride` with a 128-bit slot width; kinds
    // select scalar32/64 vs vector128 transport widths in C++. Homes also
    // record the lane's physical argument position (`slot + index`):
    // SysV/AAPCS64 number FP slots from 0 in their own sequence, Win64
    // from its shared integer/FP position, so mixed GPR/FP order stays
    // keyed by physical slot instead of two appended banks.
    let mut fp_names: Vec<CString> = Vec::new();
    let mut fp_homes: Vec<(i64, u32, u32)> = Vec::new();
    {
        let mut push_lane = |base: i64, stride: u64, count: u32, slot: u32, tag: &str| {
            for i in 0..count {
                let home = base + i as i64 * stride as i64;
                if !fp_homes.iter().any(|(h, _, _)| *h == home) {
                    fp_names.push(CString::new(format!("{tag}{i}")).unwrap());
                    // 128-bit home width; scalar transport moves the low
                    // 4/8 bytes of it (see laneAt/C++ partial stores).
                    fp_homes.push((home, 128, slot + i));
                }
            }
        };
        for lane in spec.unknown_call.fp_args {
            push_lane(lane.base, lane.stride, lane.count, lane.slot, "fp");
        }
        for lane in spec.unknown_call.fp_results {
            push_lane(lane.base, lane.stride, lane.count, lane.slot, "fpr");
        }
    }
    let mut regs_owned: Vec<crate::abi_form::Reg> = reg_ids
        .iter()
        .zip(&reg_names)
        .map(|(&g, n)| crate::abi_form::Reg {
            home: info.globals[g as usize].mem_offset,
            bits: info.globals[g as usize].ty.bits(),
            name: n.to_string_lossy().into_owned(),
            // x86 segment bases: thread state, not arguments.
            thread: n.to_bytes().ends_with(b"_base"),
        })
        .collect();
    // FP lane homes join the register table after the GPRs; their indices
    // are `reg_ids.len() + position`. `by_name`/`index` only cover GPRs;
    // lane indices below resolve positionally into `regs`.
    let fp_base = regs_owned.len() as u32;
    regs_owned.extend(
        fp_homes
            .iter()
            .zip(&fp_names)
            .map(|(&(home, bits, _), n)| crate::abi_form::Reg {
                home,
                bits,
                name: n.to_string_lossy().into_owned(),
                thread: false,
            }),
    );
    // Lane index to register-table position: `fp_homes` holds lanes in
    // lane-table order (args then results, deduplicated by home), so the
    // position of lane `l` is its index in that order. Lanes are keyed by
    // physical slot (`FpLane::slot` + lane), which is what makes Win64's
    // shared integer/FP sequence physical rather than an appended bank:
    // SysV/AAPCS64 lanes start at slot 0 of their own sequence, Win64
    // lanes at their shared-sequence position.
    let fp_index = |lane: u32| -> Result<u32, Error> {
        fp_homes
            .iter()
            .position(|&(_, _, slot)| slot == lane)
            .map(|position| fp_base + position as u32)
            .ok_or_else(|| Error::Llvm(format!("no FP lane {lane}")))
    };
    let index = |g: TempId| reg_ids.iter().position(|&r| r == g).map(|i| i as u32);
    let by_name = |n: &str| -> Result<u32, Error> {
        info.globals
            .iter()
            .position(|g| g.name.as_deref() == Some(n))
            .and_then(|g| index(g as TempId))
            .ok_or_else(|| Error::Llvm(format!("no register {n}")))
    };
    let all = |ns: &[&str]| ns.iter().map(|n| by_name(n)).collect::<Result<Vec<_>, _>>();
    let sp = by_name(spec.sp)?;
    let pc = index(info.pc_global).ok_or_else(|| Error::Llvm("pc is not a register".into()))?;
    let conv_args = all(spec.unknown_call.args)?;
    let sys_args = all(spec.syscall.args)?;
    let (pop, bias, word) = match spec.ret {
        ReturnConvention::Stack { word } => (word as i64, word, word),
        ReturnConvention::LinkRegister(_) => (0, 0, u64::from(info.guest_bits / 8)),
    };

    // Signatures: the convention's registers, up to the last one used, as in
    // the original calling convention (other registers a function reads are
    // taken to be incidental: merged into, or used by IPA register
    // allocation).
    let prefix = |set: &BTreeSet<TempId>, regs: &[u32]| -> Vec<u32> {
        let n = regs
            .iter()
            .rposition(|&r| set.contains(&reg_ids[r as usize]))
            .map_or(0, |i| i + 1);
        regs[..n].to_vec()
    };
    let results = all(spec.unknown_call.results)?;
    let convention_clobbers = all(spec.unknown_call.clobbers)?;
    struct Owned {
        args: Vec<u32>,
        stack: Vec<i64>,
        rets: Vec<u32>,
        balanced: bool,
        preserved: Vec<u32>,
        arg_kinds: Vec<u32>,
        stack_kinds: Vec<u32>,
        ret_kinds: Vec<u32>,
        ret_class: u32,
        sret_param: u32,
        // Canonical declared C spellings aligned with the LLVM formals:
        // `arg_spellings[i]` for register/stack formal `i`
        // (`biara.c_type`), `ret_spelling` for the return
        // (`biara.c_return`). Empty where undeclared.
        arg_spellings: Vec<String>,
        ret_spelling: String,
    }
    let stubs: BTreeSet<u64> = cfg
        .functions
        .keys()
        .copied()
        .filter(|&e| cfg.stub_import(e).is_some())
        .collect();
    let mut owned = Vec::new();
    let mut entries = Vec::new();
    for (&e, abi) in abis {
        if stubs.contains(&e) || !cfg.functions.contains_key(&e) {
            continue;
        }
        let kept: Vec<u32> = if abi.analysis.converged {
            abi.preserved.iter().filter_map(|&g| index(g)).collect()
        } else {
            (0..reg_ids.len() as u32)
                .filter(|r| *r != sp && *r != pc && !convention_clobbers.contains(r))
                .collect()
        };
        // Slots always name their physical homes. SysV/AAPCS64 have
        // independent integer/FP sequences; Win64 shares one sequence.
        // Declared signatures (when present) drive the formal order:
        // `explicit_order_*` preserves declaration order so
        // `mixed(u64,double,u64,float)` emits interleaved LLVM formals
        // `(i64,double,i64,float)`, not int-bank then FP-bank.
        let declared = !abi.explicit_order_spellings.is_empty();
        let mut argsel = if abi.analysis.converged {
            prefix(&abi.args, &conv_args)
        } else {
            conv_args.clone()
        };
        let kind = |lane: u32, types: &BTreeMap<u32, biara_abi::LaneType>| {
            if abi.fp_conflicts.contains(&lane) {
                KIND_CONFLICT
            } else {
                match types.get(&lane) {
                    Some(biara_abi::LaneType::Float32) => KIND_F32,
                    Some(biara_abi::LaneType::Float64) => KIND_F64,
                    Some(biara_abi::LaneType::Vector128) => KIND_VEC128,
                    None => KIND_RAW,
                }
            }
        };
        let fp_count = abi.fp_args.last().map_or(0, |lane| lane + 1);
        let mut arg_kinds = vec![KIND_I64; argsel.len()];
        // Declared spellings aligned with the recovered formals; the
        // ordered path below rebuilds both vectors from the declaration.
        let mut arg_spellings: Vec<String> = vec![String::new(); argsel.len()];
        if declared {
            // Rebuild register formals in declared interleaved order.
            // Each `explicit_order_*` entry names one declared formal:
            // lanes (register TempId) for register formals, `u32::MAX`
            // for stack formals, `u32::MAX-1` for Win64 shared FP slots
            // (position in `explicit_order_stack`), `u32::MAX-2` for
            // split-sequence FP lanes (lane in `explicit_order_stack`).
            let mut ordered: Vec<u32> = Vec::new();
            let mut ordered_kinds: Vec<u32> = Vec::new();
            let mut ordered_spellings: Vec<String> = Vec::new();
            let mut seen_regs: BTreeSet<u32> = BTreeSet::new();
            let mut seen_fp: BTreeSet<u32> = BTreeSet::new();
            for ((&lane, &stack), spelling) in abi
                .explicit_order_lanes
                .iter()
                .zip(&abi.explicit_order_stack)
                .zip(&abi.explicit_order_spellings)
            {
                if lane == u32::MAX {
                    // Stack formal: handled via the stack-arg path below
                    // (spellings align there); skip here.
                    continue;
                } else if lane == u32::MAX - 1 {
                    // Win64 shared FP slot at shared position `stack`.
                    let position = stack as u32;
                    if seen_fp.contains(&position) {
                        continue;
                    }
                    seen_fp.insert(position);
                    ordered.push(fp_index(position)?);
                    ordered_kinds.push(kind(position, &abi.fp_arg_types));
                    ordered_spellings.push(spelling.clone());
                } else if lane == u32::MAX - 2 {
                    // Split FP lane `stack`.
                    let fp_lane = stack as u32;
                    if seen_fp.contains(&fp_lane) {
                        continue;
                    }
                    seen_fp.insert(fp_lane);
                    ordered.push(fp_index(fp_lane)?);
                    ordered_kinds.push(kind(fp_lane, &abi.fp_arg_types));
                    ordered_spellings.push(spelling.clone());
                } else {
                    // Integer/pointer/bool register formal.
                    let reg =
                        index(lane).ok_or_else(|| Error::Llvm(format!("no ABI lane {lane}")))?;
                    if seen_regs.contains(&reg) {
                        continue;
                    }
                    seen_regs.insert(reg);
                    ordered.push(reg);
                    ordered_kinds.push(KIND_I64);
                    ordered_spellings.push(spelling.clone());
                }
            }
            // Append recovered lanes the declaration did not name. On a
            // declared Win64 shared sequence the explicit order already
            // names every position: recovered integer/FP state only
            // aliases those positions (XMMn shadows the k-th slot), so
            // appending it would invent a phantom fifth formal.
            if declared && spec.unknown_call.home != 0 {
                // Nothing to append: every shared position is declared.
            } else {
                for &reg in &argsel {
                    if !seen_regs.contains(&reg) {
                        ordered.push(reg);
                        ordered_kinds.push(KIND_I64);
                        ordered_spellings.push(String::new());
                        seen_regs.insert(reg);
                    }
                }
                if spec.unknown_call.home != 0 {
                    let count = argsel.len().max(fp_count as usize);
                    for position in 0..count as u32 {
                        if seen_fp.contains(&position) {
                            continue;
                        }
                        if abi.fp_args.contains(&position) {
                            ordered.push(fp_index(position)?);
                            ordered_kinds.push(kind(position, &abi.fp_arg_types));
                            ordered_spellings.push(String::new());
                            seen_fp.insert(position);
                        }
                    }
                } else {
                    for lane in 0..fp_count {
                        if seen_fp.contains(&lane) {
                            continue;
                        }
                        if abi.fp_args.contains(&lane) {
                            ordered.push(fp_index(lane)?);
                            ordered_kinds.push(kind(lane, &abi.fp_arg_types));
                            ordered_spellings.push(String::new());
                            seen_fp.insert(lane);
                        }
                    }
                }
            }
            argsel = ordered;
            arg_kinds = ordered_kinds;
            arg_spellings = ordered_spellings;
        } else if spec.unknown_call.home != 0 {
            let count = argsel.len().max(fp_count as usize);
            argsel.clear();
            arg_kinds.clear();
            arg_spellings.clear();
            for (position, &reg) in conv_args.iter().enumerate().take(count) {
                let lane = position as u32;
                if abi.fp_args.contains(&lane) {
                    argsel.push(fp_index(lane)?);
                    arg_kinds.push(kind(lane, &abi.fp_arg_types));
                } else {
                    argsel.push(reg);
                    arg_kinds.push(KIND_I64);
                }
                arg_spellings.push(String::new());
            }
        } else {
            for lane in 0..fp_count {
                argsel.push(fp_index(lane)?);
                arg_kinds.push(kind(lane, &abi.fp_arg_types));
                arg_spellings.push(String::new());
            }
        }
        // Explicit declared lanes lower to their LLVM transports.
        // Integer/pointer transport is bit-exact (inttoptr/ptrtoint), so
        // callers and callees agree on the slot type without changing
        // guest bits; conflicting float lanes were already rejected in
        // `apply_abi_annotations`. Argument sets never consult `*_rets`.
        for (position, &reg) in argsel.iter().enumerate() {
            // FP-lane registers have no `reg_ids` entry; their kind is
            // already fixed above, and their spelling came from the
            // ordered declaration walk.
            let Some(table) = reg_ids
                .iter()
                .position(|&r| index(r).is_some_and(|p| p == reg))
            else {
                continue;
            };
            let lane = reg_ids[table];
            if abi.explicit_bool_args.contains(&lane) {
                arg_kinds[position] = KIND_BOOL;
            } else if abi.explicit_ptr_args.contains(&lane) && arg_kinds[position] == KIND_I64 {
                arg_kinds[position] = KIND_PTR;
            } else if arg_kinds[position] == KIND_I64 {
                match abi.explicit_narrow_args.get(&lane) {
                    Some(8) => arg_kinds[position] = KIND_I8,
                    Some(16) => arg_kinds[position] = KIND_I16,
                    _ => {
                        // Declared 32-bit lanes narrow the register word
                        // bit-exactly (LLP64 `long` keeps i32 transport).
                        let is_declared_32 = arg_spellings[position] == "int32_t"
                            || arg_spellings[position] == "uint32_t";
                        if is_declared_32 {
                            arg_kinds[position] = KIND_I32;
                        }
                    }
                }
            }
        }
        let mut retsel = if cfg.functions[&e].returns {
            if abi.analysis.converged {
                prefix(&abi.returns, &results)
            } else {
                results.clone()
            }
        } else {
            Vec::new()
        };
        let mut ret_kinds = vec![KIND_I64; retsel.len()];
        if cfg.functions[&e].returns {
            for &lane in &abi.fp_returns {
                retsel.push(fp_index(lane)?);
                ret_kinds.push(kind(lane, &abi.fp_ret_types));
            }
            // Result sets never consult `*_args` (AAPCS64 `x0` split).
            for (position, &reg) in retsel.iter().enumerate() {
                let Some(table) = reg_ids
                    .iter()
                    .position(|&r| index(r).is_some_and(|p| p == reg))
                else {
                    continue;
                };
                let lane = reg_ids[table];
                if abi.explicit_bool_rets.contains(&lane) {
                    ret_kinds[position] = KIND_BOOL;
                } else if abi.explicit_ptr_rets.contains(&lane) && ret_kinds[position] == KIND_I64 {
                    ret_kinds[position] = KIND_PTR;
                } else if ret_kinds[position] == KIND_I64 {
                    match abi.explicit_narrow_rets.get(&lane) {
                        Some(8) => ret_kinds[position] = KIND_I8,
                        Some(16) => ret_kinds[position] = KIND_I16,
                        _ => {
                            let is_declared_32 = abi.explicit_return_spelling == "int32_t"
                                || abi.explicit_return_spelling == "uint32_t";
                            if is_declared_32 {
                                ret_kinds[position] = KIND_I32;
                            }
                        }
                    }
                }
            }
        }
        let sret_reg = spec
            .unknown_call
            .sret_slot
            .and_then(|n| {
                info.globals
                    .iter()
                    .position(|g| g.name.as_deref() == Some(n))
            })
            .and_then(|g| index(g as TempId))
            .unwrap_or(sp);
        let mut ret_class = RET_DIRECT;
        let mut sret_param = u32::MAX;
        match abi.ret_class {
            Some(biara_cfg::ReturnClass::Pair) if retsel.len() == 2 => {
                ret_class = RET_PAIR;
            }
            Some(biara_cfg::ReturnClass::Memory) => {
                if let Some(position) = argsel.iter().position(|&r| r == sret_reg) {
                    arg_kinds[position] = KIND_SRET;
                    sret_param = position as u32;
                } else {
                    sret_param = argsel.len() as u32;
                    argsel.push(sret_reg);
                    arg_kinds.push(KIND_SRET);
                    arg_spellings.push(String::new());
                }
                retsel.clear();
                ret_kinds.clear();
                ret_class = RET_MEMORY;
            }
            _ => {}
        }
        // Stack formals: recovered offsets plus declared spills, sorted.
        // Declared stack spellings align positionally with `stack` via the
        // `explicit_order_*` stack entries and `explicit_stack_*` maps.
        let mut stack: Vec<i64> = abi.stack_args.iter().copied().collect();
        stack.sort();
        stack.dedup();
        let mut stack_kinds: Vec<u32> = vec![KIND_I64; stack.len()];
        let mut stack_spellings: Vec<String> = vec![String::new(); stack.len()];
        // Index declared stack formals by offset for spelling lookup.
        let declared_stack: BTreeMap<i64, &str> = abi
            .explicit_order_lanes
            .iter()
            .zip(&abi.explicit_order_stack)
            .zip(&abi.explicit_order_spellings)
            .filter(|((lane, _), _)| **lane == u32::MAX)
            .map(|((_, off), spelling)| (*off, spelling.as_str()))
            .collect();
        for (i, off) in stack.iter().enumerate() {
            if abi.explicit_stack_bool.contains(off) {
                stack_kinds[i] = KIND_BOOL;
            } else if let Some(w) = abi.explicit_stack_narrow.get(off) {
                match w {
                    8 => stack_kinds[i] = KIND_I8,
                    16 => stack_kinds[i] = KIND_I16,
                    32 => stack_kinds[i] = KIND_I32,
                    _ => {}
                }
            }
            if let Some(spelling) = declared_stack.get(off) {
                stack_spellings[i] = (*spelling).to_owned();
            }
        }
        // Full formal spelling vector: register formals then stack formals.
        // Full kind vector likewise: register kinds then stack kinds, so
        // the native side lowers stack formals to their declared scalar
        // types (not always `i64`).
        let mut full_spellings = arg_spellings;
        full_spellings.extend(stack_spellings);
        let mut full_kinds = arg_kinds;
        full_kinds.extend(stack_kinds.iter().copied());
        owned.push(Owned {
            args: argsel,
            stack,
            rets: retsel,
            balanced: abi.analysis.converged && abi.frame.balanced,
            preserved: kept,
            arg_kinds: full_kinds,
            stack_kinds,
            ret_kinds,
            ret_class,
            sret_param,
            arg_spellings: full_spellings,
            ret_spelling: abi.explicit_return_spelling.clone(),
        });
        entries.push((e, abi.frame.size));
    }
    let mut sigs_owned: Vec<crate::abi_form::Sig> = Vec::new();
    for ((e, size), o) in entries.iter().zip(&owned) {
        let f = module
            .get_function(&name(*e))
            .ok_or_else(|| Error::Llvm(format!("{} not lifted", name(*e))))?;
        // Room for pushes the analysis does not count (return addresses),
        // and the entry stack pointer aligned as a call leaves it.
        let below = (size + 32).next_multiple_of(16) + bias;
        let top = o.stack.iter().copied().max().map_or(0, |m| m + 8);
        let above = (top.max(word as i64) as u64 + 16).next_multiple_of(16);
        let _ = &f;
        sigs_owned.push(crate::abi_form::Sig {
            function: name(*e).to_owned(),
            args: o.args.clone(),
            stack_args: o.stack.clone(),
            rets: o.rets.clone(),
            below,
            above,
            entry: *e,
            balanced: o.balanced,
            preserved: o.preserved.clone(),
            arg_kinds: Some(o.arg_kinds.clone()),
            ret_kinds: Some(o.ret_kinds.clone()),
            ret_class: match o.ret_class {
                RET_PAIR => crate::abi_form::RetClass::Pair,
                RET_MEMORY => crate::abi_form::RetClass::Memory,
                _ => crate::abi_form::RetClass::Direct,
            },
            sret_param: (o.sret_param != u32::MAX).then_some(o.sret_param),
        });
    }

    // What every call of the lifted code stands for.
    let pc_kind = cx.get_kind_id(PC_MD);
    let mut import_names: Vec<CString> = Vec::new();
    let stub_names: BTreeMap<String, u64> = stubs.iter().map(|&e| (name(e), e)).collect();
    let mut raw_calls = Vec::new();
    let lifted_names: BTreeSet<String> = cfg
        .functions
        .keys()
        .filter(|e| !stubs.contains(e))
        .map(|&e| name(e))
        .collect();
    let import_id = |n: &str, names: &mut Vec<CString>| {
        let n = n.split('@').next().unwrap_or(n);
        let c = CString::new(n).unwrap();
        match names.iter().position(|x| *x == c) {
            Some(i) => i,
            None => {
                names.push(c);
                names.len() - 1
            }
        }
    };
    for f in module.get_functions() {
        if f.count_basic_blocks() == 0 {
            continue;
        }
        for bb in f.get_basic_blocks() {
            for inst in bb.get_instructions() {
                if inst.get_opcode() != InstructionOpcode::Call {
                    continue;
                }
                let Some(callee) = CallSiteValue::try_from(inst)
                    .ok()
                    .and_then(|c| c.get_called_fn_value())
                else {
                    continue;
                };
                let callee = callee.get_name().to_str().unwrap_or_default().to_owned();
                let raw = inst.ir_id();
                // Analysis-only return boundaries never reach the C: drop them
                // here so role lookup never sees a marker callee.
                if callee == crate::calls::RETURN_MARKER {
                    inst.erase_from_basic_block();
                    continue;
                }
                let owner = f.get_name().to_string_lossy().into_owned();
                if callee == SYSCALL {
                    raw_calls.push((owner, raw, CALL_SYSCALL, None, 0, u32::MAX));
                    continue;
                }
                let stub = stub_names.get(&callee).copied();
                let lifted = lifted_names.contains(&callee);
                if callee != DISPATCH && stub.is_none() && !lifted {
                    continue;
                }
                let pc = inst
                    .get_metadata(pc_kind)
                    .and_then(|m| m.get_node_values()?.first().copied())
                    .and_then(|v| v.into_int_value().get_zero_extended_constant());
                let exit = pc.and_then(|pc| {
                    let (_, b) = cfg.blocks.range(..=pc).next_back()?;
                    b.exits.iter().map(|x| x.kind).find(|k| {
                        matches!(
                            k,
                            ExitKind::Call { .. }
                                | ExitKind::IndirectCall { .. }
                                | ExitKind::Jump(_)
                                | ExitKind::IndirectJump { .. }
                        )
                    })
                });
                let (target, slot, ret) = match exit {
                    Some(ExitKind::Call { target, ret }) => (Some(target), None, ret),
                    Some(ExitKind::IndirectCall { ret, slot }) => (None, slot, ret),
                    Some(ExitKind::Jump(t)) => (Some(t), None, 0),
                    Some(ExitKind::IndirectJump { slot, .. }) => (None, slot, 0),
                    _ => (None, None, 0),
                };
                let import = stub
                    .and_then(|s| cfg.stub_import(s))
                    .or_else(|| target.and_then(|t| cfg.stub_import(t)))
                    .or_else(|| slot.and_then(|s| cfg.imports.get(&s).map(String::as_str)));
                let (kind, import) = match (lifted, import) {
                    (true, _) => (CALL_DIRECT, None),
                    (false, Some(i)) => (CALL_IMPORT, Some(import_id(i, &mut import_names))),
                    (false, None) => (CALL_INDIRECT, None),
                };
                // Imports of known fixed arity use exactly that many
                // arguments (extra live registers are not arguments).
                // Variadic imports (printf, open, ...) keep inference.
                let arity = match (kind, import) {
                    (CALL_IMPORT, Some(i)) => {
                        fixed_arity(&import_names[i].to_string_lossy()).map_or(u32::MAX, |n| n)
                    }
                    _ => u32::MAX,
                };
                raw_calls.push((owner, raw, kind, import, ret, arity));
            }
        }
    }
    // Call sites as owned values; the containing function is filled in per
    // function below (the raw list is module-wide, built during lowering).
    let calls_owned: Vec<crate::abi_form::Call> = raw_calls
        .iter()
        .map(|(function, inst, kind, import, ret, arity)| crate::abi_form::Call {
            function: function.clone(),
            inst: *inst,
            kind: match *kind {
                CALL_IMPORT => crate::abi_form::CallKind::Import,
                CALL_INDIRECT => crate::abi_form::CallKind::Indirect,
                CALL_SYSCALL => crate::abi_form::CallKind::Syscall,
                _ => crate::abi_form::CallKind::Direct,
            },
            import: import.map(|i| import_names[i].to_string_lossy().into_owned()),
            arity: (*arity != u32::MAX).then_some(*arity),
            ret: *ret,
        })
        .collect();

    // Helpers, as the lowering treats them. Where the spec lists every
    // helper that accesses the convention's registers through env, only
    // those registers (and the other globals: flags, pc, segment bases)
    // travel through it.
    let others: Vec<u32> = (0..reg_ids.len() as u32)
        .filter(|&r| {
            let n = info.globals[reg_ids[r as usize] as usize].name.as_deref();
            !n.is_some_and(|n| spec.registers.contains(&n))
        })
        .collect();
    let listed: BTreeMap<&str, (Vec<u32>, Vec<u32>)> = spec
        .helper_regs
        .iter()
        .map(|&(name, reads, writes)| {
            let ids = |set: biara_cfg::RegSet| -> Result<Vec<u32>, Error> {
                let (biara_cfg::RegSet::Named(ns) | biara_cfg::RegSet::Fields { names: ns, .. }) =
                    set;
                let mut v = all(ns)?;
                v.extend(&others);
                Ok(v)
            };
            Ok((name, (ids(reads)?, ids(writes)?)))
        })
        .collect::<Result<_, Error>>()?;
    let none = (others.clone(), others.clone());
    let helper_symbols: Vec<String> = cfg.helpers().map(|h| h.symbol()).collect();
    let effects = crate::helper_effects::effects(info, helper_symbols.iter().map(String::as_str))?;
    // Non-register globals narrowed to what the helper's bitcode touches.
    let narrowed = |listed: &(Vec<u32>, Vec<u32>), access: &crate::helper_effects::Access| {
        let keep = |r: &u32, bits: &[bool]| {
            !others.contains(r) || bits.get(reg_ids[*r as usize] as usize).is_none_or(|&b| b)
        };
        (
            listed
                .0
                .iter()
                .copied()
                .filter(|r| keep(r, &access.reads))
                .collect::<Vec<u32>>(),
            listed
                .1
                .iter()
                .copied()
                .filter(|r| keep(r, &access.writes))
                .collect::<Vec<u32>>(),
        )
    };
    let mut env_only: Vec<Option<(Vec<u32>, Vec<u32>)>> = Vec::new();
    let mut helper_syms: Vec<CString> = Vec::new();
    let mut roles = Vec::new();
    for h in cfg.helpers() {
        let reads = h.flags & call_flags::NO_READ_GLOBALS == 0;
        let writes = reads
            && h.flags & call_flags::NO_WRITE_GLOBALS == 0
            && !h.no_return()
            && !h.preserves_globals();
        let regs = listed
            .get(h.name.as_str())
            .or(spec.helper_regs_complete.then_some(&none));
        env_only.push(
            regs.zip(effects.get(&h.symbol()))
                .map(|(r, a)| narrowed(r, a)),
        );
        helper_syms.push(CString::new(h.symbol()).unwrap());
        let pure = h.flags & call_flags::NO_SIDE_EFFECTS != 0;
        roles.push((
            if reads { HELPER_READS } else { 0 }
                | if writes { HELPER_WRITES } else { 0 }
                | if pure { HELPER_PURE } else { 0 },
            regs,
        ));
    }
    let helpers_owned: Vec<crate::abi_form::HelperRole> = helper_syms
        .iter()
        .zip(&roles)
        .zip(&env_only)
        .map(|((s, &(mode, regs)), env)| crate::abi_form::HelperRole {
            symbol: s.to_string_lossy().into_owned(),
            reads: mode & HELPER_READS != 0,
            writes: mode & HELPER_WRITES != 0,
            pure_: mode & HELPER_PURE != 0,
            listed: regs.is_some(),
            reads_regs: regs.map_or_else(Vec::new, |r| r.0.clone()),
            writes_regs: regs.map_or_else(Vec::new, |r| r.1.clone()),
            env_reads: env.as_ref().map(|r| r.0.clone()),
            env_writes: env.as_ref().map(|r| r.1.clone()),
        })
        .collect();

    // Owned ABI-form inputs: the register table, signatures, call sites and
    // helper roles are built from the recovered analysis above.
    crate::memory::verify_uses_stage(&module, "abi:in");
    crate::memory::assert_uses(&module, "abi:in");
    let conv_owned = crate::abi_form::Conv {
        sp,
        pc,
        pop,
        args: conv_args.clone(),
        ret: results[0],
        sys_args,
        sys_ret: by_name(spec.syscall.results[0])?,
        env_size: info.env_size as u64,
        margin: MARGIN,
        dispatch,
    };
    let mut drop_owned: Vec<String> = stubs
        .iter()
        .filter(|&&e| module.get_function(&name(e)).is_some())
        .map(|&e| name(e))
        .collect();
    for d in [RUN, DISPATCH, SYSCALL] {
        if module.get_function(d).is_some() {
            drop_owned.push(d.to_owned());
        }
    }
    module.update(|data| {
        crate::abi_form::form(
            &mut data.module,
            &conv_owned,
            &regs_owned,
            &sigs_owned,
            &calls_owned,
            &helpers_owned,
            &drop_owned,
        )?;
        data.reindex();
        Ok::<_, String>(())
    })
    .map_err(|e| Error::Llvm(format!("ABI form: {e}")))?;
    crate::memory::verify_uses_stage(&module, "abi:final");
    crate::memory::assert_uses(&module, "abi:final");
    module
        .verify()
        .map_err(|e| Error::Llvm(format!("ABI form: {e}")))?;
    // Declared C spellings attach AFTER the native ABI form rewrote the
    // functions: per-parameter `biara.c_type` on each ABI-form formal and
    // function `biara.c_return` for the return. String attributes (not
    // metadata: the function-pass pipeline preserves attributes through
    // simplification, and the summary/native renderer read them back).
    // Only actual ABI-form formals carry them: implicit env/CPU state
    // never takes a declared type, and stack slots are formals too.
    // `entries`/`owned` (the pre-ABI-form vectors) align positionally;
    // names resolve through the ABI-form module below.
    {
        use biara_ir_compat::attributes::AttributeLoc;
        for ((entry, _), o) in entries.iter().zip(&owned) {
            let Some(func_name) = name_of(*entry).or_else(|| names.get(entry).cloned()) else {
                continue;
            };
            let Some(func) = module.get_function(&func_name) else {
                continue;
            };
            if func.count_basic_blocks() == 0 {
                continue;
            }
            for (i, spelling) in o.arg_spellings.iter().enumerate() {
                if spelling.is_empty() {
                    continue;
                }
                if i >= func.count_params() as usize {
                    break;
                }
                func.add_attribute(
                    AttributeLoc::Param(i as u32),
                    cx.create_string_attribute(crate::signatures::DECLARED_PARAM_ATTR, spelling),
                );
            }
            if !o.ret_spelling.is_empty() {
                func.add_attribute(
                    AttributeLoc::Function,
                    cx.create_string_attribute(
                        crate::signatures::DECLARED_RETURN_ATTR,
                        &o.ret_spelling,
                    ),
                );
            }
        }
    }
    // Keep known guest addresses on declarations for navigating calls
    // outside the presentation selection.
    let callee_entries: BTreeMap<_, _> = names
        .iter()
        .map(|(&entry, name)| (name.as_str(), entry))
        .collect();
    module.update(|module| {
        for declaration in &mut module.module.decls {
            if let Some(&entry) = callee_entries.get(declaration.name.as_str()) {
                declaration.attrs.callee_addr = Some(entry);
            }
        }
        for function in &mut module.module.functions {
            if function.entry.is_none()
                && function.blocks.is_empty()
                && let Some(&entry) = callee_entries.get(function.name.as_str())
            {
                function.attrs.callee_addr = Some(entry);
            }
        }
    });
    // ABI lowering assigns each guest definition its entry address.
    let os = match cfg.os {
        "linux" => 1,
        "darwin" => 2,
        "windows" => 3,
        _ => 0,
    };
    let entries = module.update(|module| {
        module
            .module
            .functions
            .iter_mut()
            .filter_map(|function| {
                let entry = function.attrs.entry_addr?;
                function.attrs.os = Some(os);
                Some((entry, function.name.clone()))
            })
            .collect()
    });

    // Names in the CPU state: every global in env.
    let cpu: Vec<(i64, u32, String)> = info
        .globals
        .iter()
        .filter(|g| g.kind == TempKind::Global && g.mem_base == Some(env_global))
        .filter_map(|g| Some((g.mem_offset, g.ty.bits() / 8, g.name.clone()?.to_string())))
        .collect();
    let conv_names: Vec<String> = conv_args
        .iter()
        .map(|&r| reg_names[r as usize].to_string_lossy().into_owned())
        .collect();
    let data_syms: Vec<(u64, u64, String)> = data
        .iter()
        .map(|(&addr, (n, size))| (addr, *size, n.clone()))
        .collect();
    // Function addresses name themselves in comments
    // (`__libc_start_main(0x4003e0 /* guest_main */, ...)`).
    let mut fn_entries: Vec<u64> = cfg.functions.keys().copied().collect();
    fn_entries.sort();
    let mut fns = Vec::with_capacity(fn_entries.len());
    for e in fn_entries {
        let mut n = name_of(e).unwrap_or_else(|| format!("sub_{e:x}"));
        if n == "main" && cfg.stub_import(e).is_none() {
            // Printed as `guest_main` (C's own `main` wraps it).
            n = "guest_main".to_owned();
        }
        if n.contains("*/") {
            n = n.replace("*/", "* /");
        }
        fns.push((e, n));
    }
    Ok(PreparedC {
        module,
        summaries: Summaries {
            cpu,
            conv_args: conv_names,
            banner: banner.replace("*/", "* /"),
            data: data_syms,
            fns,
            entries,
            guest_bits: info.guest_bits,
            specialize: info
                .helpers
                .as_ref()
                .filter(|_| !spec.specialized_helpers.is_empty())
                .map(|path| Specialize {
                    bitcode: CString::new(path.as_os_str().as_encoded_bytes()).unwrap(),
                    symbols: spec
                        .specialized_helpers
                        .iter()
                        .map(|(name, _)| CString::new(format!("helper_{name}")).unwrap())
                        .collect(),
                    selectors: spec.specialized_helpers.iter().map(|&(_, i)| i).collect(),
                }),
        },
    })
}

/// Lift every function of `cfg` and put it in ABI form, as C that compiles
/// and runs: an indirect call to an unrecovered target first tries the lifted
/// functions (`biara_call_at`). The returned stage owns its module and compact
/// summaries only; drop `cfg`, `abis`, and the libtcg guard before the
/// expensive `transform`/`render`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_c<'ctx>(
    cx: &'ctx Context,
    machine: &TargetMachine,
    info: &ContextInfo,
    cfg: &Cfg,
    abis: &BTreeMap<u64, FunctionAbi>,
    name_of: &dyn Fn(u64) -> Option<String>,
    banner: &str,
    data: &BTreeMap<u64, (String, u64)>,
) -> Result<PreparedC<'ctx>, Error> {
    prepare_c_with(
        cx, machine, info, cfg, abis, name_of, banner, data, None, true,
    )
}

/// Lower only `selection` (plus directly referenced callees/stubs, as
/// declarations with recovered signatures) before/after the shared ABI
/// lowering. Unknown addresses resolve nowhere and are skipped. This is the
/// form for reading: an indirect call to an unrecovered target is one call
/// through the pointer, without [`prepare_c`]'s dispatch to lifted
/// functions; otherwise a full-CFG selection lowers as [`prepare_c`] does.
#[allow(clippy::too_many_arguments)]
pub fn prepare_c_selected<'ctx>(
    cx: &'ctx Context,
    machine: &TargetMachine,
    info: &ContextInfo,
    cfg: &Cfg,
    abis: &BTreeMap<u64, FunctionAbi>,
    name_of: &dyn Fn(u64) -> Option<String>,
    banner: &str,
    data: &BTreeMap<u64, (String, u64)>,
    selection: &BTreeSet<u64>,
) -> Result<PreparedC<'ctx>, Error> {
    if selection.iter().all(|e| cfg.functions.contains_key(e))
        && selection.len() == cfg.functions.len()
    {
        return prepare_c_with(
            cx, machine, info, cfg, abis, name_of, banner, data, None, false,
        );
    }
    let view = crate::resolution_view(cfg, selection);
    let view_abis: BTreeMap<u64, FunctionAbi> = view
        .functions
        .keys()
        .filter_map(|e| abis.get(e).map(|abi| (*e, abi.clone())))
        .collect();
    let view_data: BTreeMap<u64, (String, u64)> = view
        .functions
        .keys()
        .filter_map(|e| data.get(e).map(|d| (*e, d.clone())))
        .collect();
    // Bodies land only for view functions that have blocks (the selection
    // plus stubs); referenced callees stay declarations for signatures and
    // dispatch. Lifting a body-less function panics on its missing entry,
    // so unknown selection addresses resolve nowhere and are skipped
    // rather than failing the whole job. Callee declarations without
    // recovered ABI entries keep their IR default (raw-word) signature:
    // `prepare_c_with` only assigns recovered signatures to ABI-known
    // entries, and unknown callees/imports already lower through the
    // convention's unknown-call shape at call sites.
    let known: BTreeSet<u64> = view
        .functions
        .iter()
        .filter(|(_, f)| !f.blocks.is_empty())
        .map(|(e, _)| *e)
        .collect();
    prepare_c_with(
        cx,
        machine,
        info,
        &view,
        &view_abis,
        name_of,
        banner,
        &view_data,
        Some(crate::Analysis {
            only: &known,
            target_markers: false,
        }),
        false,
    )
}
impl<'ctx> PreparedC<'ctx> {
    /// Apply annotation names already supported by the renderer: rename
    /// each annotated LLVM function to its unique display name (deduped
    /// exactly as `name_of` was at prepare time) and refresh the `entries`
    /// /`fns` summaries. Explicit signatures need no work here: they
    /// already adjusted the ABI map before lifting. Global and struct
    /// display names apply at the transformed stage (data table and
    /// layout renames), where the renderer consumes them.
    pub fn apply_annotations(&mut self, annotations: &Annotations) -> Result<(), Error> {
        apply_renames(
            &self.module,
            &mut self.summaries.entries,
            &mut self.summaries.fns,
            annotations,
        )
    }

    /// Simplify the ABI form and recover guest strings/prototypes.
    /// `read` only needs constant guest memory; the image may be
    /// released once this returns.
    /// Function-pass concurrency comes from `options`; LLVM state is never
    /// shared between computing threads. Cross-function transformations and
    /// rendering remain serial. Capture options before changing CPU affinity.
    pub fn transform(
        self,
        machine: &TargetMachine,
        read: Reader<'_>,
        options: DecompileOptions,
    ) -> Result<TransformedC<'ctx>, Error> {
        let PreparedC { module, summaries } = self;
        simplify(&module, machine, options, summaries.specialize.as_ref())?;
        // Jump tables: switch on the index rather than on code addresses.
        let reader = |addr: u64, len: usize| -> Option<Vec<u8>> {
            let mut buf = vec![0u8; len];
            read(addr, &mut buf).then_some(buf)
        };
        let mut indexed = 0;
        module.update(|m| {
            for f in &mut m.module.functions {
                if f.blocks.is_empty() {
                    continue;
                }
                indexed += crate::index_switches::index_switches(f, &reader).total();
            }
        });
        if indexed > 0 {
            // A complete table's switch has no default; with two
            // destinations it reads as an `if` (`switch-range-to-icmp`).
            function_passes(
                &module,
                machine,
                c"function(simplifycfg<switch-range-to-icmp>,instcombine<no-verify-fixpoint>,adce,\
                 simplifycfg<switch-range-to-icmp>)",
                options,
            )?;
        }
        module.update(|m| {
            // QEMU value-only condition-code helpers do not access the
            // environment or trap. Require the ABI former's purity evidence
            // as well as the known helper name.
            let discardable: BTreeSet<String> = m
                .module
                .decls
                .iter()
                .map(|d| (&d.name, &d.attrs))
                .chain(m.module.functions.iter().map(|f| (&f.name, &f.attrs)))
                .filter(|(name, attrs)| {
                    matches!(name.as_str(), "helper_cc_compute_c" | "helper_cc_compute_all" | "helper_cc_compute_nz")
                        && attrs.entry_addr.is_none()
                        && attrs.memory.is_some_and(|effect| !effect.argmem_write && !effect.inaccessible_write)
                })
                .map(|(name, _)| name.clone())
                .collect();
            for f in &mut m.module.functions {
                if f.blocks.is_empty() {
                    continue;
                }
                biara_ir::pass::promote_loop_slots(f);
                if discardable.contains("helper_cc_compute_nz") {
                    crate::rewrite::fold_logicq_nonzero(f);
                }
                biara_ir::pass::fold(f);
                biara_ir::pass::prune_constant_edges(f);
                biara_ir::pass::dce_with_unused_calls(f, |name| discardable.contains(name));
            }
        });
        module.verify().map_err(|e| Error::Llvm(e.to_string()))?;
        let (strings, shapes) = guest_strings(&module, read, 96, summaries.guest_bits);
        // Typed import declarations: `const char *` at string positions,
        // `uint64_t` elsewhere, up to the most arguments any call passes.
        let mut shape_names: Vec<&String> = shapes.keys().collect();
        shape_names.sort();
        let mut protos = Vec::with_capacity(shape_names.len());
        for name in shape_names {
            let shape = &shapes[name];
            let mut mask = 0u64;
            for &i in crate::audit::string_args(name) {
                if i < 64 {
                    mask |= 1u64 << i;
                }
            }
            // Fixed parameters cover every call; `, ...` covers the rest.
            protos.push((
                (*name).clone(),
                shape.min_args,
                mask,
                shape.min_args != shape.max_args,
            ));
        }
        Ok(TransformedC {
            layouts: None,
            layout_debug_dirty: false,
            notes: Default::default(),
            module,
            cpu: summaries.cpu,
            conv_args: summaries.conv_args,
            banner: summaries.banner,
            data: summaries.data,
            fns: summaries.fns,
            entries: summaries.entries,
            strings: strings
                .into_iter()
                .map(|(addr, text)| (addr, text.into_string().unwrap_or_default()))
                .collect(),
            protos,
            structs: BTreeMap::new(),
        })
    }
}

/// Callback state for `render`: the Rust sink plus the first error.
struct RenderState<'w> {
    out: &'w mut dyn std::io::Write,
    err: Option<std::io::Error>,
}

unsafe extern "C" fn write_cb(ctx: *mut c_void, p: *const c_char, n: usize) -> i32 {
    let state = unsafe { &mut *(ctx as *mut RenderState) };
    if state.err.is_some() {
        return 1;
    }
    // Never unwind across FFI: catch panics, record them as errors.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        state
            .out
            .write_all(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) })
    }));
    match r {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            state.err = Some(e);
            1
        }
        Err(_) => {
            state.err = Some(std::io::Error::other("C sink panicked"));
            1
        }
    }
}

struct PackageState<'a> {
    consumer: &'a mut dyn FnMut(FunctionPackage) -> std::io::Result<()>,
    notes: &'a crate::notes::Notes,
    err: Option<std::io::Error>,
}
unsafe extern "C" fn package_cb(ctx: *mut c_void, p: *const c_char, n: usize) -> i32 {
    let state = unsafe { &mut *(ctx as *mut PackageState) };
    if state.err.is_some() {
        return 1;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut package: FunctionPackage =
            serde_json::from_slice(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) })
                .map_err(std::io::Error::other)?;
        // Authoritative native table rides on the record (`symbols`):
        // build the lexer's table from it, falling back to the legacy
        // display-text tables only for records predating native emission.
        // Hostile spans (out-of-range/overlapping) surface as consumer
        // errors, never panics: `package_cb` returns nonzero and the
        // error reaches `visit_functions` as `Error::Io`.
        let mut table: Vec<crate::tokens::LexSymbol> = match &package.symbols {
            Some(native) => {
                let mut table = Vec::with_capacity(
                    native.functions.len() + native.globals.len() + native.types.len(),
                );
                for f in &native.functions {
                    table.push(crate::tokens::LexSymbol {
                        text: f.text.clone(),
                        symbol: biara_proto::tokens::SymbolRef::Function { address: f.address },
                    });
                }
                for g in &native.globals {
                    table.push(crate::tokens::LexSymbol {
                        text: g.text.clone(),
                        symbol: biara_proto::tokens::SymbolRef::Global { address: g.address },
                    });
                }
                for t in &native.types {
                    table.push(crate::tokens::LexSymbol {
                        text: t.text.clone(),
                        symbol: biara_proto::tokens::SymbolRef::Type {
                            layout: t.layout,
                            function: package.address,
                        },
                    });
                }
                table
            }
            None => fallback_symbols(&package),
        };
        // The record's own locals and parameters, by the names the renderer emitted.
        table.extend(package.names.iter().map(|n| crate::tokens::LexSymbol {
            text: n.name.clone(),
            symbol: biara_proto::tokens::SymbolRef::Local {
                name: n.name.clone(),
            },
        }));
        package.tokens = crate::tokens::lex(&package.body, &package.signature, &table);
        state
            .notes
            .apply(&mut package, &table)
            .map_err(std::io::Error::other)?;
        (state.consumer)(package)
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            state.err = Some(e);
            1
        }
        Err(_) => {
            state.err = Some(std::io::Error::other("decompilation consumer panicked"));
            1
        }
    }
}

/// Legacy display-text symbol table for records predating native `symbols`
/// emission: sanitized function/global spellings plus layout short names.
/// Cannot distinguish shadowed locals (no authoritative scope); kept only
/// so old records still lex. New records always carry `symbols` and never
/// use this path.
fn fallback_symbols(package: &FunctionPackage) -> Vec<crate::tokens::LexSymbol> {
    let mut symbols = Vec::new();
    for dep in &package.dependencies {
        let (kind, text) = (dep.kind.as_str(), dep.id.as_str());
        let short = text.rsplit(':').next().unwrap_or(text);
        if kind == "function" {
            symbols.push(crate::tokens::LexSymbol {
                text: short.to_owned(),
                symbol: biara_proto::tokens::SymbolRef::Function {
                    address: package.address,
                },
            });
        } else if kind == "global" {
            symbols.push(crate::tokens::LexSymbol {
                text: short.to_owned(),
                symbol: biara_proto::tokens::SymbolRef::Global {
                    address: package.address,
                },
            });
        } else if kind == "type" {
            symbols.push(crate::tokens::LexSymbol {
                text: short.to_owned(),
                symbol: biara_proto::tokens::SymbolRef::Type {
                    layout: 0,
                    function: package.address,
                },
            });
        }
    }
    symbols
}

/// The register a DWARF register number names in the TCG context, for the architectures the
/// lifter supports.
fn debug_register(arch: &str, reg: u16) -> Option<String> {
    match arch {
        "x86_64" => [
            "rax", "rdx", "rcx", "rbx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ]
        .get(reg as usize)
        .map(|s| s.to_string()),
        "aarch64" if reg < 31 => Some(format!("x{reg}")),
        _ => None,
    }
}

impl<'ctx> TransformedC<'ctx> {
    /// Name parameters and stack objects from `image`'s debug information: variables that sit
    /// in a register at function entry take their source name, and whole stack objects take
    /// their name and declared type. Ambiguous bindings keep neutral names.
    pub fn apply_image_debug(&mut self, image: &biara_loader::Image) {
        let names: Vec<_> = image
            .debug_names
            .iter()
            .filter_map(|n| {
                Some(DebugName {
                    function: n.function,
                    register: debug_register(image.arch, n.register)?,
                    name: n.name.clone(),
                })
            })
            .collect();
        self.apply_debug_names(&names);
        let objects: Vec<_> = image
            .stack_objects
            .iter()
            .map(|o| DebugObject {
                function: o.function,
                start: o.range.start,
                end: o.range.end,
                offset: o.offset,
                size: o.size,
                name: o.name.clone(),
                type_name: o.type_name.clone(),
            })
            .collect();
        self.apply_debug_objects(&objects);
    }

    fn ensure_layouts(&mut self) -> Result<(), Error> {
        if self.layouts.is_none() {
            self.layouts = Some(crate::layouts::Handle::build(
                &self.module,
                &self.cpu,
                MARGIN,
            )?);
        }
        if self.layout_debug_dirty {
            // Split the borrows: `bind_structs` only reads `self.structs`
            // (plus module/facts), so copy the struct declarations out
            // before taking the mutable layouts handle.
            let structs = self.structs.clone();
            let layouts = self.layouts.as_mut().unwrap();
            layouts.apply_debug(&self.module)?;
            Self::bind_structs_inner(&self.module, &structs, layouts)?;
        }
        self.layout_debug_dirty = false;
        Ok(())
    }

    /// Bind explicit `struct name *` lanes to their declared layouts.
    /// Each binding names one layout class reached through a bound lane;
    /// unrelated classes with matching shapes never change. Asserted
    /// field types and provenance flow through the re-exported facts.
    fn bind_structs(&self, layouts: &mut crate::layouts::Handle) -> Result<(), Error> {
        Self::bind_structs_inner(&self.module, &self.structs, layouts)
    }

    fn bind_structs_inner(
        module: &biara_ir_compat::module::Module<'_>,
        structs: &std::collections::BTreeMap<String, biara_proto::annotations::StructAnnotation>,
        layouts: &mut crate::layouts::Handle,
    ) -> Result<(), Error> {
        if structs.is_empty() {
            return Ok(());
        }
        let facts = layouts.facts()?;
        let signatures = crate::signatures::summarize(module, &facts)?;
        // Declared struct lanes name their layout through the per-formal
        // `biara.c_type` spelling (`struct Name *`), not through map
        // iteration order: only lanes whose declared spelling names the
        // struct bind that struct's layout. Unrelated layouts with
        // matching shapes never change.
        let mut referenced: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut wanted: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
        for sig in &signatures {
            for (index, spelling) in sig.declared_params.iter().enumerate() {
                let Some(struct_name) = spelling
                    .strip_prefix("struct ")
                    .and_then(|s| s.strip_suffix(" *"))
                    .filter(|s| !s.is_empty() && !s.contains([' ', '*']))
                else {
                    continue;
                };
                if sig
                    .params
                    .get(index)
                    .is_some_and(|t| matches!(t, crate::signatures::AbiTy::Ptr { .. }))
                    && let Some(bound) = facts
                        .args
                        .iter()
                        .find(|a| a.function == sig.function && a.arg == index as u32)
                        .and_then(|a| a.layout)
                {
                    referenced.insert(bound);
                    wanted.insert(bound, struct_name.to_owned());
                }
            }
        }
        let mut binds: Vec<(String, biara_proto::annotations::StructAnnotation)> = Vec::new();
        for (name, decl) in structs {
            // Only bind structs a declared lane actually names; a struct
            // whose layout no named lane reaches leaves output unchanged.
            if !wanted.values().any(|w| w == name) {
                continue;
            }
            let mut used = false;
            for id in &referenced {
                if wanted.get(id).is_some_and(|w| w != name) {
                    continue;
                }
                let Some(layout) = facts.layouts.iter().find(|l| l.id == *id) else {
                    continue;
                };
                let covers = layout.fields.iter().all(|f| {
                    decl.fields
                        .iter()
                        .any(|d| d.offset == f.off && d.bytes == f.bytes)
                });
                if covers && !layout.fields.is_empty() {
                    used = true;
                    break;
                }
            }
            if used {
                binds.push((name.clone(), decl.clone()));
            }
        }
        layouts.bind_by_name(&binds, &referenced)
    }

    /// Reusable observed layout evidence. Sizes describe accessed bytes, not
    /// declared object extents; conflicts and bounded-analysis status remain
    /// explicit. The renderer consumes this same cached analysis.
    pub fn layout_facts(&mut self) -> Result<crate::layouts::LayoutFacts, Error> {
        self.ensure_layouts()?;
        self.layouts.as_ref().unwrap().facts()
    }

    /// Layout evidence and the ABI types of the transformed functions.
    pub fn type_facts(&mut self) -> Result<TypeFacts, Error> {
        let layouts = self.layout_facts()?;
        let signatures = crate::signatures::summarize(&self.module, &layouts)?;
        Ok(TypeFacts {
            layouts,
            signatures,
        })
    }
    /// Visit independent guest-function records in deterministic presentation
    /// order. One function is buffered; callback errors/panics stop immediately.
    /// The caller owns any sink flushing (unlike `render`, this is not a sink).
    /// Each record also carries a lexical [`biara_proto::tokens::Token`]
    /// stream over its body plus the authoritative native `symbols` table
    /// the lexer resolved against: byte offsets plus optional semantic
    /// symbol references (functions/globals by address, types by layout id
    /// scoped to the referencing function record). Identity derives from
    /// real LLVM/native entities at emission, never lexical guesses:
    /// declarations, plain global loads, address uses, calls/function
    /// values, casts and type uses all attribute; the record's locals and
    /// parameters attribute as `Local` by emitted name; member-field sides,
    /// keywords, numbers, comments and string contents never do. Locals
    /// were suffixed against the table at emission, so a rename
    /// substitution touches only genuine symbols. Local renames and
    /// comments from [`TransformedC::apply_annotations`] are already
    /// applied to the records passed to `consumer`.
    pub fn visit_functions(
        mut self,
        consumer: &mut dyn FnMut(FunctionPackage) -> std::io::Result<()>,
    ) -> Result<CStats, Error> {
        // Ensure layouts (renames already applied) so the native table the
        // renderer emits carries final spellings; tokens resolve in
        // `package_cb` against each record's own `symbols` table.
        self.layout_facts()?;
        let notes = std::mem::take(&mut self.notes);
        let mut state = PackageState {
            consumer,
            notes: &notes,
            err: None,
        };
        let result = self.emit(
            1,
            package_cb,
            &mut state as *mut PackageState as *mut c_void,
        );
        if let Some(e) = state.err {
            return Err(Error::Io(e));
        }
        result
    }

    /// Apply annotation display names: function renames (same contract as
    /// [`PreparedC::apply_annotations`]), global renames over the data
    /// table, struct display renames over the cached layout analysis, and
    /// local renames and address comments over each rendered record (see
    /// [`TransformedC::visit_functions`]; a missing local or a name its body
    /// already uses fails the visit). Layout ids, sizes, offsets and
    /// bindings never move; struct
    /// declarations that cover no recovered layout leave output unchanged.
    pub fn apply_annotations(&mut self, annotations: &Annotations) -> Result<(), Error> {
        self.layout_debug_dirty = self.layout_debug_dirty
            || !annotations.functions.is_empty()
            || !annotations.structs.is_empty();
        apply_renames(&self.module, &mut self.entries, &mut self.fns, annotations)?;
        apply_global_renames(&mut self.data, annotations)?;
        self.structs = annotations.structs.clone();
        self.notes = crate::notes::Notes::new(annotations);
        Ok(())
    }

    /// Select analysis bodies only, in the supplied root/context order.
    /// Code and call declarations remain intact for faithful C rendering.
    pub fn select_functions(&mut self, entries: &[u64]) {
        let mut order = BTreeMap::new();
        for (index, &entry) in entries.iter().enumerate() {
            order.entry(entry).or_insert(index as u64);
        }
        self.module.update(|module| {
            for function in &mut module.module.functions {
                if let Some(entry) = function.attrs.entry_addr {
                    function.attrs.present = order.get(&entry).copied();
                    function.attrs.omit_from_presentation = function.attrs.present.is_none();
                }
            }
        });
    }

    /// Attach source names for unique entry-register bindings.
    pub fn apply_debug_names(&mut self, names: &[DebugName]) {
        let mut by_entry: BTreeMap<u64, Vec<&DebugName>> = BTreeMap::new();
        for name in names.iter().filter(|name| !name.name.is_empty()) {
            by_entry.entry(name.function).or_default().push(name);
        }
        self.module.update(|module| {
            for function in &mut module.module.functions {
                function.attrs.debug_param_names.clear();
                let Some(names) = function.attrs.entry_addr.and_then(|entry| by_entry.get(&entry))
                else {
                    continue;
                };
                let mut bindings: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                let mut registers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                for name in names {
                    bindings.entry(&name.register).or_default().insert(&name.name);
                    registers.entry(&name.name).or_default().insert(&name.register);
                }
                for (register, names) in bindings {
                    if let Some(&name) = names.first()
                        && names.len() == 1
                        && registers[name].len() == 1
                    {
                        function.attrs.debug_param_names.insert(register.into(), name.into());
                    }
                }
            }
        });
    }

    /// Supply range-specific declared objects. The renderer requires an exact
    /// whole-slot match and source coverage; absent/ambiguous bindings stay neutral.
    pub fn apply_debug_objects(&mut self, objects: &[DebugObject]) {
        self.layout_debug_dirty = true;
        let cx = self.module.get_context();
        let kind = cx.get_kind_id("biara.debug_objects");
        for (&entry, symbol) in &self.entries {
            let nodes: Vec<_> = objects
                .iter()
                .filter(|o| o.function == entry && o.start < o.end && o.size != 0)
                .map(|o| {
                    cx.metadata_node(&[
                        cx.i64_type().const_int(o.start, false).into(),
                        cx.i64_type().const_int(o.end, false).into(),
                        cx.i64_type().const_int(o.offset as u64, true).into(),
                        cx.i64_type().const_int(o.size, false).into(),
                        cx.metadata_string(&o.name).into(),
                        cx.metadata_string(o.type_name.as_deref().unwrap_or(""))
                            .into(),
                    ])
                    .into()
                })
                .collect();
            self.module
                .get_function(symbol)
                .unwrap()
                .as_global_value()
                .set_metadata(cx.metadata_node(&nodes), kind);
        }
    }

    /// Emit the C source to `out`, chunk by chunk. No full C buffer
    /// exists on either side: `biara_emit_c_cached` streams bounded
    /// pieces and stops at the first failed write, which surfaces here.
    /// Flushes the sink on success and returns the placeholder count.
    pub fn render(mut self, out: &mut dyn std::io::Write) -> Result<CStats, Error> {
        let mut state = RenderState { out, err: None };
        let result = self.emit(0, write_cb, &mut state as *mut RenderState as *mut c_void);
        if let Some(error) = state.err {
            return Err(Error::Io(error));
        }
        let stats = result?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.out.flush()))
            .unwrap_or_else(|_| Err(std::io::Error::other("C sink panicked")))?;
        Ok(stats)
    }

    fn emit(&mut self, mode: u32, write: WriteFn, ctx: *mut c_void) -> Result<CStats, Error> {
        self.ensure_layouts()?;
        let cpu: Vec<crate::cgen::CpuField> = self
            .cpu
            .iter()
            .map(|(off, bytes, name)| crate::cgen::CpuField {
                // Env-relative, as `CpuField` documents: `emit_cpu_state` adds
                // `Options::margin` itself. Adding it here as well declared
                // every named field one margin past where the stores land.
                off: *off,
                bytes: *bytes,
                name: name.clone(),
            })
            .collect();
        let data: Vec<crate::cgen::DataSym> = self
            .data
            .iter()
            .map(|(addr, size, name)| crate::cgen::DataSym {
                addr: *addr,
                size: *size,
                name: name.clone(),
            })
            .collect();
        let strings: Vec<crate::cgen::GuestStr> = self
            .strings
            .iter()
            .map(|(addr, text)| crate::cgen::GuestStr {
                addr: *addr,
                text: text.clone(),
            })
            .collect();
        let syms: Vec<crate::cgen::GuestStr> = self
            .fns
            .iter()
            .map(|(addr, name)| crate::cgen::GuestStr {
                addr: *addr,
                text: name.clone(),
            })
            .collect();
        let protos: Vec<crate::cgen::Proto> = self
            .protos
            .iter()
            .map(|(name, nargs, mask, ellipsis)| crate::cgen::Proto {
                name: name.clone(),
                nargs: *nargs,
                strmask: *mask,
                ellipsis: *ellipsis,
            })
            .collect();
        // The renderer consumes the compact owned layout facts.
        let facts = self.layouts.as_ref().unwrap().analysis().layouts();
        let opts = crate::cgen::Options {
            cpu: &cpu,
            conv_args: &self.conv_args,
            margin: MARGIN,
            banner: &self.banner,
            data: &data,
            strings: &strings,
            protos: &protos,
            syms: &syms,
            layouts: &facts,
        };
        // The sink the caller supplied is a C callback; wrap it so `cgen`
        // writes straight into it chunk by chunk.
        struct Sink {
            write: WriteFn,
            ctx: *mut c_void,
            err: Option<std::io::Error>,
        }
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                let ok = unsafe {
                    (self.write)(self.ctx, buf.as_ptr().cast(), buf.len())
                };
                if ok != 0 {
                    let e = std::io::Error::other("C sink failed");
                    self.err = Some(std::io::Error::other("C sink failed"));
                    return Err(e);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut sink = Sink {
            write,
            ctx,
            err: None,
        };
        let ir = self.module.ir();
        let emitted = if mode == 0 {
            crate::cgen::emit(&ir, &opts, &mut sink)
        } else {
            crate::cgen::emit_packages(&ir, &opts, &mut |s: &str| {
                use std::io::Write as _;
                sink.write_all(s.as_bytes())
            })
        };
        if let Some(e) = sink.err {
            return Err(Error::Io(e));
        }
        let unsupported = emitted.map_err(Error::Llvm)?;
        Ok(CStats { unsupported })
    }
}

/// Rename annotated LLVM functions and refresh the `entries`/`fns`
/// summaries. Names dedupe against the unannotated display names exactly as
/// `prepare_c` does (`{name}_{entry:x}` on collision); direct calls
/// reference the renamed `FunctionValue`, so they follow automatically.
/// Explicit signatures need no work here: they already adjusted the ABI
/// map in `apply_abi_annotations` before lifting, so the module below
/// already carries the declared lane types.
fn apply_renames(
    module: &Module<'_>,
    entries: &mut BTreeMap<u64, String>,
    fns: &mut [(u64, String)],
    annotations: &Annotations,
) -> Result<(), Error> {
    annotations
        .validate()
        .map_err(|e| Error::Llvm(e.to_string()))?;
    let new_names: BTreeMap<u64, String> = annotations.functions.iter().try_fold(
        BTreeMap::new(),
        |mut acc: BTreeMap<u64, String>, (&address, function)| {
            if let (Some(name), Some(_)) = (function.name.as_deref(), entries.get(&address)) {
                if name.is_empty() {
                    return Err(Error::Llvm(format!(
                        "empty annotation name for {address:#x}"
                    )));
                }
                acc.insert(address, name.to_owned());
            }
            Ok::<_, Error>(acc)
        },
    )?;
    if new_names.is_empty() {
        return Ok(());
    }
    // Names currently taken by functions we are not renaming.
    let mut taken: BTreeSet<String> = entries
        .iter()
        .filter(|(address, _)| !new_names.contains_key(address))
        .map(|(_, name)| name.clone())
        .collect();
    let mut fresh: BTreeMap<u64, String> = BTreeMap::new();
    for (&address, wanted) in &new_names {
        let mut candidate = wanted.clone();
        if taken.contains(&candidate) {
            candidate = format!("{wanted}_{address:x}");
        }
        // Successive annotations wanting the same name collide too.
        while taken.contains(&candidate) {
            candidate = format!("{candidate}_{address:x}");
        }
        taken.insert(candidate.clone());
        fresh.insert(address, candidate);
    }
    for (&address, name) in &fresh {
        let old = entries.get(&address).cloned().unwrap_or_default();
        if old == *name {
            continue;
        }
        let Some(function) = module.get_function(&old) else {
            continue;
        };
        function.as_global_value().set_name(name);
        entries.insert(address, name.clone());
        if let Some(slot) = fns.iter_mut().find(|(entry, _)| *entry == address) {
            slot.1 = name.clone();
        }
    }
    Ok(())
}

/// Rename annotated copied-data globals and refresh the `data` summary.
/// Names dedupe against unannotated display names; unknown addresses are
/// ignored (they resolve nowhere). The renderer prints `data` names
/// through `ident()`, so sanitization stays in one place.
fn apply_global_renames(
    data: &mut [(u64, u64, String)],
    annotations: &Annotations,
) -> Result<(), Error> {
    if annotations.globals.is_empty() {
        return Ok(());
    }
    annotations
        .validate()
        .map_err(|e| Error::Llvm(e.to_string()))?;
    let mut taken: BTreeSet<String> = data
        .iter()
        .filter(|(address, _, _)| !annotations.globals.contains_key(address))
        .map(|(_, _, name)| name.clone())
        .collect();
    for (address, name) in &annotations.globals {
        let Some(slot) = data.iter_mut().find(|(entry, _, _)| entry == address) else {
            continue;
        };
        if slot.2 == *name {
            taken.insert(name.clone());
            continue;
        }
        let mut candidate = name.clone();
        if taken.contains(&candidate) {
            candidate = format!("{name}_{address:x}");
        }
        while taken.contains(&candidate) {
            candidate = format!("{candidate}_{address:x}");
        }
        taken.insert(candidate.clone());
        slot.2 = candidate;
    }
    Ok(())
}

/// Helper specialization inlined QEMU's helper definitions from bitcode at
/// the calls whose operation argument was constant. Reading and inlining
/// bitcode is LLVM's, so without LLVM there is nothing to inline: the calls
/// stay calls, which is correct code, just less pretty. Reports 0 inlined.
fn specialize_helpers(_module: &Module<'_>, _specialize: &Specialize) -> Result<usize, Error> {
    Ok(0)
}

/// Run `pipeline` over every function with a body.
///
/// LLVM ran these pipelines in isolated parallel units over its own IR; the
/// passes here are `biara_ir`'s, applied in order to each function. Running
/// them serially costs throughput on very large modules but changes nothing
/// about the result, and an unknown pass name is an error rather than a
/// silently shorter pipeline.
fn function_passes(
    module: &Module<'_>,
    _machine: &TargetMachine,
    pipeline: &CStr,
    _options: DecompileOptions,
) -> Result<(), Error> {
    let text = pipeline
        .to_str()
        .map_err(|_| Error::Llvm("pipeline is not UTF-8".into()))?;
    // Reject the name before touching anything, so a typo cannot half-run.
    biara_ir::pass::parse_pipeline(text).map_err(Error::Llvm)?;
    module.update(|m| {
        for f in &mut m.module.functions {
            if f.blocks.is_empty() {
                continue;
            }
            biara_ir::pass::run_pipeline(f, text).expect("validated above");
        }
    });
    Ok(())
}

/// Function-local cleanup of the ABI form: promote registers, fold the
/// frame address arithmetic into the frame allocas (until nothing new
/// folds), inline `specialize` helpers whose operation is now constant,
/// then the usual scalar pipeline; no other inlining.
fn simplify(
    module: &Module<'_>,
    machine: &TargetMachine,
    options: DecompileOptions,
    specialize: Option<&Specialize>,
) -> Result<(), Error> {
    let run = |p: &CStr| function_passes(module, machine, p, options);
    for _ in 0..4 {
        run(c"function(sroa,early-cse<memssa>,instcombine<no-verify-fixpoint>)")?;
        let mut folded = 0;
        module.update(|m| {
            for f in &mut m.module.functions {
                if !f.blocks.is_empty() {
                    folded += crate::rewrite::fold_frames(f);
                }
            }
        });
        if folded == 0 {
            break;
        }
    }
    // x86 condition codes: `helper_cc_compute_nz(x, _, CC_OP_LOGICQ)` is `x`.
    if let Some(specialize) = specialize {
        specialize_helpers(module, specialize)?;
    }
    run(
        c"function(sroa,instcombine<no-verify-fixpoint>,simplifycfg,gvn,dse,adce,\
         instcombine<no-verify-fixpoint>,simplifycfg)",
    )?;
    module
        .run_passes("globaldce", machine, PassBuilderOptions::create())
        .map_err(|e| Error::Llvm(e.to_string()))?;
    // Plain divisions read as `/` and `%`: fold the prelude calls whose
    // high half only extends the low back into `sdiv`/`srem`.
    let mut sugared = 0;
    module.update(|m| {
        for f in &mut m.module.functions {
            if !f.blocks.is_empty() {
                sugared += crate::rewrite::div_sugar(f);
            }
        }
    });
    if sugared > 0 {
        run(c"function(simplifycfg,instcombine<no-verify-fixpoint>,adce)")?;
    }
    // One `return` per arm instead of a `common_ret_op` join: duplicate a
    // return-only block into unconditionally-branching predecessors, then
    // clean up what died.
    let mut duped = 0;
    module.update(|m| {
        for f in &mut m.module.functions {
            if !f.blocks.is_empty() {
                duped += crate::rewrite::dup_returns(f);
            }
        }
    });
    if duped > 0 {
        run(c"function(simplifycfg,adce)")?;
    }
    module.verify().map_err(|e| Error::Llvm(e.to_string()))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use biara_ir::{BinOp, Builder, Constant, Declaration, FuncType, Global, Type};

    fn test_function(name: &str, ret: Type, params: Vec<Type>) -> Builder {
        let mut builder = Builder::new(name, FuncType { ret, params, varargs: false });
        builder.func.ensure_params();
        builder
    }


    #[test]
    fn render_reports_deferred_write_failure() {
        let cx = Context::create();
        let module = cx.create_module("sink");
        let ty = cx.i64_type();
        let function = module.add_function("answer", ty.fn_type(&[], false), None);
        let builder = cx.create_builder();
        builder.position_at_end(cx.append_basic_block(function, "entry"));
        builder
            .build_return(Some(&ty.const_int(42, false)))
            .unwrap();
        let transformed = TransformedC {
            layouts: None,
            layout_debug_dirty: false,
            notes: Default::default(),
            module,
            cpu: Vec::new(),
            conv_args: Vec::new(),
            banner: String::new(),
            data: Vec::new(),
            fns: Vec::new(),
            entries: BTreeMap::new(),
            strings: Vec::new(),
            protos: Vec::new(),
            structs: BTreeMap::new(),
        };
        // This small output fits in BufWriter. The underlying write only
        // fails when render flushes, not during the native callbacks.
        let full = std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/full")
            .unwrap();
        let mut sink = std::io::BufWriter::new(full);
        let Err(Error::Io(error)) = transformed.render(&mut sink) else {
            panic!("render must report the deferred disk-full error");
        };
        assert_eq!(error.raw_os_error(), Some(libc::ENOSPC));
    }

    fn package_module<'ctx>(cx: &'ctx Context) -> TransformedC<'ctx> {
        let module = cx.create_module("packages");
        let ty = cx.i64_type();
        let builder = cx.create_builder();
        let mut entries = BTreeMap::new();
        for (entry, name) in [(0x1000, "first"), (0x2000, "second")] {
            let f = module.add_function(name, ty.fn_type(&[], false), None);
            f.as_global_value().set_metadata(
                cx.metadata_node(&[
                    ty.const_int(entry, false).into(),
                    cx.i32_type().const_int(1, false).into(),
                ]),
                cx.get_kind_id("biara.entry"),
            );
            builder.position_at_end(cx.append_basic_block(f, "entry"));
            builder
                .build_return(Some(&ty.const_int(entry, false)))
                .unwrap();
            entries.insert(entry, name.to_owned());
        }
        TransformedC {
            layouts: None,
            layout_debug_dirty: false,
            notes: Default::default(),
            module,
            cpu: Vec::new(),
            conv_args: Vec::new(),
            banner: String::new(),
            data: Vec::new(),
            fns: Vec::new(),
            entries,
            strings: Vec::new(),
            protos: Vec::new(),
            structs: BTreeMap::new(),
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn generated_c_preserves_scalar_and_vector_bits() {
        let cx = Context::create();
        let mut transformed = package_module(&cx);
        transformed.module = cx.create_module("bit-patterns");
        transformed.module.update(|m| {
            let lanes = Type::Vector(Box::new(Type::Float(32)), 4);
            for (name, ty, width, mask) in [
                ("flip_sign", Type::Float(64), 64, i64::MIN as i128),
                ("flip_vector", lanes.clone(), 128, u64::MAX as i128),
            ] {
                let word = Type::Int(width);
                let mut builder = test_function(name, ty.clone(), vec![ty.clone()]);
                let x = builder.func.params[0];
                let block = builder.add_block("entry");
                let bits = builder.cast(block, &ty, &word, x);
                let mask = builder.const_typed(mask, width);
                let flipped = builder.bin(block, BinOp::Xor, &word, bits, mask);
                let out = builder.cast(block, &word, &ty, flipped);
                builder.ret(block, Some(out));
                m.module.functions.push(builder.func);
            }

            let word = Type::i128();
            let pairs = Type::Vector(Box::new(Type::i64()), 2);
            let mut builder = test_function("vector_word", Type::i64(), vec![lanes.clone()]);
            let x = builder.func.params[0];
            let block = builder.add_block("entry");
            let halves = builder.cast(block, &lanes, &pairs, x);
            let bits = builder.cast(block, &pairs, &word, halves);
            let shift = builder.const_typed(64, 128);
            let high = builder.bin(block, BinOp::Lshr, &word, bits, shift);
            let result = builder.emit(block, biara_ir::Inst::Trunc { from: word, to: Type::i64(), value: high });
            builder.ret(block, Some(result));
            m.module.functions.push(builder.func);
        });
        transformed.entries.clear();
        let mut source = Vec::new();
        transformed.render(&mut source).unwrap();
        source.extend_from_slice(
            br#"
            int main(void) {
                uint64_t values[] = {0, 0x8000000000000000ull, 0x3ff0000000000000ull,
                    0x7ff0000000000000ull, 0x7ff8000012345678ull, 0xfff8000012345678ull};
                for (unsigned i = 0; i < sizeof(values)/sizeof(*values); ++i) {
                    union { uint64_t bits; double value; } in = {.bits = values[i]};
                    union { uint64_t bits; double value; } out = {.value = flip_sign(in.value)};
                    if (out.bits != (in.bits ^ 0x8000000000000000ull)) return 1;
                }
                union { biara_u128 bits; biara_v4f value; } in = {
                    .bits = ((biara_u128)0x800000007fc01234ull << 64) | 0x7fc0567800000000ull};
                union { biara_u128 bits; biara_v4f value; } out = {.value = flip_vector(in.value)};
                if (out.bits != (in.bits ^ 0xffffffffffffffffull)) return 2;
                if (vector_word(in.value) != 0x800000007fc01234ull) return 3;
                return 0;
            }
        "#,
        );
        let dir = std::env::temp_dir().join(format!("biara-bit-patterns-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c = dir.join("generated.c");
        let binary = dir.join("generated");
        std::fs::write(&c, source).unwrap();
        let output = std::process::Command::new(env!("BIARA_CLANG"))
            .args(["-std=gnu17", "-O1", "-Wall", "-Werror"])
            .arg(&c)
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            std::process::Command::new(&binary)
                .status()
                .unwrap()
                .success()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn generated_strings_preserve_bytes_and_escaping_pointer_identity() {
        let cx = Context::create();
        let make = || {
            let mut transformed = package_module(&cx);
            transformed.module = cx.create_module("strings");
            transformed.module.update(|m| {
                for (name, ret, arity) in [
                    ("strcmp", Type::i32(), 2),
                    ("strlen", Type::i64(), 1),
                    ("capture", Type::i64(), 1),
                ] {
                    m.module.decls.push(Declaration {
                        name: name.into(),
                        ty: FuncType { ret, params: vec![Type::i64(); arity], varargs: false },
                        attrs: Default::default(),
                    });
                }
                for (index, (name, callee, addr)) in [
                    ("only", Some("strcmp"), 0x3000),
                    ("shared_a", Some("strcmp"), 0x4000),
                    ("shared_b", Some("strcmp"), 0x4000),
                    ("escape_a", Some("capture"), 0x5000),
                    ("escape_b", Some("capture"), 0x6000),
                    ("raw_length", Some("strlen"), 0x7000),
                    ("raw_address", None, 0x7000),
                ].into_iter().enumerate() {
                    let compares = callee == Some("strcmp");
                    let ret = if compares { Type::i32() } else { Type::i64() };
                    let params = if compares { vec![Type::i64()] } else { vec![] };
                    let mut builder = test_function(name, ret.clone(), params);
                    builder.func.attrs.entry_addr = Some(0x1000 + index as u64);
                    let block = builder.add_block("entry");
                    let address = builder.const_int(addr);
                    let value = if let Some(callee) = callee {
                        let callee = builder.const_func(callee);
                        let mut args = builder.func.params.clone();
                        args.push(address);
                        builder.call(block, callee, args, &ret)
                    } else {
                        address
                    };
                    builder.ret(block, Some(value));
                    m.module.functions.push(builder.func);
                }
            });
            transformed.entries.clear();
            transformed.strings = vec![
                (0x3000, r#"quote\" slash\\\n\0019"#.into()),
                (0x4000, "shared".into()),
                (0x5000, "same bytes".into()),
                (0x6000, "same bytes".into()),
                (0x7000, "raw".into()),
            ];
            transformed.protos = vec![
                ("strcmp".into(), 2, 3, false),
                ("strlen".into(), 1, 1, false),
                ("capture".into(), 1, 1, false),
            ];
            transformed
        };
        let mut complete = Vec::new();
        make().render(&mut complete).unwrap();
        let mut dependencies = BTreeMap::new();
        let mut bodies = String::new();
        make()
            .visit_functions(&mut |package| {
                for dependency in package.dependencies {
                    dependencies.entry(dependency.id).or_insert(dependency.text);
                }
                bodies.push_str(&package.body);
                Ok(())
            })
            .unwrap();
        let packaged = format!(
            "#include <stdint.h>\n{}{}",
            dependencies.into_values().collect::<String>(),
            bodies,
        )
        .into_bytes();
        let harness = br#"
            uint64_t capture(const char *s) { return (uint64_t)s; }
            int main(void) {
                if (only((uint64_t)"quote\" slash\\\n\0019") != 0) return 1;
                if (shared_a((uint64_t)"shared") != 0 ||
                    shared_b((uint64_t)"shared") != 0) return 2;
                // Equal text at distinct escaping addresses is not one object.
                if (escape_a() == escape_b()) return 3;
                if (raw_length() != 3 || raw_address() != 0x7000) return 4;
                return 0;
            }
        "#;
        let dir = std::env::temp_dir().join(format!("biara-strings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (mode, mut source) in [("complete", complete), ("packaged", packaged)] {
            source.extend_from_slice(harness);
            let c = dir.join(format!("{mode}.c"));
            let binary = dir.join(mode);
            std::fs::write(&c, source).unwrap();
            let output = std::process::Command::new(env!("BIARA_CLANG"))
                .args(["-std=gnu17", "-O1", "-fno-builtin", "-Wall", "-Werror"])
                .arg(&c)
                .arg("-o")
                .arg(&binary)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                std::process::Command::new(&binary)
                    .status()
                    .unwrap()
                    .success(),
                "{mode}"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn package_consumer_error_stops_before_later_functions() {
        let cx = Context::create();
        let mut visits = Vec::new();
        let error = package_module(&cx)
            .visit_functions(&mut |package| {
                visits.push((package.address, package.metrics.casts));
                Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
            })
            .err()
            .unwrap();
        assert!(matches!(error,Error::Io(e) if e.kind()==std::io::ErrorKind::PermissionDenied));
        // A `(void)` parameter list is not an expression cast.
        assert_eq!(visits, vec![(0x1000, 0)]);
    }

    #[test]
    fn package_consumer_panic_does_not_cross_native_boundary() {
        let cx = Context::create();
        let mut visits = 0;
        let result = package_module(&cx).visit_functions(&mut |_| {
            visits += 1;
            panic!("consumer failed");
        });
        assert!(matches!(result, Err(Error::Io(_))));
        assert_eq!(visits, 1);
    }

    #[test]
    fn failed_function_round_can_be_followed_by_a_successful_round() {
        let cx = Context::create();
        let transformed = package_module(&cx);
        let machine = crate::analysis_machine().unwrap();
        let options = DecompileOptions::with_workers(std::num::NonZeroUsize::new(2).unwrap());
        let error = function_passes(
            &transformed.module,
            &machine,
            c"function(biara.invalid.pass)",
            options,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Llvm(_)));
        function_passes(
            &transformed.module,
            &machine,
            c"function(instcombine<no-verify-fixpoint>,simplifycfg)",
            options,
        )
        .unwrap();
        // Execution proof through the interpreter: both functions still
        // compute their constant after the failed round and the retry.
        let ir = transformed.module.ir();
        let mut interp = crate::interp::Interp::new(&ir, (0, 0x10000));
        for (name, expected) in [("first", 0x1000u128), ("second", 0x2000)] {
            assert_eq!(interp.call(name, &[]).unwrap(), expected, "{name}");
        }
    }

    #[test]
    fn failed_verification_preserves_bodies_before_retry() {
        let cx = Context::create();
        let transformed = package_module(&cx);
        let machine = crate::analysis_machine().unwrap();
        let options = DecompileOptions::with_workers(std::num::NonZeroUsize::new(2).unwrap());
        let invalid =
            transformed
                .module
                .add_function("invalid", cx.i64_type().fn_type(&[], false), None);
        let block = cx.append_basic_block(invalid, "entry");
        let builder = cx.create_builder();
        builder.position_at_end(block);
        // Reject invalid native IR before any pass mutates the module.
        builder
            .build_return(Some(&cx.i32_type().const_int(42, false)))
            .unwrap();
        let error = transformed.module.verify().unwrap_err();
        assert!(error.contains("invalid: ret"), "{error}");
        invalid
            .get_first_basic_block()
            .unwrap()
            .get_terminator()
            .unwrap()
            .erase_from_basic_block();
        builder.position_at_end(invalid.get_first_basic_block().unwrap());
        builder
            .build_return(Some(&cx.i64_type().const_int(42, false)))
            .unwrap();
        function_passes(
            &transformed.module,
            &machine,
            c"function(instcombine<no-verify-fixpoint>,simplifycfg)",
            options,
        )
        .unwrap();
        // After repairing the body, every function (including the repaired
        // one) still computes its value.
        let ir = transformed.module.ir();
        let mut interp = crate::interp::Interp::new(&ir, (0, 0x10000));
        for (name, expected) in [("first", 0x1000u128), ("second", 0x2000), ("invalid", 42)] {
            assert_eq!(interp.call(name, &[]).unwrap(), expected, "{name}");
        }
    }
    #[test]
    fn tokens_attribute_authoritative_hits_not_locals_or_literals() {
        use crate::tokens::{LexSymbol, c_ident, lex};
        use biara_proto::tokens::{SymbolRef, substitute};
        // The renderer uniquifies locals against the table at emission,
        // so the local below is `helper_1`, not `helper`: every `helper`
        // hit is a genuine symbol (declaration, address use, call,
        // plain value use all attribute). Comments and string literals
        // never do, even when their text matches.
        let body = "\nuint64_t my_caller(uint64_t arg0)\n{\n    uint64_t helper_1 = arg0 + 1;\n    /* call helper(1) for help */\n    uint64_t v0 = helper(\"helper\");\n    return helper(v0) + helper_1;\n}\n";
        let symbols = vec![LexSymbol {
            text: c_ident("helper"),
            symbol: SymbolRef::Function { address: 0x2000 },
        }];
        let tokens = lex(body, "uint64_t my_caller(uint64_t arg0)", &symbols);
        let refs: Vec<_> = tokens.iter().filter(|t| t.symbol.is_some()).collect();
        assert_eq!(refs.len(), 2, "both code hits attribute: {tokens:?}");
        for r in &refs {
            assert_eq!(&body[r.start as usize..r.end as usize], "helper");
            assert_eq!(r.symbol, Some(SymbolRef::Function { address: 0x2000 }));
        }
        let renames = BTreeMap::from([(
            SymbolRef::Function { address: 0x2000 },
            "renamed".to_owned(),
        )]);
        let renamed = substitute(body, &tokens, &renames).unwrap();
        assert!(
            renamed.contains("return renamed(v0) + helper_1;"),
            "{renamed}"
        );
        assert!(
            renamed.contains("uint64_t helper_1 = arg0 + 1;"),
            "{renamed}"
        );
        assert!(
            renamed.contains("/* call helper(1) for help */"),
            "{renamed}"
        );
        // Hostile token streams are errors, never panics.
        let mut shifted = tokens.clone();
        let hit = shifted.iter_mut().find(|t| t.symbol.is_some()).unwrap();
        hit.start += 1;
        assert!(substitute(body, &shifted, &renames).is_err());
        let mut overlap = tokens.clone();
        let first = overlap.iter().find(|t| t.symbol.is_some()).unwrap().clone();
        overlap.push(first);
        assert!(substitute(body, &overlap, &renames).is_err());
    }
    #[test]
    fn tokens_attribute_globals_and_types_with_scope() {
        use crate::tokens::{LexSymbol, c_ident, lex};
        use biara_proto::tokens::SymbolRef;
        let body = "\nuint64_t my_fn(uint64_t x)\n{\n    struct s1 a = my_global + my_fn(1);\n    struct s1 *b = &my_global;\n    my_global = x;\n    return (uint64_t)b;\n}\n";
        let symbols = vec![
            LexSymbol {
                text: c_ident("my_global"),
                symbol: SymbolRef::Global { address: 0x5000 },
            },
            LexSymbol {
                text: "s1".into(),
                symbol: SymbolRef::Type {
                    layout: 3,
                    function: 0x4000,
                },
            },
            LexSymbol {
                text: c_ident("my_fn"),
                symbol: SymbolRef::Function { address: 0x4000 },
            },
        ];
        let tokens = lex(body, "struct s1 *my_fn(uint64_t x)", &symbols);
        // Plain loads (`my_global` as a value), address uses (`&`), and
        // stores all attribute: no plain-value shortcut.
        let globals: Vec<_> = tokens
            .iter()
            .filter(|t| matches!(t.symbol, Some(SymbolRef::Global { .. })))
            .collect();
        assert!(globals.len() >= 3, "{tokens:?}");
        assert!(
            globals
                .iter()
                .all(|t| &body[t.start as usize..t.end as usize] == "my_global")
        );
        // Type hits carry the referencing function scope explicitly.
        let types: Vec<_> = tokens
            .iter()
            .filter(|t| matches!(t.symbol, Some(SymbolRef::Type { .. })))
            .collect();
        assert_eq!(types.len(), 2, "{tokens:?}");
    }

    #[test]
    fn tokens_never_attribute_members_comments_or_strings() {
        use crate::tokens::{LexSymbol, c_ident, lex};
        use biara_proto::tokens::SymbolRef;
        // `count` is a member field (after `.`/`->`), never a global,
        // even though a global spells the same. Comments and strings
        // never attribute either.
        let body = "\nuint64_t my_fn(uint64_t x)\n{\n    uint64_t v = p.count + q->count;\n    /* count my_global */\n    return v + \"count\"[0];\n}\n";
        let symbols = vec![
            LexSymbol {
                text: "count".into(),
                symbol: SymbolRef::Global { address: 0x6000 },
            },
            LexSymbol {
                text: c_ident("my_global"),
                symbol: SymbolRef::Global { address: 0x5000 },
            },
            LexSymbol {
                text: c_ident("my_fn"),
                symbol: SymbolRef::Function { address: 0x4000 },
            },
        ];
        let tokens = lex(body, "uint64_t my_fn(uint64_t x)", &symbols);
        for t in &tokens {
            let text = &body[t.start as usize..t.end as usize];
            if text == "count" && t.symbol.is_some() {
                // Only non-member positions may attribute; member sides
                // must not.
                let idx = tokens.iter().position(|u| u.start == t.start).unwrap();
                let prev = tokens[..idx].iter().rfind(|u| {
                    u.kind != biara_proto::tokens::TokenKind::Whitespace
                        && u.kind != biara_proto::tokens::TokenKind::Comment
                });
                let prev_text = prev
                    .map(|u| &body[u.start as usize..u.end as usize])
                    .unwrap_or("");
                assert!(
                    prev_text != "." && prev_text != "->",
                    "member side attributed: {tokens:?}"
                );
            }
        }
        // The comment and string literal mentions stay unattributed: only
        // code identifiers can carry symbols, and these are masked.
        let code_refs: Vec<_> = tokens.iter().filter(|t| t.symbol.is_some()).collect();
        assert!(code_refs.iter().all(|t| {
            let idx = tokens.iter().position(|u| u.start == t.start).unwrap();
            tokens[idx].kind == biara_proto::tokens::TokenKind::Identifier
        }));
    }

    #[test]
    fn substitute_keys_by_symbol_not_address() {
        use biara_proto::tokens::{SymbolRef, Token, substitute};
        // A function address and a global image address that are
        // numerically equal are distinct rename keys: no raw-u64
        // collision.
        let body = "aa bb";
        let tokens = vec![
            Token {
                start: 0,
                end: 2,
                kind: biara_proto::tokens::TokenKind::Identifier,
                symbol: Some(SymbolRef::Function { address: 42 }),
            },
            Token {
                start: 2,
                end: 3,
                kind: biara_proto::tokens::TokenKind::Whitespace,
                symbol: None,
            },
            Token {
                start: 3,
                end: 5,
                kind: biara_proto::tokens::TokenKind::Identifier,
                symbol: Some(SymbolRef::Global { address: 42 }),
            },
        ];
        let renames = BTreeMap::from([(SymbolRef::Function { address: 42 }, "ff".to_owned())]);
        assert_eq!(substitute(body, &tokens, &renames).unwrap(), "ff bb");
        let renames = BTreeMap::from([(SymbolRef::Global { address: 42 }, "gg".to_owned())]);
        assert_eq!(substitute(body, &tokens, &renames).unwrap(), "aa gg");
    }
    #[test]
    fn grouped_round_preserves_private_calls_and_shared_global_state() {
        let cx = Context::create();
        let module = cx.create_module("shared-state");
        module.update(|m| {
            let word = Type::i64();
            for (name, value) in [("factor", 7), ("state", 11)] {
                m.module.globals.push(Global {
                    name: name.into(),
                    ty: word.clone(),
                    init: Some(Constant::int(value, 64)),
                    internal: true,
                });
            }
            for (name, callee, global) in [
                ("first", Some("leaf"), Some("factor")),
                ("second", Some("leaf"), Some("state")),
                ("leaf", Some("leaf2"), None),
                ("leaf2", None, Some("factor")),
            ] {
                let mut builder = test_function(name, word.clone(), vec![word.clone()]);
                let x = builder.func.params[0];
                let block = builder.add_block("entry");
                let value = if let Some(callee) = callee {
                    let callee = builder.const_func(callee);
                    builder.call(block, callee, vec![x], &word)
                } else {
                    let factor = builder.const_int(3);
                    builder.bin(block, BinOp::Mul, &word, x, factor)
                };
                let result = if let Some(global) = global {
                    let address = builder.func.add_const(Constant::GlobalPtr(global.into()));
                    let amount = builder.load(block, &word, address);
                    builder.bin(block, BinOp::Add, &word, value, amount)
                } else {
                    value
                };
                builder.ret(block, Some(result));
                m.module.functions.push(builder.func);
            }
            let mut builder = test_function("set_state", Type::Void, vec![word.clone()]);
            let block = builder.add_block("entry");
            let x = builder.func.params[0];
            let address = builder.func.add_const(Constant::GlobalPtr("state".into()));
            builder.store(block, &word, x, address);
            builder.ret(block, None);
            m.module.functions.push(builder.func);
        });
        let machine = crate::native_machine().unwrap();
        function_passes(
            &module,
            &machine,
            c"function(instcombine<no-verify-fixpoint>,simplifycfg,gvn)",
            DecompileOptions::with_workers(std::num::NonZeroUsize::new(2).unwrap()),
        )
        .unwrap();
        // The interpreter borrows caller-owned storage for native globals.
        let ir = module.ir();
        let mut globals = [7u64, 11];
        let address = globals.as_mut_ptr() as u64;
        let mut interp = crate::interp::Interp::new(&ir, (0, 0x10000));
        interp.map((address, address + 16));
        interp.bind("factor", address);
        interp.bind("state", address + 8);
        let m = u64::MAX as u128;
        assert_eq!(interp.call("second", &[5]).unwrap(), 33);
        for state in [0u128, 19, m] {
            interp.call("set_state", &[state]).unwrap();
            for x in [0u128, 1, 1 << 63, m] {
                let value = x
                    .wrapping_mul(3)
                    .wrapping_add(7)
                    & u64::MAX as u128;
                assert_eq!(
                    interp.call("first", &[x]).unwrap(),
                    value.wrapping_add(7) & m,
                    "first({x})"
                );
                assert_eq!(
                    interp.call("second", &[x]).unwrap(),
                    value.wrapping_add(state) & m,
                    "second({x})"
                );
            }
        }
    }
}
