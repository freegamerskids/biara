//! Guest memory that alias analysis can see through.
//!
//! Lowering turns every guest address into `inttoptr i64 %addr`. Two things
//! then keep LLVM from forwarding a guest store to a later load:
//!
//! - Guest vs. CPU state: `env` is a `noalias` argument, but an `inttoptr`
//!   pointer may be based on anything that escaped, `env` included, so every
//!   register write-back clobbers every guest load. Guest memory never
//!   overlaps the CPU state, so guest and `env` accesses are put in two
//!   disjoint scopes (`!alias.scope` / `!noalias`, read by ScopedNoAliasAA).
//! - Guest vs. guest: once promotion and instcombine have folded the address
//!   arithmetic, a stack slot is `inttoptr (add %sp.in, -16)`, and BasicAA
//!   does not look through `inttoptr`. Rewriting each
//!   `inttoptr (add %base, C)` as `getelementptr i8, (inttoptr %base), C`
//!   gives slots off the same base a common underlying object and constant
//!   offsets, which BasicAA decomposes: a store to `[sp, #16]` no longer
//!   kills a load from `[sp, #24]`.
//!
//! Together they let GVN forward spills (and jump-table indices kept on the
//! stack at -O0) and DSE drop dead ones. Addresses are unchanged (no
//! `inbounds`); only the representation and the alias facts change.
//!
//! The SSA/canonicalization prefix runs through a reusable native function
//! pass manager. It clears analyses between functions, including while a
//! module is still being built, to avoid retaining whole-module analysis
//! state or repeatedly processing completed functions.

use std::{ffi::c_void, marker::PhantomData, ptr::NonNull};

use biara_ir_compat::{
    AddressSpace,
    basic_block::BasicBlock,
    module::Module,
    passes::PassBuilderOptions,
    targets::TargetMachine,
    values::{
        BasicValue, BasicValueEnum, FunctionValue, InstructionOpcode, InstructionValue, IntValue,
        MetadataValue,
    },
};

use crate::Error;

/// The canonicalization prefix, reused one completed function at a time.
///
/// LLVM ran `function(sroa,early-cse<memssa>,instcombine<no-verify-fixpoint>)`
/// here; `biara_ir::pass::simplify` is the same canonicalisation (allocas to
/// SSA, constant folding, DCE, CFG tidying) applied until it reaches a
/// fixpoint. Nothing is cached between functions, matching the old contract.
pub(crate) struct Trimmer<'m> {
    _machine: PhantomData<&'m TargetMachine>,
}

impl<'m> Trimmer<'m> {
    pub(crate) fn new(_machine: &'m TargetMachine) -> Self {
        Self {
            _machine: PhantomData,
        }
    }

    pub(crate) fn run(&mut self, function: FunctionValue<'_>) {
        let ctx = function.ctx();
        ctx.update(|m| {
            let idx = function.index();
            if let Some(f) = m.module.functions.get_mut(idx) {
                biara_ir::pass::simplify(f);
            }
        });
    }
}

/// Read-only verifier for cross-function value uses, run after every
/// rewriting stage. Debug builds only; enable with `BIARA_VERIFY_IDS=1`.
#[cfg(debug_assertions)]
pub(crate) fn verify_uses_stage(module: &Module<'_>, stage: &str) {
    if std::env::var_os("BIARA_VERIFY_IDS").is_none() {
        return;
    }
    let mut functions = 0usize;
    let mut operands = 0usize;
    let mut bad_functions = 0usize;
    let mut bad_operands = 0usize;
    module.update(|m| {
        for f in &m.module.functions {
            functions += 1;
            operands += biara_ir::use_count(f);
            let issues = biara_ir::use_issues(f);
            if issues.is_empty() {
                continue;
            }
            bad_functions += 1;
            bad_operands += issues.len();
            for issue in issues.iter().take(4) {
                let value_kind = if (issue.value.0 as usize) < f.values.len() {
                    format!("{:?}", f.value(issue.value))
                } else {
                    "outside arena".to_owned()
                };
                let defined = if (issue.value.0 as usize) < f.defined_in.len() {
                    Some(f.defined_in[issue.value.0 as usize])
                } else {
                    None
                };
                let use_inst = issue.inst.and_then(|i| f.inst(i));
                eprintln!(
                    "verify_uses stage={stage} fn={} value={:?} out_of_range={} block={} inst={:?} operand={} kind={} defined_in={:?} use_inst={:?}",
                    f.name, issue.value, issue.out_of_range, issue.block.0, issue.inst, issue.operand, value_kind, defined, use_inst
                );
            }
        }
    });
    eprintln!(
        "verify_uses stage={stage} functions={functions} operands={operands} bad_functions={bad_functions} bad_operands={bad_operands}"
    );
}

#[cfg(not(debug_assertions))]
pub(crate) fn verify_uses_stage(_module: &Module<'_>, _stage: &str) {}

/// Permanent debug-build assertion: after the final rewrite, every operand
/// must name a value defined in its own function. A regression here means the
/// emitted IR is wired across functions and every fact derived from it is
/// suspect.
#[cfg(debug_assertions)]
pub(crate) fn assert_uses(module: &Module<'_>, stage: &str) {
    module.update(|m| {
        for f in &m.module.functions {
            if let Err(e) = biara_ir::verify_uses(f) {
                panic!("{stage}: {e}");
            }
        }
    });
}

#[cfg(not(debug_assertions))]
pub(crate) fn assert_uses(_module: &Module<'_>, _stage: &str) {}

/// Promote registers to SSA values and fold address arithmetic, then rebase
/// guest pointers and scope memory accesses; the first step of every
/// pipeline. (Explicit `instcombine` verifies its fixpoint and aborts the
/// process on large lifted functions; the default pipelines do not.)
pub(crate) fn canonicalize(module: &Module<'_>, machine: &TargetMachine) -> Result<(), Error> {
    trim(module, machine);
    verify_uses_stage(module, "trim");
    rebase_guest_pointers(module)?;
    verify_uses_stage(module, "rebase");
    scope_memory(module);
    verify_uses_stage(module, "scope");
    Ok(())
}

fn trim(module: &Module<'_>, machine: &TargetMachine) {
    let mut trimmer = Trimmer::new(machine);
    for function in module
        .get_functions()
        .filter(|f| f.count_basic_blocks() != 0)
    {
        trimmer.run(function);
    }
}

/// Preserve integer guest address expressions for readonly target evaluation.
pub(crate) fn simplify_targets(module: &Module<'_>, machine: &TargetMachine) -> Result<(), Error> {
    trim(module, machine);
    verify_uses_stage(module, "targets:trim");
    scope_memory(module);
    simplify_local(module, machine)?;
    verify_uses_stage(module, "targets:final");
    Ok(())
}

fn simplify_local(module: &Module<'_>, machine: &TargetMachine) -> Result<(), Error> {
    module
        .run_passes(
            "function(simplifycfg,gvn,instcombine<no-verify-fixpoint>,simplifycfg)",
            machine,
            PassBuilderOptions::create(),
        )
        .map_err(|e| Error::Llvm(e.to_string()))
}

#[derive(Clone, Copy, PartialEq)]
enum Space {
    Guest,
    Env,
}

/// Tag every load and store of a lifted function (`void f(ptr %env)`) as a
/// guest or a CPU-state access: `!alias.scope` its own scope, `!noalias` the
/// other. Accesses whose pointer is neither (helpers' own memory after
/// inlining, phis of pointers) are left alone and alias conservatively.
fn scope_memory(module: &Module<'_>) {
    let cx = module.get_context();
    let domain = cx.metadata_node(&[cx.metadata_string("biara.memory").into()]);
    let scope = |name: &str| {
        let s = cx.metadata_node(&[cx.metadata_string(name).into(), domain.into()]);
        cx.metadata_node(&[s.into()])
    };
    let (guest, env) = (scope("biara.guest"), scope("biara.env"));
    let (scope_kind, noalias_kind) = (cx.get_kind_id("alias.scope"), cx.get_kind_id("noalias"));
    for f in module.get_functions() {
        let Some(env_arg) = lifted_env(f) else {
            continue;
        };
        for bb in f.get_basic_block_iter() {
            for inst in bb.get_instructions() {
                let ptr = match inst.get_opcode() {
                    InstructionOpcode::Load => 0,
                    InstructionOpcode::Store => 1,
                    _ => continue,
                };
                let Some(BasicValueEnum::PointerValue(p)) =
                    inst.get_operand(ptr).and_then(|o| o.value())
                else {
                    continue;
                };
                let (own, other): (MetadataValue<'_>, MetadataValue<'_>) =
                    match space(p.into(), env_arg) {
                        Some(Space::Guest) => (guest, env),
                        Some(Space::Env) => (env, guest),
                        None => continue,
                    };
                inst.set_metadata(own, scope_kind).unwrap();
                inst.set_metadata(other, noalias_kind).unwrap();
            }
        }
    }
}

/// The `env` argument of a lifted function (one pointer parameter, with a
/// body).
fn lifted_env(f: FunctionValue<'_>) -> Option<BasicValueEnum<'_>> {
    (f.count_params() == 1 && f.count_basic_blocks() > 0)
        .then(|| f.get_nth_param(0))
        .flatten()
        .filter(|p| p.is_pointer_value())
}

/// Whether `p` points into guest memory (derived from `inttoptr`) or into
/// the CPU state (derived from `env`), looking through GEPs.
fn space<'ctx>(mut p: BasicValueEnum<'ctx>, env: BasicValueEnum<'ctx>) -> Option<Space> {
    loop {
        if p == env {
            return Some(Space::Env);
        }
        let inst = p.as_instruction_value()?;
        match inst.get_opcode() {
            InstructionOpcode::IntToPtr => return Some(Space::Guest),
            InstructionOpcode::GetElementPtr => p = inst.get_operand(0)?.value()?,
            _ => return None,
        }
    }
}

/// Rewrite `inttoptr (add %base, C)` as `gep i8, (inttoptr %base), C`
/// throughout `module`. One `inttoptr %base` is shared per base and
/// function, placed right after `%base` is defined (or at the function entry
/// for arguments and globals).
pub(crate) fn rebase_guest_pointers(module: &Module<'_>) -> Result<(), Error> {
    let cx = module.get_context();
    let ptr = cx.ptr_type(AddressSpace::default());
    let i8t = cx.i8_type();
    let b = cx.create_builder();
    for f in module.get_functions() {
        let Some(entry) = f.get_first_basic_block() else {
            continue;
        };
        let mut sites = Vec::new();
        for bb in f.get_basic_block_iter() {
            let mut i = bb.get_first_instruction();
            while let Some(inst) = i {
                i = inst.get_next_instruction();
                if inst.get_opcode() == InstructionOpcode::IntToPtr
                    && let Some((base, off)) = base_offset(inst)
                {
                    sites.push((inst, base, off));
                }
            }
        }
        let mut bases: Vec<(IntValue<'_>, biara_ir_compat::values::PointerValue<'_>)> = Vec::new();
        for (inst, base, off) in sites {
            let base_ptr = match bases.iter().find(|(v, _)| *v == base) {
                Some(&(_, p)) => p,
                None => {
                    // Right after the definition; phis stay grouped at the
                    // top of their block, arguments go to the entry.
                    // The base's defining block, when it has one; a value the
                    // IR cannot place is materialised at the entry.
                    let at = match base.as_instruction() {
                        Some(def) if def.get_opcode() == InstructionOpcode::Phi => def
                            .get_parent()
                            .and_then(first_non_phi)
                            .or_else(|| first_non_phi(entry)),
                        Some(def) => def
                            .get_next_instruction()
                            .or_else(|| def.get_parent().and_then(first_non_phi))
                            .or_else(|| first_non_phi(entry)),
                        None => first_non_phi(entry),
                    };
                    b.position_before(&at.expect("a block ends in a terminator"));
                    let p = b.build_int_to_ptr(base, ptr, "")?;
                    bases.push((base, p));
                    p
                }
            };
            b.position_before(&inst);
            let off = cx.i64_type().const_int(off as u64, false);
            let gep = unsafe { b.build_gep(i8t, base_ptr, &[off], "")? };
            let Some(gep) = gep.as_instruction() else {
                continue;
            };
            inst.replace_all_uses_with(&gep);
            inst.erase_from_basic_block();
        }
    }
    Ok(())
}

/// `(%base, C)` when `inst` is `inttoptr (add %base, C)` with a non-constant
/// `%base` of 64 bits.
fn base_offset<'ctx>(inst: InstructionValue<'ctx>) -> Option<(IntValue<'ctx>, i64)> {
    // A store of a pointer stores a pointer; there is no integer to rebase.
    let BasicValueEnum::IntValue(addr) = inst.get_operand(0)?.value()? else {
        return None;
    };
    let add = addr.as_instruction()?;
    if add.get_opcode() != InstructionOpcode::Add || addr.get_type().get_bit_width() != 64 {
        return None;
    }
    let operand = |i| match add.get_operand(i)?.value()? {
        BasicValueEnum::IntValue(v) => Some(v),
        _ => None,
    };
    let (x, c) = (operand(0)?, operand(1)?);
    let off = c.get_sign_extended_constant()?;
    (!x.is_const()).then_some((x, off))
}

fn first_non_phi(bb: BasicBlock<'_>) -> Option<InstructionValue<'_>> {
    bb.get_instructions()
        .find(|i| i.get_opcode() != InstructionOpcode::Phi)
}
