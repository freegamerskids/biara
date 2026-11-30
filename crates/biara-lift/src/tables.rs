//! Indirect-target resolution: announce calls and jumps to
//! `biara.target(pc, site)`, simplify so registers flow as SSA, and bound
//! and enumerate destinations through readonly guest memory. Bounded caller
//! substitution also evaluates integer expressions and established shared-frame
//! loads. Candidate callees and jump targets feed CFG recovery; caller-derived
//! candidates do not establish exhaustiveness, and residual unknowns remain
//! explicit. Expression, context, memory-walk and enumeration limits stop work
//! conservatively and are reported through recovery limitations.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    ffi::{CString, c_char, c_void},
};

use biara_cfg::{Cfg, DispatchKind, ExitKind, LimitReason, Options};
use biara_tcg::Libtcg;
use biara_ir_compat::{
    context::{AsContextRef, Context},
    module::Module,
    targets::TargetMachine,
    values::AsValueRef,
};

use crate::{
    Error,
    calls::{Arg, CallSites, Callee},
};

/// Announces an indirect target: `void biara.target(i64 pc, i64 block)`.
pub(crate) const MARKER: &str = "biara.target";

type Reader<'r> = &'r dyn Fn(u64, &mut [u8]) -> bool;

/// One indirect site's resolved destinations.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct SiteResolution {
    /// Targets the site can reach.
    pub targets: BTreeSet<u64>,
    /// True when every possible target was enumerated.
    pub complete: bool,
    /// True when an enumeration limit stopped the work, so `targets` is a lower
    /// bound. This gates `table_limit_sites` and the block-level limit
    /// attribution, so it keeps that single meaning.
    pub limited: bool,
    /// True when any candidate was abandoned for a limit, even if the site
    /// still resolved exhaustively. Monotone, and separate from `limited` on
    /// purpose: a site whose targets are complete must not be reported as a
    /// resolution failure merely because an alternative was skipped.
    pub skipped: bool,
}

impl Default for SiteResolution {
    fn default() -> Self {
        Self {
            targets: BTreeSet::new(),
            complete: true,
            limited: false,
            skipped: false,
        }
    }
}

/// Resolve marked targets through readonly guest memory. Each site's result
/// combines all lifted contexts; failed reads leave a residual unknown.
pub(crate) fn find(
    module: &Module<'_>,
    machine: &TargetMachine,
    read: Reader,
    max_entries: u64,
    frame: Option<&crate::ranges::FrameFacts>,
) -> Result<BTreeMap<u64, SiteResolution>, Error> {
    crate::memory::simplify_targets(module, machine)?;
    let mut out: BTreeMap<u64, SiteResolution> = BTreeMap::new();
    let reader = |addr: u64, len: usize| -> Option<Vec<u8>> {
        let mut buf = vec![0u8; len];
        read(addr, &mut buf).then_some(buf)
    };
    let mut each = Vec::new();
    module.update(|m| {
        for f in &m.module.functions {
            if f.blocks.is_empty() {
                continue;
            }
            each.push((f.name.clone(), f.clone()));
        }
    });
    for (_, f) in each {
        for (site, res) in crate::indirect::indirect_targets_with(&f, &reader, max_entries, frame) {
            let entry = out.entry(site).or_default();
            entry.targets.extend(res.targets);
            entry.complete &= res.complete;
            entry.limited |= res.limited;
            entry.skipped |= res.skipped;
        }
    }
    Ok(out)
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct ResolutionArtifact {
    pub targets: BTreeMap<u64, SiteResolution>,
    pub calls: crate::calls::CallFacts,
}

pub fn analyze_resolution(
    cfg: &Cfg,
    info: &biara_tcg::ContextInfo,
    machine: &TargetMachine,
    read: &dyn Fn(u64, &mut [u8]) -> bool,
    pending: &BTreeSet<u64>,
    max_entries: u64,
) -> Result<ResolutionArtifact, Error> {
    let cx = Context::create();
    let module = crate::lift_with(
        &cx,
        machine,
        info,
        cfg,
        None,
        &|_| None,
        "targets",
        Some(crate::Analysis {
            only: pending,
            target_markers: true,
        }),
        false,
    )?;
    let frame = frame_facts(cfg, info);
    let targets = find(&module, machine, read, max_entries, frame.as_ref())?;
    let mut calls = CallSites::for_resolution(machine, info, cfg)?;
    calls.collect(&module);
    Ok(ResolutionArtifact {
        targets,
        calls: calls.into_facts(),
    })
}

/// Calling-convention facts needed to prove that a stack slot survives a call.
/// A function lifted on its own carries no ABI information, so the resolver
/// passes these in from the recovered image.
fn frame_facts(cfg: &Cfg, info: &biara_tcg::ContextInfo) -> Option<crate::ranges::FrameFacts> {
    let spec = cfg.spec(&info.arch).ok()?;
    let sp = info
        .globals
        .iter()
        .find(|g| g.name.as_deref() == Some(spec.sp))?;
    let ret_word = match spec.ret {
        biara_cfg::ReturnConvention::Stack { word } => u64::from(word),
        _ => 0,
    };
    let arg_homes = spec
        .unknown_call
        .args
        .iter()
        .filter_map(|name| {
            let i = info
                .globals
                .iter()
                .position(|g| g.name.as_deref() == Some(*name))?;
            Some(info.globals[i].mem_offset)
        })
        .collect();
    Some(crate::ranges::FrameFacts {
        sp_home: sp.mem_offset,
        home: spec.unknown_call.home,
        ret_word,
        arg_homes,
    })
}

/// Only selected bodies and directly referenced callee/stub facts enter a job.
pub fn resolution_view(cfg: &Cfg, pending: &BTreeSet<u64>) -> Cfg {
    let mut view = Cfg {
        os: cfg.os,
        imports: cfg.imports.clone(),
        ..Default::default()
    };
    let mut needed = pending.clone();
    for entry in pending {
        let function = &cfg.functions[entry];
        needed.extend(&function.calls);
        needed.extend(&function.tail_calls);
        for pc in &function.blocks {
            let block = &cfg.blocks[pc];
            for exit in &block.exits {
                if let ExitKind::Jump(target) | ExitKind::Call { target, .. } = exit.kind
                    && cfg.functions.contains_key(&target)
                {
                    needed.insert(target);
                }
            }
        }
    }
    for entry in needed {
        let Some(function) = cfg.functions.get(&entry) else {
            continue;
        };
        let body = pending.contains(&entry) || cfg.stub_import(entry).is_some();
        let function = if body {
            function.clone()
        } else {
            biara_cfg::Function {
                entry,
                returns: function.returns,
                ..Default::default()
            }
        };
        for pc in &function.blocks {
            view.blocks
                .entry(*pc)
                .or_insert_with(|| cfg.blocks[pc].clone());
            if let Some(reason) = cfg.unresolved.get(pc) {
                view.unresolved.insert(*pc, reason.clone());
            }
            if let Some(targets) = cfg.jump_tables.get(pc) {
                view.jump_tables.insert(*pc, targets.clone());
            }
            if cfg.incomplete_jump_tables.contains(pc) {
                view.incomplete_jump_tables.insert(*pc);
            }
            if let Some(targets) = cfg.indirect_calls.get(pc) {
                view.indirect_calls.insert(*pc, targets.clone());
            }
            for exit in &cfg.blocks[pc].exits {
                for target in exit.kind.local_successors() {
                    if let Some(reason) = cfg.unresolved.get(&target) {
                        view.unresolved.insert(target, reason.clone());
                    }
                }
            }
        }
        view.functions.insert(entry, function);
    }
    view
}

/// Version of [`RecoveryState`]'s serialized form; persistent stores key saved
/// states by it, so a changed form starts afresh instead of misreading one.
pub const RECOVERY_STATE_VERSION: u32 = 3;

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct RecoveryState {
    pub round: usize,
    pub attempted_jumps: BTreeSet<u64>,
    /// Per function, a digest of what its resolution read ([`graph_digest`]):
    /// constant in size, where the inputs themselves grow with every block.
    pub graph_cache: BTreeMap<u64, [u8; 32]>,
    pub callback_entries: BTreeSet<u64>,
}

pub struct RecoverySnapshot {
    pub cfg: Cfg,
    pub state: RecoveryState,
    /// The exact recovery request finished; the CFG can still contain limitations.
    pub finished: bool,
}

pub trait RecoveryBackend: biara_cfg::RecoveryBackend {
    fn restore(&mut self) -> Result<Option<RecoverySnapshot>, Error> {
        Ok(None)
    }
    fn checkpoint(&mut self, _cfg: &Cfg, _state: &RecoveryState) -> Result<(), Error> {
        Ok(())
    }
    fn resolve(
        &mut self,
        cfg: &Cfg,
        pending: &BTreeSet<u64>,
        machine: &TargetMachine,
        read: &dyn Fn(u64, &mut [u8]) -> bool,
        max_entries: u64,
    ) -> Result<ResolutionArtifact, Error> {
        analyze_resolution(cfg, self.info(), machine, read, pending, max_entries)
    }
}

impl RecoveryBackend for Libtcg {}

/// Limits for `recover_resolving`.
pub struct ResolveOptions {
    pub cfg: Options,
    /// Largest jump table enumerated.
    pub max_table_entries: u64,
    /// Upper bound on recover/resolve rounds.
    pub max_rounds: usize,
    /// Upper bound on how far a callback chain is followed through argument
    /// substitution. Reaching it marks the site limited.
    pub callback_depth_limit: usize,
    /// Upper bound on distinct callback states visited, which also caps the
    /// summary rounds and the per-argument constants budget. Reaching it marks
    /// the site limited.
    pub callback_state_limit: usize,
}

impl Default for ResolveOptions {
    fn default() -> Self {
        Self {
            cfg: Options::default(),
            max_table_entries: 4096,
            max_rounds: 16,
            callback_depth_limit: 16,
            callback_state_limit: 4096,
        }
    }
}

/// Resolve readonly indirect targets and propagate callback arguments through
/// known callers. Callback candidates do not prove the caller set exhaustive.
pub fn recover_resolving<'c>(
    lib: &mut dyn RecoveryBackend,
    machine: &TargetMachine,
    code_at: &dyn Fn(u64) -> Option<(&'c [u8], u64)>,
    read: Reader,
    entries: &[u64],
    mut opts: ResolveOptions,
) -> Result<Cfg, Error> {
    let snapshot = match lib.restore()? {
        Some(snapshot) if snapshot.finished => return Ok(snapshot.cfg),
        snapshot => snapshot,
    };
    let (mut previous, mut state) = snapshot.map_or_else(
        || (Cfg::default(), RecoveryState::default()),
        |snapshot| (snapshot.cfg, snapshot.state),
    );
    opts.cfg.jump_tables.extend(previous.jump_tables.clone());
    opts.cfg
        .incomplete_jump_tables
        .extend(&previous.incomplete_jump_tables);
    opts.cfg
        .indirect_calls
        .extend(previous.indirect_calls.clone());
    let RecoveryState {
        mut round,
        mut attempted_jumps,
        mut graph_cache,
        mut callback_entries,
    } = state;
    let bodies = Bodies::new(opts.cfg.discovery.as_ref());
    loop {
        let mut cfg = biara_cfg::recover_from(
            lib,
            code_at,
            entries.iter().chain(&callback_entries).copied(),
            &opts.cfg,
            previous,
        )?;
        cfg.recovery.resolution_rounds = round;
        cfg.recovery.table_entry_limit = opts.max_table_entries;
        cfg.recovery.callback_depth_limit = opts.callback_depth_limit;
        cfg.recovery.callback_state_limit = opts.callback_state_limit;
        let indirect_sites: BTreeSet<_> = cfg
            .blocks
            .iter()
            .filter_map(|(&pc, b)| {
                b.exits
                    .iter()
                    .any(|x| match x.kind {
                        ExitKind::IndirectCall { slot, .. } | ExitKind::IndirectJump { slot, .. } => {
                            slot.is_none_or(|s| !cfg.imports.contains_key(&s))
                        }
                        _ => false,
                    })
                    .then_some(pc)
            })
            .collect();
        let unresolved_sites: BTreeSet<_> = indirect_sites
            .iter()
            .copied()
            .filter(|pc| {
                cfg.blocks[pc].exits.iter().any(|x| match x.kind {
                    ExitKind::IndirectCall { .. } => {
                        !cfg.indirect_calls.get(pc).is_some_and(|t| t.complete)
                    }
                    ExitKind::IndirectJump { .. } => !attempted_jumps.contains(pc),
                    _ => false,
                })
            })
            .collect();
        let mut pending = BTreeSet::new();
        let mut owners: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for f in cfg.functions.values() {
            let relevant = !f.blocks.is_disjoint(&indirect_sites);
            if !relevant {
                continue;
            }
            for &b in f.blocks.intersection(&indirect_sites) {
                owners.entry(b).or_default().push(f.entry);
            }
            if !f.blocks.is_disjoint(&unresolved_sites)
                || graph_cache
                    .get(&f.entry)
                    .is_none_or(|old| *old != graph_digest(&cfg, f))
            {
                pending.insert(f.entry);
            }
        }
        // A physical site can belong to multiple recovered functions. Combine
        // all of its contexts, not merely the context whose graph changed.
        let mut queue: VecDeque<_> = pending.iter().copied().collect();
        while let Some(entry) = queue.pop_front() {
            for b in cfg.functions[&entry].blocks.intersection(&indirect_sites) {
                for &owner in &owners[b] {
                    if pending.insert(owner) {
                        queue.push_back(owner);
                    }
                }
            }
        }
        state = RecoveryState {
            round,
            attempted_jumps,
            graph_cache,
            callback_entries,
        };
        lib.checkpoint(&cfg, &state)?;
        (round, attempted_jumps, graph_cache, callback_entries) = (
            state.round,
            state.attempted_jumps,
            state.graph_cache,
            state.callback_entries,
        );
        if pending.is_empty() {
            // finish_dispatch_exits(&mut cfg);
            return Ok(cfg);
        }
        if round >= opts.max_rounds {
            for &entry in &pending {
                for b in &cfg.functions[&entry].blocks {
                    let indirect = cfg.blocks[b].exits.iter().any(|e| {
                        matches!(
                            e.kind,
                            ExitKind::IndirectCall { .. } | ExitKind::IndirectJump { .. }
                        )
                    });
                    if indirect {
                        cfg.recovery
                            .limit_reasons
                            .entry(*b)
                            .or_insert(LimitReason::Rounds);
                    }
                    if let Some(targets) = cfg.indirect_calls.get_mut(b) {
                        targets.complete = false;
                    }
                }
            }
            cfg.recovery.resolution_limit_reached = true;
            // finish_dispatch_exits(&mut cfg);
            return Ok(cfg);
        }
        round += 1;
        cfg.recovery.resolution_rounds = round;
        let artifact = lib.resolve(&cfg, &pending, machine, read, opts.max_table_entries)?;
        let found = artifact.targets;
        let mut sites = CallSites::for_resolution(machine, lib.info(), &cfg)?;
        sites.import_facts(artifact.calls);
        let pc_blocks: BTreeMap<_, _> = cfg
            .blocks
            .iter()
            .filter_map(|(&b, body)| body.insns.last().map(|&pc| (pc, b)))
            .collect();
        let roots: Vec<_> = sites
            .sites()
            .iter()
            .filter_map(|call| {
                if let Callee::Indirect { target } = &call.callee {
                    let site = *pc_blocks.get(&call.pc)?;
                    Some((site, call.caller, target.clone(), 0usize))
                } else {
                    None
                }
            })
            .collect();
        let mut root_sites: BTreeSet<u64> = roots.iter().map(|&(site, ..)| site).collect();
        let callbacks = callback_targets(&mut sites, roots, read, &opts)?;
        drop(sites);
        cfg.recovery.callback_limit_reached |= callbacks.limited;
        if let Some(reason) = callbacks.limit {
            if root_sites.is_empty() {
                // The callback analysis can hit its limit while summarising a
                // lifted callee without a root site of its own. Attribute the
                // reason to the indirect sites in the pending bodies so the
                // per-block JSON still explains the limitation.
                for &entry in &pending {
                    root_sites.extend(cfg.functions[&entry].blocks.iter().copied().filter(|b| {
                        cfg.blocks[b].exits.iter().any(|e| {
                            matches!(
                                e.kind,
                                ExitKind::IndirectCall { .. } | ExitKind::IndirectJump { .. }
                            )
                        })
                    }));
                }
            }
            if root_sites.is_empty() {
                // Some callback limits are discovered while summarising a
                // callee with no indirect root of its own. Attribute the reason
                // to the indirect sites anywhere in the pending graph.
                root_sites.extend(cfg.blocks.iter().filter_map(|(&site, block)| {
                    block.exits.iter().any(|e| {
                        matches!(
                            e.kind,
                            ExitKind::IndirectCall { .. } | ExitKind::IndirectJump { .. }
                        )
                    }).then_some(site)
                }));
            }
            for site in root_sites {
                cfg.recovery.limit_reasons.entry(site).or_insert(reason);
            }
        } else if callbacks.limited {
            let reason = if opts.callback_depth_limit == 0 {
                LimitReason::CallbackDepth
            } else {
                LimitReason::CallbackState
            };
            for (&site, block) in &cfg.blocks {
                if block.exits.iter().any(|e| {
                    matches!(
                        e.kind,
                        ExitKind::IndirectCall { .. } | ExitKind::IndirectJump { .. }
                    )
                }) {
                    cfg.recovery.limit_reasons.entry(site).or_insert(reason);
                }
            }
        }
        for &entry in &pending {
            graph_cache.insert(entry, graph_digest(&cfg, &cfg.functions[&entry]));
        }
        let open_flow: BTreeMap<_, BTreeSet<_>> =
            cfg.functions
                .values()
                .map(|f| {
                    let open =
                        f.blocks
                            .iter()
                            .copied()
                            .filter(|b| {
                                cfg.blocks[b].exits.iter().any(|e| {
                let unknown_jump = matches!(e.kind, ExitKind::IndirectJump { slot, .. }
                    if slot.is_none_or(|s| !cfg.imports.contains_key(&s)))
                    && (cfg.jump_tables.get(b).is_none_or(BTreeSet::is_empty)
                        || cfg.incomplete_jump_tables.contains(b));
                unknown_jump || e.kind.local_successors().any(|t| cfg.unresolved.contains_key(&t))
            })
                            })
                            .collect();
                    (f.entry, open)
                })
                .collect();
        let mut changed = false;
        for (site, mut resolution) in found {
            if resolution.limited {
                cfg.recovery.table_limit_sites.insert(site);
                cfg.recovery
                    .limit_reasons
                    .entry(site)
                    .or_insert(LimitReason::TableEntries);
            }
            let is_call = cfg.blocks[&site]
                .exits
                .iter()
                .any(|e| matches!(e.kind, ExitKind::IndirectCall { .. }));
            resolution.complete &= !resolution.targets.is_empty()
                && owners.get(&site).is_none_or(|fs| {
                    fs.iter()
                        .all(|f| open_flow[f].iter().all(|&open| !is_call && open == site))
                });
            resolution.targets.retain(|&t| {
                let mapped = code_at(t).is_some();
                if !mapped {
                    resolution.complete = false;
                }
                mapped
            });
            // A switch's cases lie in its own function. An index the jump
            // does not bound (a byte read from memory) enumerates past the
            // table into its neighbours, whose entries land in other
            // functions: dropped, and the table is not known to be whole.
            if !is_call {
                let before = resolution.targets.len();
                resolution.targets.retain(|&t| bodies.allows(site, t));
                if resolution.targets.len() != before {
                    resolution.complete = false;
                }
            }
            // Context evidence cannot create an exhaustive proof. Keep an
            // independent local proof only if it covers every added candidate.
            resolution.complete &= callbacks
                .functions
                .get(&site)
                .is_none_or(|targets| targets.is_subset(&resolution.targets))
                && callbacks
                    .local
                    .get(&site)
                    .is_none_or(|targets| targets.is_subset(&resolution.targets))
                && opts
                    .cfg
                    .indirect_calls
                    .get(&site)
                    .is_none_or(|known| known.targets.is_subset(&resolution.targets));
            if is_call {
                let known = opts.cfg.indirect_calls.entry(site).or_default();
                for t in resolution.targets {
                    changed |= known.targets.insert(t);
                }
                known.complete = resolution.complete;
                known.skipped |= resolution.skipped;
            } else {
                attempted_jumps.insert(site);
                if !resolution.complete {
                    opts.cfg.incomplete_jump_tables.insert(site);
                } else {
                    opts.cfg.incomplete_jump_tables.remove(&site);
                }
                let known = opts.cfg.jump_tables.entry(site).or_default();
                for t in resolution.targets {
                    changed |= known.insert(t);
                }
            }
        }
        // Interprocedural function-pointer evidence is not a local jump-table
        // label. Keep these roots even when they are also jump destinations.
        for targets in callbacks.functions.values() {
            for &target in targets.iter().filter(|&&t| code_at(t).is_some()) {
                changed |= callback_entries.insert(target);
            }
        }
        for (site, targets) in callbacks.local.into_iter().chain(callbacks.functions) {
            let is_call = cfg.blocks[&site]
                .exits
                .iter()
                .any(|e| matches!(e.kind, ExitKind::IndirectCall { .. }));
            for t in targets.into_iter().filter(|&t| code_at(t).is_some()) {
                if is_call {
                    let known = opts.cfg.indirect_calls.entry(site).or_default();
                    changed |= known.targets.insert(t);
                } else {
                    opts.cfg.incomplete_jump_tables.insert(site);
                    changed |= opts.cfg.jump_tables.entry(site).or_default().insert(t);
                }
            }
        }
        // Compare final completeness, not temporary results before context evidence.
        changed |= opts.cfg.indirect_calls.iter().any(|(site, targets)| {
            targets.complete != cfg.indirect_calls.get(site).is_some_and(|old| old.complete)
        });
        changed |= opts.cfg.incomplete_jump_tables != cfg.incomplete_jump_tables;
        opts.cfg.jump_tables.retain(|_, ts| !ts.is_empty());
        cfg.jump_tables = opts.cfg.jump_tables.clone();
        cfg.indirect_calls = opts.cfg.indirect_calls.clone();
        cfg.incomplete_jump_tables = opts.cfg.incomplete_jump_tables.clone();
        state = RecoveryState {
            round,
            attempted_jumps,
            graph_cache,
            callback_entries,
        };
        lib.checkpoint(&cfg, &state)?;
        (round, attempted_jumps, graph_cache, callback_entries) = (
            state.round,
            state.attempted_jumps,
            state.graph_cache,
            state.callback_entries,
        );
        if !changed {
            // finish_dispatch_exits(&mut cfg);
            return Ok(cfg);
        }
        previous = cfg;
    }
}

/// A residual indirect jump whose target shape is a runtime dispatch (not a
/// broken resolution) becomes that explicit exit kind, unless a table-entry
/// limit cut the site. This keeps `unknown_indirect_jump` for genuine gaps and
/// does not launder a limit into a data-dependence claim.
pub fn finish_dispatch_exits(cfg: &mut Cfg) {
    let resolved: BTreeSet<u64> = cfg
        .jump_tables
        .iter()
        .filter(|(pc, targets)| !cfg.incomplete_jump_tables.contains(*pc) && !targets.is_empty())
        .map(|(&pc, _)| pc)
        .collect();
    let table_limited = cfg.recovery.table_limit_sites.clone();
    let mut converted = Vec::new();
    for (&pc, block) in &mut cfg.blocks {
        if resolved.contains(&pc) {
            // The site's targets are complete; a callback-summary limit
            // elsewhere in the graph is not a truncation of this site.
            cfg.recovery.limit_reasons.remove(&pc);
            continue;
        }
        if table_limited.contains(&pc) {
            continue;
        }
        let block = std::sync::Arc::make_mut(block);
        for exit in &mut block.exits {
            let ExitKind::IndirectJump {
                dispatch: Some(kind),
                ..
            } = exit.kind
            else {
                continue;
            };
            exit.kind = match kind {
                DispatchKind::ComputedIndex => ExitKind::ComputedIndex,
                DispatchKind::RegisterTarget => ExitKind::RegisterTarget,
            };
            converted.push(pc);
        }
    }
    for pc in converted {
        cfg.incomplete_jump_tables.remove(&pc);
        cfg.jump_tables.remove(&pc);
        cfg.recovery.limit_reasons.remove(&pc);
    }
}

/// Exact, allocation-free comparison input for a function's recovered graph.
/// Cache owns one flat sequence; no hash equality can hide a new predecessor.
/// Digest of [`graph_inputs`].
fn graph_digest(cfg: &Cfg, function: &biara_cfg::Function) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for word in graph_inputs(cfg, function) {
        hasher.update(&word.to_le_bytes());
    }
    hasher.finalize().into()
}

fn graph_inputs<'a>(
    cfg: &'a Cfg,
    function: &'a biara_cfg::Function,
) -> impl Iterator<Item = u64> + 'a {
    std::iter::once(function.blocks.len() as u64).chain(function.blocks.iter().flat_map(|&pc| {
        let jumps = cfg.jump_tables.get(&pc);
        let calls = cfg.indirect_calls.get(&pc);
        [
            pc,
            cfg.blocks[&pc].end(),
            jumps.map_or(0, BTreeSet::len) as u64,
        ]
        .into_iter()
        .chain(jumps.into_iter().flat_map(|ts| ts.iter().copied()))
        .chain(std::iter::once(calls.map_or(0, |t| t.targets.len()) as u64))
        .chain(calls.into_iter().flat_map(|t| t.targets.iter().copied()))
    }))
}

/// Known function bodies ([`biara_cfg::Discovery::extents`]), for telling a
/// jump table's cases from what lies past its end.
struct Bodies {
    extents: Vec<std::ops::Range<u64>>,
    /// Per extent, the largest end of it and those before it.
    ends: Vec<u64>,
}

impl Bodies {
    fn new(discovery: Option<&biara_cfg::Discovery>) -> Self {
        let extents = discovery.map_or_else(Vec::new, |d| d.extents.clone());
        let ends = extents
            .iter()
            .scan(0, |end, r| {
                *end = r.end.max(*end);
                Some(*end)
            })
            .collect();
        Self { extents, ends }
    }

    /// Whether a jump at `site` may go to `target`: unless a known body holds
    /// `site`, anything; else a place in such a body, or the start of any
    /// body (a tail call through a table of functions).
    fn allows(&self, site: u64, target: u64) -> bool {
        let mut i = self.extents.partition_point(|r| r.start <= site);
        let mut inside = false;
        while i > 0 && self.ends[i - 1] > site {
            i -= 1;
            let body = &self.extents[i];
            if body.contains(&site) {
                if body.contains(&target) {
                    return true;
                }
                inside = true;
            }
        }
        !inside
            || self
                .extents
                .binary_search_by_key(&target, |r| r.start)
                .is_ok()
    }
}

#[derive(Default)]
struct CallbackTargets {
    local: BTreeMap<u64, BTreeSet<u64>>,
    functions: BTreeMap<u64, BTreeSet<u64>>,
    limited: bool,
    limit: Option<LimitReason>,
}

fn mark_limited(out: &mut CallbackTargets, reason: LimitReason) {
    out.limited = true;
    out.limit.get_or_insert(reason);
}

fn callback_targets(
    sites: &mut CallSites<'_>,
    mut roots: Vec<(u64, u64, Arg, usize)>,
    read: Reader<'_>,
    opts: &ResolveOptions,
) -> Result<CallbackTargets, Error> {
    let depth_limit = opts.callback_depth_limit;
    let state_limit = opts.callback_state_limit;
    let mut out = CallbackTargets::default();
    if roots.len() > state_limit {
        mark_limited(&mut out, LimitReason::CallbackState);
    }
    roots.truncate(state_limit);
    let mut work: VecDeque<_> = roots.into();
    let mut seen = HashSet::new();
    while let Some((site, at, arg, depth)) = work.pop_front() {
        if depth >= depth_limit {
            mark_limited(&mut out, LimitReason::CallbackDepth);
            continue;
        }
        if seen.len() == state_limit {
            mark_limited(&mut out, LimitReason::CallbackState);
            break;
        }
        if !seen.insert((site, at, arg.clone())) {
            continue;
        }
        let function_pointer = depth > 0 || internal_result(&arg);
        let mut summary_rounds = 0;
        loop {
            let needed = sites.missing_summaries(&arg);
            if needed.is_empty() {
                break;
            }
            if summary_rounds == state_limit {
                mark_limited(&mut out, LimitReason::CallbackState);
                break;
            }
            let before = sites.lifted().len();
            sites.add(&needed)?;
            summary_rounds += 1;
            if sites.lifted().len() == before {
                break;
            }
        }
        let arg = sites.resolve_arg(&arg, at);
        let targets = if function_pointer {
            &mut out.functions
        } else {
            &mut out.local
        };
        let mut budget = state_limit;
        if !constants(&arg, read, targets.entry(site).or_default(), &mut budget) {
            mark_limited(&mut out, LimitReason::CallbackState);
        }
        if !needs_entry(&arg) {
            continue;
        }
        let callers: BTreeSet<_> = sites
            .cfg()
            .functions
            .values()
            .filter(|f| f.calls.contains(&at) || f.tail_calls.contains(&at))
            .map(|f| f.entry)
            .collect();
        sites.add(&callers)?;
        // Substitution resolves call results eagerly. Load their summaries
        // before binding entry arguments, or a factory result becomes Unknown
        // and its dependency can no longer be discovered.
        let mut summary_rounds = 0;
        loop {
            let needed: BTreeSet<_> = sites
                .sites()
                .iter()
                .filter(|c| matches!(c.callee, Callee::Function(f) if f == at))
                .flat_map(|call| call.args.iter().chain(call.registers.values()))
                .flat_map(|arg| sites.missing_summaries(arg))
                .collect();
            if needed.is_empty() {
                break;
            }
            if summary_rounds == state_limit {
                mark_limited(&mut out, LimitReason::CallbackState);
                break;
            }
            let before = sites.lifted().len();
            sites.add(&needed)?;
            summary_rounds += 1;
            if sites.lifted().len() == before {
                break;
            }
        }
        for call in sites
            .sites()
            .iter()
            .filter(|c| matches!(c.callee, Callee::Function(f) if f == at))
        {
            if seen.len() + work.len() >= state_limit {
                mark_limited(&mut out, LimitReason::CallbackState);
                break;
            }
            work.push_back((
                site,
                call.caller,
                sites.substitute_arg(&arg, at, call),
                depth + 1,
            ));
        }
    }
    if sites.analysis_limited() {
        mark_limited(&mut out, LimitReason::CallbackState);
    }
    Ok(out)
}

fn internal_result(arg: &Arg) -> bool {
    match arg {
        Arg::FunctionResult { .. } | Arg::RegisterResult { .. } => true,
        Arg::Offset { base, .. } | Arg::Load { base, .. } => internal_result(base),
        Arg::OneOf(values) | Arg::Expr { args: values, .. } => values.iter().any(internal_result),
        _ => false,
    }
}

fn needs_entry(arg: &Arg) -> bool {
    match arg {
        Arg::Incoming(_) | Arg::Deref { .. } | Arg::Stack(_) => true,
        Arg::Offset { base, .. } | Arg::Load { base, .. } => needs_entry(base),
        Arg::OneOf(vs) | Arg::Expr { args: vs, .. } => vs.iter().any(needs_entry),
        _ => false,
    }
}

/// Enumerate only established values, with a bounded expression walk.
/// Two varying operands may be correlated; do not invent their Cartesian product.
fn constants(arg: &Arg, read: Reader<'_>, out: &mut BTreeSet<u64>, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    match arg {
        Arg::Const(v) => {
            out.insert(*v);
        }
        Arg::OneOf(vs) => {
            for v in vs {
                if !constants(v, read, out, budget) {
                    return false;
                }
            }
        }
        Arg::Offset { base, off } => {
            let mut values = BTreeSet::new();
            if !constants(base, read, &mut values, budget) {
                return false;
            }
            out.extend(values.into_iter().map(|v| v.wrapping_add(*off as u64)));
        }
        Arg::Load { base, off, bits } if (8..=64).contains(bits) && bits % 8 == 0 => {
            let mut addresses = BTreeSet::new();
            if !constants(base, read, &mut addresses, budget) {
                return false;
            }
            for address in addresses {
                let mut bytes = [0; 8];
                if read(
                    address.wrapping_add(*off as u64),
                    &mut bytes[..(*bits / 8) as usize],
                ) {
                    out.insert(u64::from_le_bytes(bytes));
                }
            }
        }
        Arg::Expr { op, bits, args } => {
            if args.len() != op.arity() {
                return true;
            }
            let mut values: [BTreeSet<u64>; 3] = std::array::from_fn(|_| BTreeSet::new());
            for (arg, values) in args.iter().zip(&mut values) {
                if !constants(arg, read, values, budget) {
                    return false;
                }
                if values.is_empty() {
                    return true;
                }
            }
            let varying = values[..args.len()].iter().filter(|v| v.len() > 1).count();
            if varying > 1 {
                return true;
            }
            let mut operands = [0; 3];
            for (i, values) in values[..args.len()].iter().enumerate() {
                operands[i] = *values.first().unwrap();
            }
            if let Some(i) = values[..args.len()].iter().position(|v| v.len() > 1) {
                for value in &values[i] {
                    if *budget == 0 {
                        return false;
                    }
                    *budget -= 1;
                    operands[i] = *value;
                    if let Some(value) = op.apply(*bits, &operands[..args.len()]) {
                        out.insert(value);
                    }
                }
            } else if let Some(value) = op.apply(*bits, &operands[..args.len()]) {
                out.insert(value);
            }
        }
        _ => {}
    }
    true
}
