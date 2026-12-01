//! Control-flow-edge range refinement, ported from `cpp/edge_ranges.h`.
//!
//! Baseline ranges come from a value's definition; dominating branch and
//! switch outcomes narrow them further. The old baseline was LLVM's
//! `LazyValueInfo`; here it is `biara_ir`'s `transfer`, which walks the
//! defining expression with the same wrapping arithmetic.
//!
//! Soundness contract (unchanged from the C++ port, keep it):
//! - A range is only narrowed by an edge whose outcome provably held on
//!   every path to the query block. Facts from one arm of a disjunction never
//!   leak into a join: when no single in-edge dominates, only branches
//!   dominating the whole join apply.
//! - Expression transfer is width-correct wrapping arithmetic on
//!   `ConstantRange`. Unmodelled operations (div/rem, loads, calls, GEPs)
//!   stop the walk and keep the incoming range.
//! - Joins hull incoming ranges. Disjoint alternatives are never intersected.
//! - The refined set must sit inside the baseline; otherwise the walk
//!   overreached and the baseline stands.
//! - Every walk carries a hard budget; exhaustion falls back to the baseline.

use biara_ir::{
    BinOp, BlockId, Constant, ConstantRange, Dominators, Function, Inst, IntPred, Terminator, Type,
    Value, ValueId,
};

/// Dominator levels climbed per query; expression-walk nesting depth.
const DEPTH: u32 = 24;
/// Instructions and edges touched per top-level query.
const VISITS: u32 = 256;
/// Distinct phi arms given exact ranges before the rest hull to unknown.
const JOIN_PATHS: usize = 8;
/// Blocks scanned while finding the store that reaches one load.
const SLOT_BLOCKS: usize = 4096;

/// Calling-convention facts a caller may supply so a stack slot can be shown
/// to survive a call. A function lifted on its own has no ABI information in
/// its IR, so [`EdgeRanges::new`] leaves this `None` and every call counts as
/// a write to every guest slot.
#[derive(Clone, Debug, Default)]
pub struct FrameFacts {
    /// Env home offset of the guest stack pointer.
    pub sp_home: i64,
    /// Bytes above the stack pointer at a call that the callee owns
    /// (Win64's 32-byte home space; zero where the convention reserves none).
    pub home: u64,
    /// Bytes of the return address the call pushes above the callee's frame.
    pub ret_word: u64,
    /// Env home offsets of the integer argument registers.
    pub arg_homes: Vec<i64>,
}

/// Where a pointer value can point, to the extent the function proves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AddressSpace {
    /// The lifted `env` pointer (CPU state). Never guest memory.
    Env { off: i64 },
    /// A builder-local `alloca` and a constant byte offset.
    Local { root: ValueId, off: i64 },
    /// Guest memory: a fixed base and a constant byte offset.
    Guest { base: GuestBase, off: u64 },
}

/// The base a guest address expression is relative to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuestBase {
    /// A constant address, folded into the offset.
    Const,
    /// An SSA value. Values are computed once, so the same id plus the same
    /// offset is the same address for every execution of the function.
    Value(ValueId),
}

/// Everything a load may read bit 0 from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitFact {
    /// A known bit.
    Const(bool),
    /// Bit 0 is the result of `cmp`, XOR `inverted`.
    Cmp(ValueId, bool),
    /// Not provable.
    Unknown,
}

/// One instruction that may write memory, kept once for reload-equivalence.
#[derive(Clone, Debug)]
enum SlotWrite {
    Store {
        block: BlockId,
        pos: usize,
        ty: Type,
        ptr: ValueId,
    },
    Call {
        block: BlockId,
        pos: usize,
        call: ValueId,
    },
}

impl SlotWrite {
    fn at(&self) -> (BlockId, usize) {
        match *self {
            SlotWrite::Store { block, pos, .. } | SlotWrite::Call { block, pos, .. } => {
                (block, pos)
            }
        }
    }
}

/// What a store does to a load's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreEffect {
    /// The store defines the value the load reads.
    Reaching,
    /// The store provably touches a different address.
    Disjoint,
    /// The store may touch the slot but does not fully define it.
    Clobber,
}

/// Refinement state for one function, reused across a batch of queries.
pub struct EdgeRanges<'f> {
    f: &'f Function,
    doms: Dominators,
    /// The sole predecessor of a block, or `None` when it has 0 or 2+.
    single_pred: Vec<Option<BlockId>>,
    /// Caller-supplied convention facts, when the caller has them.
    frame: Option<FrameFacts>,
    /// Stores and calls, for proving that two reloads read one value.
    writes: Vec<SlotWrite>,
}

impl<'f> EdgeRanges<'f> {
    pub fn new(f: &'f Function) -> Self {
        Self::with_frame(f, None)
    }

    /// Same refinement, with calling-convention facts available to prove that
    /// a stack slot outside the callee's frame survives a call.
    pub fn with_frame(f: &'f Function, frame: Option<FrameFacts>) -> Self {
        let doms = Dominators::new(f);
        let mut single_pred = vec![None; f.blocks.len()];
        let mut seen = vec![false; f.blocks.len()];
        for b in 0..f.blocks.len() {
            let from = BlockId(b as u32);
            for to in f.blocks[b].term.as_ref().map(biara_ir::successor_blocks).unwrap_or_default() {
                let slot = &mut single_pred[to.0 as usize];
                let flag = &mut seen[to.0 as usize];
                if *flag {
                    *slot = None;
                } else {
                    *flag = true;
                    *slot = Some(from);
                }
            }
        }
        let mut this = Self {
            f,
            doms,
            single_pred,
            frame,
            writes: Vec::new(),
        };
        this.writes = this.build_writes();
        this
    }

    /// Every store and call, with the facts the reload-equivalence check needs.
    fn build_writes(&self) -> Vec<SlotWrite> {
        let mut writes = Vec::new();
        for (index, block) in self.f.blocks.iter().enumerate() {
            let block_id = BlockId(index as u32);
            for (pos, &inst) in block.insts.iter().enumerate() {
                match self.f.inst(inst) {
                    Some(Inst::Store { ty, ptr, .. }) => writes.push(SlotWrite::Store {
                        block: block_id,
                        pos,
                        ty: ty.clone(),
                        ptr: *ptr,
                    }),
                    Some(Inst::Call { .. }) => writes.push(SlotWrite::Call {
                        block: block_id,
                        pos,
                        call: inst,
                    }),
                    _ => {}
                }
            }
        }
        writes
    }

    /// A range for `value` from a dominating `if` guard, walking the
    /// single-predecessor chain above `block`.
    /// The range a value's own definition guarantees, independent of any
    /// guard: masking with a contiguous low mask always yields at most that
    /// mask. Anything else is left full — a partial bound here would be a
    /// guess about the operand, not a fact about the result.
    pub fn defined_range(&self, value: ValueId) -> Option<ConstantRange> {
        // A reload reads the value its reaching store wrote, so the mask that
        // bounds that value bounds the reload too. Without this an index
        // spilled to the guest stack and reloaded lost the bound its own
        // definition gave it.
        let mut cur = value;
        for _ in 0..8 {
            match self.reaching_value(cur) {
                Some(stored) => cur = stored,
                None => break,
            }
        }
        let w = self.width_of(cur)?;
        let m = biara_ir::analysis::mask(w);
        let Some(Inst::Bin { op: BinOp::And, lhs, rhs, .. }) = self.f.inst(cur) else {
            return None;
        };
        let mask = match (self.const_value(*lhs), self.const_value(*rhs)) {
            (_, Some(k)) => k,
            (Some(k), _) => k,
            _ => return None,
        };
        let mask = mask & m;
        // Only a run of low ones bounds the result to `[0, mask]`.
        if mask != 0 && mask & mask.wrapping_add(1) != 0 {
            return None;
        }
        Some(ConstantRange::new(0, mask, w))
    }

    /// Whether `a` and `b` denote the same value under casts and reloads of
    /// a local slot. A guard compares a register reload that the table index
    /// was widened from, so the two ids differ but the quantity is one.
    pub fn same_under_casts(&self, a: ValueId, b: ValueId) -> bool {
        self.peel_casts(a) == self.peel_casts(b)
    }

    fn peel_casts(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.f.inst(v) {
                Some(Inst::Zext { value, .. })
                | Some(Inst::Sext { value, .. })
                | Some(Inst::Trunc { value, .. })
                | Some(Inst::Cast { value, .. }) => v = *value,
                Some(Inst::Load { ptr, .. }) => {
                    let stored = if is_local_slot(self.f, *ptr) {
                        self.store_into(*ptr, v)
                    } else {
                        self.reaching_value(v)
                    };
                    match stored {
                        Some(w) => v = w,
                        None => return v,
                    }
                }
                _ => return v,
            }
        }
        v
    }

    /// The value stored to `slot` before `at` in its own block, if any.
    ///
    /// `slot` is usually a `gep` into the frame alloca rather than the alloca
    /// itself (`load(gep(alloc, n))` for a spilled register), so the gep is
    /// peeled first. Matching only a bare `Alloca` rejected every spilled
    /// reload, which is why no guard could reach a value read back from a slot.
    fn store_into(&self, slot: ValueId, at: ValueId) -> Option<ValueId> {
        if !is_local_slot(self.f, slot) {
            return None;
        }
        let b = self.block_of(at)?;
        let insts = &self.f.blocks[b.0 as usize].insts;
        let pos = insts.iter().position(|&i| i == at)?;
        insts[..pos].iter().rev().find_map(|&i| match self.f.inst(i) {
            Some(Inst::Store { ptr, value, .. }) if *ptr == slot => Some(*value),
            _ => None,
        })
    }

    /// Where `v` can point, as far as this function proves.
    ///
    /// Constants, `add`/`sub` of constants, `gep` and representation casts are
    /// folded, so two separately computed `add(sp, -24)` addresses reduce to
    /// the same `(base, offset)` even when their value ids differ. Arithmetic
    /// is only folded at 64 bits: an `add i32` wraps at 32 and combining its
    /// constant with a 64-bit offset would name a different address. Anything
    /// else becomes the guest base itself, which is exact (an SSA value has
    /// one value) and conservative for aliasing (a different base may point
    /// at the same byte, so it counts as a may-alias).
    fn address_space(&self, v: ValueId) -> AddressSpace {
        let mut cur = v;
        let mut off: u64 = 0;
        for _ in 0..64 {
            if !self.in_arena(cur) {
                break;
            }
            match self.f.value(cur) {
                Value::Const(Constant::Zero) => {
                    return AddressSpace::Guest {
                        base: GuestBase::Const,
                        off,
                    };
                }
                Value::Const(c) => {
                    if let Some(k) = c.as_u128() {
                        return AddressSpace::Guest {
                            base: GuestBase::Const,
                            off: off.wrapping_add(k as u64),
                        };
                    }
                    break;
                }
                Value::Param { ty: Type::Ptr, index: 0, .. }
                    if self.f.params.len() == 1 && self.f.params[0] == cur =>
                {
                    return AddressSpace::Env { off: off as i64 };
                }
                Value::Param { .. } => {
                    return AddressSpace::Guest {
                        base: GuestBase::Value(cur),
                        off,
                    };
                }
                Value::Inst(inst) => match inst {
                    Inst::Alloca { .. } => {
                        return AddressSpace::Local {
                            root: cur,
                            off: off as i64,
                        };
                    }
                    Inst::Gep { base, offset } => {
                        off = off.wrapping_add(*offset as u64);
                        cur = *base;
                    }
                    Inst::Cast { value, .. } => cur = *value,
                    Inst::Bin {
                        op: BinOp::Add,
                        ty,
                        lhs,
                        rhs,
                    } if ty.int_bits() == Some(64) => {
                        if let Some(k) = self.const_value(*rhs) {
                            off = off.wrapping_add(k as u64);
                            cur = *lhs;
                        } else if let Some(k) = self.const_value(*lhs) {
                            off = off.wrapping_add(k as u64);
                            cur = *rhs;
                        } else {
                            break;
                        }
                    }
                    Inst::Bin {
                        op: BinOp::Sub,
                        ty,
                        lhs,
                        rhs,
                    } if ty.int_bits() == Some(64) => {
                        if let Some(k) = self.const_value(*rhs) {
                            off = off.wrapping_sub(k as u64);
                            cur = *lhs;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                },
            }
        }
        AddressSpace::Guest {
            base: GuestBase::Value(cur),
            off,
        }
    }

    /// Whether the pointer names a guest slot based on a value fixed for the
    /// whole invocation: an entry register (its load lives in the entry block)
    /// or a parameter. A reload of such a slot is a spill, not a table probe,
    /// so its address arithmetic must not be mined for table indices.
    pub(crate) fn is_frame_slot(&self, ptr: ValueId) -> bool {
        match self.address_space(ptr) {
            AddressSpace::Guest {
                base: GuestBase::Value(b),
                ..
            } => {
                matches!(self.f.value(b), Value::Param { .. })
                    || self.block_of(b) == self.f.entry
            }
            _ => false,
        }
    }

    /// The value a load reads, when one store provably reaches it.
    ///
    /// Walk the control-flow graph backwards from the load. Each path must
    /// reach one store that exactly covers the load (same slot, same width);
    /// every such store must write the same value, so the load is that value
    /// on every execution. Anything else declines:
    ///
    /// - a store that may alias the slot but does not exactly cover it is a
    ///   clobber (it may have written part or all of the slot);
    /// - a path to the function entry with no store means the slot already
    ///   held an unknown value (an incoming parameter spill, for example);
    /// - a call may write any guest slot. It is only crossed when the ABI
    ///   facts prove the slot lies in the caller's own frame at or above the
    ///   stack pointer at the call and outside the callee's home/argument
    ///   area, no argument points at it, and the callee's frame (which starts
    ///   below that stack pointer) cannot reach it. With no facts, it is a
    ///   clobber: "unsure" always falls on the conservative side.
    ///
    /// The walk is a backward may-analysis over block states, so a store that
    /// executes after the load on a loop back edge is still seen as a possible
    /// reaching store (the initial block is rescanned without the load cut
    /// point), and different stores must agree on the value rather than merely
    /// existing.
    pub(crate) fn reaching_value(&self, load: ValueId) -> Option<ValueId> {
        let values = self.reaching_values(load)?;
        (values.len() == 1).then(|| values[0])
    }

    /// Every value the load can read, when every path reaches at least one
    /// store and no intervening access can clobber the slot.
    ///
    /// A merge may see different stores on different arms. That is not a
    /// single value and not an interval (two function addresses can be far
    /// apart), but it is still a finite, known set: the load reads one of them
    /// at runtime, so evaluating the site once per alternative is an
    /// over-approximation, never a wrong target. `None` means a path reaches
    /// the function entry with no store, a clobber sits in between, or the
    /// walk ran out of budget — the set is unknown and nothing is enumerated.
    pub(crate) fn reaching_values(&self, load: ValueId) -> Option<Vec<ValueId>> {
        let mut values: Vec<ValueId> = Vec::new();
        for (value, _) in self.reaching_origins(load)? {
            if !values.contains(&value) {
                values.push(value);
            }
        }
        Some(values)
    }

    /// The reaching stores for a load, as `(stored value, store block)`.
    ///
    /// Each candidate's range must be evaluated **at its store block**: a
    /// guard on the edge that enters the store bounds the value that was
    /// written, even when that edge does not dominate the load's block (a
    /// loop body). The store block is also where the value is captured, so a
    /// later redefinition of the same SSA value cannot move the fact.
    fn reaching_origins(&self, load: ValueId) -> Option<Vec<(ValueId, BlockId)>> {
        let Some(Inst::Load { ty, ptr, .. }) = self.f.inst(load) else {
            return None;
        };
        let slot = self.address_space(*ptr);
        if matches!(slot, AddressSpace::Env { .. }) {
            return None;
        }
        let bits = ty.int_bits()?;
        let bytes = u64::from(biara_ir::ty_bytes(ty));
        let block = self.block_of(load)?;
        // (block, cut): the initial state scans only instructions before the
        // load. Every predecessor is scanned from its terminator.
        let mut pending = vec![(block, true)];
        let mut seen_full: Vec<BlockId> = Vec::new();
        let mut values: Vec<(ValueId, BlockId)> = Vec::new();
        let mut steps = 0usize;
        while let Some((b, cut)) = pending.pop() {
            steps += 1;
            if steps > SLOT_BLOCKS {
                return None;
            }
            let insts = &self.f.blocks[b.0 as usize].insts;
            let stop = if cut {
                insts.iter().position(|&i| i == load)?
            } else {
                insts.len()
            };
            let mut found = None;
            for &i in insts[..stop].iter().rev() {
                match self.f.inst(i) {
                    Some(Inst::Store {
                        ty: sty,
                        value,
                        ptr: sptr,
                        ..
                    }) => match self.store_effect(&slot, bits, bytes, sty, *sptr) {
                        StoreEffect::Reaching => {
                            found = Some(*value);
                            break;
                        }
                        StoreEffect::Disjoint => {}
                        StoreEffect::Clobber => return None,
                    },
                    Some(Inst::Call { args, .. }) => {
                        if !self.call_preserves_slot(i, &slot, bytes, args) {
                            return None;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(value) = found {
                if !values.contains(&(value, b)) {
                    values.push((value, b));
                }
                continue;
            }
            if Some(b) == self.f.entry {
                return None;
            }
            for &p in &self.f.blocks[b.0 as usize].preds {
                if !seen_full.contains(&p) {
                    seen_full.push(p);
                    pending.push((p, false));
                }
            }
        }
        (!values.is_empty()).then_some(values)
    }

    /// How a store to `sptr` affects the load's slot.
    ///
    /// `bits`/`bytes` describe the load. Only a store of exactly the same
    /// width can define it; a store of a different bit width may occupy the
    /// same bytes (`i1` and `i8` are both one byte) but does not carry the
    /// load's value, so it is a clobber rather than a definition.
    fn store_effect(
        &self,
        slot: &AddressSpace,
        bits: u32,
        bytes: u64,
        store_ty: &Type,
        sptr: ValueId,
    ) -> StoreEffect {
        let store_bytes = u64::from(biara_ir::ty_bytes(store_ty));
        let same_width = store_ty.int_bits() == Some(bits);
        // Two addresses in the same space are comparable. CPU state, guest
        // memory, and builder-local allocas are distinct spaces: `env` never
        // escapes to guest code, and an `inttoptr` guest address never denotes
        // a host `alloca` (the separation the existing alloca forwarding
        // relies on). A store in another space cannot touch this slot.
        match (*slot, self.address_space(sptr)) {
            (
                AddressSpace::Guest {
                    base: load_base,
                    off: load_off,
                },
                AddressSpace::Guest {
                    base: store_base,
                    off: store_off,
                },
            ) => {
                if store_base != load_base {
                    // Different bases may still be the same byte at runtime.
                    return StoreEffect::Clobber;
                }
                slot_effect(load_off, bytes, store_off, store_bytes, same_width)
            }
            (
                AddressSpace::Local {
                    root: load_root,
                    off: load_off,
                },
                AddressSpace::Local {
                    root: store_root,
                    off: store_off,
                },
            ) => {
                if load_root != store_root {
                    // Distinct allocations are distinct objects.
                    return StoreEffect::Disjoint;
                }
                slot_effect(load_off as u64, bytes, store_off as u64, store_bytes, same_width)
            }
            _ => StoreEffect::Disjoint,
        }
    }

    /// Whether `call` leaves the guest `slot` alone, under the caller-supplied
    /// convention facts. Requires proof; `None` facts never prove anything.
    fn call_preserves_slot(
        &self,
        call: ValueId,
        slot: &AddressSpace,
        bytes: u64,
        args: &[ValueId],
    ) -> bool {
        let Some(frame) = self.frame.as_ref() else {
            return false;
        };
        let AddressSpace::Guest {
            base: GuestBase::Value(base),
            off,
        } = *slot
        else {
            return false;
        };
        // The base must be the entry stack pointer, so the slot is in this
        // function's own frame rather than some other guest address.
        let Some(entry_sp) = self.entry_home(frame.sp_home) else {
            return false;
        };
        if base != entry_sp {
            return false;
        }
        // The stack pointer at the call, from the CPU-state home the lifter
        // writes before a call. Unknown means unsure, and unsure is a clobber.
        let Some(sp_now) = self.home_value_before(call, frame.sp_home) else {
            return false;
        };
        let AddressSpace::Guest {
            base: GuestBase::Value(sp_base),
            off: sp_off,
        } = self.address_space(sp_now)
        else {
            return false;
        };
        if sp_base != base {
            return false;
        }
        // Frame offsets are small signed deltas; a slot below the stack
        // pointer at the call is inside the callee's own frame (the stack
        // grows down), so it is writable by the callee.
        let (s, k) = (off as i64, sp_off as i64);
        if s < k {
            return false;
        }
        // Win64 gives the callee the home/argument words above the pushed
        // return address. A slot overlapping them is writable.
        if frame.home > 0 {
            let start = k.wrapping_add(frame.ret_word as i64);
            if overlaps_span(s, bytes, start, frame.home) {
                return false;
            }
        }
        // An argument that points into the slot lets the callee write it.
        for &home in &frame.arg_homes {
            let Some(v) = self.home_value_before(call, home) else {
                return false;
            };
            if self.points_into(v, slot, bytes) {
                return false;
            }
        }
        // The call's own value operands can also carry a guest address; the
        // lifted convention passes `env`, which is not guest memory.
        for &a in args {
            if matches!(self.address_space(a), AddressSpace::Env { .. }) {
                continue;
            }
            if self.points_into(a, slot, bytes) {
                return false;
            }
        }
        true
    }

    /// The entry-block value loaded from the CPU-state home `home`.
    fn entry_home(&self, home: i64) -> Option<ValueId> {
        let entry = self.f.entry?;
        let insts = &self.f.blocks[entry.0 as usize].insts;
        insts.iter().copied().find(|&i| {
            matches!(
                self.f.inst(i),
                Some(Inst::Load { ty, ptr, .. })
                    if ty.int_bits() == Some(64)
                        && self.address_space(*ptr) == AddressSpace::Env { off: home }
            )
        })
    }

    /// The value most recently stored to the CPU-state home `home` before
    /// `at`, in `at`'s own block. A call in between may have rewritten the
    /// state, and a block boundary is not followed (both are "unsure").
    fn home_value_before(&self, at: ValueId, home: i64) -> Option<ValueId> {
        let b = self.block_of(at)?;
        let insts = &self.f.blocks[b.0 as usize].insts;
        let pos = insts.iter().position(|&i| i == at)?;
        for &i in insts[..pos].iter().rev() {
            match self.f.inst(i) {
                Some(Inst::Store { ty, value, ptr, .. })
                    if ty.int_bits() == Some(64)
                        && self.address_space(*ptr) == AddressSpace::Env { off: home } =>
                {
                    return Some(*value);
                }
                Some(Inst::Call { .. }) => return None,
                _ => {}
            }
        }
        None
    }

    /// Whether the address value `v` can be a byte inside `[slot, slot+bytes)`.
    fn points_into(&self, v: ValueId, slot: &AddressSpace, bytes: u64) -> bool {
        let AddressSpace::Guest {
            base: slot_base,
            off: slot_off,
        } = *slot
        else {
            return false;
        };
        match self.address_space(v) {
            AddressSpace::Env { .. } => false,
            AddressSpace::Guest {
                base,
                off,
            } => {
                if base != slot_base {
                    return true;
                }
                let (o, lo) = (off as i64, slot_off as i64);
                (lo as i128) <= (o as i128) && (o as i128) < lo as i128 + bytes as i128
            }
            AddressSpace::Local { .. } => true,
        }
    }

    /// The base value an expression is a zero-extended low-bit projection of,
    /// and how many low bits it keeps.
    ///
    /// Only bit-preserving shape is followed: representation casts, `zext`,
    /// `trunc`, and `and` with a run of low ones. After each step the original
    /// expression equals `base & (2^bits - 1)` zero-extended to its type, so
    /// two expressions with the same base are equal in their low `bits` bits.
    /// `sext` is refused: it copies the sign bit upward, which is not a
    /// projection of the source's bits.
    fn peel_bit_source(&self, v: ValueId, follow_loads: bool) -> Option<(ValueId, u32)> {
        let mut cur = v;
        let mut bits = self.width_of(v)?;
        for _ in 0..16 {
            match self.f.inst(cur) {
                Some(Inst::Cast { value, .. }) => cur = *value,
                Some(Inst::Zext { from, value, .. }) => {
                    bits = bits.min(from.int_bits()?);
                    cur = *value;
                }
                Some(Inst::Trunc { to, value, .. }) => {
                    bits = bits.min(to.int_bits()?);
                    cur = *value;
                }
                Some(Inst::Sext { .. }) => return None,
                Some(Inst::Bin {
                    op: BinOp::And,
                    ty,
                    lhs,
                    rhs,
                }) => {
                    let (k, other) = match (self.const_value(*lhs), self.const_value(*rhs)) {
                        (_, Some(k)) => (k, *lhs),
                        (Some(k), _) => (k, *rhs),
                        _ => break,
                    };
                    let m = k & biara_ir::analysis::mask(ty.int_bits()?);
                    // A mask with gaps is not a projection of the low bits.
                    if m == 0 || m & m.wrapping_add(1) != 0 {
                        break;
                    }
                    bits = bits.min(m.count_ones());
                    cur = other;
                }
                Some(Inst::Load { ty, .. }) if follow_loads => match self.reaching_value(cur) {
                    Some(stored) => {
                        // The walk only forwards a store of the load's width,
                        // so the load is the identity on the bits it reads.
                        bits = bits.min(ty.int_bits()?);
                        cur = stored;
                    }
                    None => break,
                },
                _ => break,
            }
        }
        Some((cur, bits))
    }

    /// Whether two expressions are the same bit pattern: same zero-extended
    /// low-bit projection of the same base. Used to fold `x - x` and `x ^ x`,
    /// which is how a "computed" arm length of `n - n` and `n - n + 64`
    /// becomes 0 and 64 again after spilling and reloading `n`.
    fn same_bits(&self, a: ValueId, b: ValueId) -> bool {
        match (
            self.peel_bit_source(a, true),
            self.peel_bit_source(b, true),
        ) {
            (Some((base_a, bits_a)), Some((base_b, bits_b))) => {
                base_a == base_b && bits_a == bits_b
            }
            _ => false,
        }
    }

    /// When a comparison operand `side` constrains `value`.
    ///
    /// Both must reduce to the same base value with at least `value`'s whole
    /// width retained, so `value == side mod 2^width(value)`. The comparison
    /// region may then be narrowed to the query's width. Without the retained
    /// width check, `and x, 0xff` compared against 7 would wrongly bound all
    /// of `x`; without the same-base check, unrelated values would share a
    /// guard.
    fn guard_equivalent(
        &self,
        side: ValueId,
        value: ValueId,
        limit: Option<u32>,
    ) -> Option<u32> {
        let wv = self
            .width_of(value)?
            .min(limit.unwrap_or(u32::MAX));
        // Two shapes both count:
        // - keep reloads as loads and prove the slots agree (`same_reload`);
        // - follow a unique reaching store and compare the stored values.
        // The second is what relates a guard on a reloaded counter to an
        // expression computed from a later reload of the same slot.
        let check = |side_base: ValueId,
                     side_bits: u32,
                     value_base: ValueId,
                     value_bits: u32| {
            (side_base == value_base || self.same_reload(side_base, value_base))
                && side_bits >= wv
                && value_bits >= wv
        };
        let nofollow = match (
            self.peel_bit_source(side, false),
            self.peel_bit_source(value, false),
        ) {
            (Some((sb, sbits)), Some((vb, vbits))) => check(sb, sbits, vb, vbits),
            _ => false,
        };
        let follow = match (
            self.peel_bit_source(side, true),
            self.peel_bit_source(value, true),
        ) {
            (Some((sb, sbits)), Some((vb, vbits))) => check(sb, sbits, vb, vbits),
            _ => false,
        };
        (nofollow || follow).then_some(wv)
    }

    /// Whether `v` is provably 0 or 1, so "non-zero" is exactly its low bit.
    fn is_boolean(&self, v: ValueId, depth: u32) -> bool {
        if depth == 0 || !self.in_arena(v) {
            return false;
        }
        match self.f.value(v) {
            Value::Const(Constant::Zero) => true,
            Value::Const(c) => c.as_u128().is_some_and(|k| k <= 1),
            Value::Param { .. } => false,
            Value::Inst(inst) => match inst {
                // An integer comparison always produces `i1`; `ty` is the
                // operand type.
                Inst::Icmp { .. } => true,
                Inst::Zext { from, value, .. } => {
                    from.int_bits() == Some(1) || self.is_boolean(*value, depth - 1)
                }
                Inst::Trunc { to, value, .. } => {
                    to.int_bits() == Some(1) || self.is_boolean(*value, depth - 1)
                }
                Inst::Cast { value, .. } | Inst::Freeze { value, .. } => {
                    self.is_boolean(*value, depth - 1)
                }
                Inst::Bin {
                    op: BinOp::And,
                    ty,
                    lhs,
                    rhs,
                } => {
                    let (k, other) = match (self.const_value(*lhs), self.const_value(*rhs)) {
                        (_, Some(k)) => (k, *lhs),
                        (Some(k), _) => (k, *rhs),
                        _ => {
                            return self.is_boolean(*lhs, depth - 1)
                                && self.is_boolean(*rhs, depth - 1)
                        }
                    };
                    let k = k & biara_ir::analysis::mask(ty.int_bits().unwrap_or(1));
                    k == 1 || (k & 1 == 1 && self.is_boolean(other, depth - 1))
                }
                Inst::Bin {
                    op: BinOp::Or | BinOp::Xor,
                    lhs,
                    rhs,
                    ..
                } => {
                    self.is_boolean(*lhs, depth - 1) && self.is_boolean(*rhs, depth - 1)
                }
                Inst::Bin {
                    op: BinOp::Shl | BinOp::Lshr | BinOp::Ashr,
                    lhs,
                    rhs,
                    ..
                } => {
                    self.const_value(*rhs) == Some(0) && self.is_boolean(*lhs, depth - 1)
                }
                Inst::Un { op: biara_ir::UnOp::Not, ty, .. } => ty.int_bits() == Some(1),
                Inst::Phi { incoming, .. } => incoming
                    .iter()
                    .all(|(value, _)| self.is_boolean(*value, depth - 1)),
                Inst::Select { yes, no, .. } => {
                    self.is_boolean(*yes, depth - 1) && self.is_boolean(*no, depth - 1)
                }
                Inst::Load { .. } => self.reaching_values(v).is_some_and(|values| {
                    !values.is_empty()
                        && values
                            .iter()
                            .all(|&stored| self.is_boolean(stored, depth - 1))
                }),
                _ => false,
            },
        }
    }

    /// Every bit-0 value a boolean expression can take.
    ///
    /// A set, not one fact: a merge or a reload with several reaching stores
    /// contributes one alternative per path. `Const(false)` and
    /// `Const(true)` alternatives are concrete; an `Unknown` alternative
    /// means the bit is not proven and, if it survives the branch filter,
    /// blocks every conclusion.
    fn bit_origins(
        &self,
        v: ValueId,
        depth: u32,
        budget: &mut u32,
        seen: &mut Vec<ValueId>,
    ) -> Vec<BitFact> {
        if depth == 0 || *budget == 0 || !self.in_arena(v) || seen.contains(&v) {
            return vec![BitFact::Unknown];
        }
        *budget -= 1;
        match self.f.value(v) {
            Value::Const(Constant::Zero) => vec![BitFact::Const(false)],
            Value::Const(c) => match c.as_u128() {
                Some(k) => vec![BitFact::Const(k & 1 != 0)],
                None => vec![BitFact::Unknown],
            },
            Value::Param { .. } => vec![BitFact::Unknown],
            Value::Inst(inst) => match inst {
                Inst::Icmp { .. } => vec![BitFact::Cmp(v, false)],
                Inst::Trunc { value, .. }
                | Inst::Zext { value, .. }
                | Inst::Sext { value, .. }
                | Inst::Cast { value, .. }
                | Inst::Freeze { value, .. } => self.bit_origins(*value, depth - 1, budget, seen),
                Inst::Un { op: biara_ir::UnOp::Neg, value, .. } => {
                    // Two's-complement negation preserves the low bit.
                    self.bit_origins(*value, depth - 1, budget, seen)
                }
                Inst::Un { op: biara_ir::UnOp::Not, value, .. } => self
                    .bit_origins(*value, depth - 1, budget, seen)
                    .into_iter()
                    .map(invert_fact)
                    .collect(),
                Inst::Bin {
                    op,
                    ty,
                    lhs,
                    rhs,
                } => {
                    let constant = self.const_value(*rhs);
                    match (op, constant) {
                        (BinOp::And, Some(k)) => {
                            if k & 1 == 0 {
                                vec![BitFact::Const(false)]
                            } else {
                                self.bit_origins(*lhs, depth - 1, budget, seen)
                            }
                        }
                        (BinOp::Or, Some(k)) => {
                            if k & 1 == 1 {
                                vec![BitFact::Const(true)]
                            } else {
                                self.bit_origins(*lhs, depth - 1, budget, seen)
                            }
                        }
                        (BinOp::Xor, Some(k)) => {
                            let out = self.bit_origins(*lhs, depth - 1, budget, seen);
                            if k & 1 == 1 {
                                out.into_iter().map(invert_fact).collect()
                            } else {
                                out
                            }
                        }
                        (BinOp::Shl, Some(k)) => {
                            if k == 0 {
                                self.bit_origins(*lhs, depth - 1, budget, seen)
                            } else {
                                vec![BitFact::Const(false)]
                            }
                        }
                        (BinOp::Lshr | BinOp::Ashr, Some(0)) => {
                            self.bit_origins(*lhs, depth - 1, budget, seen)
                        }
                        (BinOp::Lshr | BinOp::Ashr, Some(_)) => vec![BitFact::Unknown],
                        _ if ty.int_bits().is_some() => {
                            let left = self.bit_origins(*lhs, depth - 1, budget, seen);
                            let right = self.bit_origins(*rhs, depth - 1, budget, seen);
                            let combine: fn(BitFact, BitFact) -> BitFact = match op {
                                BinOp::And | BinOp::Mul => and_fact,
                                BinOp::Or => or_fact,
                                BinOp::Xor | BinOp::Add | BinOp::Sub => xor_fact,
                                _ => return vec![BitFact::Unknown],
                            };
                            combine_facts(&left, &right, combine)
                        }
                        _ => vec![BitFact::Unknown],
                    }
                }
                Inst::Load { .. } => {
                    let Some(values) = self.reaching_values(v) else {
                        return vec![BitFact::Unknown];
                    };
                    seen.push(v);
                    let mut out = Vec::new();
                    for stored in values {
                        for fact in self.bit_origins(stored, depth - 1, budget, seen) {
                            push_fact(&mut out, fact);
                        }
                    }
                    seen.pop();
                    if out.is_empty() {
                        out.push(BitFact::Unknown);
                    }
                    out
                }
                Inst::Phi { incoming, .. } => {
                    seen.push(v);
                    let mut out = Vec::new();
                    for (arm, _) in incoming {
                        for fact in self.bit_origins(*arm, depth - 1, budget, seen) {
                            push_fact(&mut out, fact);
                        }
                    }
                    seen.pop();
                    if out.is_empty() {
                        out.push(BitFact::Unknown);
                    }
                    out
                }
                Inst::Select { yes, no, .. } => {
                    let mut out = Vec::new();
                    for fact in self
                        .bit_origins(*yes, depth - 1, budget, seen)
                        .into_iter()
                        .chain(self.bit_origins(*no, depth - 1, budget, seen))
                    {
                        push_fact(&mut out, fact);
                    }
                    out
                }
                _ => vec![BitFact::Unknown],
            },
        }
    }

    /// A range for `value` from a branch on the truth of a synthesized flag.
    ///
    /// `flag` must be provably boolean. Its bit-0 alternatives are filtered by
    /// the branch outcome: a constant alternative contradicting the outcome
    /// cannot be the reached path. The fact is returned only when every
    /// surviving alternative is the same comparison, so the bit provably
    /// equals that comparison on every path that reaches the edge. An
    /// `Unknown` or constant alternative, or two different comparisons, leave
    /// the walk without a fact rather than pick one arm.
    fn flag_bit_range(
        &self,
        value: ValueId,
        flag: ValueId,
        desired: bool,
        depth: u32,
        budget: &mut u32,
    ) -> Option<ConstantRange> {
        if depth == 0 || *budget == 0 || !self.is_boolean(flag, 10) {
            return None;
        }
        let mut facts = Vec::new();
        for fact in self.bit_origins(flag, 10, budget, &mut Vec::new()) {
            match fact {
                BitFact::Const(bit) if bit != desired => continue,
                fact => push_fact(&mut facts, fact),
            }
        }
        let mut chosen: Option<(ValueId, bool)> = None;
        for fact in facts {
            let BitFact::Cmp(cmp, inverted) = fact else {
                return None;
            };
            match chosen {
                None => chosen = Some((cmp, inverted)),
                Some((seen, seen_inverted)) if seen == cmp && seen_inverted == inverted => {}
                Some(_) => return None,
            }
        }
        let (cmp, inverted) = chosen?;
        let out = self.condition_range_inner(
            value,
            cmp,
            desired ^ inverted,
            depth / 2,
            budget,
            true,
            None,
        );
        out
    }

    /// Whether two loads from one slot provably read the same value: the first
    /// dominates the second, and no store or call that may write the slot can
    /// run between them. A store before the first load or after the second
    /// (including after the second in its own block) is not between.
    fn same_reload(&self, a: ValueId, b: ValueId) -> bool {
        let (Some(Inst::Load { ty: ta, ptr: pa, .. }), Some(Inst::Load { ty: tb, ptr: pb, .. })) =
            (self.f.inst(a), self.f.inst(b))
        else {
            return false;
        };
        if ta != tb {
            return false;
        }
        let slot = self.address_space(*pa);
        if slot != self.address_space(*pb) || matches!(slot, AddressSpace::Env { .. }) {
            return false;
        }
        let (Some(ba), Some(bb)) = (self.block_of(a), self.block_of(b)) else {
            return false;
        };
        if !self.doms.dominates(ba, bb) {
            return false;
        }
        let bits = ta.int_bits().unwrap_or(0);
        let bytes = u64::from(biara_ir::ty_bytes(ta));
        let position = |block: BlockId, value: ValueId| {
            self.f.blocks[block.0 as usize]
                .insts
                .iter()
                .position(|&i| i == value)
        };
        let (Some(a_pos), Some(b_pos)) = (position(ba, a), position(bb, b)) else {
            return false;
        };
        for write in &self.writes {
            let may_write = match write {
                SlotWrite::Store { ty, ptr, .. } => matches!(
                    self.store_effect(&slot, bits, bytes, ty, *ptr),
                    StoreEffect::Reaching | StoreEffect::Clobber
                ),
                SlotWrite::Call { call, .. } => match self.f.inst(*call) {
                    Some(Inst::Call { args, .. }) => {
                        !self.call_preserves_slot(*call, &slot, bytes, args)
                    }
                    // A call whose operands are unreadable is a write.
                    _ => true,
                },
            };
            if !may_write {
                continue;
            }
            let (block, pos) = write.at();
            // A write `a` cannot reach never follows `a`, and one that cannot
            // reach `b` never precedes `b`; either way it cannot sit between.
            if !self.reaches_block(ba, block) || !self.reaches_block(block, bb) {
                continue;
            }
            let before = if block == ba {
                pos < a_pos
            } else {
                self.doms.dominates(block, ba)
            };
            let after = if block == bb {
                pos > b_pos
            } else {
                self.doms.dominates(bb, block)
            };
            if !before && !after {
                return false;
            }
        }
        true
    }

    /// Whether `to` is reachable from `from` (counting equality).
    fn reaches_block(&self, from: BlockId, to: BlockId) -> bool {
        if from == to {
            return true;
        }
        let mut seen = vec![false; self.f.blocks.len()];
        let mut stack = vec![from];
        seen[from.0 as usize] = true;
        while let Some(b) = stack.pop() {
            let Some(term) = self.f.blocks[b.0 as usize].term.as_ref() else {
                continue;
            };
            for succ in biara_ir::successor_blocks(term) {
                if succ == to {
                    return true;
                }
                if !seen[succ.0 as usize] {
                    seen[succ.0 as usize] = true;
                    stack.push(succ);
                }
            }
        }
        false
    }

    /// Equate a comparison's reload with the queried reload when they are
    /// loads of the same slot with no may-write between them. Only the
    /// caller's `path_fact` justifies this without dominance (see
    /// [`Self::condition_range_inner`]); this helper checks the alias and
    /// ordering part, not availability.
    fn same_slot_equivalent(&self, side: ValueId, value: ValueId) -> Option<u32> {
        let wv = self.width_of(value)?;
        let (side_base, side_bits) = self.peel_bit_source(side, false)?;
        let (value_base, value_bits) = self.peel_bit_source(value, false)?;
        if side_bits < wv || value_bits < wv {
            return None;
        }
        self.same_slot_no_store_between(side_base, value_base)
            .then_some(wv)
    }

    /// Two loads of one guest slot with no may-write to that slot between
    /// them, in program order. A block that neither dominates nor is
    /// dominated is allowed only because the caller has a path fact pinning
    /// the comparison's arm; a write that is neither before `a` nor after
    /// `b` on every path rejects the pair.
    fn same_slot_no_store_between(&self, a: ValueId, b: ValueId) -> bool {
        let (Some(Inst::Load { ty: ta, ptr: pa, .. }), Some(Inst::Load { ty: tb, ptr: pb, .. })) =
            (self.f.inst(a), self.f.inst(b))
        else {
            return false;
        };
        if a == b || ta != tb {
            return false;
        }
        let slot = self.address_space(*pa);
        if slot != self.address_space(*pb) || matches!(slot, AddressSpace::Env { .. }) {
            return false;
        }
        let (Some(ba), Some(bb)) = (self.block_of(a), self.block_of(b)) else {
            return false;
        };
        // `b` must not precede `a`.
        if ba != bb && self.doms.dominates(bb, ba) {
            return false;
        }
        let position = |block: BlockId, value: ValueId| {
            self.f.blocks[block.0 as usize]
                .insts
                .iter()
                .position(|&i| i == value)
        };
        let (Some(a_pos), Some(b_pos)) = (position(ba, a), position(bb, b)) else {
            return false;
        };
        if ba == bb && a_pos >= b_pos {
            return false;
        }
        let bits = ta.int_bits().unwrap_or(0);
        let bytes = u64::from(biara_ir::ty_bytes(ta));
        for write in &self.writes {
            let may_write = match write {
                SlotWrite::Store { ty, ptr, .. } => matches!(
                    self.store_effect(&slot, bits, bytes, ty, *ptr),
                    StoreEffect::Reaching | StoreEffect::Clobber
                ),
                SlotWrite::Call { call, .. } => match self.f.inst(*call) {
                    Some(Inst::Call { args, .. }) => {
                        !self.call_preserves_slot(*call, &slot, bytes, args)
                    }
                    _ => true,
                },
            };
            if !may_write {
                continue;
            }
            let (block, pos) = write.at();
            if !self.reaches_block(ba, block) || !self.reaches_block(block, bb) {
                continue;
            }
            let before = if block == ba {
                pos < a_pos
            } else {
                self.doms.dominates(block, ba)
            };
            let after = if block == bb {
                pos > b_pos
            } else {
                self.doms.dominates(bb, block)
            };
            if !before && !after {
                return false;
            }
        }
        true
    }

    fn same_masked_value(&self, left: ValueId, right: ValueId) -> bool {
        let masked = |id| match self.f.inst(id) {
            Some(Inst::Bin { op: BinOp::And, lhs, rhs, .. }) => self
                .const_value(*rhs)
                .map(|mask| (*lhs, mask))
                .or_else(|| self.const_value(*lhs).map(|mask| (*rhs, mask))),
            _ => None,
        };
        let normalize = |id| {
            let (mut source, mut mask) = masked(id)?;
            for _ in 0..8 {
                let Some((next, inner_mask)) = masked(source) else {
                    break;
                };
                source = next;
                mask &= inner_mask;
            }
            Some((source, mask))
        };
        self.f.ty(left) == self.f.ty(right)
            && normalize(left).is_some_and(|term| normalize(right) == Some(term))
    }

    pub fn guard_range(&self, value: ValueId, block: BlockId) -> Option<ConstantRange> {
        let mut b = block;
        for _ in 0..16 {
            let p = self.single_pred[b.0 as usize]?;
            let (cond, yes, no) = match self.f.blocks[p.0 as usize].term.as_ref()? {
                Terminator::CondBr { cond, yes, no } => (*cond, *yes, *no),
                Terminator::Br(target) if *target == b => {
                    b = p;
                    continue;
                }
                _ => return None,
            };
            let taken = if yes == b {
                true
            } else if no == b {
                false
            } else {
                return None;
            };
            let mut budget = VISITS;
            if let Some(range) = self.condition_range(value, cond, taken, DEPTH, &mut budget) {
                if !range.full {
                    return Some(range);
                }
            }
            b = p;
        }
        None
    }

    /// [`Self::guard_range`] projected to the low `limit` bits of `value`.
    /// A 32-bit comparison can bound the low half of a 64-bit reload; the
    /// result's width is `limit`, and it says nothing about the upper bits.
    fn guard_range_limited(
        &self,
        value: ValueId,
        block: BlockId,
        limit: u32,
    ) -> Option<ConstantRange> {
        let mut b = block;
        for _ in 0..16 {
            let p = self.single_pred[b.0 as usize]?;
            let (cond, yes, no) = match self.f.blocks[p.0 as usize].term.as_ref()? {
                Terminator::CondBr { cond, yes, no } => (*cond, *yes, *no),
                Terminator::Br(target) if *target == b => {
                    b = p;
                    continue;
                }
                _ => return None,
            };
            let taken = if yes == b {
                true
            } else if no == b {
                false
            } else {
                return None;
            };
            let mut budget = VISITS;
            if let Some(range) = self.condition_range_inner(
                value, cond, taken, DEPTH, &mut budget, false, Some(limit),
            ) {
                if !range.full && range.width == limit {
                    return Some(range);
                }
            }
            b = p;
        }
        None
    }

    /// Low `bits` of `value`, as a range of that width.
    ///
    /// Wrapping arithmetic below `bits` depends only on the low `bits` of its
    /// operands, so a guard that bounds a masked comparison (for example a
    /// 32-bit `and(load, 0xffffffff)` checked against a constant) bounds the
    /// masked form of the same value. Add/Sub/Mul/And/Or/Xor preserve this
    /// property; shifts would need bits beyond the requested window and fall
    /// back to the generic walk.
    fn expression_range_masked(
        &self,
        value: ValueId,
        bits: u32,
        block: BlockId,
        depth: u32,
        budget: &mut u32,
    ) -> Option<ConstantRange> {
        if bits == 0 || bits > 128 || depth == 0 || *budget == 0 {
            return None;
        }
        *budget -= 1;
        let m = biara_ir::analysis::mask(bits);
        if let Some(c) = self.const_value(value) {
            return Some(ConstantRange::single(c & m, bits));
        }
        if let Some(range) = self
            .guard_range_limited(value, block, bits)
            .filter(|r| !r.full)
        {
            return Some(range);
        }
        match self.f.inst(value)? {
            Inst::Load { .. } => {
                let origins = self.reaching_origins(value)?;
                let mut out: Option<ConstantRange> = None;
                for (stored, store_block) in origins {
                    let source = self.expression_range_masked(
                        stored,
                        bits,
                        store_block,
                        depth - 1,
                        budget,
                    )?;
                    out = Some(match out {
                        None => source,
                        Some(prev) => hull_range(prev, source),
                    });
                }
                out
            }
            Inst::Zext { value, .. }
            | Inst::Sext { value, .. }
            | Inst::Trunc { value, .. }
            | Inst::Cast { value, .. }
            | Inst::Freeze { value, .. } => self
                .expression_range_masked(*value, bits, block, depth - 1, budget),
            Inst::Phi { incoming, .. } => {
                let mut out: Option<ConstantRange> = None;
                for (arm, _) in incoming {
                    let source =
                        self.expression_range_masked(*arm, bits, block, depth - 1, budget)?;
                    out = Some(match out {
                        None => source,
                        Some(prev) => hull_range(prev, source),
                    });
                }
                out
            }
            Inst::Select { cond, yes, no, .. } => {
                let yes = self
                    .condition_range_inner(
                        *yes,
                        *cond,
                        true,
                        depth - 1,
                        budget,
                        false,
                        Some(bits),
                    )
                    .or_else(|| {
                        self.expression_range_masked(*yes, bits, block, depth - 1, budget)
                    })
                    .unwrap_or_else(|| ConstantRange::full(bits));
                let no = self
                    .condition_range_inner(
                        *no,
                        *cond,
                        false,
                        depth - 1,
                        budget,
                        false,
                        Some(bits),
                    )
                    .or_else(|| {
                        self.expression_range_masked(*no, bits, block, depth - 1, budget)
                    })
                    .unwrap_or_else(|| ConstantRange::full(bits));
                Some(hull_range(yes, no))
            }
            Inst::Bin { op, lhs, rhs, .. } => {
                let l = self.expression_range_masked(*lhs, bits, block, depth - 1, budget)?;
                let r = self.expression_range_masked(*rhs, bits, block, depth - 1, budget)?;
                Some(match op {
                    BinOp::Add => l.add(&r),
                    BinOp::Sub => l.sub(&r),
                    BinOp::Mul => {
                        if !l.full && !r.full && l.hi * r.hi <= m {
                            l.multiply(&r)
                        } else {
                            ConstantRange::full(bits)
                        }
                    }
                    BinOp::And => exact_bitwise(&l, &r, |a, b| a & b)
                        .or_else(|| and_low_mask(&l, &r))
                        .unwrap_or_else(|| ConstantRange::full(bits)),
                    BinOp::Or => exact_bitwise(&l, &r, |a, b| a | b)
                        .unwrap_or_else(|| ConstantRange::full(bits)),
                    BinOp::Xor => exact_bitwise(&l, &r, |a, b| a ^ b)
                        .unwrap_or_else(|| ConstantRange::full(bits)),
                    _ => return None,
                })
            }
            _ => None,
        }
    }

    /// Whether a guard compares a value to a reload of the same guest slot,
    /// including the x86 `and(lshr(reg, 0), 0xffffffff)` shape. This is used
    /// only by the relative-table resolver; call-argument inference keeps the
    /// stricter [`Self::same_under_casts`] so unrelated reloads cannot merge.
    pub fn relative_same_under_casts(&self, a: ValueId, b: ValueId) -> bool {
        let a = self.relative_peel(a);
        let b = self.relative_peel(b);
        a == b
            || matches!(
                (self.f.inst(a), self.f.inst(b)),
                (
                    Some(Inst::Load { ptr: pa, .. }),
                    Some(Inst::Load { ptr: pb, .. })
                ) if pa == pb
            )
    }

    /// A guard on any relative-equivalent reload also bounds `value`.
    pub fn relative_guard_range(
        &self,
        value: ValueId,
        block: BlockId,
    ) -> Option<ConstantRange> {
        if let Some(range) = self.guard_range(value, block) {
            return Some(range);
        }
        for (i, _) in self.f.values.iter().enumerate() {
            let other = ValueId(i as u32);
            if other == value || !self.relative_same_under_casts(value, other) {
                continue;
            }
            if let Some(range) = self.guard_range(other, block) {
                return Some(range);
            }
        }
        None
    }

    fn relative_peel(&self, mut v: ValueId) -> ValueId {
        for _ in 0..12 {
            match self.f.inst(v) {
                Some(Inst::Zext { value, .. })
                | Some(Inst::Sext { value, .. })
                | Some(Inst::Trunc { value, .. })
                | Some(Inst::Cast { value, .. }) => v = *value,
                Some(Inst::Load { ptr, .. }) => {
                    // Guest-stack reloads use the same reaching-store analysis
                    // as the range walk; builder-local allocas keep their
                    // constant-pointer identity.
                    let stored = if is_local_slot(self.f, *ptr) {
                        self.relative_store_into(*ptr, v)
                    } else {
                        self.reaching_value(v)
                    };
                    match stored {
                        Some(w) => v = w,
                        None => return v,
                    }
                }
                Some(Inst::Bin {
                    op: BinOp::Lshr,
                    lhs,
                    rhs,
                    ..
                }) if self.const_value(*rhs) == Some(0) => v = *lhs,
                Some(Inst::Bin {
                    op: BinOp::And,
                    lhs,
                    rhs,
                    ..
                }) => match (self.const_value(*lhs), self.const_value(*rhs)) {
                    (_, Some(0xffff_ffff)) => v = *lhs,
                    (Some(0xffff_ffff), _) => v = *rhs,
                    _ => return v,
                },
                _ => return v,
            }
        }
        v
    }

    fn relative_store_into(&self, slot: ValueId, at: ValueId) -> Option<ValueId> {
        fn is_slot(f: &Function, v: ValueId) -> bool {
            match f.inst(v) {
                Some(Inst::Alloca { .. }) => true,
                Some(Inst::Gep { base, .. }) => is_slot(f, *base),
                _ => false,
            }
        }
        if !is_slot(self.f, slot) {
            return None;
        }
        fn store_in(
            f: &Function,
            slot: ValueId,
            block: BlockId,
            at: Option<ValueId>,
        ) -> Option<ValueId> {
            let insts = &f.blocks[block.0 as usize].insts;
            let end = match at {
                Some(a) => insts.iter().position(|&i| i == a)?,
                None => insts.len(),
            };
            insts[..end].iter().rev().find_map(|&i| match f.inst(i) {
                Some(Inst::Store { ptr, value, .. }) if *ptr == slot => Some(*value),
                _ => None,
            })
        }
        let b = self.block_of(at)?;
        if let Some(v) = store_in(self.f, slot, b, Some(at)) {
            return Some(v);
        }
        let mut seen = vec![b];
        let mut pending = vec![b];
        let mut agreed = None;
        while let Some(block) = pending.pop() {
            let entry = Some(block) == self.f.entry;
            if let Some(v) = store_in(self.f, slot, block, None) {
                match agreed {
                    None => agreed = Some(v),
                    Some(a) if a == v => {}
                    Some(_) => return None,
                }
                if entry {
                    break;
                }
                continue;
            }
            if entry {
                return None;
            }
            for &p in &self.f.blocks[block.0 as usize].preds {
                if !seen.contains(&p) {
                    seen.push(p);
                    pending.push(p);
                }
            }
        }
        agreed
    }

    /// Refine `value`'s range at `ctx` given the baseline `base`. Returns the
    /// intersection when non-empty and inside `base`, else `base`.
    pub fn refine(&self, value: ValueId, ctx: ValueId, base: ConstantRange) -> ConstantRange {
        let width = base.width;
        if width == 0 || width > 64 {
            return base;
        }
        let Some(block) = self.block_of(ctx) else {
            return base;
        };
        let mut budget = VISITS;
        let direct = self.apply_context_facts(value, block, base, &mut budget);
        let refined = if direct.full {
            self.expression_range(value, block, DEPTH, &mut budget)
                .unwrap_or(direct)
        } else {
            direct
        };
        // Only a narrowing inside the baseline is a fact.
        match base.intersect(&refined) {
            Some(r) if !r.full && r != base => r,
            _ => base,
        }
    }

    /// Transfer ranges from guarded operands through the expression used at
    /// this point. Unsupported operations and exhausted walks stay unknown.
    fn expression_range(
        &self,
        value: ValueId,
        block: BlockId,
        depth: u32,
        budget: &mut u32,
    ) -> Option<ConstantRange> {
        let width = self.width_of(value)?;
        if let Some(constant) = self.const_value(value) {
            return Some(ConstantRange::single(constant, width));
        }
        if *budget == 0 || depth == 0 {
            return None;
        }
        *budget -= 1;
        if let Some(range) = self
            .guard_range(value, block)
            .filter(|range| !range.full)
        {
            return Some(range);
        }
        let direct = self.apply_context_facts(value, block, ConstantRange::full(width), budget);
        if !direct.full {
            return Some(direct);
        }
        // An integer comparison produces an `i1`; its whole range is
        // `[0, 1]` regardless of the operand type. Without this arm a
        // `setcc`/`&&` chain (`zext(icmp ne x, 0) << 6`) stopped the walk and
        // left a length unbounded.
        if matches!(self.f.inst(value), Some(Inst::Icmp { .. })) {
            return Some(ConstantRange::new(0, 1, width));
        }
        // A `cmov`/`select` carries the branch condition into its arms. The
        // arm that is chosen only has to obey the condition's fact: for
        // `n < 32 ? n : 32` the first arm is `[0, 31]` and the second `32`,
        // so the select is `[0, 32]` instead of the full range of `n`.
        if let Some(Inst::Select { cond, yes, no, .. }) = self.f.inst(value) {
            let yes_range = self
                .condition_range(*yes, *cond, true, depth - 1, budget)
                .or_else(|| self.expression_range(*yes, block, depth - 1, budget))
                .unwrap_or_else(|| ConstantRange::full(width));
            let no_range = self
                .condition_range(*no, *cond, false, depth - 1, budget)
                .or_else(|| self.expression_range(*no, block, depth - 1, budget))
                .unwrap_or_else(|| ConstantRange::full(width));
            return Some(hull_range(yes_range, no_range));
        }
        if let Some(Inst::Zext { from, value, .. }) = self.f.inst(value) {
            let source_width = from.int_bits()?;
            let source = self.expression_range(*value, block, depth - 1, budget)?;
            // The source is already `source_width` bits wide, so widening cannot
            // move the endpoints; only clamp them to the source type.
            return Some(trunc_range(
                source,
                biara_ir::analysis::mask(source_width),
                width,
            ));
        }
        // `Trunc`, `Sext` and `Cast` reached `return None` below, which took the
        // whole expression with them. `x86_64` at `-O0` truncates to 32 bits
        // around every arithmetic step, so a length argument is `and(zext(trunc
        // (...)), 0xffffffff)` and no guard could ever reach the value inside
        // it. Narrowing is just a wrapped interval; a sign extension only stays
        // a single interval while the source sign is unknown.
        if let Some(Inst::Trunc { to, value, .. }) = self.f.inst(value) {
            let source = self.expression_range(*value, block, depth - 1, budget)?;
            let mask = biara_ir::analysis::mask(to.int_bits()?);
            return Some(trunc_range(source, mask, width));
        }
        if let Some(Inst::Sext { from, value, .. }) = self.f.inst(value) {
            let source = self.expression_range(*value, block, depth - 1, budget)?;
            let source_bits = from.int_bits().filter(|b| *b > 0 && *b <= 128)?;
            let out_mask = biara_ir::analysis::mask(width);
            let sign = 1u128 << (source_bits - 1);
            if source.full || (source.lo < sign && source.hi >= sign) {
                // Spans the sign bit, so the widened value is not one interval.
                return Some(ConstantRange::new(0, out_mask, width));
            }
            let high = !biara_ir::analysis::mask(source_bits);
            let lo = (source.lo | high) & out_mask;
            let hi = (source.hi | high) & out_mask;
            return Some(if lo <= hi {
                ConstantRange::new(lo, hi, width)
            } else {
                ConstantRange::new(0, out_mask, width)
            });
        }
        // A `Cast` between equal-width integers is a relabelling, so the same
        // interval carries over. Anything wider or narrower is handled by the
        // `Trunc`/`Sext`/`Zext` arms above.
        if let Some(Inst::Cast { to, value, .. }) = self.f.inst(value) {
            let source = self.expression_range(*value, block, depth - 1, budget)?;
            let mask = biara_ir::analysis::mask(to.int_bits()?);
            return Some(trunc_range(source, mask, width));
        }
        // A spilled register is reloaded from its slot, so the chain that
        // carries the guard ends at a `Load` rather than at the incoming
        // register. The reaching store is the value the guard was established
        // on; without this arm every reloaded length expression stayed a full
        // range. Both the builder's local allocas and guest-stack slots
        // (`inttoptr(add(sp, k))`, recomputed per access at `-O0`) are
        // followed; the guest walk only forwards when one store reaches the
        // load with no intervening clobber.
        if let Some(Inst::Load { ty, ptr, .. }) = self.f.inst(value) {
            let mask = biara_ir::analysis::mask(ty.int_bits()?);
            // Builder-local allocas and guest-stack slots both take the value
            // of a store that reaches the load. The walk proves its answer:
            // a store that may alias the slot (a different guest base, an
            // unknown address) or a may-write call returns `None`, and a path
            // with no store returns `None`. Distinct `alloca` roots are
            // distinct objects, so unrelated local stores are disjoint.
            // Reloads may reach different stores on different arms; their
            // ranges hull: every execution reads one of them, so a contiguous
            // interval covering all is sound.
            // An unresolvable load (a clobber, or a CPU-state home read
            // through `env`) is still an unknown of its own type; report the
            // full width so an enclosing mask can bound the result instead of
            // throwing away the whole expression.
            let origins = match self.reaching_origins(value) {
                Some(origins) => origins,
                None => return Some(ConstantRange::full(width)),
            };
            let mut hull: Option<ConstantRange> = None;
            for (stored, store_block) in origins {
                // Evaluate each alternative where it was written: a guard on
                // the edge into the store bounds the captured value even when
                // that edge does not dominate the load (a loop body).
                let source = self.expression_range(stored, store_block, depth - 1, budget)?;
                let source = trunc_range(source, mask, width);
                hull = Some(match hull {
                    None => source,
                    Some(prev) => hull_range(prev, source),
                });
            }
            return hull;
        }
        if let Some(Inst::Bin {
            op: BinOp::And,
            ty,
            lhs,
            rhs,
        }) = self.f.inst(value)
        {
            if let Some(width) = ty.int_bits() {
                let knowledge = match (self.const_value(*lhs), self.const_value(*rhs)) {
                    (_, Some(k)) => Some((k, *lhs)),
                    (Some(k), _) => Some((k, *rhs)),
                    _ => None,
                };
                if let Some((k, other)) = knowledge {
                    let k = k & biara_ir::analysis::mask(width);
                    let bits = k.count_ones();
                    if k != 0 && k & k.wrapping_add(1) == 0 && bits < width {
                        if let Some(narrow) = self.expression_range_masked(
                            other,
                            bits,
                            block,
                            depth - 1,
                            budget,
                        ) {
                            return Some(ConstantRange::new(narrow.lo, narrow.hi, width));
                        }
                    }
                }
            }
        }
        let Some(Inst::Bin { op, lhs, rhs, .. }) = self.f.inst(value) else {
            return None;
        };
        // `x - x` and `x ^ x` are zero even when `x` itself has no bound. Two
        // reloads of the same spill are the same bit pattern; without this a
        // length written as `n - n` on one arm stayed full instead of 0.
        if matches!(op, BinOp::Sub | BinOp::Xor) && self.same_bits(*lhs, *rhs) {
            return Some(ConstantRange::single(0, width));
        }
        let lhs = self.expression_range(*lhs, block, depth - 1, budget)?;
        let rhs = self.expression_range(*rhs, block, depth - 1, budget)?;
        if lhs.width != width || rhs.width != width {
            return None;
        }
        Some(match op {
            BinOp::Add => lhs.add(&rhs),
            BinOp::Sub => lhs.sub(&rhs),
            BinOp::Mul => {
                let mask = biara_ir::analysis::mask(width);
                if !lhs.full
                    && !rhs.full
                    && lhs.lo <= lhs.hi
                    && rhs.lo <= rhs.hi
                    && lhs.hi * rhs.hi <= mask
                {
                    lhs.multiply(&rhs)
                } else {
                    ConstantRange::full(width)
                }
            }
            BinOp::And => exact_bitwise(&lhs, &rhs, |a, b| a & b)
                .or_else(|| and_low_mask(&lhs, &rhs))
                .unwrap_or_else(|| ConstantRange::full(width)),
            // A shift compiles `n * 2` and every table index scaling. Without
            // this arm the whole chain above it evaluates to nothing, because
            // an unhandled op returns `None` and `refine` then reports a full
            // range, so no `Arg::Range` is ever produced for a masked length.
            BinOp::Shl => {
                shl_bounded(&lhs, &rhs, width).unwrap_or_else(|| ConstantRange::full(width))
            }
            BinOp::Lshr => {
                shr_bounded(&lhs, &rhs, width).unwrap_or_else(|| ConstantRange::full(width))
            }
            BinOp::Or => exact_bitwise(&lhs, &rhs, |a, b| a | b)
                .unwrap_or_else(|| ConstantRange::full(width)),
            BinOp::Xor => exact_bitwise(&lhs, &rhs, |a, b| a ^ b)
                .unwrap_or_else(|| ConstantRange::full(width)),
            _ => return None,
        })
    }

    /// Intersect `r` with what must hold on entry to `block`.
    fn apply_context_facts(
        &self,
        value: ValueId,
        block: BlockId,
        r: ConstantRange,
        budget: &mut u32,
    ) -> ConstantRange {
        let mut cur = r;
        let mut node = Some(block);
        let mut steps = 0;
        while let Some(b) = node {
            if steps >= DEPTH || *budget == 0 {
                break;
            }
            steps += 1;
            if b != block {
                // The guard block's own edge into the region that reaches
                // `block`, not necessarily straight into `block` (a guard can
                // dominate a merge several blocks later).
                if let Some(next) = self.edge_child(b, block) {
                    if let Some(edge) = self.edge_range(value, b, next) {
                        cur = match cur.intersect(&edge) {
                            Some(n) => n,
                            None => cur,
                        };
                    }
                }
            }
            node = self.doms.idom(b);
        }
        cur
    }

    /// The successor of `from` that every path to `to` must enter.
    ///
    /// It is the dominator-tree child on the way to `to`, and it must have
    /// `from` as its only predecessor. Dominance alone already says every path
    /// passes it; the single-predecessor check is what proves the edge out of
    /// `from` is the one that was taken, so the branch outcome held on every
    /// path rather than on one arm that later rejoins.
    fn edge_child(&self, from: BlockId, to: BlockId) -> Option<BlockId> {
        let child = *self
            .doms
            .children(from)
            .iter()
            .find(|&&c| self.doms.dominates(c, to))?;
        let preds = &self.f.blocks[child.0 as usize].preds;
        (preds.len() == 1 && preds.contains(&from)).then_some(child)
    }

    /// The range of `value` implied by taking the edge `from -> to`.
    fn edge_range(&self, value: ValueId, from: BlockId, to: BlockId) -> Option<ConstantRange> {
        let width = self.width_of(value)?;
        match self.f.blocks[from.0 as usize].term.as_ref().unwrap_or(&Terminator::Unreachable) {
            Terminator::CondBr { cond, yes, no } => {
                if yes == no {
                    return None;
                }
                let taken = *yes == to;
                if !taken && *no != to {
                    return None;
                }
                let mut budget = VISITS;
                self.condition_range(value, *cond, taken, DEPTH, &mut budget)
            }
            Terminator::Switch {
                value: cond,
                default,
                cases,
            } => {
                if *cond != value {
                    return None;
                }
                let is_default = *default == to;
                let mut found: Option<ConstantRange> = None;
                let mut count = 0usize;
                for (k, target) in cases {
                    if is_default && *target == to {
                        return None;
                    }
                    if !is_default && *target != to {
                        continue;
                    }
                    let single = ConstantRange::single(*k, width);
                    found = Some(match found {
                        None => single,
                        Some(prev) => prev.union_with(&single).unwrap_or(prev),
                    });
                    count += 1;
                }
                let found = found?;
                if is_default {
                    // Only invert an exact case union; hull gaps are reachable.
                    let m = biara_ir::analysis::mask(width);
                    let span = (found.hi.wrapping_sub(found.lo) & m).wrapping_add(1);
                    if found.full || span != cases.len() as u128 {
                        return None;
                    }
                    return Some(found.inverse());
                }
                let _ = count;
                Some(found)
            }
            _ => None,
        }
    }

    /// The range of `value` implied by `cond` having outcome `taken`.
    fn condition_range(
        &self,
        value: ValueId,
        cond: ValueId,
        taken: bool,
        depth: u32,
        budget: &mut u32,
    ) -> Option<ConstantRange> {
        self.condition_range_inner(value, cond, taken, depth, budget, false, None)
    }

    /// As [`Self::condition_range`], with `path_fact` set when the caller
    /// already proved that this comparison executed on the taken path (the
    /// flag-bit derivation in [`Self::flag_bit_range`]). Only then may a
    /// reload of the comparison's slot be equated with the compared reload
    /// without ordinary dominance, because the flag byte proves which arm
    /// produced the tested bit.
    fn condition_range_inner(
        &self,
        value: ValueId,
        cond: ValueId,
        taken: bool,
        depth: u32,
        budget: &mut u32,
        path_fact: bool,
        limit: Option<u32>,
    ) -> Option<ConstantRange> {
        if depth == 0 || *budget == 0 {
            return None;
        }
        *budget -= 1;
        let width = self
            .width_of(value)?
            .min(limit.unwrap_or(u32::MAX));
        if self.is_int(cond) {
            // `cond == value`: the branch proves zero or non-zero.
            if cond == value {
                return Some(ConstantRange::icmp_region(
                    if taken { IntPred::Ne } else { IntPred::Eq },
                    0,
                    width,
                ));
            }
        }
        match self.f.inst(cond) {
            Some(Inst::Zext { value: inner, .. })
            | Some(Inst::Sext { value: inner, .. })
            | Some(Inst::Trunc { value: inner, .. }) => {
                self.condition_range_inner(
                    value,
                    *inner,
                    taken,
                    depth / 2,
                    budget,
                    path_fact,
                    limit,
                )
            }
            Some(Inst::Phi { incoming, .. }) => {
                if incoming.len() > JOIN_PATHS {
                    return None;
                }
                if let Some(def) = self.block_of(value) {
                    let here = self.block_of(cond);
                    if here == Some(def) || !self.dominates(def, here.unwrap_or(def)) {
                        return None;
                    }
                }
                let mut out: Option<ConstantRange> = None;
                for (incoming_value, _) in incoming {
                    if *budget == 0 {
                        return None;
                    }
                    *budget -= 1;
                    if let Some(c) = self.const_value(*incoming_value) {
                        if c == 0 && taken {
                            continue;
                        }
                        return None;
                    }
                    let arm = self.condition_range_inner(
                        value,
                        *incoming_value,
                        taken,
                        depth / 2,
                        budget,
                        path_fact,
                        limit,
                    )?;
                    out = Some(match out {
                        None => arm,
                        Some(prev) => prev.union_with(&arm)?,
                    });
                }
                out
            }
            Some(Inst::Icmp {
                pred,
                ty,
                lhs,
                rhs,
            }) => {
                let w = ty.int_bits()?;
                // The lifter branches on a synthesised flag word rather than
                // on the comparison itself: `ne (0 - zext(cmp)) & flags, 0`
                // says `cmp` held. The comparison underneath still bounds the
                // value it compared, so unwrap to it with the right polarity.
                if matches!(pred, IntPred::Eq | IntPred::Ne)
                    && (self.const_value(*lhs) == Some(0) || self.const_value(*rhs) == Some(0))
                {
                    let other = if self.const_value(*lhs) == Some(0) { *rhs } else { *lhs };
                    if let Some((inner, held)) = self.flag_comparison(other) {
                        let truth = (held == (*pred == IntPred::Ne)) == taken;
                        return self.condition_range_inner(
                            value,
                            inner,
                            truth,
                            depth / 2,
                            budget,
                            path_fact,
                            limit,
                        );
                    }
                    // The lifted flag may also be a boolean spill carried
                    // through `and`/`or`/`phi`/`zext`. Its bit 0 is the
                    // original comparison when that derivation is exact.
                    let desired = (*pred == IntPred::Ne) == taken;
                    if let Some(range) =
                        self.flag_bit_range(value, other, desired, depth, budget)
                    {
                        return Some(range);
                    }
                }
                for k in 0..2 {
                    let (side, other) = if k == 0 { (*lhs, *rhs) } else { (*rhs, *lhs) };
                    let Some(c) = self.const_value(other) else {
                        continue;
                    };
                    let pred = if k == 1 { swap(*pred) } else { *pred };
                    let pred = if taken { pred } else { negate(pred) };
                    let region = ConstantRange::icmp_region(pred, c, w);
                    if side == value || self.same_masked_value(side, value) {
                        return Some(region.trunc(width));
                    }
                    // A comparison on a zero-extended/masked form of the same
                    // quantity bounds the narrower value. The region is
                    // projected to the query's width with `trunc_range`, which
                    // declines (full width) when the endpoints fall in
                    // different blocks rather than guessing.
                    if let Some(wv) = self.guard_equivalent(side, value, limit) {
                        return Some(trunc_range(region, biara_ir::analysis::mask(wv), wv));
                    }
                    // The flag-byte derivation proves this comparison ran on
                    // the taken path. When every way the tested bit can be
                    // the desired value comes from this same comparison (a
                    // `Const(desired)` arm would have been rejected above),
                    // the compared reload executed and no store to its slot
                    // intervenes before the queried reload, which therefore
                    // reads the same value even though its block does not
                    // dominate: the comparison's arm is the only one that
                    // reaches the query with that bit.
                    if path_fact {
                        if let Some(wv) = self.same_slot_equivalent(side, value) {
                            return Some(trunc_range(region, biara_ir::analysis::mask(wv), wv));
                        }
                    }
                    // `and(X, Want)` against a dominating `and(X, Have)`.
                    if let (Some(Inst::Bin { op: BinOp::And, lhs: a0, rhs: a1, .. }), Some(Inst::Bin { op: BinOp::And, lhs: b0, rhs: b1, .. })) =
                        (self.f.inst(value), self.f.inst(side))
                    {
                        if a0 == b0 {
                            if let (Some(want), Some(have)) =
                                (self.const_value(*a1), self.const_value(*b1))
                            {
                                return masked_region(want, have, &region, w);
                            }
                        }
                    }
                    if c == 0 && matches!(pred, IntPred::Eq | IntPred::Ne) {
                        return self.condition_range_inner(
                            value,
                            side,
                            pred == IntPred::Ne,
                            depth / 2,
                            budget,
                            path_fact,
                            limit,
                        );
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// `and(sub(0, zext(cmp)), flags)` names the comparison `cmp` — a
    /// non-zero result means it held. Returns `cmp` and whether the flag is
    /// set when the comparison is true (always so here; the sign of the
    /// answer lives in the caller's polarity).
    fn flag_comparison(&self, v: ValueId) -> Option<(ValueId, bool)> {
        let Some(Inst::Bin { op: BinOp::And, lhs, .. }) = self.f.inst(v) else {
            return None;
        };
        let Some(Inst::Bin { op: BinOp::Sub, lhs: z, rhs: c, .. }) = self.f.inst(*lhs) else {
            return None;
        };
        if self.const_value(*z) != Some(0) {
            return None;
        }
        let mut cur = *c;
        for _ in 0..4 {
            match self.f.inst(cur) {
                Some(Inst::Zext { value, .. })
                | Some(Inst::Trunc { value, .. })
                | Some(Inst::Sext { value, .. }) => cur = *value,
                _ => break,
            }
        }
        matches!(self.f.inst(cur), Some(Inst::Icmp { .. })).then_some((cur, true))
    }

    /// The block a value is defined in.
    fn block_of(&self, v: ValueId) -> Option<BlockId> {
        self.f.defined_in.get(v.0 as usize).copied().flatten()
    }

    /// A value from another function's arena names nothing here.
    fn in_arena(&self, v: ValueId) -> bool {
        (v.0 as usize) < self.f.values.len()
    }

    fn width_of(&self, v: ValueId) -> Option<u32> {
        if !self.in_arena(v) {
            return None;
        }
        match self.f.ty(v) {
            Type::Int(b) if b <= 64 => Some(b),
            _ => None,
        }
    }

    fn is_int(&self, v: ValueId) -> bool {
        self.in_arena(v) && matches!(self.f.ty(v), Type::Int(_))
    }

    fn const_value(&self, v: ValueId) -> Option<u128> {
        if !self.in_arena(v) {
            return None;
        }
        match self.f.value(v) {
            Value::Const(c) => c.as_u128(),
            _ => None,
        }
    }

    fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        self.doms.dominates(a, b)
    }
}

/// Whether `v` is a builder-local slot: an `alloca` or a constant-offset
/// `gep` into one.
pub(crate) fn is_local_slot(f: &Function, v: ValueId) -> bool {
    match f.inst(v) {
        Some(Inst::Alloca { .. }) => true,
        Some(Inst::Gep { base, .. }) => is_local_slot(f, *base),
        _ => false,
    }
}

/// What a store at the same address does to a load's slot.
fn slot_effect(
    load_off: u64,
    bytes: u64,
    store_off: u64,
    store_bytes: u64,
    same_width: bool,
) -> StoreEffect {
    if !ranges_overlap(load_off, bytes, store_off, store_bytes) {
        return StoreEffect::Disjoint;
    }
    if same_width && store_off == load_off && store_bytes == bytes {
        StoreEffect::Reaching
    } else {
        // A partial overwrite leaves part of the load's bytes from elsewhere;
        // a different-width store does not carry the load's value.
        StoreEffect::Clobber
    }
}

fn push_fact(out: &mut Vec<BitFact>, fact: BitFact) {
    if !out.contains(&fact) {
        out.push(fact);
    }
}

fn invert_fact(fact: BitFact) -> BitFact {
    match fact {
        BitFact::Const(bit) => BitFact::Const(!bit),
        BitFact::Cmp(cmp, inverted) => BitFact::Cmp(cmp, !inverted),
        BitFact::Unknown => BitFact::Unknown,
    }
}

fn and_fact(a: BitFact, b: BitFact) -> BitFact {
    match (a, b) {
        (BitFact::Const(false), _) | (_, BitFact::Const(false)) => BitFact::Const(false),
        (BitFact::Const(true), x) | (x, BitFact::Const(true)) => x,
        (BitFact::Cmp(c1, i1), BitFact::Cmp(c2, i2)) if c1 == c2 => {
            if i1 == i2 {
                BitFact::Cmp(c1, i1)
            } else {
                BitFact::Const(false)
            }
        }
        _ => BitFact::Unknown,
    }
}

fn or_fact(a: BitFact, b: BitFact) -> BitFact {
    match (a, b) {
        (BitFact::Const(true), _) | (_, BitFact::Const(true)) => BitFact::Const(true),
        (BitFact::Const(false), x) | (x, BitFact::Const(false)) => x,
        (BitFact::Cmp(c1, i1), BitFact::Cmp(c2, i2)) if c1 == c2 => {
            if i1 == i2 {
                BitFact::Cmp(c1, i1)
            } else {
                BitFact::Const(true)
            }
        }
        _ => BitFact::Unknown,
    }
}

fn xor_fact(a: BitFact, b: BitFact) -> BitFact {
    match (a, b) {
        (BitFact::Const(bit), x) | (x, BitFact::Const(bit)) => {
            if bit {
                invert_fact(x)
            } else {
                x
            }
        }
        (BitFact::Cmp(c1, i1), BitFact::Cmp(c2, i2)) if c1 == c2 => {
            BitFact::Const(i1 != i2)
        }
        _ => BitFact::Unknown,
    }
}

fn combine_facts(
    left: &[BitFact],
    right: &[BitFact],
    combine: fn(BitFact, BitFact) -> BitFact,
) -> Vec<BitFact> {
    let mut out = Vec::new();
    for &a in left {
        for &b in right {
            push_fact(&mut out, combine(a, b));
        }
    }
    if out.is_empty() {
        out.push(BitFact::Unknown);
    }
    out
}

/// A contiguous interval covering both ranges, or the full width when one is
/// wrapped/full. This is a hull, not a union: gaps are allowed, because a
/// reload at a merge may read any arm's store.
fn hull_range(a: ConstantRange, b: ConstantRange) -> ConstantRange {
    let width = a.width.max(b.width);
    if a.full || b.full || a.lo > a.hi || b.lo > b.hi {
        return ConstantRange::full(width);
    }
    ConstantRange::new(a.lo.min(b.lo), a.hi.max(b.hi), width)
}

/// Whether the byte ranges `[a, a+a_bytes)` and `[b, b+b_bytes)` intersect.
/// Offsets are signed frame deltas, so compare in `i128` after sign extension.
fn ranges_overlap(a: u64, a_bytes: u64, b: u64, b_bytes: u64) -> bool {
    let (a, b) = (a as i64 as i128, b as i64 as i128);
    a < b + b_bytes as i128 && b < a + a_bytes as i128
}

/// Whether the byte range `[off, off+bytes)` intersects `[start, start+len)`.
fn overlaps_span(off: i64, bytes: u64, start: i64, len: u64) -> bool {
    let (a0, a1) = (off as i128, off as i128 + bytes as i128);
    let (b0, b1) = (start as i128, start as i128 + len as i128);
    a0 < b1 && b0 < a1
}

/// Bound `X & k` for a constant low-bit mask `k`.
///
/// `exact_bitwise` enumerates both ranges and gives up past `MAX_PAIRS`
/// combinations, which an unbounded operand always exceeds. That left the most
/// common mask in lifted code, `and X, 0xffffffff` from a 32-bit zero-extension
/// or a `[i & 1]` index, as a full range. `X & k` is a submask of `k` and never
/// exceeds it; when `k` is a run of low ones every value in `[0, k]` is
/// reachable, so that interval is exact. Any other `k` has gaps, so this
/// declines and leaves the answer to the exhaustive path.
fn and_low_mask(lhs: &ConstantRange, rhs: &ConstantRange) -> Option<ConstantRange> {
    let (k, other) = match (lhs.single_value(), rhs.single_value()) {
        (None, Some(k)) => (k, lhs),
        (Some(k), None) => (k, rhs),
        // Both constant is folded exactly by `exact_bitwise`.
        _ => return None,
    };
    if k & k.wrapping_add(1) != 0 {
        return None;
    }
    // Never widen: masking can only clear bits, so the result cannot exceed the
    // operand's own high end. Taking `k` alone would throw away a tighter bound
    // already established for the operand, which is the whole point of the
    // guarded-operand transfer above it.
    if other.full {
        return Some(ConstantRange::new(0, k, lhs.width));
    }
    if other.lo > other.hi {
        return None;
    }
    if other.lo == (other.lo & k) && other.hi == (other.hi & k) {
        // The whole operand already fits inside the mask, so it is unchanged.
        return Some(*other);
    }
    Some(ConstantRange::new(0, other.hi.min(k), lhs.width))
}

/// Bound `X << amt` for a constant `amt`.
///
/// `n * 2` compiles to a shift, and every table index is scaled by one. Sound
/// only while nothing shifts out of the top: past that the result wraps and is
/// no longer a contiguous interval, so this declines instead of guessing. An
/// exact width-or-wider shift sends every bit out, which is `0` for a single
/// value and unboundable as a set.
fn shl_bounded(lhs: &ConstantRange, rhs: &ConstantRange, width: u32) -> Option<ConstantRange> {
    let amt = rhs.single_value()?;
    if lhs.full || lhs.lo > lhs.hi {
        return None;
    }
    if amt >= width as u128 {
        return (lhs.lo == lhs.hi).then(|| ConstantRange::new(0, 0, width));
    }
    // Bits needed for the high end, plus the shift, must fit the width.
    let needed = (128 - lhs.hi.leading_zeros()) + amt as u32;
    if needed > width {
        return None;
    }
    Some(ConstantRange::new(lhs.lo << amt, lhs.hi << amt, width))
}

/// Bound `X >> amt` for a constant `amt`. A logical shift never increases a
/// value, so the high end can only fall.
fn shr_bounded(lhs: &ConstantRange, rhs: &ConstantRange, width: u32) -> Option<ConstantRange> {
    let amt = rhs.single_value()?;
    if lhs.full || lhs.lo > lhs.hi {
        return None;
    }
    // A shift this wide is poison in LLVM rather than zero, so decline instead
    // of claiming a value for it. Only a single input is safe to name.
    if amt >= width as u128 {
        return (lhs.lo == lhs.hi).then(|| ConstantRange::new(0, 0, width));
    }
    Some(ConstantRange::new(lhs.lo >> amt, lhs.hi >> amt, width))
}

/// The interval a value in `range` occupies after narrowing to `mask` bits.
///
/// Masking the endpoints is only valid while both land in the same block of
/// `2^bits`: `[250, 300]` narrowed to 4 bits is not `[10, 12]`, it reaches every
/// residue, so anything crossing a boundary or spanning a full block has to be
/// reported as the whole narrowed type rather than a wrong interval.
fn trunc_range(range: ConstantRange, mask: u128, width: u32) -> ConstantRange {
    if range.full || range.lo > range.hi {
        return ConstantRange::new(0, mask, width);
    }
    let bits = mask.count_ones();
    if range.hi - range.lo >= mask {
        return ConstantRange::new(0, mask, width);
    }
    if bits < 128 && (range.lo >> bits) == (range.hi >> bits) {
        return ConstantRange::new(range.lo & mask, range.hi & mask, width);
    }
    ConstantRange::new(0, mask, width)
}

fn exact_bitwise(
    lhs: &ConstantRange,
    rhs: &ConstantRange,
    op: impl Fn(u128, u128) -> u128,
) -> Option<ConstantRange> {
    const MAX_PAIRS: u128 = 4096;
    let left = lhs.intervals();
    let right = rhs.intervals();
    let cardinality =
        |intervals: &[(u128, u128)]| intervals.iter().map(|(lo, hi)| hi - lo + 1).sum::<u128>();
    if cardinality(&left).checked_mul(cardinality(&right))? > MAX_PAIRS {
        return None;
    }
    let mut lo = u128::MAX;
    let mut hi = 0;
    for (a0, a1) in left {
        for a in a0..=a1 {
            for &(b0, b1) in &right {
                for b in b0..=b1 {
                    let value = op(a, b) & biara_ir::analysis::mask(lhs.width);
                    lo = lo.min(value);
                    hi = hi.max(value);
                }
            }
        }
    }
    Some(ConstantRange::new(lo, hi, lhs.width))
}

/// Bound `and(X, want)` using a dominating sibling `and(X, have)` fact.
/// When the free bits form a low-bit mask, a contiguous `[0, H)` region is
/// rounded up to their tile size — every masked value is covered.
fn masked_region(
    want: u128,
    have: u128,
    region: &ConstantRange,
    width: u32,
) -> Option<ConstantRange> {
    if region.full || region.lo != 0 {
        return None;
    }
    let free = want & !have;
    let stride = free.wrapping_add(1);
    if stride == 0 || !stride.is_power_of_two() {
        return None;
    }
    let m = biara_ir::analysis::mask(width);
    if region.hi & !free == 0 || region.hi > m {
        return None;
    }
    let upper = (region.hi | free) & m;
    if upper < region.hi {
        return None;
    }
    Some(ConstantRange::new(0, upper, width))
}

fn swap(p: IntPred) -> IntPred {
    match p {
        IntPred::Slt => IntPred::Sgt,
        IntPred::Sle => IntPred::Sge,
        IntPred::Sgt => IntPred::Slt,
        IntPred::Sge => IntPred::Sle,
        other => other,
    }
}

fn negate(p: IntPred) -> IntPred {
    match p {
        IntPred::Eq => IntPred::Ne,
        IntPred::Ne => IntPred::Eq,
        IntPred::Slt => IntPred::Sge,
        IntPred::Sle => IntPred::Sgt,
        IntPred::Sgt => IntPred::Sle,
        IntPred::Sge => IntPred::Slt,
        IntPred::Ult => IntPred::Uge,
        IntPred::Ule => IntPred::Ugt,
        IntPred::Ugt => IntPred::Ule,
        IntPred::Uge => IntPred::Ult,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(v: u128, w: u32) -> ConstantRange {
        ConstantRange::single(v, w)
    }

    #[test]
    fn a_low_bit_mask_bounds_a_value_that_pairs_cannot_enumerate() {
        // The four suite failures all reduce to this shape: mask an unbounded
        // value by 0xffffffff. `exact_bitwise` sees 2^64 pairs and bails, so
        // before this rule the result stayed full and `calls.rs` never produced
        // an `Arg::Range` for the length.
        let r = and_low_mask(&ConstantRange::full(64), &c(0xffff_ffff, 64)).expect("bound");
        assert!(!r.full);
        assert_eq!((r.lo, r.hi), (0, 0xffff_ffff));
    }

    #[test]
    fn a_low_bit_mask_never_widens_an_already_tighter_operand() {
        // The guard walk bounds `n * 2` to [0, 94]; masking by 0xffffffff must
        // keep that, not replace it with [0, 0xffffffff]. Losing it here is what
        // the first version of this rule did.
        let tight = ConstantRange::new(0, 94, 64);
        let r = and_low_mask(&tight, &c(0xffff_ffff, 64)).expect("bounded");
        assert_eq!(
            (r.lo, r.hi),
            (0, 94),
            "mask must not widen a tighter operand"
        );
        // An operand that already fits inside the mask is passed through.
        let inside = ConstantRange::new(0, 47, 64);
        let kept = and_low_mask(&inside, &c(0xffff_ffff, 64)).expect("bounded");
        assert_eq!((kept.lo, kept.hi), (0, 47));
    }

    /// A guard on a 32-bit projection bounds the masked value, never the
    /// full 64-bit one: `n = 1 << 40` satisfies `(n & 0xffffffff) < 2` but
    /// not `[0, 1]`. The explicit masked query is exact; the ordinary guard
    /// walk must decline.
    #[test]
    fn a_32_bit_guard_does_not_bound_the_full_value() {
        use biara_ir::FuncType;
        use biara_ir::build::Builder;

        let ty = Type::Int(64);
        let mut b = Builder::new(
            "masked_guard",
            FuncType {
                ret: Type::Void,
                params: vec![Type::Int(64)],
                varargs: false,
            },
        );
        let n = b.add_param(Type::Int(64), "n");
        let entry = b.add_block("entry");
        let yes = b.add_block("yes");
        let no = b.add_block("no");
        let mask = b.const_typed(0xffff_ffff, 64);
        let low = b.bin(entry, BinOp::And, &ty, n, mask);
        let two = b.const_typed(2, 64);
        let cmp = b.icmp(entry, IntPred::Ult, &ty, low, two);
        b.cond_br(entry, cmp, yes, no);
        b.ret(yes, None);
        b.ret(no, None);
        let f = b.finish();
        let edges = EdgeRanges::new(&f);

        let mut budget = VISITS;
        let masked = edges
            .expression_range_masked(n, 32, yes, DEPTH, &mut budget)
            .expect("masked range");
        assert_eq!((masked.lo, masked.hi, masked.width), (0, 1, 32));

        let mut budget = VISITS;
        assert!(
            edges.guard_range(n, yes).is_none(),
            "a low-32-bit comparison must not bound the whole 64-bit value"
        );
    }

    /// A `select` arm gets a fact only from the select's own condition. An
    /// unrelated comparison between other values must leave the arm wide.
    #[test]
    fn a_select_arm_is_not_bounded_by_an_unrelated_condition() {
        use biara_ir::FuncType;
        use biara_ir::build::Builder;

        let ty = Type::Int(64);
        let mut b = Builder::new(
            "select_arm",
            FuncType {
                ret: Type::Void,
                params: vec![Type::Int(64), Type::Int(64)],
                varargs: false,
            },
        );
        let n = b.add_param(Type::Int(64), "n");
        let m = b.add_param(Type::Int(64), "m");
        let entry = b.add_block("entry");
        let yes = b.add_block("yes");
        let no = b.add_block("no");
        let two = b.const_typed(2, 64);
        let cmp = b.icmp(entry, IntPred::Ult, &ty, m, two);
        let zero = b.const_typed(0, 64);
        let selected = b.select(entry, &ty, cmp, n, zero);
        b.cond_br(entry, cmp, yes, no);
        b.ret(yes, None);
        b.ret(no, None);
        let f = b.finish();
        let edges = EdgeRanges::new(&f);

        let mut budget = VISITS;
        let range = edges
            .expression_range(selected, yes, DEPTH, &mut budget)
            .expect("select range");
        assert!(range.full, "n is not constrained by `m < 2`: {range:?}");
    }

    #[test]
    fn a_mask_with_gaps_is_left_to_the_exhaustive_path() {
        // {0,1,4,5} is not [0,5]: claiming the interval would overstate what is
        // reachable, so the rule must decline.
        for k in [0b101u128, 0b110, 0b1001] {
            assert!(
                and_low_mask(&ConstantRange::full(64), &c(k, 64)).is_none(),
                "mask {k:#b} has gaps"
            );
        }
    }

    #[test]
    fn shifting_does_not_invent_a_bound_that_wraps() {
        // `n * 2` is the shift this had to handle: [0,47] << 1 is [0,94].
        let r = shl_bounded(&ConstantRange::new(0, 47, 64), &c(1, 64), 64).unwrap();
        assert_eq!((r.lo, r.hi), (0, 94));
        // A range whose high end would shift off the top is not an interval any
        // more, so it must be refused rather than wrapped into a wrong answer.
        assert!(shl_bounded(&ConstantRange::new(0, 1 << 63, 64), &c(1, 64), 64).is_none());
        // An unbounded operand gets nothing from a shift either.
        assert!(shl_bounded(&ConstantRange::full(64), &c(1, 64), 64).is_none());
    }

    #[test]
    fn narrowing_does_not_mask_endpoints_across_a_boundary() {
        // The whole reason `Trunc` had to be handled: `-O0` x86_64 truncates to
        // 32 bits around every arithmetic step, so no guard could reach the
        // value inside. But masking the endpoints outright is unsound once they
        // fall in different blocks: [250, 300] at 4 bits reaches every residue.
        let m4 = biara_ir::analysis::mask(4);
        assert_eq!(
            trunc_range(ConstantRange::new(250, 300, 64), m4, 64),
            ConstantRange::new(0, m4, 64)
        );
        // Within one block the endpoints are exact.
        let m32 = biara_ir::analysis::mask(32);
        assert_eq!(
            trunc_range(ConstantRange::new(0, 47, 64), m32, 64),
            ConstantRange::new(0, 47, 64)
        );
        // A full input narrows to the whole narrowed type, not to nothing.
        assert_eq!(
            trunc_range(ConstantRange::full(64), m32, 64),
            ConstantRange::new(0, m32, 64)
        );
    }

    #[test]
    fn a_logical_shift_cannot_raise_the_high_end() {
        let r = shr_bounded(&ConstantRange::new(0x1000, 0x2000, 64), &c(4, 64), 64).unwrap();
        assert_eq!((r.lo, r.hi), (0x100, 0x200));
        // Shifting the whole width is poison, not zero, so a range is declined
        // while a single value can still be named.
        assert!(shr_bounded(&ConstantRange::new(0, 0xffff_ffff, 64), &c(64, 64), 64).is_none());
        let one = shr_bounded(&ConstantRange::new(7, 7, 64), &c(64, 64), 64).unwrap();
        assert_eq!((one.lo, one.hi), (0, 0));
    }
}
