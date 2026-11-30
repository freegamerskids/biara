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

/// Refinement state for one function, reused across a batch of queries.
pub struct EdgeRanges<'f> {
    f: &'f Function,
    doms: Dominators,
    /// The sole predecessor of a block, or `None` when it has 0 or 2+.
    single_pred: Vec<Option<BlockId>>,
}

impl<'f> EdgeRanges<'f> {
    pub fn new(f: &'f Function) -> Self {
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
        Self {
            f,
            doms,
            single_pred,
        }
    }

    /// A range for `value` from a dominating `if` guard, walking the
    /// single-predecessor chain above `block`.
    /// The range a value's own definition guarantees, independent of any
    /// guard: masking with a contiguous low mask always yields at most that
    /// mask. Anything else is left full — a partial bound here would be a
    /// guess about the operand, not a fact about the result.
    pub fn defined_range(&self, value: ValueId) -> Option<ConstantRange> {
        let w = self.width_of(value)?;
        let m = biara_ir::analysis::mask(w);
        let Some(Inst::Bin { op: BinOp::And, lhs, rhs, .. }) = self.f.inst(value) else {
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
                Some(Inst::Load { ptr, .. }) => match self.store_into(*ptr, v) {
                    Some(w) => v = w,
                    None => return v,
                },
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
        let b = self.block_of(at)?;
        let insts = &self.f.blocks[b.0 as usize].insts;
        let pos = insts.iter().position(|&i| i == at)?;
        insts[..pos].iter().rev().find_map(|&i| match self.f.inst(i) {
            Some(Inst::Store { ptr, value, .. }) if *ptr == slot => Some(*value),
            _ => None,
        })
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
                Some(Inst::Load { ptr, .. }) => match self.relative_store_into(*ptr, v) {
                    Some(w) => v = w,
                    None => return v,
                },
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
        // register. `store_into` already walks back to the store that defined
        // the slot, which is the value the guard was established on; without
        // this arm every reloaded length expression stayed a full range.
        if let Some(Inst::Load { ty, ptr, .. }) = self.f.inst(value) {
            let stored = self.store_into(*ptr, value)?;
            let source = self.expression_range(stored, block, depth - 1, budget)?;
            let mask = biara_ir::analysis::mask(ty.int_bits()?);
            return Some(trunc_range(source, mask, width));
        }
        let Some(Inst::Bin { op, lhs, rhs, .. }) = self.f.inst(value) else {
            return None;
        };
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
                if let Some(edge) = self.edge_range(value, b, block) {
                    cur = match cur.intersect(&edge) {
                        Some(n) => n,
                        None => cur,
                    };
                }
            }
            node = self.doms.idom(b);
        }
        cur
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
        if depth == 0 || *budget == 0 {
            return None;
        }
        *budget -= 1;
        let width = self.width_of(value)?;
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
                self.condition_range(value, *inner, taken, depth / 2, budget)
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
                    let arm = self.condition_range(value, *incoming_value, taken, depth / 2, budget)?;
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
                        return self.condition_range(value, inner, truth, depth / 2, budget);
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
                        return self.condition_range(value, side, pred == IntPred::Ne, depth / 2, budget);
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
