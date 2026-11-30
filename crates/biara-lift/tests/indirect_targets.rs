//! Indirect-target resolution: enumerate a bounded table of code addresses.

use biara_ir::{BinOp, Builder, FuncType, Inst, Module, Terminator, Type};

fn module() -> Module {
    // f(i): `biara.target(load(table + i*8), site=5)`, with `i` bounded to
    // [0,1] by a dominating guard.
    let ty = FuncType {
        ret: Type::Void,
        params: vec![Type::Int(64)],
        varargs: false,
    };
    let mut b = Builder::new("f", ty);
    let i = b.add_param(Type::Int(64), "i");
    let entry = b.add_block("entry");
    let body = b.add_block("body");
    let escape = b.add_block("escape");
    let one = b.const_typed(1, 64);
    let over = b.icmp(entry, biara_ir::IntPred::Ugt, &Type::Int(64), i, one);
    b.cond_br(entry, over, escape, body);
    b.ret(escape, None);

    let eight = b.const_typed(8, 64);
    let strided = b.emit(body, Inst::Bin { op: BinOp::Mul, ty: Type::Int(64), lhs: i, rhs: eight });
    let base = b.const_typed(0x8000, 64);
    let addr = b.emit(body, Inst::Bin { op: BinOp::Add, ty: Type::Int(64), lhs: base, rhs: strided });
    let ptr = b.emit(body, Inst::Cast { from: Type::Int(64), to: Type::Ptr, value: addr });
    let target = b.emit(body, Inst::Load { ty: Type::Int(64), ptr, align: 8 });
    let marker = b.const_func("biara.target");
    let site = b.const_typed(5, 64);
    b.emit(
        body,
        Inst::Call {
            callee: marker,
            args: vec![target, site],
            ty: Type::Void,
        },
    );
    b.ret(body, None);

    let mut m = Module::new("t", "", "");
    m.functions.push(b.finish());
    m
}

#[test]
fn a_bounded_table_enumerates_its_targets() {
    let m = module();
    let table = [0x1111u64, 0x2222u64];
    let read = |addr: u64, len: usize| -> Option<Vec<u8>> {
        let idx = ((addr.wrapping_sub(0x8000)) / 8) as usize;
        let v = *table.get(idx)?;
        Some(v.to_le_bytes()[..len.min(8)].to_vec())
    };
    let sites = biara_lift::indirect::indirect_targets(&m.functions[0], &read, 256);
    let res = sites.get(&5).expect("site 5 resolved");
    assert!(res.targets.contains(&0x1111), "{res:?}");
    assert!(res.targets.contains(&0x2222), "{res:?}");
}

// ---- Guest-stack spill/reload forwarding -----------------------------------
//
// `-O0` x86-64 spills a table index to the guest stack and reloads it through
// separately computed `inttoptr(add(sp, k))` addresses. The resolver must
// normalise both addresses to the same `(frame base, offset)` slot and read
// the reaching store's value, unless something in between may clobber it.

use biara_ir::{BlockId, ValueId};
use biara_lift::ranges::FrameFacts;
use std::collections::BTreeMap;

const SITE: u64 = 11;
/// Read-only target table in the test image.
const TABLE: u64 = 0x8000;

fn table_read(addr: u64, len: usize) -> Option<Vec<u8>> {
    let table = [0x1111u64, 0x2222u64];
    let idx = (addr.wrapping_sub(TABLE) / 8) as usize;
    let v = *table.get(idx)?;
    Some(v.to_le_bytes()[..len.min(8)].to_vec())
}

/// A lifted-shaped function (`void f(ptr env)`) with `i & 1` spilled to a
/// guest-stack slot in the entry block. `extra` runs in `body`, between the
/// spill and the reload; `finish` reloads the slot through a separately built
/// address and calls `table[idx]`.
struct Spill {
    b: Builder,
    body: BlockId,
    env: ValueId,
    sp: ValueId,
    idx: ValueId,
}

impl Spill {
    fn new() -> Self {
        let ty = FuncType {
            ret: Type::Void,
            params: vec![Type::Ptr],
            varargs: false,
        };
        let mut b = Builder::new("f", ty);
        let env = b.add_param(Type::Ptr, "env");
        let entry = b.add_block("entry");
        let body = b.add_block("body");
        let i64t = Type::Int(64);
        // The x86-64 env layout the lifter uses: rsp at +32, the second
        // argument register at +56.
        let sp_home = b.gep(entry, env, 32);
        let sp = b.load(entry, &i64t, sp_home);
        let i_home = b.gep(entry, env, 56);
        let i = b.load(entry, &i64t, i_home);
        let one = b.const_typed(1, 64);
        let idx = b.bin(entry, BinOp::And, &i64t, i, one);
        let off = b.const_typed(0x30, 64);
        let addr = b.bin(entry, BinOp::Add, &i64t, sp, off);
        let slot = b.cast(entry, &i64t, &Type::Ptr, addr);
        b.store(entry, &i64t, idx, slot);
        b.br(entry, body);
        Self {
            b,
            body,
            env,
            sp,
            idx,
        }
    }

    /// Reload the slot through a different value id and call through the
    /// bounded table index.
    fn finish(self) -> Module {
        let mut b = self.b;
        let i64t = Type::Int(64);
        let body = self.body;
        let sp = self.sp;
        let hi = b.const_typed(0x20, 64);
        let lo = b.const_typed(0x10, 64);
        let partial = b.bin(body, BinOp::Add, &i64t, sp, hi);
        let addr = b.bin(body, BinOp::Add, &i64t, partial, lo);
        let slot = b.cast(body, &i64t, &Type::Ptr, addr);
        let idx = b.load(body, &i64t, slot);
        let three = b.const_typed(3, 64);
        let scaled = b.bin(body, BinOp::Shl, &i64t, idx, three);
        let table = b.const_typed(TABLE as i128, 64);
        let target_addr = b.bin(body, BinOp::Add, &i64t, scaled, table);
        let target_ptr = b.cast(body, &i64t, &Type::Ptr, target_addr);
        let target = b.load(body, &i64t, target_ptr);
        let marker = b.const_func("biara.target");
        let site = b.const_typed(SITE as i128, 64);
        b.emit(
            body,
            Inst::Call {
                callee: marker,
                args: vec![target, site],
                ty: Type::Void,
            },
        );
        b.ret(body, None);
        let mut m = Module::new("t", "", "");
        m.functions.push(b.finish());
        m
    }
}

fn resolve(m: &Module, frame: Option<&FrameFacts>) -> BTreeMap<u64, biara_lift::indirect::SiteResolution> {
    biara_lift::indirect::indirect_targets_with(&m.functions[0], &table_read, 256, frame)
}

/// One store reaches the reload; the separate address computation must not
/// hide it.
#[test]
fn a_recomputed_guest_slot_address_reaches_the_store() {
    let m = Spill::new().finish();
    let sites = resolve(&m, None);
    let res = sites.get(&SITE).expect("site resolved");
    assert_eq!(res.targets, [0x1111, 0x2222].into_iter().collect(), "{res:?}");
    assert!(res.complete, "{res:?}");
}

/// A store through an address with a different base may alias the slot, so
/// the reaching store is no longer provable.
#[test]
fn an_intervening_unknown_store_stops_forwarding() {
    let mut s = Spill::new();
    let b = &mut s.b;
    let i64t = Type::Int(64);
    let body = s.body;
    // `*(i + 8) = 0`: a different base, so it may be the same byte at runtime.
    let eight = b.const_typed(8, 64);
    let unknown_addr = b.bin(body, BinOp::Add, &i64t, s.idx, eight);
    let unknown = b.cast(body, &i64t, &Type::Ptr, unknown_addr);
    let zero = b.const_typed(0, 64);
    b.store(body, &i64t, zero, unknown);
    let m = s.finish();
    let sites = resolve(&m, None);
    let res = sites.get(&SITE).expect("site entry present");
    // The bounded-range probe may still offer candidates, but it must not
    // claim that a store reaches the reload: no exhaustive set is proven.
    assert!(!res.complete, "{res:?}");
}

/// A call may write any guest slot when no convention facts are supplied.
#[test]
fn an_intervening_call_stops_forwarding() {
    let mut s = Spill::new();
    let b = &mut s.b;
    let env = s.env;
    let body = s.body;
    let callee = b.const_func("opaque");
    b.call(body, callee, vec![env], &Type::Void);
    let m = s.finish();
    let sites = resolve(&m, None);
    let res = sites.get(&SITE).expect("site entry present");
    // The bounded-range probe may still offer candidates, but it must not
    // claim that a store reaches the reload: no exhaustive set is proven.
    assert!(!res.complete, "{res:?}");
}

/// With Win64 home/argument facts, a slot above the callee's home area in the
/// caller's own frame survives the call and forwarding still works.
#[test]
fn a_caller_frame_slot_survives_a_call_with_abi_facts() {
    let mut s = Spill::new();
    let b = &mut s.b;
    let i64t = Type::Int(64);
    let env = s.env;
    let body = s.body;
    let sp = s.sp;
    // The lifter writes the stack pointer back to its env home before a call.
    let sp_home = b.gep(body, env, 32);
    b.store(body, &i64t, sp, sp_home);
    let callee = b.const_func("opaque");
    b.call(body, callee, vec![env], &Type::Void);
    let m = s.finish();
    let facts = FrameFacts {
        sp_home: 32,
        home: 32,
        ret_word: 8,
        arg_homes: vec![56],
    };
    let sites = resolve(&m, Some(&facts));
    let res = sites.get(&SITE).expect("site resolved");
    assert_eq!(res.targets, [0x1111, 0x2222].into_iter().collect(), "{res:?}");
}

/// A store on only one arm leaves the other path reading an unknown initial
/// value; the join must not take the stored arm's value.
#[test]
fn a_store_on_one_path_is_not_a_reaching_store() {
    let mut b = Builder::new(
        "f",
        FuncType {
            ret: Type::Void,
            params: vec![Type::Ptr],
            varargs: false,
        },
    );
    let env = b.add_param(Type::Ptr, "env");
    let entry = b.add_block("entry");
    let store = b.add_block("store");
    let join = b.add_block("join");
    let i64t = Type::Int(64);
    let sp_home = b.gep(entry, env, 32);
    let sp = b.load(entry, &i64t, sp_home);
    let i_home = b.gep(entry, env, 56);
    let i = b.load(entry, &i64t, i_home);
    let one = b.const_typed(1, 64);
    let idx = b.bin(entry, BinOp::And, &i64t, i, one);
    let off = b.const_typed(0x30, 64);
    let addr = b.bin(entry, BinOp::Add, &i64t, sp, off);
    let slot = b.cast(entry, &i64t, &Type::Ptr, addr);
    let zero = b.const_typed(0, 64);
    let cond = b.icmp(entry, biara_ir::IntPred::Ne, &i64t, i, zero);
    b.cond_br(entry, cond, store, join);
    b.store(store, &i64t, idx, slot);
    b.br(store, join);
    // Reload through a different address computation.
    let hi = b.const_typed(0x20, 64);
    let lo = b.const_typed(0x10, 64);
    let partial = b.bin(join, BinOp::Add, &i64t, sp, hi);
    let read_addr = b.bin(join, BinOp::Add, &i64t, partial, lo);
    let read_ptr = b.cast(join, &i64t, &Type::Ptr, read_addr);
    let loaded = b.load(join, &i64t, read_ptr);
    let three = b.const_typed(3, 64);
    let scaled = b.bin(join, BinOp::Shl, &i64t, loaded, three);
    let table = b.const_typed(TABLE as i128, 64);
    let target_addr = b.bin(join, BinOp::Add, &i64t, scaled, table);
    let target_ptr = b.cast(join, &i64t, &Type::Ptr, target_addr);
    let target = b.load(join, &i64t, target_ptr);
    let marker = b.const_func("biara.target");
    let site = b.const_typed(SITE as i128, 64);
    b.emit(
        join,
        Inst::Call {
            callee: marker,
            args: vec![target, site],
            ty: Type::Void,
        },
    );
    b.ret(join, None);
    let mut m = Module::new("t", "", "");
    m.functions.push(b.finish());
    let sites = resolve(&m, None);
    let res = sites.get(&SITE).expect("site entry present");
    // The bounded-range probe may still offer candidates, but it must not
    // claim that a store reaches the reload: no exhaustive set is proven.
    assert!(!res.complete, "{res:?}");
}
