//! Value ids repeat across functions. A handle must never resolve its id in
//! another function: the wrong opcode, operand or type silently changes every
//! fact derived from it.
use biara_ir_compat as inkwell;
use inkwell::context::Context;
use inkwell::values::InstructionOpcode;

/// Build `param + k` in a fresh function.
fn add<'ctx>(
    cx: &'ctx Context,
    m: &inkwell::module::Module<'ctx>,
    name: &str,
    k: u64,
) -> inkwell::values::InstructionValue<'ctx> {
    let b = cx.create_builder();
    let ft = cx.i64_type().fn_type(&[cx.i64_type().into()], false);
    let f = m.add_function(name, ft, None);
    let entry = cx.append_basic_block(f, "entry");
    b.position_at_end(entry);
    let p = f.get_first_param().unwrap().into_int_value();
    let c = cx.i64_type().const_int(k, false);
    b.build_int_add(p, c, "sum")
        .unwrap()
        .as_instruction_value()
        .unwrap()
}

/// Build `param - k` in a fresh function.
fn sub<'ctx>(
    cx: &'ctx Context,
    m: &inkwell::module::Module<'ctx>,
    name: &str,
    k: u64,
) -> inkwell::values::InstructionValue<'ctx> {
    let b = cx.create_builder();
    let ft = cx.i64_type().fn_type(&[cx.i64_type().into()], false);
    let f = m.add_function(name, ft, None);
    let entry = cx.append_basic_block(f, "entry");
    b.position_at_end(entry);
    let p = f.get_first_param().unwrap().into_int_value();
    let c = cx.i64_type().const_int(k, false);
    b.build_int_sub(p, c, "diff")
        .unwrap()
        .as_instruction_value()
        .unwrap()
}

#[test]
fn colliding_ids_resolve_in_their_own_function() {
    let cx = Context::create();
    let m = cx.create_module("t");
    let before = inkwell::owner_mismatch_count();
    let added = add(&cx, &m, "add", 7);
    let subtracted = sub(&cx, &m, "sub", 9);
    // Both functions put the arithmetic result at the same arena id.
    assert_eq!(added.ir_id(), subtracted.ir_id());

    assert_eq!(added.get_opcode(), InstructionOpcode::Add);
    assert_eq!(subtracted.get_opcode(), InstructionOpcode::Sub);

    let constant = |inst: inkwell::values::InstructionValue<'_>| {
        inst.get_operand(1)
            .and_then(|o| o.value())
            .expect("constant operand")
            .into_int_value()
            .get_zero_extended_constant()
    };
    assert_eq!(constant(added), Some(7));
    assert_eq!(constant(subtracted), Some(9));
    assert_eq!(inkwell::owner_mismatch_count(), before);
}
