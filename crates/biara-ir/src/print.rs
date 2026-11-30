//! Textual output in LLVM IR syntax.
//!
//! [`biara_ir`] is a deliberately small SSA model, but `--emit llvm` must be
//! consumable by the external LLVM tools (`llvm-as`, `opt`, `llc`, clang).
//! The printer therefore carries the extra LLVM syntax the model leaves
//! implicit: typed constants, function types on varargs calls, void
//! instructions without result names, quoted symbols, and the `!biara.pc`
//! metadata recomp-link reads from lifted instructions.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

use crate::{Constant, Function, Inst, IntPred, Module, Terminator, Type, Value, ValueId};

pub fn print_module(m: &Module) -> String {
    Printer::with_module(m).module(m)
}

pub fn print_function(f: &Function) -> String {
    let mut p = Printer::default();
    let mut out = p.function(f);
    p.write_metadata(&mut out);
    out
}

#[derive(Default)]
struct Printer {
    /// Signatures for direct calls. Only names are used; the bodies are not
    /// needed to print a call's varargs type.
    signatures: HashMap<String, crate::FuncType>,
    /// Unique `!biara.pc` nodes in first-use order.
    metadata: Vec<u64>,
    metadata_ids: HashMap<u64, u32>,
}

impl Printer {
    fn with_module(m: &Module) -> Self {
        let mut p = Self::default();
        for d in &m.decls {
            p.signatures.insert(d.name.clone(), d.ty.clone());
        }
        for f in &m.functions {
            p.signatures.insert(f.name.clone(), f.ty.clone());
        }
        p
    }

    fn metadata_id(&mut self, pc: u64) -> u32 {
        if let Some(id) = self.metadata_ids.get(&pc) {
            return *id;
        }
        let id = self.metadata.len() as u32;
        self.metadata.push(pc);
        self.metadata_ids.insert(pc, id);
        id
    }

    fn write_metadata(&self, out: &mut String) {
        for (id, pc) in self.metadata.iter().enumerate() {
            let _ = writeln!(out, "!{id} = !{{i64 {pc}}}");
        }
    }

    fn module(&mut self, m: &Module) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "; ModuleID = '{}'", m.name);
        let _ = writeln!(out, "source_filename = \"{}\"", escape_string(&m.name));
        if !m.triple.is_empty() {
            let _ = writeln!(out, "target triple = \"{}\"", escape_string(&m.triple));
        }
        if !m.data_layout.is_empty() {
            let _ = writeln!(
                out,
                "target datalayout = \"{}\"",
                escape_string(&m.data_layout)
            );
        }
        out.push('\n');
        for g in &m.globals {
            self.global(&mut out, g);
        }
        let function_names: BTreeSet<&str> = m.functions.iter().map(|f| f.name.as_str()).collect();
        let mut declared = BTreeSet::new();
        for d in &m.decls {
            if function_names.contains(d.name.as_str()) || !declared.insert(d.name.as_str()) {
                continue;
            }
            self.declaration(&mut out, &d.name, &d.ty, &d.attrs, false, None);
        }
        for f in &m.functions {
            if f.blocks.is_empty() {
                self.declaration(&mut out, &f.name, &f.ty, &f.attrs, false, None);
            } else {
                out.push('\n');
                out.push_str(&self.function(f));
            }
        }
        self.write_metadata(&mut out);
        out
    }

    fn global(&self, out: &mut String, g: &crate::Global) {
        let name = quote_global(&g.name);
        let ty = print_ty(&g.ty);
        if let Some(init) = &g.init {
            let _ = writeln!(
                out,
                "@{} = {}global {} {}",
                name,
                if g.internal { "internal " } else { "" },
                ty,
                self.constant(init, Some(&g.ty))
            );
        } else if g.internal {
            let _ = writeln!(
                out,
                "@{} = internal global {} zeroinitializer",
                name, ty
            );
        } else {
            let _ = writeln!(out, "@{} = external global {}", name, ty);
        }
    }

    fn declaration(
        &self,
        out: &mut String,
        name: &str,
        ty: &crate::FuncType,
        attrs: &crate::FuncAttrs,
        define: bool,
        param_names: Option<&[String]>,
    ) {
        let params = if define {
            ty.params
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut attrs_text = String::new();
                    if attrs.noalias_params.contains(&(i as u32)) {
                        attrs_text.push_str(" noalias");
                    }
                    if attrs.nocapture_params.contains(&(i as u32)) {
                        attrs_text.push_str(" captures(none)");
                    }
                    let name = param_names
                        .and_then(|names| names.get(i))
                        .map(String::as_str)
                        .unwrap_or("%v0");
                    // `param_names` already carries the `%`.
                    format!("{}{} {name}", print_ty(p), attrs_text)
                })
                .collect::<Vec<_>>()
        } else {
            ty.params.iter().map(print_ty).collect::<Vec<_>>()
        };
        let mut params = params.join(", ");
        if ty.varargs {
            if !params.is_empty() {
                params.push_str(", ");
            }
            params.push_str("...");
        }
        let ret = print_ty(&ty.ret);
        let name = quote_global(name);
        let mut attrs_text = String::new();
        if attrs.noreturn {
            attrs_text.push_str(" noreturn");
        }
        if attrs.noinline {
            attrs_text.push_str(" noinline");
        }
        if define {
            let _ = writeln!(
                out,
                "define {ret} {name}({params}){attrs_text} {{"
            );
        } else {
            let _ = writeln!(out, "declare {ret} {name}({params}){attrs_text}");
        }
    }

    fn function(&mut self, f: &Function) -> String {
        let mut out = String::new();
        let names: Vec<String> = f.params.iter().map(|p| name_of(f, *p)).collect();
        self.declaration(&mut out, &f.name, &f.ty, &f.attrs, true, Some(&names));
        for b in &f.blocks {
            let _ = writeln!(out, "{}:", label(&b.name));
            for &i in &b.insts {
                let Some(inst) = f.inst(i) else {
                    continue;
                };
                if matches!(inst, Inst::Marker { .. }) {
                    continue;
                }
                let ty = crate::inst_ty(inst, f);
                let text = self.inst(f, inst);
                if ty == Type::Void {
                    let _ = write!(out, "  {text}");
                } else {
                    let _ = write!(out, "  %v{} = {text}", i.0);
                }
                if let Some(pc) = f.pc.get(i.0 as usize).copied().flatten() {
                    let id = self.metadata_id(pc);
                    let _ = write!(out, ", !biara.pc !{id}");
                }
                out.push('\n');
            }
            match &b.term {
                Some(t) => {
                    let _ = writeln!(out, "  {}", self.term(f, t));
                }
                None => {
                    // An open block cannot be printed as valid LLVM. Keep the
                    // fact visible rather than inventing a terminator.
                    let _ = writeln!(out, "  ; unterminated");
                }
            }
        }
        out.push_str("}\n");
        out
    }

    fn operand(&self, f: &Function, v: ValueId, expected: Option<&Type>) -> String {
        match f.values.get(v.0 as usize) {
            Some(Value::Const(c)) => self.constant(c, expected),
            _ => name_of(f, v),
        }
    }

    fn constant(&self, c: &Constant, expected: Option<&Type>) -> String {
        match c {
            Constant::Int { bits, width } => {
                if *width == 1 {
                    if *bits & 1 == 1 { "true".to_owned() } else { "false".to_owned() }
                } else {
                    crate::analysis::signed(*bits, *width).to_string()
                }
            }
            Constant::Zero => match expected {
                Some(Type::Ptr) => "null".to_owned(),
                Some(Type::Int(_)) => "0".to_owned(),
                Some(Type::Float(_)) => "0.0".to_owned(),
                _ => "zeroinitializer".to_owned(),
            },
            Constant::Undef => "undef".to_owned(),
            Constant::Function(n) | Constant::GlobalPtr(n) => quote_global(n),
            Constant::Aggregate(items) => self.aggregate(items, expected),
        }
    }

    fn aggregate(&self, items: &[Constant], expected: Option<&Type>) -> String {
        let (open, close, elem) = match expected {
            Some(Type::Array(elem, _)) | Some(Type::Vector(elem, _)) => {
                if matches!(expected, Some(Type::Vector(..))) {
                    ("<", ">", Some(elem.as_ref()))
                } else {
                    ("[", "]", Some(elem.as_ref()))
                }
            }
            Some(Type::Struct(fields)) => ("{", "}", None),
            _ => ("[", "]", None),
        };
        let mut s = String::from(open);
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let ty = match expected {
                Some(Type::Struct(fields)) => fields.get(i),
                Some(Type::Array(elem, _)) | Some(Type::Vector(elem, _)) => Some(elem.as_ref()),
                _ => None,
            };
            if let Some(ty) = ty {
                let _ = write!(s, "{} {}", print_ty(ty), self.constant(item, Some(ty)));
            } else {
                s.push_str(&self.constant(item, None));
            }
        }
        s.push_str(close);
        s
    }

    fn inst(&self, f: &Function, i: &Inst) -> String {
        match i {
            Inst::Bin { op, ty, lhs, rhs } => format!(
                "{} {} {}, {}",
                op.name(),
                print_ty(ty),
                self.operand(f, *lhs, Some(ty)),
                self.operand(f, *rhs, Some(ty))
            ),
            Inst::Un { op, ty, value } => match op {
                crate::UnOp::Not => format!(
                    "xor {} {}, -1",
                    print_ty(ty),
                    self.operand(f, *value, Some(ty))
                ),
                crate::UnOp::Neg => format!(
                    "sub {} 0, {}",
                    print_ty(ty),
                    self.operand(f, *value, Some(ty))
                ),
                other => {
                    let bits = ty.int_bits().unwrap_or(64);
                    let arg = self.operand(f, *value, Some(ty));
                    if matches!(other, crate::UnOp::Ctlz | crate::UnOp::Cttz) {
                        format!(
                            "call {} @llvm.{}.{}({} {}, i1 false)",
                            print_ty(ty),
                            other.name(),
                            bits,
                            print_ty(ty),
                            arg
                        )
                    } else {
                        format!(
                            "call {} @llvm.{}.{}({} {})",
                            print_ty(ty),
                            other.name(),
                            bits,
                            print_ty(ty),
                            arg
                        )
                    }
                }
            },
            Inst::Rot {
                left,
                ty,
                value,
                amount,
            } => format!(
                "call {} @llvm.f{}.{}({} {}, {} {}, {} {})",
                print_ty(ty),
                if *left { "shl" } else { "shr" },
                ty.int_bits().unwrap_or(64),
                print_ty(ty),
                self.operand(f, *value, Some(ty)),
                print_ty(ty),
                self.operand(f, *value, Some(ty)),
                print_ty(ty),
                self.operand(f, *amount, Some(ty))
            ),
            Inst::Fence => "fence seq_cst".to_owned(),
            Inst::Icmp { pred, ty, lhs, rhs } => format!(
                "icmp {} {} {}, {}",
                pred.name(),
                print_ty(ty),
                self.operand(f, *lhs, Some(ty)),
                self.operand(f, *rhs, Some(ty))
            ),
            Inst::Select { ty, cond, yes, no } => format!(
                "select i1 {}, {} {}, {} {}",
                self.operand(f, *cond, Some(&Type::i1())),
                print_ty(ty),
                self.operand(f, *yes, Some(ty)),
                print_ty(ty),
                self.operand(f, *no, Some(ty))
            ),
            Inst::Trunc { from, to, value } => format!(
                "trunc {} {} to {}",
                print_ty(from),
                self.operand(f, *value, Some(from)),
                print_ty(to)
            ),
            Inst::Zext { from, to, value } => format!(
                "zext {} {} to {}",
                print_ty(from),
                self.operand(f, *value, Some(from)),
                print_ty(to)
            ),
            Inst::Sext { from, to, value } => format!(
                "sext {} {} to {}",
                print_ty(from),
                self.operand(f, *value, Some(from)),
                print_ty(to)
            ),
            Inst::Cast { from, to, value } => {
                let op = match (from, to) {
                    (Type::Ptr, _) => "ptrtoint",
                    (_, Type::Ptr) => "inttoptr",
                    _ => "bitcast",
                };
                format!(
                    "{} {} {} to {}",
                    op,
                    print_ty(from),
                    self.operand(f, *value, Some(from)),
                    print_ty(to)
                )
            }
            Inst::Alloca { ty } => format!("alloca {}", print_ty(ty)),
            Inst::Load { ty, ptr, align } => format!(
                "load {}, ptr {}, align {align}",
                print_ty(ty),
                self.operand(f, *ptr, Some(&Type::Ptr))
            ),
            Inst::Store {
                ty,
                value,
                ptr,
                align,
            } => format!(
                "store {} {}, ptr {}, align {align}",
                print_ty(ty),
                self.operand(f, *value, Some(ty)),
                self.operand(f, *ptr, Some(&Type::Ptr))
            ),
            Inst::Gep { base, offset } => format!(
                "getelementptr inbounds i8, ptr {}, i64 {offset}",
                self.operand(f, *base, Some(&Type::Ptr))
            ),
            Inst::Call { callee, args, ty } => {
                let (target, varargs, param_types) = match f.values.get(callee.0 as usize) {
                    Some(Value::Const(Constant::Function(n))) => {
                        let ft = self.signatures.get(n);
                        (
                            quote_global(n),
                            ft.is_some_and(|ft| ft.varargs),
                            ft.map(|ft| ft.params.clone()).unwrap_or_default(),
                        )
                    }
                    _ => (
                        self.operand(f, *callee, Some(&Type::Ptr)),
                        false,
                        Vec::new(),
                    ),
                };
                let args = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let ty = param_types.get(i).cloned().unwrap_or_else(|| f.ty(*a));
                        format!(
                            "{} {}",
                            print_ty(&ty),
                            self.operand(f, *a, Some(&ty))
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                if varargs {
                    format!(
                        "call {} ({}) {}({})",
                        print_ty(ty),
                        print_params(&param_types),
                        target,
                        args
                    )
                } else {
                    format!("call {} {}({})", print_ty(ty), target, args)
                }
            }
            Inst::Phi { ty, incoming } => format!(
                "phi {} {}",
                print_ty(ty),
                incoming
                    .iter()
                    .map(|(v, b)| format!(
                        "[ {}, %{} ]",
                        self.operand(f, *v, Some(ty)),
                        label(&f.block(*b).name)
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Inst::ExtractValue { agg, index, .. } => format!(
                "extractvalue {} {}, {index}",
                print_ty(&f.ty(*agg)),
                self.operand(f, *agg, Some(&f.ty(*agg)))
            ),
            Inst::InsertValue {
                agg,
                value,
                index,
                ..
            } => {
                let agg_ty = f.ty(*agg);
                format!(
                    "insertvalue {} {}, {} {}, {index}",
                    print_ty(&agg_ty),
                    self.operand(f, *agg, Some(&agg_ty)),
                    print_ty(&f.ty(*value)),
                    self.operand(f, *value, Some(&f.ty(*value)))
                )
            }
            Inst::Freeze { ty, value } => format!(
                "freeze {} {}",
                print_ty(ty),
                self.operand(f, *value, Some(ty))
            ),
            Inst::Marker { text } => text.clone(),
        }
    }

    fn term(&self, f: &Function, t: &Terminator) -> String {
        match t {
            Terminator::Ret(None) => "ret void".to_owned(),
            Terminator::Ret(Some(v)) => {
                let ty = f.ty(*v);
                format!("ret {} {}", print_ty(&ty), self.operand(f, *v, Some(&ty)))
            }
            Terminator::Br(b) => format!("br label %{}", label(&f.block(*b).name)),
            Terminator::CondBr { cond, yes, no } => format!(
                "br i1 {}, label %{}, label %{}",
                self.operand(f, *cond, Some(&Type::i1())),
                label(&f.block(*yes).name),
                label(&f.block(*no).name)
            ),
            Terminator::Switch {
                value,
                default,
                cases,
            } => {
                let ty = f.ty(*value);
                let mut s = format!(
                    "switch {} {}, label %{} [",
                    print_ty(&ty),
                    self.operand(f, *value, Some(&ty)),
                    label(&f.block(*default).name)
                );
                for (v, b) in cases {
                    let width = ty.int_bits().unwrap_or(64);
                    let _ = write!(
                        s,
                        " {} {}, label %{}",
                        print_ty(&ty),
                        crate::analysis::signed(*v, width),
                        label(&f.block(*b).name)
                    );
                }
                s.push_str(" ]");
                s
            }
            Terminator::Unreachable => "unreachable".to_owned(),
        }
    }
}

fn name_of(f: &Function, v: ValueId) -> String {
    if let Some(Value::Param { name, .. }) = f.values.get(v.0 as usize)
        && name == "env"
    {
        return format!("%{}", label(name));
    }
    format!("%v{}", v.0)
}

fn print_params(params: &[Type]) -> String {
    let mut s = params.iter().map(print_ty).collect::<Vec<_>>().join(", ");
    if !s.is_empty() {
        s.push_str(", ");
    }
    s.push_str("...");
    s
}

fn print_ty(t: &Type) -> String {
    match t {
        Type::Void => "void".to_owned(),
        Type::Int(w) => format!("i{w}"),
        Type::Float(32) => "float".to_owned(),
        Type::Float(64) => "double".to_owned(),
        Type::Float(w) => format!("f{w}"),
        Type::Ptr => "ptr".to_owned(),
        Type::Array(e, n) => format!("[{} x {}]", n, print_ty(e)),
        Type::Struct(fields) => format!(
            "{{ {} }}",
            fields.iter().map(print_ty).collect::<Vec<_>>().join(", ")
        ),
        Type::Vector(e, n) => format!("<{} x {}>", n, print_ty(e)),
        Type::Func(ft) => format!("{} ({})", print_ty(&ft.ret), params(ft)),
    }
}

fn params(t: &crate::FuncType) -> String {
    let mut s = t.params.iter().map(print_ty).collect::<Vec<_>>().join(", ");
    if t.varargs {
        if !s.is_empty() {
            s.push_str(", ");
        }
        s.push_str("...");
    }
    s
}

fn label(name: &str) -> String {
    if valid_label(name) {
        name.to_owned()
    } else {
        format!("\"{}\"", escape_symbol(name))
    }
}

fn quote_global(name: &str) -> String {
    format!("@{}", label(name))
}

fn valid_label(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || matches!(first, b'$' | b'.' | b'_' | b'-')) {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'$' | b'.' | b'_' | b'-'))
}

fn escape_symbol(name: &str) -> String {
    let mut s = String::new();
    for byte in name.bytes() {
        if (0x21..=0x7e).contains(&byte) && byte != b'"' && byte != b'\\' {
            s.push(byte as char);
        } else {
            let _ = write!(s, "\\{byte:02X}");
        }
    }
    s
}

fn escape_string(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\22"),
            '\\' => out.push_str("\\5C"),
            c if c.is_control() => {
                let _ = write!(out, "\\{:02X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub fn pred_name(p: IntPred) -> &'static str {
    p.name()
}
