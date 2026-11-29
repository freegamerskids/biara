# QEMU patches: GPL-2.0-or-later

The rest of this repository is MIT (see `../LICENSE`). Everything in this directory is not.

`qemu-11.1.2/0001-libtcg.patch` modifies QEMU source files (`accel/tcg/translator.c`,
`include/exec/translator.h`, `meson.build`); `qemu-11.1.2/0002-libtcg-macos.patch` modifies
`configure`, `meson.build`, `linux-user/meson.build`, `linux-user/syscall_defs.h`,
`common-user/meson.build` and `gdbstub/user-target.c` so the linux-user targets' translator
builds on macOS; `qemu-11.1.2/0003-vex128-only.patch` makes `target/i386/tcg/decode-new.c.inc`
reject VEX.L=1 encodings of the 128-bit-only (V)PINSR*/(V)PEXTR*/VINSERTPS/VEXTRACTPS as
invalid opcodes, as the hardware does, instead of failing an assertion in the translator;
`qemu-11.1.2/0004-pinsr-vex-mmx-illegal.patch` makes `target/i386/tcg/emit.c.inc` reject a
VEX.pp=00 encoding of the shared `0F C4` PINSRW entry as an invalid opcode. That encoding
selects the MMX operand form, which no VEX prefix can name, and `gen_pinsr` used to fail its
`vec_len == 16` assertion on it instead; the guard matches what `gen_binary_int_sse` already
does for the other MMX/SSE pairs on the same opcodes.
QEMU is licensed under the GNU GPL, version 2 or
(for these files) any later version, and a modification of those files is a derivative work
under the same terms. The patches are therefore **GPL-2.0-or-later**, not MIT. QEMU's own license
text is in `qemu-11.1.2/COPYING`.

Consequence for distributing builds: `scripts/build-libtcg.sh` compiles `libtcg/libtcg.c`
inside the patched QEMU tree. The resulting `libtcg-<arch>.so` (`.dylib` on macOS, with `libtcg/user-stubs.c`) and the `helpers-<arch>.bc`
bitcode (compiled from QEMU's helper sources) are GPL-licensed binaries. Whoever distributes
them must also offer the corresponding source: the QEMU release tarball named in
`scripts/versions.sh`, this patch, and `libtcg/`.

The Rust code never links against QEMU. It loads `libtcg-<arch>.so` at run time (`libloading`)
across the plain C ABI in `libtcg/libtcg.h`, so the Rust binaries themselves stay MIT. The
repository does not contain QEMU's source; `scripts/fetch-deps.sh` downloads it.
