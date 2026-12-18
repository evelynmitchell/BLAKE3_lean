"""A symbolic Armv8-M Mainline Thumb-2 machine for proving the Arm Cortex-M
Tier 2 kernels (#616).

Models 32-bit registers (r0..r12, sp, lr, pc) and byte-addressed regions with
strict contract checking:
  - bounds, writability, no unwritten reads;
  - strict 4-byte alignment on word loads/stores (proving zero faults even when
    firmware enables CCR.UNALIGN_TRP = 1, and rejecting word loads from
    byte-aligned buffers such as `block`);
  - 8-byte AAPCS stack alignment at entry and return;
  - full disassembly coverage with zero gaps between entry and end symbols.

Instruction subset (everything c/blake3_scalar_thumbv8m.S and
c/blake3_mve_thumbv8m.S use):
  Thumb-2 scalar: push, pop, sub, add, str, ldr, ldrb, orr (with optional
                  lsl #imm), movw, movt, eor, ror, bx lr.
  Helium MVE:     vpush, vpop, vdup.32, vldrw.u32, vstrw.32, vadd.i32, veor,
                  vrev32.16, vshr.u32, vsli.32.
Anything else raises Unproved.
"""

import os
import re
import shutil
import subprocess
import tempfile
import mem_contract

from z3 import BitVecVal, Concat, Extract, LShR, RotateRight, ZeroExt, Z3_OP_BLSHR, is_app_of, is_bv_value, simplify


class Unproved(Exception):
    pass


class Ptr:
    def __init__(self, region, offset):
        self.region, self.offset = region, offset

    def __add__(self, n):
        if not isinstance(n, int) or not isinstance(self.offset, int):
            raise Unproved("pointer arithmetic with a symbolic offset (offsets must stay concrete)")
        return Ptr(self.region, self.offset + n)

    def __sub__(self, n):
        if not isinstance(n, int) or not isinstance(self.offset, int):
            raise Unproved("pointer arithmetic with a symbolic offset (offsets must stay concrete)")
        return Ptr(self.region, self.offset - n)

    def __eq__(self, other):
        return isinstance(other, Ptr) and self.region == other.region and self.offset == other.offset

    def __repr__(self):
        return f"Ptr({self.region}, {self.offset})"


class Region:
    def __init__(self, name, size, writable, initial=None, align=4):
        """`initial`: offset -> 8-bit term for untouched bytes, or None.
        `align`: guaranteed alignment of region base in bytes (1 for arbitrary
        byte slices like `block`, 4 for u32 slices, 8 for AAPCS stack)."""
        self.name = name
        self.size = size
        self.writable = writable
        self.initial = initial
        self.align = align
        self.bytes = {}
        self.ptrs = {}  # aligned 4-byte offset -> Ptr

    def read_byte(self, off):
        for p_off in range(off - 3, off + 1):
            if p_off in self.ptrs:
                raise Unproved(f"byte read from pointer slot {self.name}+{p_off}")
        if off in self.bytes:
            return self.bytes[off]
        if self.initial is None:
            raise Unproved(f"read of unwritten {self.name}+{off}")
        return self.initial(off)

    def write_byte(self, off, val):
        for p_off in range(off - 3, off + 1):
            self.ptrs.pop(p_off, None)
        self.bytes[off] = val

    def read_word(self, off):
        if off in self.ptrs:
            return self.ptrs[off]
        parts = [self.read_byte(off + i) for i in range(4)]
        return Concat(*reversed(parts))

    def write_word(self, off, val):
        for p_off in range(off - 3, off + 4):
            self.ptrs.pop(p_off, None)
        if isinstance(val, Ptr):
            for i in range(4):
                self.bytes.pop(off + i, None)
            self.ptrs[off] = val
        else:
            for i in range(4):
                self.bytes[off + i] = Extract(8 * i + 7, 8 * i, val)


REGS = [f"r{i}" for i in range(13)] + ["sp", "lr", "pc"]
REG_ALIASES = {"ip": "r12", "fp": "r11", "sl": "r10", "sb": "r9"}
QREGS = [f"q{i}" for i in range(8)]
DREGS = [f"d{i}" for i in range(16)]


def norm_reg(name):
    name = name.strip().lower()
    name = REG_ALIASES.get(name, name)
    if name not in REGS:
        raise Unproved(f"unknown Arm register {name!r}")
    return name


def norm_qreg(name):
    name = name.strip().lower()
    if name not in QREGS:
        raise Unproved(f"unknown MVE Q register {name!r}")
    return name


def _parse_dreglist(op):
    op = op.strip()
    if not (op.startswith("{") and op.endswith("}")):
        raise Unproved(f"bad VFP register list {op!r}")
    dregs = []
    for part in op[1:-1].split(","):
        part = part.strip().lower()
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo, hi = lo.strip(), hi.strip()
            if lo not in DREGS or hi not in DREGS:
                raise Unproved(f"unsupported VFP register range {part!r}")
            lo_i, hi_i = int(lo[1:]), int(hi[1:])
            if lo_i > hi_i:
                raise Unproved(f"descending VFP register range {part!r}")
            for i in range(lo_i, hi_i + 1):
                dregs.append(i)
        else:
            if part not in DREGS:
                raise Unproved(f"unknown VFP register {part!r}")
            dregs.append(int(part[1:]))
    if not dregs:
        raise Unproved("empty VFP register list")
    # ARM vpush/vpop require strictly ascending contiguous D registers.
    for a, b in zip(dregs, dregs[1:]):
        if b != a + 1:
            raise Unproved(f"non-contiguous VFP register list {op!r}")
    return dregs


class Machine:
    def __init__(self, code, regions, allow_mve=True):
        """`code`: {address: (size, mnemonic, [operands])}; `regions`: {name: Region}."""
        self.code = code
        self.regions = regions
        self.allow_mve = allow_mve
        self.r = {reg: BitVecVal(0, 32) for reg in REGS}
        self.q = {q: [BitVecVal(0, 32) for _ in range(4)] for q in QREGS}
        self.r["sp"] = Ptr("stack", regions["stack"].size)
        self.r["lr"] = Ptr("return", 0)
        self.z = None
        self.steps = 0

    def reg(self, name):
        name = norm_reg(name)
        v = self.r[name]
        if isinstance(v, Ptr):
            raise Unproved(f"arithmetic on pointer in {name}")
        return v

    def set(self, name, val):
        name = norm_reg(name)
        if isinstance(val, int):
            val = BitVecVal(val & 0xFFFF_FFFF, 32)
        self.r[name] = val

    def qreg(self, name):
        return self.q[norm_qreg(name)]

    def set_q(self, name, lanes):
        assert len(lanes) == 4
        self.q[norm_qreg(name)] = list(lanes)

    def access(self, addr, n, write, elem_align=None):
        req_align = n if elem_align is None else elem_align
        return mem_contract.check_memory_access(
            self.regions,
            self.r.get("sp"),
            addr,
            n,
            write,
            ptr_cls=Ptr,
            err_cls=Unproved,
            require_concrete_offset=True,
            req_align=req_align,
        )

    def set_sp(self, new_sp):
        if not isinstance(new_sp, Ptr) or new_sp.region != "stack":
            raise Unproved(f"sp set to non-stack pointer {new_sp!r}")
        stack = self.regions["stack"]
        if not (0 <= new_sp.offset <= stack.size):
            raise Unproved(f"sp {new_sp} outside stack [0, {stack.size}]")
        if new_sp.offset % 4 != 0:
            raise Unproved(f"unaligned sp {new_sp}")
        old_sp = self.r.get("sp")
        if isinstance(old_sp, Ptr) and old_sp.region == "stack" and new_sp.offset > old_sp.offset:
            # Moving SP upward releases stack slots; on Cortex-M an exception
            # frame can overwrite them immediately, so invalidate all released
            # bytes and pointer slots.
            for off in range(old_sp.offset, new_sp.offset):
                stack.bytes.pop(off, None)
                stack.ptrs.pop(off, None)
        self.r["sp"] = new_sp

    def load_word(self, addr):
        reg = self.access(addr, 4, False)
        return reg.read_word(addr.offset)

    def load_byte(self, addr):
        reg = self.access(addr, 1, False)
        return ZeroExt(24, reg.read_byte(addr.offset))

    def store_word(self, addr, val):
        reg = self.access(addr, 4, True)
        reg.write_word(addr.offset, val)

    def load_vec32(self, addr):
        reg = self.access(addr, 16, False, elem_align=4)
        lanes = [reg.read_word(addr.offset + 4 * i) for i in range(4)]
        for w in lanes:
            if isinstance(w, Ptr):
                raise Unproved(f"vector load of pointer at {addr}")
        return lanes

    def store_vec32(self, addr, lanes):
        reg = self.access(addr, 16, True, elem_align=4)
        for i, w in enumerate(lanes):
            reg.write_word(addr.offset + 4 * i, w)


def _imm(s):
    s = s.strip()
    if s.startswith("#"):
        s = s[1:]
    return int(s, 0)


def _parse_mem(op):
    m = re.fullmatch(r"\[\s*(\w+)\s*(?:,\s*#(-?(?:0x[0-9a-fA-F]+|\d+))\s*)?\]", op.strip())
    if not m:
        raise Unproved(f"unmodelled memory operand {op!r}")
    base = norm_reg(m.group(1))
    off = int(m.group(2), 0) if m.group(2) is not None else 0
    return base, off


def _parse_reglist(op):
    op = op.strip()
    if not (op.startswith("{") and op.endswith("}")):
        raise Unproved(f"bad register list {op!r}")
    regs = []
    for part in op[1:-1].split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo_r, hi_r = norm_reg(lo), norm_reg(hi)
            if not (lo_r.startswith("r") and hi_r.startswith("r")):
                raise Unproved(f"unsupported register range {part!r}")
            for i in range(int(lo_r[1:]), int(hi_r[1:]) + 1):
                regs.append(f"r{i}")
        else:
            regs.append(norm_reg(part))
    return regs


def _split_ops(text):
    ops, buf, depth = [], [], 0
    for ch in text:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            ops.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        ops.append(tail)
    return ops


def _check_gpr(name, allow_lr=True):
    r = norm_reg(name)
    if r in ("pc", "sp") or (not allow_lr and r == "lr"):
        raise Unproved(f"disallowed special register operand {r!r}")
    return r


def _operand2_rhs(m, ops, mnem):
    rhs = m.reg(_check_gpr(ops[2], allow_lr=True))
    if len(ops) == 4:
        sm = re.fullmatch(r"ror\s+#(\d+)", ops[3].strip(), re.I)
        if not sm:
            raise Unproved(f"unmodelled {mnem} shift {ops[3]!r}")
        sh = int(sm.group(1))
        if not (1 <= sh <= 31):
            raise Unproved(f"unexpected {mnem} ror shift {sh}")
        rhs = RotateRight(rhs, sh)
    return rhs


def step(m, pc, sz, mnem, ops):
    base_mnem = mnem[:-2] if mnem.endswith(".w") else mnem
    if not m.allow_mve and base_mnem.startswith("v"):
        raise Unproved(f"FP/MVE instruction {mnem!r} disallowed in scalar-only proof at {pc:#x}")
    # Only flag-preserving instructions keep `m.z` valid; any other opcode clears
    # it unless explicitly set below (`adds`/`subs`), preventing stale-flag reads.
    if base_mnem not in ("str", "ldr", "ldrb", "push", "pop", "bne", "bx", "movw", "movt", "vpush", "vpop", "vldrw", "vstrw", "vadd", "veor", "vshr", "vsli"):
        m.z = None
    nxt = pc + sz

    if base_mnem == "push":
        regs = _parse_reglist(ops[0])
        for reg in regs:
            _check_gpr(reg, allow_lr=True)
        sp = m.r["sp"]
        if not isinstance(sp, Ptr):
            raise Unproved("push with non-pointer sp")
        new_sp = sp - 4 * len(regs)
        m.set_sp(new_sp)
        for i, reg in enumerate(regs):
            m.store_word(new_sp + 4 * i, m.r[reg])
        return nxt

    if base_mnem == "pop":
        regs = _parse_reglist(ops[0])
        sp = m.r["sp"]
        if not isinstance(sp, Ptr):
            raise Unproved("pop with non-pointer sp")
        returned = False
        for i, reg in enumerate(regs):
            if reg == "sp":
                raise Unproved("pop into sp is unmodelled")
            val = m.load_word(sp + 4 * i)
            if reg == "pc":
                if not (isinstance(val, Ptr) and val.region == "return" and val.offset == 0):
                    raise Unproved(f"pop pc loaded non-return target {val!r}")
                returned = True
            else:
                m.r[reg] = val
        m.set_sp(sp + 4 * len(regs))
        return "ret" if returned else nxt

    if base_mnem == "sub" and len(ops) == 3 and norm_reg(ops[0]) == "sp" and norm_reg(ops[1]) == "sp":
        m.set_sp(m.r["sp"] - _imm(ops[2]))
        return nxt

    if base_mnem == "add" and len(ops) == 3 and norm_reg(ops[0]) == "sp" and norm_reg(ops[1]) == "sp":
        m.set_sp(m.r["sp"] + _imm(ops[2]))
        return nxt

    if base_mnem == "str" and len(ops) == 2:
        src = _check_gpr(ops[0], allow_lr=True)
        base, off = _parse_mem(ops[1])
        if base == "pc":
            raise Unproved("pc-relative str is unmodelled")
        m.store_word(m.r[base] + off, m.r[src])
        return nxt

    if base_mnem == "ldr" and len(ops) == 2:
        dst = _check_gpr(ops[0], allow_lr=True)
        base, off = _parse_mem(ops[1])
        if base == "pc":
            raise Unproved("pc-relative ldr is unmodelled")
        m.r[dst] = m.load_word(m.r[base] + off)
        return nxt

    if base_mnem == "ldrb" and len(ops) == 2:
        dst = _check_gpr(ops[0], allow_lr=True)
        base, off = _parse_mem(ops[1])
        if base == "pc":
            raise Unproved("pc-relative ldrb is unmodelled")
        m.r[dst] = m.load_byte(m.r[base] + off)
        return nxt

    if base_mnem == "movw" and len(ops) == 2:
        dst = _check_gpr(ops[0], allow_lr=False)
        m.set(dst, _imm(ops[1]) & 0xFFFF)
        return nxt

    if base_mnem == "movt" and len(ops) == 2:
        dst = _check_gpr(ops[0], allow_lr=False)
        lo = Extract(15, 0, m.reg(dst))
        hi = BitVecVal(_imm(ops[1]) & 0xFFFF, 16)
        m.set(dst, Concat(hi, lo))
        return nxt

    if base_mnem in ("add", "adds") and len(ops) == 3 and ops[2].strip().startswith("#"):
        dst = _check_gpr(ops[0], allow_lr=False)
        lhs = _check_gpr(ops[1], allow_lr=True)
        res = m.reg(lhs) + BitVecVal(_imm(ops[2]), 32)
        m.set(dst, res)
        if base_mnem == "adds":
            val = simplify(res)
            if not is_bv_value(val):
                raise Unproved(f"symbolic adds flag at {pc:#x}: {val!r}")
            m.z = val.as_long() == 0
        return nxt

    if base_mnem == "subs" and len(ops) == 3 and ops[2].strip().startswith("#"):
        dst = _check_gpr(ops[0], allow_lr=False)
        lhs = _check_gpr(ops[1], allow_lr=True)
        res = simplify(m.reg(lhs) - BitVecVal(_imm(ops[2]), 32))
        m.set(dst, res)
        if not is_bv_value(res):
            raise Unproved(f"symbolic subs flag at {pc:#x}: {res!r}")
        m.z = (res.as_long() == 0)
        return nxt

    if base_mnem == "bne" and len(ops) == 1:
        if m.z is None:
            raise Unproved(f"bne with unknown Z flag at {pc:#x}")
        tm = re.match(r"(?:0x)?([0-9a-fA-F]+)(?:\s|<|$)", ops[0].strip())
        if not tm:
            raise Unproved(f"unparsed bne target {ops[0]!r}")
        tgt = int(tm.group(1), 16)
        if m.code and tgt not in m.code:
            raise Unproved(f"bne target {tgt:#x} outside disassembled kernel at {pc:#x}")
        return nxt if m.z else tgt

    if base_mnem == "add" and len(ops) in (3, 4):
        dst = _check_gpr(ops[0], allow_lr=False)
        lhs = _check_gpr(ops[1], allow_lr=True)
        m.set(dst, m.reg(lhs) + _operand2_rhs(m, ops, "add"))
        return nxt

    if base_mnem == "eor" and len(ops) in (3, 4):
        dst = _check_gpr(ops[0], allow_lr=False)
        lhs = _check_gpr(ops[1], allow_lr=True)
        m.set(dst, m.reg(lhs) ^ _operand2_rhs(m, ops, "eor"))
        return nxt

    if base_mnem == "ror" and len(ops) == 3:
        dst = _check_gpr(ops[0], allow_lr=False)
        src = _check_gpr(ops[1], allow_lr=False)
        cnt = _imm(ops[2])
        if not (1 <= cnt <= 31):
            raise Unproved(f"unexpected ror count {cnt}")
        m.set(dst, RotateRight(m.reg(src), cnt))
        return nxt

    if base_mnem == "orr" and len(ops) in (3, 4):
        dst = _check_gpr(ops[0], allow_lr=False)
        lhs = _check_gpr(ops[1], allow_lr=False)
        rhs = m.reg(_check_gpr(ops[2], allow_lr=False))
        if len(ops) == 4:
            sm = re.fullmatch(r"lsl\s+#(\d+)", ops[3].strip(), re.I)
            if not sm:
                raise Unproved(f"unmodelled orr shift {ops[3]!r}")
            sh = int(sm.group(1))
            if not (1 <= sh <= 31):
                raise Unproved(f"unexpected lsl shift {sh}")
            rhs = rhs << sh
        m.set(dst, m.reg(lhs) | rhs)
        return nxt

    if base_mnem == "bx" and len(ops) == 1:
        tgt = _check_gpr(ops[0], allow_lr=True)
        val = m.r[tgt]
        if not (isinstance(val, Ptr) and val.region == "return" and val.offset == 0):
            raise Unproved(f"bx {tgt} targeted non-return address {val!r}")
        return "ret"

    # --- Armv8.1-M Helium MVE vector instructions ---
    if base_mnem == "vpush" and len(ops) == 1:
        dregs = _parse_dreglist(ops[0])
        sp = m.r["sp"]
        if not isinstance(sp, Ptr):
            raise Unproved("vpush with non-pointer sp")
        new_sp = sp - 8 * len(dregs)
        m.set_sp(new_sp)
        for i, d in enumerate(dregs):
            q = m.q[f"q{d // 2}"]
            lo_lane = 2 * (d % 2)
            m.store_word(new_sp + 8 * i, q[lo_lane])
            m.store_word(new_sp + 8 * i + 4, q[lo_lane + 1])
        return nxt

    if base_mnem == "vpop" and len(ops) == 1:
        dregs = _parse_dreglist(ops[0])
        sp = m.r["sp"]
        if not isinstance(sp, Ptr):
            raise Unproved("vpop with non-pointer sp")
        for i, d in enumerate(dregs):
            w0 = m.load_word(sp + 8 * i)
            w1 = m.load_word(sp + 8 * i + 4)
            if isinstance(w0, Ptr) or isinstance(w1, Ptr):
                raise Unproved(f"vpop loaded pointer into d{d}")
            q = m.q[f"q{d // 2}"]
            lo_lane = 2 * (d % 2)
            q[lo_lane] = w0
            q[lo_lane + 1] = w1
        m.set_sp(sp + 8 * len(dregs))
        return nxt

    if base_mnem == "vdup.32" and len(ops) == 2:
        qd = norm_qreg(ops[0])
        rn = _check_gpr(ops[1], allow_lr=False)
        v = m.reg(rn)
        m.set_q(qd, [v, v, v, v])
        return nxt

    if base_mnem == "vldrw.u32" and len(ops) == 2:
        qd = norm_qreg(ops[0])
        base, off = _parse_mem(ops[1])
        if base == "pc":
            raise Unproved("pc-relative vldrw.u32 is unmodelled")
        m.set_q(qd, m.load_vec32(m.r[base] + off))
        return nxt

    if base_mnem == "vstrw.32" and len(ops) == 2:
        qs = norm_qreg(ops[0])
        base, off = _parse_mem(ops[1])
        if base == "pc":
            raise Unproved("pc-relative vstrw.32 is unmodelled")
        m.store_vec32(m.r[base] + off, m.qreg(qs))
        return nxt

    if base_mnem == "vadd.i32" and len(ops) == 3:
        qd, qn, qm = norm_qreg(ops[0]), norm_qreg(ops[1]), norm_qreg(ops[2])
        a, b = m.qreg(qn), m.qreg(qm)
        m.set_q(qd, [a[i] + b[i] for i in range(4)])
        return nxt

    if base_mnem == "veor" and len(ops) == 3:
        qd, qn, qm = norm_qreg(ops[0]), norm_qreg(ops[1]), norm_qreg(ops[2])
        a, b = m.qreg(qn), m.qreg(qm)
        m.set_q(qd, [a[i] ^ b[i] for i in range(4)])
        return nxt

    if base_mnem == "vrev32.16" and len(ops) == 2:
        qd, qn = norm_qreg(ops[0]), norm_qreg(ops[1])
        a = m.qreg(qn)
        # Halfword swap of a 32-bit word is identically RotateRight(x, 16).
        m.set_q(qd, [RotateRight(x, 16) for x in a])
        return nxt

    if base_mnem == "vshr.u32" and len(ops) == 3:
        qd, qn = norm_qreg(ops[0]), norm_qreg(ops[1])
        cnt = _imm(ops[2])
        if not (1 <= cnt <= 31):
            raise Unproved(f"unexpected vshr.u32 count {cnt}")
        a = m.qreg(qn)
        m.set_q(qd, [LShR(x, cnt) for x in a])
        return nxt

    if base_mnem == "vsli.32" and len(ops) == 3:
        qd, qn = norm_qreg(ops[0]), norm_qreg(ops[1])
        cnt = _imm(ops[2])
        if not (1 <= cnt <= 31):
            raise Unproved(f"unexpected vsli.32 shift {cnt}")
        dst_lanes = m.qreg(qd)
        src_lanes = m.qreg(qn)
        # Armv8.1-M VSLI.32: inserts (src << cnt)[31:cnt] into dst[31:cnt],
        # preserving dst[cnt-1:0]. When dst == LShR(src, 32 - cnt), this is
        # identically RotateRight(src, 32 - cnt) (same canon.py idiom as x86.py).
        out_lanes = []
        for d_lane, s_lane in zip(dst_lanes, src_lanes):
            if (
                is_app_of(d_lane, Z3_OP_BLSHR)
                and is_bv_value(d_lane.arg(1))
                and d_lane.arg(1).as_long() == 32 - cnt
                and d_lane.arg(0).eq(s_lane)
            ):
                out_lanes.append(RotateRight(s_lane, 32 - cnt))
            else:
                out_lanes.append(Concat(Extract(31 - cnt, 0, s_lane), Extract(cnt - 1, 0, d_lane)))
        m.set_q(qd, out_lanes)
        return nxt

    raise Unproved(f"unmodelled instruction at {pc:#x}: {mnem} {', '.join(ops)}")


def run(m, entry, limit=10000):
    pc = entry
    while True:
        if m.steps >= limit:
            raise Unproved(f"step limit ({limit}) exceeded at {pc:#x}")
        if pc not in m.code:
            raise Unproved(f"jumped outside disassembled code to {pc:#x}")
        sz, mnem, ops = m.code[pc]
        m.steps += 1
        nxt = step(m, pc, sz, mnem, ops)
        if nxt == "ret":
            return
        pc = nxt


def _clang():
    for c in ("clang-21", "clang-19", "clang-18", "clang-17", "clang"):
        if shutil.which(c):
            return c
    raise Unproved("clang not found")


def _objdump():
    for c in ("llvm-objdump-21", "llvm-objdump-19", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump"):
        if shutil.which(c):
            return c
    raise Unproved("llvm-objdump not found")


def assemble(src_path, mcpu="cortex-m33"):
    obj = os.path.join(tempfile.mkdtemp(), os.path.basename(src_path) + ".o")
    subprocess.run(
        [_clang(), "--target=thumbv8m.main-none-eabi", f"-mcpu={mcpu}", "-c", src_path, "-o", obj],
        check=True,
    )
    return obj


def symbols_with_sections(obj):
    out = subprocess.check_output([_objdump(), "-t", obj], text=True)
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and re.fullmatch(r"[0-9a-fA-F]+", parts[0]):
            # Clear Thumb bit 0 when present so addresses match disassembly offsets.
            # llvm-objdump -t prints: <addr> <flags...> <section> <size> <name>
            syms[parts[-1]] = (int(parts[0], 16) & ~1, parts[-3])
    return syms


def symbols(obj):
    return {name: addr for name, (addr, _sec) in symbols_with_sections(obj).items()}


def parse_disassembly(text, entry, stop):
    """Parse `llvm-objdump -d` output (with raw Thumb halfword encodings) and
    verify exact byte-for-byte coverage from `entry` to `stop` with zero gaps."""
    raw = []
    for line in text.splitlines():
        m = re.match(
            r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{4}(?:\s+[0-9a-fA-F]{4})?)\s+(\S+)(?:\s+(.*))?$",
            line,
        )
        if not m:
            continue
        addr = int(m.group(1), 16)
        if not (entry <= addr < stop):
            continue
        enc_words = m.group(2).split()
        width = 2 * len(enc_words)
        mnem = m.group(3).lower()
        rest = (m.group(4) or "").split("@", 1)[0].split("//", 1)[0].strip()
        ops = _split_ops(rest) if rest else []
        raw.append((addr, width, mnem, ops))
    if not raw or raw[0][0] != entry:
        raise Unproved(f"disassembly did not start at entry {entry:#x}")
    code = {}
    expected = entry
    for addr, width, mnem, ops in raw:
        if addr != expected:
            raise Unproved(f"disassembly gap before {addr:#x} (expected {expected:#x})")
        code[addr] = (width, mnem, ops)
        expected = addr + width
    if expected != stop:
        raise Unproved(f"disassembly ended at {expected:#x}, expected {stop:#x}")
    return code


def parse_relocations(text, entry, stop, section):
    """Reject any relocation record in `section` whose 4-byte patch site
    `[addr, addr + 4)` intersects `[entry, stop)`."""
    cur_sec = None
    for line in text.splitlines():
        sec_m = re.match(r"^\s*RELOCATION RECORDS FOR \[([^\]]+)\]:", line)
        if sec_m:
            cur_sec = sec_m.group(1)
            continue
        if cur_sec != section:
            continue
        m = re.match(r"^\s*([0-9a-fA-F]+)\s+(R_ARM_\S+)\s+(.*)$", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        if addr < stop and addr + 4 > entry:
            raise Unproved(f"unlinked relocation {m.group(2)} in {section} at {addr:#x} intersecting [{entry:#x}, {stop:#x})")


def _has_section(obj, section):
    headers = subprocess.check_output([_objdump(), "--section-headers", obj], text=True)
    for line in headers.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == section:
            return True
    return False


def disassemble(obj, entry, stop, *, section, mcpu="cortex-m33"):
    if not _has_section(obj, section):
        raise Unproved(f"section {section!r} not found in {obj}")
    reloc_out = subprocess.check_output([_objdump(), "-r", obj], text=True)
    parse_relocations(reloc_out, entry, stop, section=section)
    out = subprocess.check_output([_objdump(), "-d", f"--section={section}", f"--mcpu={mcpu}", obj], text=True)
    return parse_disassembly(out, entry, stop)
