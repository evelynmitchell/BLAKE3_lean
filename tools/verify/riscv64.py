"""A symbolic RV64I + RVV 1.0 (Zve32x + Zvkb) machine for proving the RISC-V
Tier 2 scalar (#598) and vector (#631) kernels.

Instruction subset:
- Scalar RV64I: addi, addiw, addw, andi, beq, beqz, bne, bnez, j, lbu, ld, li,
  lui, lw, mv, or, ret, sd, slli, slliw, srli, srliw, sw, xor, zext.b.
- Vector RVV 1.0 (Zve32x, SEW=32, LMUL=1, ta, ma): csrr (vlenb), vsetvli,
  vle32.v, vse32.v, vmv.v.x, vmv.v.v, vadd.vv, vadd.vi, vxor.vv, vor.vv,
  vsrl.vi, vsll.vi.
- Vector Bit-manipulation (Zvkb): vror.vi.
Anything else raises Unproved.
"""

import re
import subprocess
import tempfile
import os

from z3 import BitVec, BitVecVal, Concat, Extract, LShR, SignExt, ZeroExt, is_bv_value, simplify
import mem_contract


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

    def __repr__(self):
        return f"Ptr({self.region}, {self.offset})"


class Region:
    def __init__(self, name, size, writable, initial=None):
        """`initial`: offset -> 8-bit term for untouched bytes, or None."""
        self.name, self.size, self.writable, self.initial = name, size, writable, initial
        self.bytes = {}

    def read_byte(self, off):
        if off in self.bytes:
            return self.bytes[off]
        if self.initial is None:
            raise Unproved(f"read of unwritten {self.name}+{off}")
        return self.initial(off)

    def write_byte(self, off, val):
        self.bytes[off] = val


REGS = (["zero", "ra", "sp", "gp", "tp"] + [f"a{i}" for i in range(8)]
        + [f"t{i}" for i in range(7)] + [f"s{i}" for i in range(12)])


VREGS = [f"v{i}" for i in range(32)]


class Machine:
    def __init__(self, code, regions, vlen=128):
        """`code`: {address: (mnemonic, [operands])}; `regions`: {name: Region}.
        `vlen`: hardware vector register width in bits (multiple of 32, >= 32)."""
        if vlen < 32 or vlen % 32 != 0:
            raise ValueError(f"vlen must be a positive multiple of 32, got {vlen}")
        self.code, self.regions = code, regions
        self.x = {r: BitVecVal(0, 64) for r in REGS}
        self.x["sp"] = Ptr("stack", regions["stack"].size)
        self.x["ra"] = Ptr("return", 0)
        self.vlen = vlen
        self.vlmax = vlen // 32
        self.vl = None
        self.vtype = None
        self.v = {vr: [BitVec(f"{vr}_in_{l}", 32) for l in range(self.vlmax)] for vr in VREGS}
        self._ta_counter = 0
        self.steps = 0

    def tail_poison(self):
        """Fresh symbolic 32-bit word representing a tail-agnostic (ta) lane."""
        self._ta_counter += 1
        return BitVec(f"rvv_ta_{self._ta_counter}", 32)

    def require_v_e32_m1(self):
        if self.vl is None or self.vtype != ("e32", "m1", "ta", "ma"):
            raise Unproved("vector instruction executed before vsetvli e32, m1, ta, ma")
        return self.vl

    def set_v(self, name, active_lanes):
        if name not in self.v:
            raise Unproved(f"unknown vector register {name!r}")
        vl = self.require_v_e32_m1()
        assert len(active_lanes) == vl
        self.v[name] = list(active_lanes) + [self.tail_poison() for _ in range(self.vlmax - vl)]

    def get_v(self, name):
        if name not in self.v:
            raise Unproved(f"unknown vector register {name!r}")
        vl = self.require_v_e32_m1()
        return self.v[name][:vl]

    def reg(self, name):
        if name == "zero":
            return BitVecVal(0, 64)
        v = self.x[name]
        if isinstance(v, Ptr):
            raise Unproved(f"arithmetic on pointer in {name}")
        return v

    def set(self, name, val):
        if name == "zero":
            return
        if isinstance(val, int):
            val = BitVecVal(val & ((1 << 64) - 1), 64)
        self.x[name] = val

    def access(self, addr, n, write):
        return mem_contract.check_memory_access(
            self.regions,
            self.x.get("sp"),
            addr,
            n,
            write,
            ptr_cls=Ptr,
            err_cls=Unproved,
            require_concrete_offset=True,
        )

    def load(self, addr, n, signed):
        r = self.access(addr, n, False)
        parts = [r.read_byte(addr.offset + i) for i in range(n)]
        val = Concat(*reversed(parts)) if n > 1 else parts[0]
        if n == 8:
            return val
        return SignExt(64 - 8 * n, val) if signed else ZeroExt(64 - 8 * n, val)

    def store(self, addr, val, n):
        r = self.access(addr, n, True)
        for i in range(n):
            r.write_byte(addr.offset + i, Extract(8 * i + 7, 8 * i, val))


def _imm(s):
    return int(s, 0)


def _concrete_u64(val, what):
    if isinstance(val, Ptr):
        raise Unproved(f"{what} on pointer {val!r}")
    s = simplify(val)
    if not is_bv_value(s):
        raise Unproved(f"{what} depends on symbolic value {s}")
    return s.as_long() & ((1 << 64) - 1)


def _rot32(x, n):
    n &= 31
    if n == 0:
        return x
    return LShR(x, n) | (x << (32 - n))


def step(m, pc, mnem, ops):
    """Execute one instruction; return next pc, or "ret"."""
    def r(name):
        return m.reg(name)

    def mem(op):
        # offset(base) form
        mm = re.fullmatch(r"(-?(?:0x[0-9a-fA-F]+|\d+))\((\w+)\)", op)
        if not mm:
            raise Unproved(f"bad memory operand {op!r}")
        base = m.x[mm.group(2)]
        if not isinstance(base, Ptr):
            raise Unproved(f"memory access through non-pointer {mm.group(2)}")
        return base + int(mm.group(1), 0)

    def vmem(op):
        # (base) unit-stride vector memory operand
        mm = re.fullmatch(r"\((\w+)\)", op)
        if not mm:
            raise Unproved(f"bad vector memory operand {op!r}")
        base = m.x[mm.group(1)]
        if not isinstance(base, Ptr):
            raise Unproved(f"vector memory access through non-pointer {mm.group(1)}")
        return base

    if mnem == "ret":
        return "ret"
    if mnem == "j":
        return _imm(ops[0])
    if mnem == "beqz":
        return _imm(ops[1]) if _concrete_u64(r(ops[0]), "beqz") == 0 else pc + 4
    if mnem == "bnez":
        return _imm(ops[1]) if _concrete_u64(r(ops[0]), "bnez") != 0 else pc + 4
    if mnem == "beq":
        return _imm(ops[2]) if _concrete_u64(r(ops[0]), "beq") == _concrete_u64(r(ops[1]), "beq") else pc + 4
    if mnem == "bne":
        return _imm(ops[2]) if _concrete_u64(r(ops[0]), "bne") != _concrete_u64(r(ops[1]), "bne") else pc + 4

    dst = ops[0] if ops else None
    if mnem == "mv":
        m.set(dst, m.x[ops[1]])
    elif mnem == "addi":
        base = m.x[ops[1]]
        if isinstance(base, Ptr):
            m.set(dst, base + _imm(ops[2]))
        else:
            m.set(dst, r(ops[1]) + _imm(ops[2]))
    elif mnem == "addiw":
        m.set(dst, SignExt(32, Extract(31, 0, r(ops[1]) + _imm(ops[2]))))
    elif mnem == "addw":
        m.set(dst, SignExt(32, Extract(31, 0, r(ops[1]) + r(ops[2]))))
    elif mnem == "andi":
        m.set(dst, r(ops[1]) & _imm(ops[2]))
    elif mnem == "li":
        m.set(dst, _imm(ops[1]))
    elif mnem == "lui":
        # imm is the 20-bit upper immediate; masking also normalizes a
        # signed-decimal rendering (e.g. `lui a0, -1`) to the same bits.
        m.set(dst, SignExt(32, BitVecVal((_imm(ops[1]) & 0xFFFFF) << 12, 32)))
    elif mnem == "zext.b":
        m.set(dst, ZeroExt(56, Extract(7, 0, r(ops[1]))))
    elif mnem == "slli":
        m.set(dst, r(ops[1]) << _imm(ops[2]))
    elif mnem == "slliw":
        m.set(dst, SignExt(32, Extract(31, 0, r(ops[1])) << _imm(ops[2])))
    elif mnem == "srli":
        m.set(dst, LShR(r(ops[1]), _imm(ops[2])))
    elif mnem == "srliw":
        m.set(dst, SignExt(32, LShR(Extract(31, 0, r(ops[1])), _imm(ops[2]))))
    elif mnem == "or":
        m.set(dst, r(ops[1]) | r(ops[2]))
    elif mnem == "xor":
        m.set(dst, r(ops[1]) ^ r(ops[2]))
    elif mnem == "lw":
        m.set(dst, m.load(mem(ops[1]), 4, True))
    elif mnem == "lbu":
        m.set(dst, m.load(mem(ops[1]), 1, False))
    elif mnem == "ld":
        m.set(dst, m.load(mem(ops[1]), 8, False))
    elif mnem == "sw":
        m.store(mem(ops[1]), Extract(31, 0, r(ops[0])), 4)
    elif mnem == "sd":
        v = m.x[ops[0]]
        if isinstance(v, Ptr):
            raise Unproved("storing a pointer with sd (kernel stores only data)")
        m.store(mem(ops[1]), v, 8)
    elif mnem == "csrr":
        if ops[1] != "vlenb":
            raise Unproved(f"unhandled csrr {ops}")
        m.set(dst, m.vlen // 8)
    elif mnem == "vsetvli":
        if len(ops) != 6 or tuple(ops[2:6]) != ("e32", "m1", "ta", "ma"):
            raise Unproved(f"unsupported vsetvli config {ops}")
        avl = _concrete_u64(r(ops[1]), "vsetvli avl")
        vl = min(avl, m.vlmax)
        m.vl = vl
        m.vtype = ("e32", "m1", "ta", "ma")
        m.set(dst, vl)
    elif mnem == "vle32.v":
        vl = m.require_v_e32_m1()
        base = vmem(ops[1])
        lanes = [Extract(31, 0, m.load(base + 4 * l, 4, False)) for l in range(vl)]
        m.set_v(dst, lanes)
    elif mnem == "vse32.v":
        vl = m.require_v_e32_m1()
        base = vmem(ops[1])
        vals = m.get_v(ops[0])
        for l in range(vl):
            m.store(base + 4 * l, vals[l], 4)
    elif mnem == "vmv.v.x":
        vl = m.require_v_e32_m1()
        w = Extract(31, 0, r(ops[1]))
        m.set_v(dst, [w for _ in range(vl)])
    elif mnem == "vmv.v.v":
        m.set_v(dst, m.get_v(ops[1]))
    elif mnem == "vadd.vv":
        a, b = m.get_v(ops[1]), m.get_v(ops[2])
        m.set_v(dst, [x + y for x, y in zip(a, b)])
    elif mnem == "vadd.vi":
        imm = _imm(ops[2])
        if not (-16 <= imm <= 15):
            raise Unproved(f"vadd.vi immediate out of range: {imm}")
        iv = BitVecVal(imm & 0xFFFFFFFF, 32)
        m.set_v(dst, [x + iv for x in m.get_v(ops[1])])
    elif mnem == "vxor.vv":
        a, b = m.get_v(ops[1]), m.get_v(ops[2])
        m.set_v(dst, [x ^ y for x, y in zip(a, b)])
    elif mnem == "vor.vv":
        a, b = m.get_v(ops[1]), m.get_v(ops[2])
        m.set_v(dst, [x | y for x, y in zip(a, b)])
    elif mnem == "vsrl.vi":
        n = _imm(ops[2])
        if not (0 <= n < 32):
            raise Unproved(f"vsrl.vi shift out of range: {n}")
        m.set_v(dst, [LShR(x, n) for x in m.get_v(ops[1])])
    elif mnem == "vsll.vi":
        n = _imm(ops[2])
        if not (0 <= n < 32):
            raise Unproved(f"vsll.vi shift out of range: {n}")
        m.set_v(dst, [x << n for x in m.get_v(ops[1])])
    elif mnem == "vror.vi":
        n = _imm(ops[2])
        if not (0 <= n < 32):
            raise Unproved(f"vror.vi rotate out of range: {n}")
        m.set_v(dst, [_rot32(x, n) for x in m.get_v(ops[1])])
    else:
        raise Unproved(f"unhandled instruction {mnem} {ops}")
    return pc + 4


def run(m, entry, max_steps=100_000):
    pc = entry
    while True:
        m.steps += 1
        if m.steps > max_steps:
            raise Unproved("too many steps")
        if pc not in m.code:
            raise Unproved(f"execution reached {pc:#x}, outside the code under proof")
        mnem, ops = m.code[pc]
        nxt = step(m, pc, mnem, ops)
        if nxt == "ret":
            to = m.x["ra"]
            if isinstance(to, Ptr) and to.region == "return":
                return m
            raise Unproved(f"return through {to!r}")
        pc = nxt


CC = os.environ.get("RISCV_CC", "clang")


def assemble(path):
    obj = os.path.join(tempfile.mkdtemp(), "kernel.o")
    subprocess.run([CC, "--target=riscv64-linux-gnu", "-march=rv64i", "-mno-relax", "-c", path, "-o", obj], check=True)
    return obj


def symbols(obj):
    """Symbols defined in .text, by name. Mapping symbols ($x/$d) are
    dropped, so a section or file symbol can never alias a kernel entry
    or its end label; callers assert the exact names they need exist."""
    out = subprocess.run(["llvm-objdump", "--syms", obj], capture_output=True, text=True, check=True).stdout
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        # ADDR FLAGS SECTION SIZE NAME (flags may be several tokens)
        if len(parts) < 5:
            continue
        try:
            addr = int(parts[0], 16)
        except ValueError:
            continue
        if ".text" not in parts or parts[-1].startswith("$"):
            continue
        syms[parts[-1]] = addr
    return syms


def disassemble(obj, start, stop, mattr=None):
    # Refuse unresolved relocations inside [start, stop): an unlinked object's
    # branch/jump target would read as PC+0 if a relocation remained pending.
    rel = subprocess.run(["llvm-objdump", "-r", obj], capture_output=True, text=True, check=True).stdout
    in_text_rel = False
    for line in rel.splitlines():
        if line.startswith("RELOCATION RECORDS FOR "):
            in_text_rel = "[.text]" in line
            continue
        if in_text_rel:
            rm = re.match(r"\s*([0-9a-fA-F]+)\s+(\S+)", line)
            if rm:
                raddr = int(rm.group(1), 16)
                if start <= raddr < stop:
                    raise Unproved(f"unresolved relocation {rm.group(2)} at {raddr:#x} inside proved range [{start:#x}, {stop:#x})")
    cmd = ["llvm-objdump", "-d", "--no-show-raw-insn"]
    if mattr:
        cmd.append(f"--mattr={mattr}")
    cmd.append(obj)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    code = {}
    for line in out.splitlines():
        mm = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if not mm:
            continue
        addr = int(mm.group(1), 16)
        if not (start <= addr < stop):
            continue
        ops = [o.strip() for o in mm.group(3).split(",")] if mm.group(3).strip() else []
        # objdump prints register-offset operands without spaces already; strip comments
        ops = [o.split("<")[0].strip() for o in ops]
        # Some objdump configurations print x8 as fp; the machine calls it s0.
        ops = [("s0" if o == "fp" else o) for o in ops]
        code[addr] = (mm.group(2), ops)
    # Nothing in [start, stop) may be silently dropped: the proved code is
    # exactly the contiguous instruction stream between the two symbols.
    expect = start
    for addr in sorted(code):
        if addr != expect:
            raise Unproved(f"disassembly gap at {addr:#x} (expected {expect:#x}); refusing to prove a partial stream")
        expect = addr + 4
    if expect != stop:
        raise Unproved(f"disassembly ends at {expect:#x}, but the end symbol is at {stop:#x}")
    return code
