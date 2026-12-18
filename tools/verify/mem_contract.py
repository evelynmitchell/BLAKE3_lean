"""Shared memory-access safety contract for every ISA symbolic verifier
(`aarch64.py`, `x86.py`, `thumb.py`, `riscv64.py`).

Centralizing pointer validity, region bounds, live stack-pointer lower-bound
enforcement (`addr.offset >= sp.offset` for stack accesses; BLAKE3 #634),
writability, and alignment checks in one helper ensures a newly added ISA
verifier cannot silently omit any part of the memory contract.
"""


def check_memory_access(
    regions,
    sp,
    addr,
    n,
    write,
    *,
    ptr_cls,
    err_cls,
    require_concrete_offset=True,
    symbolic_in_bounds=None,
    req_align=None,
):
    """Validate an `n`-byte read or write at `addr` against `regions` and live `sp`.

    Returns the target region object on success, or raises `err_cls` on any
    contract violation:
    - non-pointer address,
    - symbolic offset when `require_concrete_offset` is True,
    - unknown (non-memory) region,
    - stack access with a non-stack `sp` or below live `sp` (`addr < sp`),
    - out-of-bounds offset/size (`[lo, region.size)`),
    - write to a read-only region,
    - misaligned access when `req_align > 1` (e.g. Cortex-M `CCR.UNALIGN_TRP`).
    """
    if not isinstance(addr, ptr_cls):
        raise err_cls(f"access through a non-pointer {addr!r}")
    if require_concrete_offset and not isinstance(addr.offset, int):
        raise err_cls(f"access with a symbolic offset at {addr!r} (offsets must stay concrete)")
    r = regions.get(addr.region)
    if r is None:
        raise err_cls(f"access to {addr.region}, which is not memory")

    if addr.region == "stack":
        if not isinstance(sp, ptr_cls) or sp.region != "stack":
            raise err_cls(f"stack access with non-stack sp {sp!r}")
        if isinstance(addr.offset, int) and isinstance(sp.offset, int) and addr.offset < sp.offset:
            raise err_cls(f"{'write' if write else 'read'} below live stack pointer {addr} < {sp}")
        lo = sp.offset
    else:
        lo = getattr(r, "lo", 0)

    if isinstance(addr.offset, int) and isinstance(lo, int) and isinstance(r.size, int):
        inside = lo <= addr.offset and addr.offset + n <= r.size
    elif symbolic_in_bounds is not None:
        inside = symbolic_in_bounds(lo, addr.offset, n, r.size)
    else:
        raise err_cls(f"symbolic bounds unsupported for {addr!r}")

    if not inside:
        raise err_cls(f"{'write' if write else 'read'} of {n} bytes at {addr} outside {r.name} [{lo}, {r.size})")

    if write and not r.writable:
        raise err_cls(f"write to read-only {r.name}")

    if req_align is not None and req_align > 1:
        if not isinstance(addr.offset, int):
            raise err_cls(f"alignment check ({req_align}B) requires concrete offset at {addr!r}")
        reg_align = getattr(r, "align", getattr(r, "alignment", 1))
        if reg_align % req_align != 0 or addr.offset % req_align != 0:
            raise err_cls(
                f"unaligned {n}-byte {'write' if write else 'read'} (need {req_align}B align) at {addr} (region align={reg_align})"
            )

    return r
