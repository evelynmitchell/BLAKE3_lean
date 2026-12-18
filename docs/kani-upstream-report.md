# Report for model-checking/kani (not yet filed)

**Title:** Assertion reachability checks make CBMC emit a full JSON trace per reached assertion; kani-driver buffers and parses them all (1.9 GB RSS on a 35-line harness CBMC checks in 0.3 GB)

**Versions:** Kani 0.68.0, CBMC 6.11.0, x86-64 Linux.

## What happens

With the default assertion reachability checks, each reachability
property that is reachable comes back from CBMC as a FAILURE with a
counterexample trace. With `--json-ui`, each assignment step in a trace
carries the full value of the object assigned to. Where a harness holds
a large uninitialized array, one such step is megabytes of JSON, and
each trace has several.

kani-driver reads all of CBMC's output, then parses it once CBMC exits.

## Reproduction

In this repository the crate is `tools/verify/kani/reach-checks-repro/`.

`Cargo.toml`:

```toml
[package]
name = "repro"
version = "0.1.0"
edition = "2021"

[lints.rust]
unexpected_cfgs = { level = "allow", check-cfg = ['cfg(kani)'] }
```

`src/lib.rs`:

```rust
use core::mem::MaybeUninit;

pub struct Big {
    stage: [MaybeUninit<u8>; 16384],
    len: usize,
}

impl Big {
    pub fn new() -> Self {
        Big { stage: [MaybeUninit::uninit(); 16384], len: 0 }
    }

    /// Copies up to 64 bytes of `input` to the start of the stage.
    pub fn update(&mut self, input: &[u8]) {
        assert!(input.len() <= 64);
        let mut i = 0;
        while i < input.len() {
            self.stage[i].write(input[i]);
            i += 1;
        }
        self.len = input.len();
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(66)]
fn write_and_read() {
    let input: [u8; 64] = kani::any();
    let mut big = Big::new();
    big.update(&input);
    assert!(big.len == 64);
    assert!(unsafe { big.stage[63].assume_init() } == input[63]);
}
```

Run `cargo kani`, then `cargo kani --no-assertion-reach-checks`.

## Numbers

Measured on a 4-CPU x86-64 VM with 16 GB, the harness already compiled.
Peak RSS is sampled every 0.5 s.

| | Wall time | kani-driver peak RSS | cbmc peak RSS |
|---|---|---|---|
| default | 26 s | 1,941 MB | 266 MB |
| `--no-assertion-reach-checks` | 2 s | not sampled: too brief | not sampled |
| default, `-Z unstable-options --cbmc-args --compact-trace` | 26 s | 1,937 MB | 266 MB |
| default, with the array zeroed (`[u8; 16384]`, `[0; 16384]`) | 6 s | not sampled | not sampled |

Running the same CBMC command by hand in the default case:

- CBMC writes 560 MB of JSON.
- 38 properties; the 8 reachability checks each carry a trace, 19 to
  21 MB apiece, of 609 to 3,064 steps.
- The largest single step is 5 MB: the assignment of `Big::new`'s
  return value's `stage`, all 16,384 elements written out.

## In our crate

The struct there is about 24 KiB with a 16 KiB uninitialized array
inside. One probe harness: 73 s and 5,350 MB in kani-driver against
837 MB in cbmc, with 1.55 GB of CBMC output; with
`--no-assertion-reach-checks`, 28 s and 30 MB in kani-driver.

A slightly larger harness was killed for lack of memory on a 15 GB
machine, reported as "CBMC appears to have run out of memory", although
CBMC itself was under 1 GB. With `--no-assertion-reach-checks` it
verifies in 32 s.

## Suggestions

1. Don't request traces for reachability checks, or ask CBMC for them
   without assignment values.
2. Parse CBMC's JSON output as a stream rather than holding it whole.
3. When the driver, not CBMC, runs out of memory, say so: the current
   message sends users to shrink a proof that is already small.

Related: PR 4680 (`--compact-trace` for concrete playback), which
describes the same oversized traces and needs a newer CBMC.
