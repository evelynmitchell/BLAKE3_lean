# Kani's reach checks, reproduced

The standalone crate from [the report for Kani's maintainers](../../../docs/kani-upstream-report.md),
which has the measurements. With Kani 0.68.0 installed (`check.py`
installs it):

```bash
cargo kani
```

```bash
cargo kani --no-assertion-reach-checks
```

The first took 26 s with `kani-driver` at 1.9 GB; the second, 2 s.
`check.py` doesn't run this crate.
