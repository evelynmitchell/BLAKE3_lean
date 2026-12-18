# The threads crate builds its hashes with core

`blake3-servil-core::hazmat` is gone. The two crates use checked tree and
batch operations rather than sharing keys, flag words, raw chaining
values, or raw compression calls.

- `TreeHasher` prepares a mode once. The pool, Pipeline, and `b3sum`
  carry `Cv` and `LastCv`: each whole value carries its level and index,
  and the right edge carries its position and length. The joins check
  these places. A root checks the submitted message length separately.
- The threads crate uses two internal hooks in `__private`:
  `tree_subtree_halves` gives two checked whole values, and
  `hasher_update_with` takes a borrowed callback for large subtrees. The Hasher checks both places
  before its stack takes their bytes. The threads crate uses these calls
  for its own multithreaded updates.
- The Pipeline hashes a room or loan on the kernels its worker was
  given. Whole rooms and slice pieces share the checked fold. Its short
  groups build typed lanes for equal whole-block messages and use the
  same kernel call as a batch. The rest hash one at a time. A group
  resolves its Pipeline's or submission's prepared mode into a local
  `TreeHasher`.

## Choosing workers and kernels

`Platform` and every `TreeHasher::*_on` platform-bypass method have been
retired (`#460`). `Platform` stays `pub(crate)` inside `blake3-servil-core`:
no external crate can name, construct, or pass a `Platform` value, and
`blake3-servil`'s workers call the same checked public `TreeHasher`
methods (`hash`, `hash_many`, `subtree_cv`, `last_cv`)
as any other caller, selecting `tree.on_this_core()` for ordinary workers.

`thread_support` is limited to non-hashing worker scheduling and storage
setup:

- `Sme2Turn` (opaque, best-effort advisory RAII turn with `acquire`,
  `is_sme2`, and `simd_degree`, zero thread-local state) and `has_sme2`;
- `prepare_collection_thread` and `prepare_sme2_scratch` (pre-warming
  thread-local buffers before worker threads park);
- `assert_slots` (validating batch shape at `Pipeline::batch` entry) and
  `fail_stop` (shared abort diagnostic).

`TreeHasher::subtree_cv_under(&turn, ...)` (borrowing the pool caller's
already-held `Sme2Turn` across its prefix pieces while honoring
`on_this_core()`), `TreeHasher::try_hash_group` (no `Platform` parameter;
takes an SME2 turn only around accepted whole-block kernel calls),
`Prepared`'s checked slot accessors, and `Part::from_checked_slots`
(`#458`) remain the narrow typed bridges. None of these exposes
compression, keys, flags, raw CVs, or `Platform` values.
