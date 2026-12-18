// The contract's check, in a process of its own: a call before initialize()
// panics, in every build, saying what the caller must do. (Its first line
// names initialize, so tools/call_initialize.py leaves it as it is.)

#[test]
#[should_panic(expected = "call blake3_servil_core::initialize() once, before any other call")]
fn a_call_before_initialize_panics() {
    // Deliberately without initialize(): this test is the contract's check.
    blake3_servil_core::convenience::hash(b"");
}

#[test]
fn every_platform_constructor_before_initialize_panics() {
    use blake3_servil_core::__private::{Sme2Turn, has_sme2};
    // Hidden thread_support platform/turn accessors must enforce initialize()
    // so safe callers cannot query CPU features or take turns before the
    // self-test runs (`Platform` itself is crate-private; #460).
    let assert_panic_contains = |name: &str, expected: &str, f: fn()| {
        let err = std::panic::catch_unwind(f).expect_err(&format!("{name} must panic"));
        let msg = err.downcast_ref::<String>().map(String::as_str).or_else(|| err.downcast_ref::<&str>().copied()).unwrap_or("");
        assert!(msg.contains(expected), "{name} panicked with {msg:?}, expected {expected:?}");
    };
    assert_panic_contains("thread_support::has_sme2", "initialize()", || {
        let _ = has_sme2();
    });
    assert_panic_contains("thread_support::Sme2Turn::acquire", "initialize()", || {
        let _ = Sme2Turn::acquire();
    });
    // `TreeHasher::hash` must enforce initialize() on both its <= 64 B fast
    // path and its multi-block path (with or without `on_this_core()`).
    assert_panic_contains("TreeHasher::hash (<= 64 B)", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain);
        let _ = tree.hash(b"hello");
    });
    assert_panic_contains("TreeHasher::on_this_core().hash (<= 64 B)", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain).on_this_core();
        let _ = tree.hash(&[0u8; 48]);
    });
    assert_panic_contains("TreeHasher::hash (> 64 B)", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain);
        let _ = tree.hash(&[0u8; 65]);
    });
    assert_panic_contains("TreeHasher::on_this_core().hash (> 64 B)", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain).on_this_core();
        let _ = tree.hash(&[0u8; 65]);
    });
    // Counter-tweaked BLINCS-0x63 TreeHasher methods must enforce initialize() even on empty slices.
    assert_panic_contains("empty TreeHasher::compress_many_at_trunc16", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain);
        tree.compress_many_at_trunc16::<16>(&[], &[], &mut []);
    });
    assert_panic_contains("empty TreeHasher::compress_chains_16_strided_trunc16", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain);
        tree.compress_chains_16_strided_trunc16(&[], 0, 1, 0, &mut []);
    });
    assert_panic_contains("empty TreeHasher::compress_counter_range", "initialize()", || {
        let tree = blake3_servil_core::throughput::TreeHasher::new(blake3_servil_core::Mode::Plain);
        tree.compress_counter_range(&[0u8; 16], 0, &mut []);
    });
}
