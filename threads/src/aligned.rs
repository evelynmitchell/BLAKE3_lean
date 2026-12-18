//! 128-byte aligned wrapper for concurrent atomic fields.
//!
//! Aligned to 128 bytes — not 64 — so independent atomic slots stay free of
//! false sharing on both 128-byte Apple Silicon lines and 64-byte x86-64
//! adjacent-line prefetchers.

/// A value aligned to 128 bytes to isolate concurrent atomic traffic from
/// false sharing across Apple Silicon (128 B lines) and x86-64 (64 B lines
/// with 128 B adjacent-line prefetch).
#[repr(align(128))]
pub(crate) struct Aligned128<T>(pub(crate) T);

impl<T> core::ops::Deref for Aligned128<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
