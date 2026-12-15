//! The buffers a stage allocates in `new`, shared by the stages.

/// `len` copies of `value`, or `None` when the allocator refuses them.
pub(crate) fn filled<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).ok()?;
    buffer.resize(len, value);
    Some(buffer)
}

/// [`filled`] at a length reckoned by checked arithmetic: `None` where the
/// length did not fit a `usize`, a refusal like the allocator's.
pub(crate) fn sized<T: Clone>(len: Option<usize>, value: T) -> Option<Vec<T>> {
    filled(len?, value)
}
