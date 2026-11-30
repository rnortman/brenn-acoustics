//! Reading a stage's input through a frame source, shared by the stages.

use brenn_stage::{FrameSource, Span, chunks};

/// Whether every sample of `span` in channels `0..channels` of `source` is
/// finite.
pub(crate) fn all_finite(
    source: &(impl FrameSource<f32> + ?Sized),
    channels: usize,
    span: Span,
) -> bool {
    (0..channels).all(|c| chunks(source, c, span).all(|piece| piece.iter().all(|x| x.is_finite())))
}

/// Copies `span` of `channel` of `source` into `line`, `span.len()` values.
pub(crate) fn copy_from(
    source: &(impl FrameSource<f32> + ?Sized),
    channel: usize,
    span: Span,
    line: &mut [f32],
) {
    let mut at = 0;
    for piece in chunks(source, channel, span) {
        line[at..at + piece.len()].copy_from_slice(piece);
        at += piece.len();
    }
}
