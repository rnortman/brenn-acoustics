//! Spans of uneven length for the no-allocation tests of stages on the stage
//! protocol. Each test binary that uses them declares `mod spans;`.

use brenn_stage::Span;

/// Spans of uneven length, used in turn.
const SPANS: [usize; 4] = [1, 333, 97, 600];

/// Calls `step` over `[from, to)` in spans of the lengths of [`SPANS`] in
/// turn.
pub fn in_spans(from: usize, to: usize, mut step: impl FnMut(Span)) {
    let mut at = from;
    for len in SPANS.iter().cycle() {
        if at >= to {
            break;
        }
        let end = (at + len).min(to);
        step(Span::new(at as u64, end as u64).unwrap());
        at = end;
    }
}
