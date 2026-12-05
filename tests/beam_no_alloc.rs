//! The beam stages allocate nothing per call: after set-up, the fixed beams
//! over spans of uneven length through a source and a sink that hand out
//! pieces of a few frames, an angle set mid-stream, a save into a vector with
//! room and a restore from it, and `lost`; the selected
//! beam across a move and its fade, and `lost`; and the selector through a
//! move and `lost`, are counted by a global allocator that counts this
//! thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::beam::{FixedBeams, SelectedBeam, Selection, Selector};
use brenn_acoustics::doa::Reading;
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Pieces, Planar, PlanarMut, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const LEN: usize = 3000;
/// Spans of uneven length, used in turn.
const SPANS: [usize; 4] = [1, 333, 97, 600];
/// Where the stream is lost and taken up again.
const LOST_AT: usize = 1500;
/// The most frames in a piece the source and the sink hand out.
const PIECE: u64 = 5;

fn array() -> LineArray {
    LineArray::new(MICS, 1.54).unwrap()
}

fn mics() -> Vec<Vec<f32>> {
    (0..MICS).map(|m| noise(LEN, 0.1, 1 + m as u64)).collect()
}

/// Calls `step` over `[from, to)` in spans of the lengths of [`SPANS`] in
/// turn.
fn in_spans(from: usize, to: usize, mut step: impl FnMut(Span)) {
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

#[test]
fn the_fixed_beams_allocate_nothing() {
    let angles = [0.5, 1.5, 2.5];
    let mut beams = FixedBeams::new(array(), &angles).unwrap();
    let mics = mics();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut out = vec![vec![0.0f32; LEN]; angles.len()];
    let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let mut sink = Pieces::new(PlanarMut::new(0, &mut slices).unwrap(), PIECE);
    let mut written = 0u64;
    let mut saved = Vec::with_capacity(4096);

    let ((), allocations) = counting_alloc::allocations(|| {
        in_spans(0, LOST_AT, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        beams.set_angle(1, 2.0).unwrap();
        // Saved with frames waiting, and restored over itself.
        beams.save(&mut Put::new(&mut saved));
        beams.restore(&mut Take::new(&saved)).unwrap();
        written += beams.lost(&mut sink).unwrap().len();
        in_spans(LOST_AT, LEN, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        written += beams.lost(&mut sink).unwrap().len();
    });

    assert_eq!(allocations, 0);
    assert_eq!(written, LEN as u64);
}

#[test]
fn the_selected_beam_allocates_nothing() {
    let angles = [0.5, 1.0, 1.5, 2.0, 2.5];
    let mut output = SelectedBeam::new(array(), &angles, 160).unwrap();
    let mics = mics();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut out = vec![0.0f32; LEN];
    let mut channel = [out.as_mut_slice()];
    let mut sink = Pieces::new(PlanarMut::new(0, &mut channel).unwrap(), PIECE);
    let mut written = 0u64;
    let mut moved = false;

    let ((), allocations) = counting_alloc::allocations(|| {
        in_spans(0, LOST_AT, |span| {
            written += output.process(&source, span, &mut sink).unwrap().len();
            if !moved && span.end() >= 1000 {
                output.select(0).unwrap();
                moved = true;
            }
        });
        written += output.lost(&mut sink).unwrap().len();
        in_spans(LOST_AT, LEN, |span| {
            written += output.process(&source, span, &mut sink).unwrap().len();
        });
        written += output.lost(&mut sink).unwrap().len();
    });

    assert_eq!(allocations, 0);
    assert_eq!(written, LEN as u64);
    assert_eq!(output.selected(), 0);
}

#[test]
fn the_selector_allocates_nothing() {
    let angles = [0.5, 1.0, 1.5, 2.0, 2.5];
    let mut selector = Selector::new(&angles, 4).unwrap();
    let reading = |end: u64| Message {
        stream: StreamKey(1),
        span: Span::new(end - 1024, end).unwrap(),
        body: Reading {
            angle: Some(0.5),
            peak: 0.5,
        },
    };
    let mut moves = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |_: Message<Selection>| moves += 1;
        for k in 0..4 {
            selector.vote(&reading(1024 + 256 * k), &mut count).unwrap();
        }
        selector.lost();
        selector.vote(&reading(1024), &mut count).unwrap();
    });

    assert_eq!(allocations, 0);
    assert_eq!(moves, 1);
    assert_eq!(selector.selected(), 0);
}
