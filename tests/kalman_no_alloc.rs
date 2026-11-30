//! The Kalman canceller allocates nothing per call: after set-up, `process`
//! over more than two hundred blocks of a four-microphone, sixteen-partition
//! canceller, in spans that are not multiples of a block, through sources and
//! a sink that hand out pieces of a few frames, then `lost`, `set_filter` and
//! `read_filter`, are counted by a global allocator that counts this thread's
//! allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use brenn_acoustics::kalman_echo::{BLOCK, KalmanCanceller, KalmanConfig, Observation};
use brenn_stage::{FrameSink, FrameSource, Message, Planar, PlanarMut, Span, StreamKey};

struct Counting;

thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    // A thread being torn down has no thread-locals left; it is not measured.
    let _ = MEASURING.try_with(|m| {
        if m.get() {
            ALLOCATIONS.with(|a| a.set(a.get() + 1));
        }
    });
}

// SAFETY: every call is passed to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const MICS: usize = 4;
const PARTITIONS: usize = 16;
const BLOCKS: usize = 210;
/// Frames in all: the last block left partial, for `lost` to write.
const LEN: usize = BLOCKS * BLOCK + 100;
/// Frames per call, not a multiple of a block.
const SPAN: usize = 777;
/// The most frames in a piece a source or the sink hands out.
const PIECE: u64 = 5;

/// A source or sink that hands out pieces of at most `PIECE` frames of the
/// one it wraps.
struct Pieces<S>(S);

fn cut(span: Span) -> Span {
    Span::new(span.start(), span.end().min(span.start() + PIECE)).unwrap()
}

impl<S: FrameSource<f32>> FrameSource<f32> for Pieces<S> {
    fn stream(&self) -> StreamKey {
        self.0.stream()
    }
    fn channels(&self) -> usize {
        self.0.channels()
    }
    fn held(&self) -> Span {
        self.0.held()
    }
    fn chunk(&self, channel: usize, span: Span) -> &[f32] {
        self.0.chunk(channel, cut(span))
    }
}

impl<S: FrameSink<f32>> FrameSink<f32> for Pieces<S> {
    fn channels(&self) -> usize {
        self.0.channels()
    }
    fn room(&self) -> Span {
        self.0.room()
    }
    fn chunk_mut(&mut self, channel: usize, span: Span) -> &mut [f32] {
        self.0.chunk_mut(channel, cut(span))
    }
}

/// `len` values of a fixed pseudo-random sequence from `seed`, within
/// `[-amplitude, amplitude)`.
fn noise(len: usize, amplitude: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * amplitude
        })
        .collect()
}

#[test]
fn processing_and_every_other_call_allocate_nothing() {
    let mut canceller = KalmanCanceller::new(KalmanConfig {
        mics: MICS,
        partitions: PARTITIONS,
        drift: 0.99999,
    })
    .unwrap();
    let reference = noise(LEN, 0.1, 1);
    let mics: Vec<Vec<f32>> = (0..MICS)
        .map(|m| {
            let near = noise(LEN, 0.01, 2 + m as u64);
            // An echo of the reference, one frame later per microphone.
            (0..LEN)
                .map(|n| near[n] + 0.5 * if n > m { reference[n - m - 1] } else { 0.0 })
                .collect()
        })
        .collect();
    let mut outs = vec![vec![0.0f32; LEN]; MICS];
    let filters = vec![noise(PARTITIONS * BLOCK, 1e-3, 9); MICS];
    let mut read = vec![0.0f32; PARTITIONS * BLOCK];

    let reference_view = [reference.as_slice()];
    let mic_views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
    let filter_views: Vec<&[f32]> = filters.iter().map(|f| f.as_slice()).collect();
    let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    let reference_source = Pieces(Planar::new(StreamKey(0), 0, &reference_view).unwrap());
    let mic_source = Pieces(Planar::new(StreamKey(1), 0, &mic_views).unwrap());
    let mut sink = Pieces(PlanarMut::new(0, &mut out_views).unwrap());
    let mut messages = 0usize;
    let mut written = 0u64;

    MEASURING.with(|m| m.set(true));
    let mut start = 0;
    while start < LEN {
        let end = (start + SPAN).min(LEN);
        let span = Span::new(start as u64, end as u64).unwrap();
        written += canceller
            .process(
                &reference_source,
                &mic_source,
                span,
                &mut sink,
                &mut |_: Message<Observation>| messages += 1,
            )
            .unwrap()
            .len();
        start = end;
    }
    let lost = canceller.lost(&mut sink).unwrap();
    canceller.set_filter(&filter_views, 1e-3).unwrap();
    canceller.read_filter(MICS - 1, &mut read).unwrap();
    MEASURING.with(|m| m.set(false));

    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
    assert_eq!(messages, BLOCKS * MICS);
    assert_eq!(written, (BLOCKS * BLOCK) as u64);
    assert_eq!(
        lost,
        Span::new((BLOCKS * BLOCK) as u64, LEN as u64).unwrap()
    );
    assert!(read.iter().all(|t| t.is_finite()));
}
