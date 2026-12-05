//! Whether one channel of a stream holds signal, block by block:
//! [`Activity`].
//!
//! A stage on the stage protocol, the `brenn_stage` crate. It reads one
//! channel of a [`FrameSource`] in blocks of a fixed length and says, for
//! each block, its mean square and whether that is above a floor, as a
//! [`Message`] stamped with the source's stream and the block's span. It is
//! specific to no signal: what a block above the floor means is its caller's.
//!
//! **What it does not do.** It holds no hangover and joins no blocks into
//! runs: a pause inside a signal is inactive blocks, and how long a run of
//! them ends anything is the rule of whoever reads the blocks.
//!
//! **Clocks.** One input stream, so one clock and one epoch. A message's span
//! is indices of that stream's clock in one epoch and names no epoch.
//! [`ActivityConfig::block`] is a count of frames of that clock, a duration
//! only at its nominal rate, which the stage does not read. A block is a
//! function of its frames alone. A break, a loss of known length or a new
//! epoch is told through [`Activity::lost`], and no message covers one.
//!
//! **Saved state.** [`Activity::save`] writes the state to bytes and
//! [`Activity::restore`] reads them into a state built from the same
//! configuration, which then emits what the saved one would have, to the
//! bit: the block being filled is saved with its first frame, its frames
//! consumed and their sum. The saved indices are of the stream last
//! consumed, in its epoch then; whoever restores hands it that stream on
//! from there.

use brenn_stage::saved::{Put, Refused, Take};
use brenn_stage::{Cursor, FrameSource, Message, MessageSink, Span, SpanError, StreamKey, Timing};
use brenn_stage::{check_held, chunks};
use std::fmt;

/// [`Activity`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"act1");

/// How [`Activity`] reads its channel. There is no default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivityConfig {
    /// The channel of the source read.
    pub channel: usize,
    /// The block length, in frames of the source's stream's clock: at least
    /// 1.
    pub block: usize,
    /// The mean square a block must be above to be active, at the source's
    /// own scale: finite and not negative. At 0 a block is active when its
    /// mean square, as `f32`, is above zero, so a block of zeros is inactive,
    /// and so is one whose mean square is too small for an `f32` to hold.
    pub floor: f32,
}

/// One block's level, the body of a [`Message`] stamped with the source's
/// stream and the block's span, in one epoch of its clock. A function of
/// those frames alone. It names no channel: the channel is the one the
/// stage was configured with, and a caller that passes the message on says
/// which.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    /// The sum of the squares of the block's samples, accumulated in `f64`,
    /// divided by the block's length in frames, as `f32`: as
    /// [`crate::level::mean_square`] computes it over the same span. At the
    /// source's own scale.
    pub mean_square: f32,
    /// Whether `mean_square` is above the configured floor.
    pub active: bool,
}

/// Why [`Activity`] refused its configuration or its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivityError {
    /// The block length is 0 frames.
    Block,
    /// The floor is negative, NaN or infinite.
    Floor,
    /// The configured channel is not below the source's `channels`.
    Channel { channel: usize, channels: usize },
    /// A span does not continue, or the source does not hold it: indices of
    /// the source's stream's clock.
    Span(SpanError),
    /// A sample of the channel in the span is NaN or infinite.
    NonFinite,
}

impl fmt::Display for ActivityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActivityError::Block => write!(f, "a block of no frames"),
            ActivityError::Floor => write!(f, "the floor is not finite and not negative"),
            ActivityError::Channel { channel, channels } => {
                write!(f, "channel {channel} of a source of {channels} channels")
            }
            ActivityError::Span(error) => error.fmt(f),
            ActivityError::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for ActivityError {}

impl From<SpanError> for ActivityError {
    fn from(error: SpanError) -> ActivityError {
        ActivityError::Span(error)
    }
}

/// Whether one channel holds signal, read in blocks of
/// [`ActivityConfig::block`] frames.
///
/// Blocks sit on a grid anchored at the first span consumed after
/// construction or after [`Activity::lost`]: the first block starts at that
/// span's start, and each next block where the last ended. What it emits
/// depends on the frames consumed, in order, and not on how calls cut them.
///
/// The state is `Clone`, and a clone continues exactly as the original.
/// Nothing is allocated after [`Activity::new`].
///
/// **Clocks.** It reads one stream's frames, indices of that stream's clock
/// in one epoch, as every span handed to [`Activity::process`] is; it
/// compares no stream key and reads no rate. Its caller tells it of every
/// frame it will not be given with [`Activity::lost`].
#[derive(Clone, Debug)]
pub struct Activity {
    config: ActivityConfig,
    cursor: Cursor,
    /// The stream of the last span consumed.
    stream: StreamKey,
    /// The index of the first frame of the block being filled.
    start: u64,
    /// Frames of the block being filled that have been consumed.
    filled: usize,
    /// The sum of the squares of those frames.
    sum: f64,
}

impl Activity {
    /// A stage reading as `config` says, nothing consumed. Refuses a block
    /// of no frames and a floor that is negative or not finite.
    pub fn new(config: ActivityConfig) -> Result<Activity, ActivityError> {
        if config.block == 0 {
            return Err(ActivityError::Block);
        }
        if !(config.floor.is_finite() && config.floor >= 0.0) {
            return Err(ActivityError::Floor);
        }
        Ok(Activity {
            config,
            cursor: Cursor::new(),
            stream: StreamKey(0),
            start: 0,
            filled: 0,
            sum: 0.0,
        })
    }

    /// The stage's lag, `block - 1` frames, and its context, 0, both in
    /// frames of the source's stream's clock: a block is said once its last
    /// frame is consumed, and depends on nothing before it.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: self.config.block as u64 - 1,
            context: 0,
        }
    }

    /// Consumes `span` of the configured channel of `source`, continuing from
    /// the last span consumed, and emits to `messages`, in order, one
    /// [`Block`] for every block the span completes, stamped with
    /// `source.stream()` and the block's span: at most
    /// `span.len() / block + 1` messages. A span of no frames returns at
    /// once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes or is emitted: a
    /// channel not below `source.channels()`, a span that does not start
    /// where the last one ended (unless it is the first since construction
    /// or [`Activity::lost`]), a source that does not hold the span, and a
    /// sample of the channel in the span that is not finite.
    ///
    /// `span` is indices of `source`'s stream's clock in one epoch, holding
    /// no break and no lost frame (convention 6 of `brenn_stage`).
    pub fn process(
        &mut self,
        source: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        messages: &mut impl MessageSink<Message<Block>>,
    ) -> Result<(), ActivityError> {
        if span.is_empty() {
            return Ok(());
        }
        let channel = self.config.channel;
        let channels = source.channels();
        if channel >= channels {
            return Err(ActivityError::Channel { channel, channels });
        }
        self.cursor.check(span)?;
        check_held(source, span)?;
        if !chunks(source, channel, span).all(|piece| piece.iter().all(|x| x.is_finite())) {
            return Err(ActivityError::NonFinite);
        }

        if !self.cursor.anchored() {
            self.start = span.start();
            self.filled = 0;
            self.sum = 0.0;
        }
        self.stream = source.stream();
        let block = self.config.block;
        for piece in chunks(source, channel, span) {
            for &x in piece {
                let x = f64::from(x);
                self.sum += x * x;
                self.filled += 1;
                if self.filled == block {
                    self.emit(messages);
                }
            }
        }
        self.cursor.advance(span);
        Ok(())
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index.
    ///
    /// A block still filling is emitted as it stands, over the frames it
    /// holds and with their mean square, stamped with the stream last
    /// consumed; it belongs to the side before. With no block filling it
    /// emits nothing. The grid is then dropped, and the next span consumed
    /// anchors a new one at whatever index it starts. So every frame
    /// consumed is described by exactly one message once its block completes
    /// or a discontinuity is stated.
    pub fn lost(&mut self, messages: &mut impl MessageSink<Message<Block>>) {
        if self.filled > 0 {
            self.emit(messages);
        }
        self.cursor.lost();
    }

    /// Saves the state, as `brenn_stage::saved` states: the cursor, the
    /// stream last consumed, the block being filled's first frame, its
    /// frames consumed and their sum of squares. The configuration is not
    /// saved. Allocates nothing where `put`'s vector has room.
    ///
    /// The cursor's end and the block's first frame are indices of the
    /// stream last consumed, in the epoch it was counting in; the bytes name
    /// the stream and no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(MARK);
        self.cursor.save(put);
        put.stream(self.stream);
        put.u64(self.start);
        put.usize(self.filled);
        put.f64(self.sum);
    }

    /// Restores a state [`Activity::save`] saved into this one, built from
    /// the configuration the saved one was. It then continues as the saved
    /// one would. Refuses, changing nothing: another mark, bytes that end
    /// early, a block filled to the configured length or beyond, and a sum
    /// that is negative or not finite. Allocates nothing.
    ///
    /// The frames handed next continue the saved stream in the saved epoch
    /// from where the saved state stood, or [`Activity::lost`] is called
    /// first: that is the caller's to hold, as across any two calls.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        ahead.mark(MARK)?;
        let mut cursor = Cursor::new();
        cursor.restore(&mut ahead)?;
        let stream = ahead.stream()?;
        let start = ahead.u64()?;
        let filled = ahead.usize("block filled")?;
        let sum = ahead.f64()?;
        if filled >= self.config.block {
            return Err(Refused::Value {
                what: "block filled",
            });
        }
        if !(sum.is_finite() && sum >= 0.0) {
            return Err(Refused::Value {
                what: "sum of squares",
            });
        }
        *take = ahead;
        self.cursor = cursor;
        self.stream = stream;
        self.start = start;
        self.filled = filled;
        self.sum = sum;
        Ok(())
    }

    /// Emits the block being filled, over the `filled` frames from `start`,
    /// and begins the next where it ends.
    fn emit(&mut self, messages: &mut impl MessageSink<Message<Block>>) {
        let mean_square = (self.sum / self.filled as f64) as f32;
        let span = Span::from_len(self.start, self.filled as u64)
            .expect("a block ends at a frame consumed");
        messages.emit(Message {
            stream: self.stream,
            span,
            body: Block {
                mean_square,
                active: mean_square > self.config.floor,
            },
        });
        self.start = span.end();
        self.filled = 0;
        self.sum = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::mean_square;
    use brenn_stage::{Pieces, Planar};
    use std::cell::Cell;

    fn span(start: u64, end: u64) -> Span {
        Span::new(start, end).unwrap()
    }

    fn activity(channel: usize, block: usize, floor: f32) -> Activity {
        Activity::new(ActivityConfig {
            channel,
            block,
            floor,
        })
        .unwrap()
    }

    /// A fixed pseudo-random sequence within `[-amplitude, amplitude)`.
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

    /// Runs `stage` over `source` in calls of the given lengths from
    /// `first`, and returns what it said.
    fn run(
        stage: &mut Activity,
        source: &impl FrameSource<f32>,
        first: u64,
        cuts: &[u64],
    ) -> Vec<Message<Block>> {
        let mut said = Vec::new();
        let mut at = first;
        for &len in cuts {
            let calls = said.len();
            stage
                .process(source, span(at, at + len), &mut |m| said.push(m))
                .unwrap();
            assert!(said.len() - calls <= len as usize / stage.config.block + 1);
            at += len;
        }
        said
    }

    /// A source that counts the pieces read from it.
    struct Counted<'a> {
        inner: Planar<'a, f32>,
        reads: Cell<usize>,
    }

    impl FrameSource<f32> for Counted<'_> {
        fn stream(&self) -> StreamKey {
            self.inner.stream()
        }
        fn channels(&self) -> usize {
            self.inner.channels()
        }
        fn held(&self) -> Span {
            self.inner.held()
        }
        fn chunk(&self, channel: usize, span: Span) -> &[f32] {
            self.reads.set(self.reads.get() + 1);
            self.inner.chunk(channel, span)
        }
    }

    #[test]
    fn a_constant_gives_its_square_and_the_floor_is_exclusive() {
        let quiet = vec![0.25f32; 40];
        let loud = vec![0.5f32; 40];
        let channels: [&[f32]; 2] = [&quiet, &loud];
        let source = Planar::new(StreamKey(7), 100, &channels).unwrap();

        // 0.25 squared is 0.0625: at the floor is inactive, above it active.
        let mut stage = activity(0, 10, 0.0625);
        let said = run(&mut stage, &source, 100, &[40]);
        assert_eq!(said.len(), 4);
        for m in &said {
            assert_eq!(m.stream, StreamKey(7));
            assert_eq!(
                m.body,
                Block {
                    mean_square: 0.0625,
                    active: false
                }
            );
        }
        let mut stage = activity(1, 10, 0.0625);
        let said = run(&mut stage, &source, 100, &[40]);
        assert!(said.iter().all(|m| m.body
            == Block {
                mean_square: 0.25,
                active: true
            }));
    }

    #[test]
    fn at_a_floor_of_zero_only_a_block_above_zero_is_active() {
        let mut x = vec![0.0f32; 30];
        x[13] = 1e-3;
        // A square too small for an f32 to hold.
        x[25] = 1e-30;
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        let mut stage = activity(0, 10, 0.0);
        let said = run(&mut stage, &source, 0, &[30]);
        let verdicts: Vec<bool> = said.iter().map(|m| m.body.active).collect();
        assert_eq!(verdicts, [false, true, false]);
        assert_eq!(said[0].body.mean_square, 0.0);
        assert_eq!(said[2].body.mean_square, 0.0);
    }

    #[test]
    fn a_block_is_the_levels_mean_square_of_its_span() {
        let x = noise(1000, 0.3, 5);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(2), 40, &channels).unwrap();
        let mut stage = activity(0, 64, 0.01);
        let said = run(&mut stage, &source, 40, &[1000]);
        assert_eq!(said.len(), 1000 / 64);
        for m in &said {
            let want = mean_square(&source, 0, m.span).unwrap();
            assert_eq!(m.body.mean_square, want);
            assert_eq!(m.body.active, want > 0.01);
        }
    }

    #[test]
    fn blocks_are_the_same_however_calls_cut_the_input() {
        let x = noise(2000, 0.2, 9);
        let channels: [&[f32]; 1] = [&x];
        let whole = Planar::new(StreamKey(3), 500, &channels).unwrap();
        let pieces = Pieces::new(whole, 7);
        let mut one = activity(0, 100, 0.005);
        let want = run(&mut one, &whole, 500, &[2000]);
        assert_eq!(want.len(), 20);

        let odd: Vec<u64> = [37; 54].into_iter().chain([2]).collect();
        let all: [&[u64]; 4] = [&[1; 2000], &[99, 1, 100, 250, 3, 1547], &[2000], &odd];
        for cuts in all {
            assert_eq!(cuts.iter().sum::<u64>(), 2000);
            for source in [&whole as &dyn FrameSource<f32>, &pieces] {
                let mut stage = activity(0, 100, 0.005);
                let mut said = Vec::new();
                let mut at = 500;
                for &len in cuts {
                    stage
                        .process(source, span(at, at + len), &mut |m| said.push(m))
                        .unwrap();
                    at += len;
                }
                assert_eq!(said, want);
            }
        }
    }

    #[test]
    fn a_span_completing_several_blocks_emits_them_in_order() {
        let x = noise(1000, 0.1, 2);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        let mut stage = activity(0, 30, 0.0);
        // 20 frames fill part of a block, then 95 complete three more.
        let said = run(&mut stage, &source, 0, &[20, 95]);
        let spans: Vec<Span> = said.iter().map(|m| m.span).collect();
        assert_eq!(spans, [span(0, 30), span(30, 60), span(60, 90)]);
        // The most a call can emit: a span one frame short of whole blocks
        // after a block one frame short of full.
        let mut stage = activity(0, 30, 0.0);
        let said = run(&mut stage, &source, 0, &[29, 61]);
        assert_eq!(said.len(), 3);
    }

    #[test]
    fn lost_emits_the_block_filling_and_the_next_span_anchors_anew() {
        let x = noise(500, 0.2, 4);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(6), 0, &channels).unwrap();
        let mut stage = activity(0, 50, 0.0);
        let mut said = run(&mut stage, &source, 0, &[120]);
        assert_eq!(said.len(), 2);
        stage.lost(&mut |m| said.push(m));
        assert_eq!(said.len(), 3);
        assert_eq!(said[2].span, span(100, 120));
        assert_eq!(said[2].stream, StreamKey(6));
        assert_eq!(
            said[2].body.mean_square,
            mean_square(&source, 0, span(100, 120)).unwrap()
        );

        // Nothing filling: nothing emitted.
        stage.lost(&mut |m| said.push(m));
        assert_eq!(said.len(), 3);

        // The next span anchors a grid at its own index, earlier or later.
        let after = run(&mut stage, &source, 7, &[100]);
        let spans: Vec<Span> = after.iter().map(|m| m.span).collect();
        assert_eq!(spans, [span(7, 57), span(57, 107)]);
    }

    #[test]
    fn lost_on_a_fresh_stage_emits_nothing() {
        let mut stage = activity(0, 4, 0.0);
        let mut said = Vec::new();
        stage.lost(&mut |m: Message<Block>| said.push(m));
        assert!(said.is_empty());
    }

    #[test]
    fn each_refusal_changes_nothing_and_comes_in_order() {
        let mut x = vec![0.1f32; 64];
        x[50] = f32::NAN;
        let channels: [&[f32]; 1] = [&x];
        let source = Counted {
            inner: Planar::new(StreamKey(1), 100, &channels).unwrap(),
            reads: Cell::new(0),
        };
        let mut stage = activity(0, 8, 0.0);
        let mut said = Vec::new();
        stage
            .process(&source, span(100, 110), &mut |m| said.push(m))
            .unwrap();
        assert_eq!(said.len(), 1);
        let reads = source.reads.get();
        let mut try_span = |stage: &mut Activity, s: Span| {
            stage.process(&source, s, &mut |m: Message<Block>| said.push(m))
        };

        // The channel first, over a span that neither continues nor is held.
        let mut wide = activity(1, 8, 0.0);
        assert_eq!(
            try_span(&mut wide, span(500, 510)),
            Err(ActivityError::Channel {
                channel: 1,
                channels: 1
            })
        );
        // Continuity before what is held.
        assert_eq!(
            try_span(&mut stage, span(500, 510)),
            Err(ActivityError::Span(SpanError::NotContinuous {
                expected: 110,
                got: 500
            }))
        );
        assert_eq!(source.reads.get(), reads);
        // What is held before a sample not finite.
        let mut fresh = activity(0, 8, 0.0);
        assert_eq!(
            try_span(&mut fresh, span(140, 170)),
            Err(ActivityError::Span(SpanError::NotHeld {
                asked: span(140, 170),
                held: span(100, 164),
            }))
        );
        assert_eq!(source.reads.get(), reads);
        assert_eq!(
            try_span(&mut stage, span(110, 160)),
            Err(ActivityError::NonFinite)
        );

        // Nothing was emitted, and nothing changed: the stage continues at
        // 110 with its block of 2 frames, and says what a stage never
        // refused says.
        assert_eq!(said.len(), 1);
        let mut clean = activity(0, 8, 0.0);
        let mut want = Vec::new();
        clean
            .process(&source, span(100, 110), &mut |m| want.push(m))
            .unwrap();
        clean
            .process(&source, span(110, 150), &mut |m| want.push(m))
            .unwrap();
        stage
            .process(&source, span(110, 150), &mut |m| said.push(m))
            .unwrap();
        assert_eq!(said, want);
    }

    #[test]
    fn a_span_out_of_order_is_taken_after_lost() {
        let x = vec![0.1f32; 100];
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        let mut stage = activity(0, 10, 0.0);
        let mut said = run(&mut stage, &source, 0, &[25]);
        assert!(matches!(
            stage.process(&source, span(40, 60), &mut |m| said.push(m)),
            Err(ActivityError::Span(SpanError::NotContinuous { .. }))
        ));
        assert_eq!(said.len(), 2);
        stage.lost(&mut |m| said.push(m));
        stage
            .process(&source, span(40, 60), &mut |m| said.push(m))
            .unwrap();
        let spans: Vec<Span> = said.iter().map(|m| m.span).collect();
        assert_eq!(
            spans,
            [
                span(0, 10),
                span(10, 20),
                span(20, 25),
                span(40, 50),
                span(50, 60)
            ]
        );
    }

    #[test]
    fn a_span_of_no_frames_does_nothing() {
        let x = vec![0.1f32; 10];
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        let mut stage = activity(3, 4, 0.0);
        let mut said = Vec::new();
        assert_eq!(
            stage.process(&source, span(99, 99), &mut |m| said.push(m)),
            Ok(())
        );
        assert!(said.is_empty());
        // Nothing anchored: a later span anywhere is checked afresh.
        let mut stage = activity(0, 4, 0.0);
        run(&mut stage, &source, 0, &[2]);
        stage
            .process(&source, span(7, 7), &mut |m| said.push(m))
            .unwrap();
        run(&mut stage, &source, 2, &[2]);
    }

    #[test]
    fn a_clone_continues_as_the_original() {
        let x = noise(900, 0.2, 11);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(4), 0, &channels).unwrap();
        let mut stage = activity(0, 64, 0.002);
        run(&mut stage, &source, 0, &[300]);
        let mut copy = stage.clone();
        let mut a = run(&mut stage, &source, 300, &[200, 150]);
        let mut b = run(&mut copy, &source, 300, &[350]);
        stage.lost(&mut |m| a.push(m));
        copy.lost(&mut |m| b.push(m));
        assert_eq!(a, b);
        assert!(!a.is_empty());
    }

    fn saved(stage: &Activity) -> Vec<u8> {
        let mut out = Vec::new();
        stage.save(&mut Put::new(&mut out));
        out
    }

    #[test]
    fn a_restored_state_continues_as_the_saved_one() {
        let x = noise(900, 0.2, 12);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(4), 0, &channels).unwrap();
        let mut stage = activity(0, 64, 0.002);
        // Inside a block: 300 is 44 frames into the fifth.
        run(&mut stage, &source, 0, &[300]);
        let bytes = saved(&stage);
        let mut restored = activity(0, 64, 0.002);
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(&restored), bytes);

        let mut a = run(&mut stage, &source, 300, &[200, 150]);
        let mut b = run(&mut restored, &source, 300, &[13, 337]);
        stage.lost(&mut |m| a.push(m));
        restored.lost(&mut |m| b.push(m));
        assert_eq!(a, b);
        assert_eq!(a[0].span, span(256, 320));
        // To the bit.
        let bits = |said: &[Message<Block>]| {
            said.iter()
                .map(|m| m.body.mean_square.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn bytes_that_cannot_be_a_state_are_refused_and_change_nothing() {
        let x = noise(400, 0.2, 13);
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(4), 0, &channels).unwrap();
        let mut wide = activity(0, 64, 0.0);
        run(&mut wide, &source, 0, &[100]);
        let bytes = saved(&wide);

        // A state of blocks of 32 cannot be filling a block at 36 frames.
        let mut stage = activity(0, 32, 0.0);
        run(&mut stage, &source, 0, &[40]);
        let before = saved(&stage);
        let mut wrong_mark = bytes.clone();
        wrong_mark[0] ^= 1;
        let mut negative = bytes.clone();
        let at = negative.len() - 8;
        negative[at..].copy_from_slice(&(-1.0f64).to_le_bytes());
        let cases: [(&[u8], Refused); 4] = [
            (
                &bytes,
                Refused::Value {
                    what: "block filled",
                },
            ),
            (
                &wrong_mark,
                Refused::Mark {
                    expected: MARK,
                    found: MARK ^ 1,
                },
            ),
            (
                &bytes[..bytes.len() - 1],
                Refused::Short { wanted: 8, left: 7 },
            ),
            (
                &negative,
                Refused::Value {
                    what: "sum of squares",
                },
            ),
        ];
        for (offered, refused) in cases {
            let mut wider = activity(0, 64, 0.0);
            run(&mut wider, &source, 0, &[40]);
            let target = if refused
                == (Refused::Value {
                    what: "block filled",
                }) {
                &mut stage
            } else {
                &mut wider
            };
            let was = saved(target);
            let mut take = Take::new(offered);
            assert_eq!(target.restore(&mut take), Err(refused));
            assert_eq!(take.left(), offered.len());
            assert_eq!(saved(target), was);
        }
        assert_eq!(saved(&stage), before);
        // And the state refused continues as if not asked.
        let mut clean = activity(0, 32, 0.0);
        let want = run(&mut clean, &source, 0, &[40, 60]);
        let got: Vec<_> = run(&mut stage, &source, 40, &[60]);
        assert_eq!(got, want[1..]);
    }

    #[test]
    fn timing_is_a_block_less_one() {
        assert_eq!(
            activity(0, 256, 0.0).timing(),
            Timing {
                lag: 255,
                context: 0
            }
        );
        assert_eq!(activity(0, 1, 0.0).timing(), Timing { lag: 0, context: 0 });
    }

    #[test]
    fn a_configuration_out_of_range_is_refused() {
        let config = |block, floor| ActivityConfig {
            channel: 0,
            block,
            floor,
        };
        assert!(matches!(
            Activity::new(config(0, 0.0)),
            Err(ActivityError::Block)
        ));
        for floor in [-1e-9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                Activity::new(config(1, floor)),
                Err(ActivityError::Floor)
            ));
        }
        assert!(Activity::new(config(1, 0.0)).is_ok());
    }

    #[test]
    fn refusals_say_what_was_refused() {
        assert_eq!(
            ActivityError::Channel {
                channel: 2,
                channels: 1
            }
            .to_string(),
            "channel 2 of a source of 1 channels"
        );
        let error = SpanError::NotContinuous {
            expected: 4,
            got: 9,
        };
        assert_eq!(ActivityError::Span(error).to_string(), error.to_string());
    }
}
