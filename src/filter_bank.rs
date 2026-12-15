//! A bank of beams, each a filter per microphone over a shared history of
//! the microphones' frames, consumed in spans: what the beam stages share.
//!
//! **Clocks.** One input stream, so one clock: every microphone channel is a
//! channel of it. A beam's output frame `n` is its filters over microphone
//! frames `n - lag ..= n + lag`, written once frame `n + lag` is consumed, on
//! the microphones' clock and epoch. `lag` is in frames of that clock. The
//! first span consumed after construction or a flush anchors the bank, the
//! frames before the anchor taken as zero.

use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{F32s, Put, Refused, Take};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Span, SpanError, Timing, check_held, check_room, write_with,
};
use std::ops::Range;

/// The most microphone frames the bank takes into its history at a time.
const STEP: usize = 256;

/// Why the bank refused a span or an output: each stage maps it onto its own
/// error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BankError {
    /// The microphones have `got` channels where the bank has `expected`.
    MicCount { expected: usize, got: usize },
    /// The output has `got` channels where the stage writes `expected`.
    OutputCount { expected: usize, got: usize },
    /// A span does not continue, the microphones do not hold it, or the
    /// output has no room: indices of the microphones' clock.
    Span(SpanError),
    /// A microphone sample is NaN or infinite.
    NonFinite,
}

impl From<SpanError> for BankError {
    fn from(error: SpanError) -> BankError {
        BankError::Span(error)
    }
}

/// The filters and history of a set of beams, and the stage's place in its
/// input.
#[derive(Clone, Debug)]
pub(crate) struct Bank {
    pub(crate) mics: usize,
    pub(crate) beams: usize,
    pub(crate) lag: usize,
    /// `2 * lag + 1`.
    taps: usize,
    /// For beam `b` and microphone `m`, at `(b * mics + m) * taps`, the
    /// filter reversed: entry `j` multiplies microphone frame `n - lag + j`
    /// in output frame `n`.
    filters: Vec<f32>,
    /// Per microphone, at `m * (2 * lag + STEP)`: its last `2 * lag` frames
    /// consumed, oldest first, zero before the anchor; during a step the
    /// step's frames follow them.
    lines: Vec<f32>,
    /// Frames consumed since the anchor whose output is not yet written: at
    /// most `lag`.
    waiting: usize,
    cursor: Cursor,
}

/// A bank's history read back from saved bytes and checked, not yet put in
/// a bank: each microphone's last `2 * lag` frames, the frames waiting and
/// the cursor, as [`Bank::save_history`] wrote them.
pub(crate) struct SavedHistory<'a> {
    lines: F32s<'a>,
    waiting: usize,
    cursor: Cursor,
}

impl Bank {
    /// `beams` beams over `mics` microphones with filters of `2 * lag + 1`
    /// taps, every filter zero, nothing consumed.
    pub(crate) fn new(mics: usize, beams: usize, lag: usize) -> Bank {
        let taps = 2 * lag + 1;
        Bank {
            mics,
            beams,
            lag,
            taps,
            filters: vec![0.0; beams * mics * taps],
            lines: vec![0.0; mics * (2 * lag + STEP)],
            waiting: 0,
            cursor: Cursor::new(),
        }
    }

    /// The count of taps of each filter, `2 * lag + 1`.
    pub(crate) fn taps(&self) -> usize {
        self.taps
    }

    /// Beam `beam`'s filters, microphone after microphone, each `taps` long
    /// and reversed, as the field documents.
    pub(crate) fn filters(&self, beam: usize) -> &[f32] {
        let len = self.mics * self.taps;
        &self.filters[beam * len..(beam + 1) * len]
    }

    /// Beam `beam`'s filters to fill, laid out as [`Bank::filters`].
    pub(crate) fn filters_mut(&mut self, beam: usize) -> &mut [f32] {
        let len = self.mics * self.taps;
        &mut self.filters[beam * len..(beam + 1) * len]
    }

    pub(crate) fn timing(&self) -> Timing {
        Timing {
            lag: self.lag as u64,
            context: self.lag as u64,
        }
    }

    /// The length of a history line.
    pub(crate) fn width(&self) -> usize {
        2 * self.lag + STEP
    }

    /// The frame written next: the first frame waiting when anchored, else
    /// `start`, where the next span anchors.
    fn next_written(&self, start: u64) -> u64 {
        if self.cursor.anchored() {
            self.cursor.end() - self.waiting as u64
        } else {
            start
        }
    }

    /// The empty span at the frame written next, for a span from `start`.
    pub(crate) fn nothing_written(&self, start: u64) -> Span {
        let next = self.next_written(start);
        Span::new(next, next).expect("an empty span")
    }

    /// Checks a span to consume, in the order the stages' `process`
    /// documents, and returns the span it writes.
    pub(crate) fn check(
        &self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &(impl FrameSink<f32> + ?Sized),
        outputs: usize,
    ) -> Result<Span, BankError> {
        if mics.channels() != self.mics {
            return Err(BankError::MicCount {
                expected: self.mics,
                got: mics.channels(),
            });
        }
        if out.channels() != outputs {
            return Err(BankError::OutputCount {
                expected: outputs,
                got: out.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(mics, span)?;
        let count = (self.waiting as u64)
            .saturating_add(span.len())
            .saturating_sub(self.lag as u64);
        let written = Span::from_len(self.next_written(span.start()), count)
            .expect("the frames written end within the span");
        check_room(out, written)?;
        if !all_finite(mics, self.mics, span) {
            return Err(BankError::NonFinite);
        }
        Ok(written)
    }

    /// Checks an output for the waiting frames, as the stages' `lost`
    /// documents, and returns their span.
    pub(crate) fn check_lost(
        &self,
        out: &(impl FrameSink<f32> + ?Sized),
        outputs: usize,
    ) -> Result<Span, BankError> {
        if out.channels() != outputs {
            return Err(BankError::OutputCount {
                expected: outputs,
                got: out.channels(),
            });
        }
        let end = self.cursor.end();
        let written =
            Span::new(end - self.waiting as u64, end).expect("the waiting frames end the input");
        check_room(out, written)?;
        Ok(written)
    }

    /// Consumes a checked `span` of `mics`, handing `emit` each step's
    /// history positions to write and the frame of the first.
    pub(crate) fn consume(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        emit: impl FnMut(&Bank, Range<usize>, u64),
    ) {
        let start = span.start();
        let next = self.next_written(start);
        self.run(
            next,
            span.len(),
            |m, offset, line| {
                let piece =
                    Span::from_len(start + offset, line.len() as u64).expect("a piece of the span");
                copy_from(mics, m, piece, line);
            },
            emit,
        );
        self.cursor.advance(span);
    }

    /// Writes the waiting frames through `emit` with zeros after them,
    /// clears the history and un-anchors.
    pub(crate) fn flush(&mut self, emit: impl FnMut(&Bank, Range<usize>, u64)) {
        if self.waiting > 0 {
            let next = self.cursor.end() - self.waiting as u64;
            self.run(next, self.lag as u64, |_, _, line| line.fill(0.0), emit);
        }
        self.lines.fill(0.0);
        self.waiting = 0;
        self.cursor.lost();
    }

    /// A stage's `process` for a bank that writes every beam, one channel
    /// each: a span of no frames returns the empty span at the frame written
    /// next, having checked and changed nothing; any other span is checked
    /// as [`Bank::check`] does, refusing before anything changes, then
    /// consumed. Returns the span written.
    pub(crate) fn process_beams(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, BankError> {
        if span.is_empty() {
            return Ok(self.nothing_written(span.start()));
        }
        let written = self.check(mics, span, out, self.beams)?;
        self.consume(mics, span, |bank, steps, first| {
            write_beams(bank, out, steps, first)
        });
        Ok(written)
    }

    /// A stage's `lost` for a bank that writes every beam, one channel each:
    /// checks `out` as [`Bank::check_lost`] does, refusing before anything
    /// changes, then flushes the waiting frames into it. Returns their span.
    pub(crate) fn lost_beams(
        &mut self,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, BankError> {
        let written = self.check_lost(out, self.beams)?;
        self.flush(|bank, steps, first| write_beams(bank, out, steps, first));
        Ok(written)
    }

    /// Saves the history: each microphone's last `2 * lag` frames consumed,
    /// microphone after microphone, then the frames waiting, then the
    /// cursor. The filters are not saved. Allocates nothing where `put`'s
    /// vector has room.
    ///
    /// The cursor's end is an index of the microphones' clock in the epoch
    /// they were counting in; the bytes name no stream and no epoch.
    pub(crate) fn save_history(&self, put: &mut Put<'_>) {
        let (history, width) = (2 * self.lag, self.width());
        for m in 0..self.mics {
            put.f32s(&self.lines[m * width..m * width + history]);
        }
        put.usize(self.waiting);
        self.cursor.save(put);
    }

    /// Reads back what [`Bank::save_history`] saved from a bank of this
    /// one's microphones and lag, changing nothing. Refuses bytes that end
    /// early, more frames waiting than the lag, and frames waiting that no
    /// bank holds: more than the cursor's end, or any with the cursor not
    /// anchored.
    pub(crate) fn take_history<'a>(
        &self,
        take: &mut Take<'a>,
    ) -> Result<SavedHistory<'a>, Refused> {
        let lines = take.f32s(self.mics * 2 * self.lag)?;
        let waiting = take.usize("frames waiting")?;
        if waiting > self.lag {
            return Err(Refused::Value {
                what: "frames waiting",
            });
        }
        let mut cursor = Cursor::new();
        cursor.restore(take)?;
        if waiting > 0 && (!cursor.anchored() || waiting as u64 > cursor.end()) {
            return Err(Refused::Value {
                what: "frames waiting",
            });
        }
        Ok(SavedHistory {
            lines,
            waiting,
            cursor,
        })
    }

    /// Puts a history [`Bank::take_history`] read in place of this one's.
    /// The microphones consumed next continue the saved stream in the saved
    /// epoch from where the saved bank stood, or the bank is flushed first.
    /// Allocates nothing.
    pub(crate) fn restore_history(&mut self, saved: SavedHistory<'_>) {
        let (history, width) = (2 * self.lag, self.width());
        for (i, value) in saved.lines.iter().enumerate() {
            self.lines[(i / history) * width + i % history] = value;
        }
        self.waiting = saved.waiting;
        self.cursor = saved.cursor;
    }

    /// Takes `len` frames into the history in steps, each step's frames of
    /// microphone `m` from `input(m, offset, line)`, and hands `emit` the
    /// positions whose output falls at or after the anchor and the frame of
    /// the first, which is `next` for the first step.
    fn run(
        &mut self,
        mut next: u64,
        len: u64,
        mut input: impl FnMut(usize, u64, &mut [f32]),
        mut emit: impl FnMut(&Bank, Range<usize>, u64),
    ) {
        let (lag, width, history) = (self.lag, self.width(), 2 * self.lag);
        let mut done = 0;
        while done < len {
            let take = (STEP as u64).min(len - done) as usize;
            for m in 0..self.mics {
                let line = &mut self.lines[m * width..(m + 1) * width];
                input(m, done, &mut line[history..history + take]);
            }
            let skip = (lag - self.waiting).min(take);
            self.waiting = (self.waiting + take).min(lag);
            emit(self, skip..take, next);
            next += (take - skip) as u64;
            for m in 0..self.mics {
                self.lines[m * width..m * width + history + take].copy_within(take.., 0);
            }
            done += take as u64;
        }
    }

    /// Beam `b`'s output for the step frame at position `t`: its filters over
    /// the history from `t`.
    pub(crate) fn sample(&self, b: usize, t: usize) -> f32 {
        self.filters(b)
            .chunks_exact(self.taps)
            .zip(self.lines.chunks_exact(self.width()))
            .map(|(filter, line)| {
                filter
                    .iter()
                    .zip(&line[t..t + self.taps])
                    .map(|(h, x)| h * x)
                    .sum::<f32>()
            })
            .sum()
    }
}

/// Writes every beam of `bank` at the history positions `steps` into `out`,
/// one channel per beam, from frame `first` on.
fn write_beams(
    bank: &Bank,
    out: &mut (impl FrameSink<f32> + ?Sized),
    steps: Range<usize>,
    first: u64,
) {
    let span = Span::from_len(first, steps.len() as u64).expect("frames written within the input");
    for b in 0..bank.beams {
        write_with(out, b, span, |i| bank.sample(b, steps.start + i));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bank's history bytes with `waiting` frames waiting and the cursor at
    /// `end`, anchored or not.
    fn history(bank: &Bank, waiting: usize, end: u64, anchored: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut put = Put::new(&mut bytes);
        put.f32s(&vec![0.0; bank.mics * 2 * bank.lag]);
        put.usize(waiting);
        let mut cursor = Cursor::new();
        cursor.advance(Span::new(0, end).unwrap());
        if !anchored {
            cursor.lost();
        }
        cursor.save(&mut put);
        bytes
    }

    fn take(bank: &Bank, bytes: &[u8]) -> Result<(usize, Cursor), Refused> {
        let mut take = Take::new(bytes);
        let saved = bank.take_history(&mut take)?;
        assert_eq!(take.left(), 0, "the history read to its end");
        Ok((saved.waiting, saved.cursor))
    }

    #[test]
    fn frames_waiting_that_a_bank_could_hold_are_read_back() {
        let bank = Bank::new(2, 1, 3);
        for (waiting, end, anchored) in [(0, 0, false), (0, 7, false), (2, 2, true), (3, 9, true)] {
            let (got, cursor) = take(&bank, &history(&bank, waiting, end, anchored)).unwrap();
            assert_eq!(got, waiting);
            assert_eq!((cursor.end(), cursor.anchored()), (end, anchored));
        }
    }

    #[test]
    fn frames_waiting_that_no_bank_holds_are_refused() {
        let bank = Bank::new(2, 1, 3);
        for (waiting, end, anchored) in [(4, 9, true), (1, 0, true), (3, 2, true), (1, 9, false)] {
            assert_eq!(
                take(&bank, &history(&bank, waiting, end, anchored)).err(),
                Some(Refused::Value {
                    what: "frames waiting"
                }),
                "{waiting} waiting at {end}, anchored {anchored}"
            );
        }
    }
}
