//! Delay-and-sum beams over a line of microphones, a decision that picks one
//! of a fixed set of beams, and one channel that follows the pick.
//!
//! Three stages on the stage protocol, the `brenn_stage` crate.
//! [`FixedBeams`] steers delay-and-sum beams at angles that can be set at any
//! time. [`Selector`] takes direction readings, a [`crate::doa::Direction`]'s
//! or any other's, and decides which beam of a fixed set the dominant source
//! is on. [`SelectedBeam`] puts out one beam of a fixed set and moves to
//! another, with a fade, when it is told. Angles and channels follow the
//! conventions of [`crate::array`].
//!
//! **Clocks.** [`FixedBeams`] and [`SelectedBeam`] take one input stream, so
//! one clock: every microphone channel is a channel of it, and the array's
//! spacing is in frames of that clock at its nominal rate. Their output is on
//! that clock and epoch, frame `n` being the array centre's frame `n`. They
//! read no rate: `lag`, `fade` and every "cycles per frame" are of that
//! clock, and the hertz figures are at a nominal 16 kHz. Their `lost` is for
//! any frames they will not be given, a loss of known length or a break
//! alike, and takes no index. [`Selector`] takes no frames, only readings
//! stamped with a stream and a span, and assumes every reading between two of
//! its `lost` calls is of one stream in one epoch.
//!
//! **Saved state.** [`FixedBeams::save`] writes its state to bytes and
//! [`FixedBeams::restore`] reads them into a state built over the same
//! array: the angles, the microphones' history and the frames waiting, the
//! filters being steered again from the angles, so that the restored state
//! writes what the saved one would have, to the bit. The saved cursor is of
//! the microphones' clock in the epoch they were counting in; whoever
//! restores hands them on from there.

use crate::array::LineArray;
use crate::doa::Reading;
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{Put, Refused, Take};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Message, MessageSink, Span, SpanError, Timing, check_held,
    check_room, write_with,
};
use std::f64::consts::PI;
use std::fmt;
use std::ops::Range;

/// Half the length of a fractional-delay filter, in frames: the windowed
/// sinc is zero from this far either side of its delay.
const HALF_WIDTH: usize = 16;

/// The most microphone frames a beam stage takes into its history at a time.
const STEP: usize = 256;

/// Why a beam stage refused its configuration, an operation or its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeamError {
    /// No beam angle was given.
    NoBeams,
    /// The angle at `index` is not finite or not within `[0, pi]`.
    AngleOutOfRange { index: usize },
    /// Beam `beam` was named where there are `beams`.
    BeamOutOfRange { beam: usize, beams: usize },
    /// The microphones have `got` channels where the array has `expected`.
    MicCount { expected: usize, got: usize },
    /// The output has `got` channels where the stage writes `expected`.
    OutputCount { expected: usize, got: usize },
    /// A span does not continue, the microphones do not hold it, or the
    /// output has no room for the frames to be written: indices of the
    /// microphones' clock.
    Span(SpanError),
    /// A microphone sample is NaN or infinite.
    NonFinite,
    /// A selector's `hold` is 0.
    HoldOutOfRange,
    /// A selected beam's `fade`, in frames of the microphones' clock, is 0.
    FadeOutOfRange { fade: usize },
    /// A selected beam was told to move while a fade is running: fewer than
    /// `fade` frames of the microphones' clock written since the last move.
    FadeRunning,
    /// A reading's span ends at `got_end`, not after `last_end`, where the
    /// last reading counted ended: indices of the readings' stream, taken to
    /// be one stream in one epoch.
    ReadingOutOfOrder { last_end: u64, got_end: u64 },
    /// A reading's angle is not finite or not within `[0, pi]`.
    ReadingAngleOutOfRange,
}

impl fmt::Display for BeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BeamError::NoBeams => write!(f, "no beam angle was given"),
            BeamError::AngleOutOfRange { index } => write!(
                f,
                "beam angle {index} is not finite and within 0..=pi radians"
            ),
            BeamError::BeamOutOfRange { beam, beams } => {
                write!(f, "beam {beam} where there are {beams}")
            }
            BeamError::MicCount { expected, got } => write!(
                f,
                "{got} microphone channels where the array has {expected}"
            ),
            BeamError::OutputCount { expected, got } => {
                write!(f, "{got} output channels where there are {expected}")
            }
            BeamError::Span(error) => error.fmt(f),
            BeamError::NonFinite => write!(f, "a sample is not finite"),
            BeamError::HoldOutOfRange => write!(f, "the hold is 0"),
            BeamError::FadeOutOfRange { fade } => write!(f, "fade {fade} is not at least 1"),
            BeamError::FadeRunning => write!(f, "a fade is running"),
            BeamError::ReadingOutOfOrder { last_end, got_end } => write!(
                f,
                "a reading ending at {got_end} does not follow the last, which ended at {last_end}"
            ),
            BeamError::ReadingAngleOutOfRange => {
                write!(
                    f,
                    "a reading's angle is not finite and within 0..=pi radians"
                )
            }
        }
    }
}

impl std::error::Error for BeamError {}

impl From<SpanError> for BeamError {
    fn from(error: SpanError) -> BeamError {
        BeamError::Span(error)
    }
}

/// Delay-and-sum beams, consumed in spans of the microphones' frames.
///
/// With `M` microphones `spacing` frames apart, the beam steered to angle
/// `phi` delays microphone `m` by
/// `D = lag + (m - (M - 1) / 2) * spacing * cos(phi)` frames and takes the
/// mean of the delayed microphones, so a plane wave from `phi` adds in step
/// and passes at gain 1. Every beam is aligned to the array's centre.
///
/// **The fractional delay** is a windowed sinc,
/// `h[k] = sinc(k - D) * (0.5 + 0.5 cos(pi (k - D) / 16))` for
/// `|k - D| < 16` and zero elsewhere. With
/// `lag = ceil((M - 1) * spacing / 2) + 16` every filter fits in
/// `2 * lag + 1` taps; for four microphones 1.54 frames apart `lag` is 19.
///
/// **Indices.** Output frame `n` of a beam is its filter over microphone
/// frames `n - lag ..= n + lag`: the array centre's frame `n`, so a source on
/// a beam's direction comes out at its own indices. Frame `n` is written once
/// microphone frame `n + lag` has been consumed. The first span consumed
/// after construction or [`FixedBeams::lost`] anchors the stage, and the
/// first frame written is the anchor's own, the frames before the anchor
/// taken as zero.
///
/// **Timing**: `lag` both ways. The output on `[s, e)` reads microphone
/// frames from `s - lag`, so a state that has consumed from there writes on
/// `[s, e)` what one that started earlier writes.
///
/// **No state per beam.** A beam is a fixed filter over the microphones'
/// frames, kept once for all beams. Moving from one beam's output to
/// another's brings no transient but the move itself, and an angle set with
/// [`FixedBeams::set_angle`] applies to every frame written after the call,
/// the `lag` frames consumed and waiting included. Glue that wants a clean
/// boundary calls [`FixedBeams::lost`] first.
///
/// **A beam over a past span** `[s, e)` of microphones glue has retained: a
/// fresh state, or any state after [`FixedBeams::lost`];
/// [`FixedBeams::set_angle`]; [`FixedBeams::process`] over
/// `[s - lag, e + lag)`; the frames `[s, e)` of what is written. Where the
/// retained frames end at `e`, [`FixedBeams::lost`] writes the tail with
/// zeros after it.
///
/// **Accuracy and the band.** Up to 0.4 cycles per frame, the response of
/// the beam at `phi` to a plane wave from `theta` at `f` cycles per frame is
/// `|sin(M x / 2) / (M sin(x / 2))|`, `x = 2 pi f spacing (cos theta - cos
/// phi)`, within 0.01 in amplitude. Above 0.45 cycles per frame the
/// fractional delay rolls off and the response falls.
///
/// For a short array that formula says little separates the beams at low
/// frequencies: while `f * M * spacing * |cos theta - cos phi|` is under
/// 0.25, a source is within 1 dB of what it is on its own beam, that is,
/// below `0.25 / (M * spacing * |cos theta - cos phi|)` cycles per frame.
/// For four microphones 1.54 frames apart that is
/// `0.04 / |cos theta - cos phi|`: the broadside beam is near
/// omnidirectional below about 0.04 cycles per frame (650 Hz at a nominal
/// 16 kHz),
/// and every beam is near omnidirectional to every source below about 0.02
/// (325 Hz), where a beam on one end of the axis meets a source on the
/// other. A source on the axis is 6 dB down on the broadside beam at 0.10
/// cycles per frame, and its first null there is at 0.16.
///
/// **Cost**: `beams * M * (2 * lag + 1)` multiply-adds per frame.
///
/// **Memory**, allocated at construction and never per call:
/// `beams * M * (2 * lag + 1)` filter values and `M * (2 * lag + 256)`
/// frames of history. It emits no message.
///
/// **Clocks.** One input stream, so one clock: every microphone channel is a
/// channel of it. The output is on that clock and epoch, frame `n` the array
/// centre's frame `n`. `lag` is in frames of that clock, and "cycles per
/// frame" is of that clock; the stage reads no rate.
#[derive(Clone, Debug)]
pub struct FixedBeams {
    bank: Bank,
    angles: Vec<f32>,
}

impl FixedBeams {
    /// One beam per angle of `angles`, in that order, nothing consumed.
    /// Refuses an empty `angles` and an angle not finite or outside
    /// `[0, pi]`.
    pub fn new(array: LineArray, angles: &[f32]) -> Result<FixedBeams, BeamError> {
        Ok(FixedBeams {
            bank: Bank::new(array, angles)?,
            angles: angles.to_vec(),
        })
    }

    /// The count of beams.
    pub fn beams(&self) -> usize {
        self.bank.beams
    }

    /// Each beam's angle, in the order of the beams.
    pub fn angles(&self) -> &[f32] {
        &self.angles
    }

    /// The stage's lag and context, both `lag`, as the
    /// [type's documentation](FixedBeams) states them.
    pub fn timing(&self) -> Timing {
        self.bank.timing()
    }

    /// Steers beam `beam` to `angle` from the next frame written on, the
    /// frames waiting included. Allocates nothing. Refuses a `beam` not
    /// below [`FixedBeams::beams`] and an angle not finite or outside
    /// `[0, pi]` (reported at the beam's index), changing nothing. It takes
    /// effect by the order of calls, at no stated index.
    pub fn set_angle(&mut self, beam: usize, angle: f32) -> Result<(), BeamError> {
        let beams = self.bank.beams;
        if beam >= beams {
            return Err(BeamError::BeamOutOfRange { beam, beams });
        }
        if !angle_in_range(angle) {
            return Err(BeamError::AngleOutOfRange { index: beam });
        }
        self.bank.steer(beam, angle);
        self.angles[beam] = angle;
        Ok(())
    }

    /// Consumes `span` of `mics`, one channel per microphone, continuing from
    /// the last span consumed, and writes to `out`, one channel per beam in
    /// the order of the angles, every frame whose `lag` later frames are now
    /// consumed. Returns the span written: it starts where the last one
    /// ended, or at the anchor; a call that writes nothing returns the empty
    /// span at the frame it would write next. A span of no frames returns at
    /// once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes: microphones of
    /// other than the array's count of channels, an output of other than
    /// [`FixedBeams::beams`] channels, a span that does not start where the
    /// last one ended (unless it is the first since construction or
    /// [`FixedBeams::lost`]), a source that does not hold the span, an
    /// output without room for the frames to be written, and a sample in the
    /// span that is not finite.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, BeamError> {
        if span.is_empty() {
            return Ok(self.bank.nothing_written(span.start()));
        }
        let beams = self.bank.beams;
        let written = self.bank.check(mics, span, out, beams)?;
        self.bank.consume(mics, span, |bank, steps, first| {
            write_beams(bank, out, steps, first)
        });
        Ok(written)
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length or a break alike. It
    /// takes no index. The frames waiting, at most `lag`, are written to `out`
    /// at their own indices with the frames that never came taken as zero,
    /// and belong to the side before the discontinuity; their span is
    /// returned, empty when none waited. The history is
    /// cleared and the next span consumed anchors the stage at whatever index
    /// it starts. Called twice, or before anything is consumed, it writes
    /// nothing.
    ///
    /// Refuses an output of other than [`FixedBeams::beams`] channels, and an
    /// output without room for the waiting frames, before anything changes.
    pub fn lost(&mut self, out: &mut (impl FrameSink<f32> + ?Sized)) -> Result<Span, BeamError> {
        let written = self.bank.check_lost(out, self.bank.beams)?;
        self.bank
            .flush(|bank, steps, first| write_beams(bank, out, steps, first));
        Ok(written)
    }

    /// Saves the state, as `brenn_stage::saved` states: the counts of beams
    /// and microphones and the lag it was built with, each beam's angle,
    /// each microphone's last `2 * lag` frames consumed, the frames waiting
    /// and the cursor. The filters are not saved: they are steered again
    /// from the angles. Allocates nothing where `put`'s vector has room.
    ///
    /// The cursor's end is an index of the microphones' clock in the epoch
    /// they were counting in; the bytes name no stream and no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        let bank = &self.bank;
        let (history, width) = (2 * bank.lag, bank.width());
        put.mark(FIXED_BEAMS_MARK);
        put.usize(bank.beams);
        put.usize(bank.mics);
        put.usize(bank.lag);
        put.f32s(&self.angles);
        for m in 0..bank.mics {
            put.f32s(&bank.lines[m * width..m * width + history]);
        }
        put.usize(bank.waiting);
        bank.cursor.save(put);
    }

    /// Restores a state [`FixedBeams::save`] saved into this one, built over
    /// the same array, which then continues exactly as the saved one would:
    /// each beam steered to its saved angle, and the same frames written.
    /// Refuses, changing nothing: another mark, bytes that end early,
    /// another count of beams or microphones, another lag, an angle not
    /// finite or outside `[0, pi]`, and more frames waiting than the lag.
    /// Allocates nothing.
    ///
    /// The microphones handed next continue the saved stream in the saved
    /// epoch from where the saved state stood, or [`FixedBeams::lost`] is
    /// called first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let (beams, mics, lag) = (self.bank.beams, self.bank.mics, self.bank.lag);
        let mut ahead = take.clone();
        ahead.mark(FIXED_BEAMS_MARK)?;
        if ahead.usize("count of beams")? != beams {
            return Err(Refused::Value {
                what: "count of beams",
            });
        }
        if ahead.usize("count of microphones")? != mics {
            return Err(Refused::Value {
                what: "count of microphones",
            });
        }
        if ahead.usize("lag")? != lag {
            return Err(Refused::Value { what: "lag" });
        }
        let angles = ahead.f32s(beams)?;
        if !angles.iter().all(angle_in_range) {
            return Err(Refused::Value { what: "angle" });
        }
        let lines = ahead.f32s(mics * 2 * lag)?;
        let waiting = ahead.usize("frames waiting")?;
        if waiting > lag {
            return Err(Refused::Value {
                what: "frames waiting",
            });
        }
        let mut cursor = Cursor::new();
        cursor.restore(&mut ahead)?;
        *take = ahead;

        angles.copy_to(&mut self.angles);
        for (b, angle) in angles.iter().enumerate() {
            self.bank.steer(b, angle);
        }
        let (history, width) = (2 * lag, self.bank.width());
        for (i, value) in lines.iter().enumerate() {
            self.bank.lines[(i / history) * width + i % history] = value;
        }
        self.bank.waiting = waiting;
        self.bank.cursor = cursor;
        Ok(())
    }
}

/// [`FixedBeams`]' mark in saved bytes.
const FIXED_BEAMS_MARK: u32 = u32::from_le_bytes(*b"fxb1");

/// Writes every beam of `bank` at the history positions `steps` into `out`,
/// from frame `first` on.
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

/// A decision of [`Selector`]: the beam it moved to and the beam it left,
/// indices into the angles it was built with. The body of a [`Message`]
/// stamped with the stream and span of the reading that completed the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    /// The beam the selection moved to.
    pub beam: usize,
    /// The beam the selection left.
    pub previous: usize,
}

/// Which beam of a fixed set the dominant source is on, decided from
/// direction readings. No frames pass through it.
///
/// **The rule.** The selection starts on the beam nearest `pi / 2`, the
/// lowest index on a tie. A reading with an angle `theta` asks for the beam
/// `k` nearest `theta` (the lowest index on a tie) when `k` is not the
/// current beam `c` and `theta` is nearer to `k`'s angle than to `c`'s by
/// more than a quarter of the angle between the two beams; otherwise it asks
/// for `c`. `hold` readings in a row asking for the same `k` move the
/// selection to `k`; a reading asking for `c`, or for a third beam, starts
/// the count again. A reading without an angle changes nothing. The quarter
/// keeps a source midway between two beams from moving the selection back and
/// forth.
///
/// **What it says.** When the selection moves, [`Selector::vote`] emits one
/// [`Selection`], stamped with the stream and span of the reading that
/// completed the count.
///
/// **One list of angles.** A [`Selection`]'s `beam` and `previous` are
/// indices into the angles this selector was built with. Glue that hands a
/// selection to [`SelectedBeam::select`] builds the two from the same slice
/// of angles, in the same order; neither can see the other's list. Glue that
/// feeds it readings every `hop` frames, from a window of at least the
/// output's `lag` frames, has no move refused for a running fade when the
/// [`SelectedBeam`]'s `fade` is within the bound its documentation gives for
/// the glue's order of calls: `hold * hop` in the order given there,
/// `hold * hop - L + 1` in a plain fixed order per span of at most `L`
/// frames.
///
/// **Timing**: zero both ways. The selection is state that never becomes
/// independent of the stage's start: the figures are for a selector that has
/// seen the readings since its construction.
///
/// **Memory**: the list of angles, allocated at construction. A call emits
/// at most one message, of a `Copy` body.
///
/// **Clocks.** It takes no frames. It assumes every reading between two
/// [`Selector::lost`] calls is of one stream in one epoch: it orders readings
/// by their spans' ends and copies each reading's stamp, and compares no
/// stream key. Glue that feeds it readings of another stream, or of a new
/// epoch, calls [`Selector::lost`] first. Its decision is stamped with the
/// reading's stream and span. `hold * hop` is frames of that stream's clock.
#[derive(Clone, Debug)]
pub struct Selector {
    angles: Vec<f32>,
    hold: usize,
    selected: usize,
    /// The beam the readings in a row ask for, and how many have.
    asking: Option<(usize, usize)>,
    /// The end of the span of the last reading counted.
    last_end: Option<u64>,
}

impl Selector {
    /// A selector over beams at `angles`, on the beam nearest broadside, no
    /// reading counted. Refuses an empty `angles`, an angle not finite or
    /// outside `[0, pi]`, and a `hold` of 0.
    pub fn new(angles: &[f32], hold: usize) -> Result<Selector, BeamError> {
        check_angles(angles)?;
        if hold == 0 {
            return Err(BeamError::HoldOutOfRange);
        }
        Ok(Selector {
            angles: angles.to_vec(),
            hold,
            selected: broadside(angles),
            asking: None,
            last_end: None,
        })
    }

    /// The index of the beam selected, in the order of the angles.
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// The stage's lag and context, both zero, as the
    /// [type's documentation](Selector) states them.
    pub fn timing(&self) -> Timing {
        Timing { lag: 0, context: 0 }
    }

    /// Counts `reading` by the rule and, when it completes a move, emits the
    /// [`Selection`] to `messages`, stamped with the reading's stream and
    /// span.
    ///
    /// Refuses a reading whose span does not end after the last counted
    /// one's, unless it is the first since construction or
    /// [`Selector::lost`], changing nothing: a reading counted twice would
    /// complete a hold that was never held. Then refuses a reading whose
    /// angle is not finite or not within `[0, pi]`, changing nothing.
    pub fn vote(
        &mut self,
        reading: &Message<Reading>,
        messages: &mut impl MessageSink<Message<Selection>>,
    ) -> Result<(), BeamError> {
        let got_end = reading.span.end();
        match self.last_end {
            Some(last_end) if got_end <= last_end => {
                return Err(BeamError::ReadingOutOfOrder { last_end, got_end });
            }
            _ => {}
        }
        if reading
            .body
            .angle
            .is_some_and(|angle| !angle_in_range(angle))
        {
            return Err(BeamError::ReadingAngleOutOfRange);
        }
        self.last_end = Some(got_end);
        let Some(angle) = reading.body.angle else {
            return Ok(());
        };
        if let Some(previous) = self.count(angle) {
            messages.emit(Message {
                stream: reading.stream,
                span: reading.span,
                body: Selection {
                    beam: self.selected,
                    previous,
                },
            });
        }
        Ok(())
    }

    /// Counts a reading of `angle`, moving the selection when it completes
    /// `hold` in a row; returns the beam left on a move.
    fn count(&mut self, angle: f32) -> Option<usize> {
        let current = self.selected;
        let k = nearest(&self.angles, angle);
        let (to_k, to_current) = (
            (angle - self.angles[k]).abs(),
            (angle - self.angles[current]).abs(),
        );
        let between = (self.angles[k] - self.angles[current]).abs();
        if k == current || to_current - to_k <= between / 4.0 {
            self.asking = None;
            return None;
        }
        let count = match self.asking {
            Some((beam, count)) if beam == k => count + 1,
            _ => 1,
        };
        if count < self.hold {
            self.asking = Some((k, count));
            return None;
        }
        self.asking = None;
        self.selected = k;
        Some(current)
    }

    /// States a discontinuity in the readings: the count in progress is
    /// forgotten, and so is the last reading's end, so the next reading may
    /// end anywhere. The selection is kept. For readings it will not be
    /// given, a break of their stream's clock, a new epoch, or a change to
    /// readings of another stream. It takes no index and emits nothing.
    pub fn lost(&mut self) {
        self.asking = None;
        self.last_end = None;
    }
}

/// One channel on one beam of a fixed set, moved to another beam with a fade
/// when it is told, consumed in spans of the microphones' frames.
///
/// Its beams are [`FixedBeams`]' at the given angles, and it indexes, checks
/// and writes as [`FixedBeams`] does, with one output channel: output frame
/// `n` is the array centre's frame `n`, written `lag` frames after microphone
/// frame `n` is consumed, and its timing is the same. It starts on the beam
/// nearest `pi / 2`, the lowest index on a tie, as [`Selector`] does. It
/// decides nothing and emits no message.
///
/// **The move.** After [`SelectedBeam::select`], from the next frame
/// written, the output is the old beam's sample times `1 - w` plus the new
/// beam's times `w`, `w` rising from 0 by `1 / fade` a frame, so the new
/// beam's alone `fade` frames later. Both beams are aligned to the array's
/// centre, so the source is in step in the two. A move while a fade is
/// running is refused.
///
/// **Driven by a selector.** [`SelectedBeam::select`] reads its argument as
/// an index into the angles this stage was built with, so glue that hands it
/// a [`Selection`]'s `beam` builds the [`Selector`] from the same slice of
/// angles, in the same order.
///
/// The order that puts each fade where a reading completes its move: run
/// [`crate::doa::Direction`] over the span; hand each reading to
/// [`Selector::vote`]; on a [`Selection`] whose reading's span ends at `e`,
/// [`SelectedBeam::process`] the microphones up to `e`, then
/// [`SelectedBeam::select`]; at the end process the rest of the span. Having
/// consumed through `e` the output has written through `e - lag`, so the fade
/// runs from frame `e - lag`. Glue that calls the three in a plain fixed
/// order per span instead starts each fade up to a span from there.
///
/// **The fade against the hold.** A move is refused until `fade` frames
/// have been written since the last. Glue that feeds the selector readings
/// every `hop` frames, from a window of at least `lag` frames, calls
/// `select` for two moves at least `hold * hop` frames written apart in the
/// order above, so with `fade` at most `hold * hop` it never meets
/// [`BeamError::FadeRunning`]. In a plain fixed order per span, with spans
/// of at most `L` frames, the two calls can come `L - 1` frames nearer, and
/// the bound is `hold * hop - L + 1`. A move of the source is followed
/// within `window + hold * hop` frames of the readings' window, and the fade
/// ends `fade` frames later, give or take a span in the plain order.
///
/// **Cost per frame**: one beam, two during a fade, at
/// `M * (2 * lag + 1)` multiply-adds each.
///
/// **Clocks.** As [`FixedBeams`]: one input stream, one clock, the output on
/// that clock and epoch. `fade` is in frames of the microphones' clock.
/// [`SelectedBeam::select`] takes effect by the order of calls, at no stated
/// index.
#[derive(Clone, Debug)]
pub struct SelectedBeam {
    bank: Bank,
    fade: usize,
    /// The beam the output is on or moving to.
    selected: usize,
    /// The beam the last move left; `selected` when no fade runs.
    previous: usize,
    /// Frames written since the last move, at most `fade`.
    faded: usize,
}

impl SelectedBeam {
    /// The output over beams at `angles` for `array`, on the beam nearest
    /// broadside, nothing consumed. Refuses what [`FixedBeams::new`] refuses
    /// and a `fade` of 0.
    pub fn new(array: LineArray, angles: &[f32], fade: usize) -> Result<SelectedBeam, BeamError> {
        let bank = Bank::new(array, angles)?;
        if fade == 0 {
            return Err(BeamError::FadeOutOfRange { fade });
        }
        let first = broadside(angles);
        Ok(SelectedBeam {
            bank,
            fade,
            selected: first,
            previous: first,
            faded: fade,
        })
    }

    /// The index of the beam the output is on or moving to, in the order of
    /// the angles.
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// The stage's lag and context, both `lag`, as for [`FixedBeams`].
    pub fn timing(&self) -> Timing {
        self.bank.timing()
    }

    /// Moves the output to `beam`, an index into the angles this stage was
    /// built with, by a fade from the next frame written. Selecting the beam
    /// the output is on does nothing. Refuses a `beam` not below the count of
    /// beams and a call while a fade is running, fewer than `fade` frames
    /// written since the last move, changing nothing.
    pub fn select(&mut self, beam: usize) -> Result<(), BeamError> {
        let beams = self.bank.beams;
        if beam >= beams {
            return Err(BeamError::BeamOutOfRange { beam, beams });
        }
        if self.previous != self.selected && self.faded < self.fade {
            return Err(BeamError::FadeRunning);
        }
        if beam != self.selected {
            self.previous = self.selected;
            self.selected = beam;
            self.faded = 0;
        }
        Ok(())
    }

    /// Consumes `span` of `mics` and writes the output to `out`, one
    /// channel, as [`FixedBeams::process`] does, with its refusals in its
    /// order, the output's count of channels being 1.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, BeamError> {
        if span.is_empty() {
            return Ok(self.bank.nothing_written(span.start()));
        }
        let written = self.bank.check(mics, span, out, 1)?;
        let mut mix = Mix {
            fade: self.fade,
            selected: self.selected,
            previous: self.previous,
            faded: &mut self.faded,
        };
        self.bank.consume(mics, span, |bank, steps, first| {
            mix.write(bank, out, steps, first)
        });
        Ok(written)
    }

    /// States a discontinuity as [`FixedBeams::lost`] does, with its
    /// refusals, the output's count of channels being 1: for any frames it
    /// will not be given, a loss of known length or a break alike, taking no
    /// index. The waiting frames continue a running fade and belong to the
    /// side before the discontinuity; the fade then ends, since the frames
    /// after a gap continue nothing, and does not cross the discontinuity.
    pub fn lost(&mut self, out: &mut (impl FrameSink<f32> + ?Sized)) -> Result<Span, BeamError> {
        let written = self.bank.check_lost(out, 1)?;
        let mut mix = Mix {
            fade: self.fade,
            selected: self.selected,
            previous: self.previous,
            faded: &mut self.faded,
        };
        self.bank
            .flush(|bank, steps, first| mix.write(bank, out, steps, first));
        self.previous = self.selected;
        self.faded = self.fade;
        Ok(written)
    }
}

/// The output of a [`SelectedBeam`] for one call: its beams and how far its
/// fade has run.
struct Mix<'a> {
    fade: usize,
    selected: usize,
    previous: usize,
    faded: &'a mut usize,
}

impl Mix<'_> {
    /// Writes the output at the history positions `steps` of `bank` into
    /// channel 0 of `out`, from frame `first` on.
    fn write(
        &mut self,
        bank: &Bank,
        out: &mut (impl FrameSink<f32> + ?Sized),
        steps: Range<usize>,
        first: u64,
    ) {
        let span =
            Span::from_len(first, steps.len() as u64).expect("frames written within the input");
        let into = *self.faded;
        let (fade, selected, previous) = (self.fade, self.selected, self.previous);
        write_with(out, 0, span, |i| {
            let t = steps.start + i;
            let into_fade = into + i;
            if previous == selected || into_fade >= fade {
                bank.sample(selected, t)
            } else {
                let w = into_fade as f32 / fade as f32;
                bank.sample(previous, t) * (1.0 - w) + bank.sample(selected, t) * w
            }
        });
        *self.faded = (into + steps.len()).min(fade);
    }
}

/// The filters and history of a set of beams, and the stage's place in its
/// input: what [`FixedBeams`] and [`SelectedBeam`] share.
#[derive(Clone, Debug)]
struct Bank {
    mics: usize,
    beams: usize,
    spacing: f64,
    lag: usize,
    /// `2 * lag + 1`.
    taps: usize,
    /// For beam `b` and microphone `m`, the filter divided by `M` and
    /// reversed, at `(b * mics + m) * taps`: entry `j` is
    /// `h[taps - 1 - j] / M`.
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

impl Bank {
    fn new(array: LineArray, angles: &[f32]) -> Result<Bank, BeamError> {
        check_angles(angles)?;
        let mics = array.mics();
        let spacing = f64::from(array.spacing());
        let centre = (mics - 1) as f64 / 2.0;
        let lag = (centre * spacing).ceil() as usize + HALF_WIDTH;
        let taps = 2 * lag + 1;
        let mut bank = Bank {
            mics,
            beams: angles.len(),
            spacing,
            lag,
            taps,
            filters: vec![0.0; angles.len() * mics * taps],
            lines: vec![0.0; mics * (2 * lag + STEP)],
            waiting: 0,
            cursor: Cursor::new(),
        };
        for (b, &angle) in angles.iter().enumerate() {
            bank.steer(b, angle);
        }
        Ok(bank)
    }

    fn timing(&self) -> Timing {
        Timing {
            lag: self.lag as u64,
            context: self.lag as u64,
        }
    }

    /// The length of a history line.
    fn width(&self) -> usize {
        2 * self.lag + STEP
    }

    /// Computes beam `beam`'s filters for `angle` in place.
    fn steer(&mut self, beam: usize, angle: f32) {
        let (mics, taps, lag, spacing) = (self.mics, self.taps, self.lag, self.spacing);
        let centre = (mics - 1) as f64 / 2.0;
        let cos = f64::from(angle).cos();
        let filters = &mut self.filters[beam * mics * taps..(beam + 1) * mics * taps];
        for (m, filter) in filters.chunks_exact_mut(taps).enumerate() {
            let delay = lag as f64 + (m as f64 - centre) * spacing * cos;
            for (h, k) in filter.iter_mut().zip((0..taps).rev()) {
                *h = (fractional_delay_tap(k as f64 - delay) / mics as f64) as f32;
            }
        }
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
    fn nothing_written(&self, start: u64) -> Span {
        let next = self.next_written(start);
        Span::new(next, next).expect("an empty span")
    }

    /// Checks a span to consume, as the stages' `process` documents, and
    /// returns the span it writes.
    fn check(
        &self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &(impl FrameSink<f32> + ?Sized),
        outputs: usize,
    ) -> Result<Span, BeamError> {
        if mics.channels() != self.mics {
            return Err(BeamError::MicCount {
                expected: self.mics,
                got: mics.channels(),
            });
        }
        if out.channels() != outputs {
            return Err(BeamError::OutputCount {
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
            return Err(BeamError::NonFinite);
        }
        Ok(written)
    }

    /// Checks an output for the waiting frames, as the stages' `lost`
    /// documents, and returns their span.
    fn check_lost(
        &self,
        out: &(impl FrameSink<f32> + ?Sized),
        outputs: usize,
    ) -> Result<Span, BeamError> {
        if out.channels() != outputs {
            return Err(BeamError::OutputCount {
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
    fn consume(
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
    fn flush(&mut self, emit: impl FnMut(&Bank, Range<usize>, u64)) {
        if self.waiting > 0 {
            let next = self.cursor.end() - self.waiting as u64;
            self.run(next, self.lag as u64, |_, _, line| line.fill(0.0), emit);
        }
        self.lines.fill(0.0);
        self.waiting = 0;
        self.cursor.lost();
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

    /// Beam `b`'s output for the step frame at position `t`: its filter over
    /// the history from `t`.
    fn sample(&self, b: usize, t: usize) -> f32 {
        let beam = &self.filters[b * self.mics * self.taps..(b + 1) * self.mics * self.taps];
        beam.chunks_exact(self.taps)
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

/// Whether `angle` is finite and within `[0, pi]`.
fn angle_in_range(angle: f32) -> bool {
    (0.0..=std::f32::consts::PI).contains(&angle)
}

/// Refuses an empty `angles` and an angle not finite or outside `[0, pi]`.
fn check_angles(angles: &[f32]) -> Result<(), BeamError> {
    if angles.is_empty() {
        return Err(BeamError::NoBeams);
    }
    if let Some(index) = angles.iter().position(|&a| !angle_in_range(a)) {
        return Err(BeamError::AngleOutOfRange { index });
    }
    Ok(())
}

/// The index of the angle of `angles` nearest broadside, the lowest on a
/// tie.
fn broadside(angles: &[f32]) -> usize {
    nearest(angles, std::f32::consts::FRAC_PI_2)
}

/// The index of the angle of `angles` nearest `angle`, the lowest on a tie.
fn nearest(angles: &[f32], angle: f32) -> usize {
    (1..angles.len()).fold(0, |best, i| {
        if (angles[i] - angle).abs() < (angles[best] - angle).abs() {
            i
        } else {
            best
        }
    })
}

/// The windowed sinc at `u` frames from its centre:
/// `sinc(u) * (0.5 + 0.5 cos(pi u / 16))` for `|u| < 16`, zero elsewhere.
fn fractional_delay_tap(u: f64) -> f64 {
    let half = HALF_WIDTH as f64;
    if u.abs() >= half {
        return 0.0;
    }
    let sinc = if u == 0.0 {
        1.0
    } else {
        (PI * u).sin() / (PI * u)
    };
    sinc * (0.5 + 0.5 * (PI * u / half).cos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doa::{Direction, DirectionConfig};
    use crate::test_signals::{
        DEGREE, amplitude, bits, low_passed, mean_square, plane_tone, plane_wave, power_db, sum,
        test_array, white, with_noise,
    };
    use brenn_stage::{Pieces, Planar, PlanarMut, StreamKey};

    const STREAM: StreamKey = StreamKey(5);

    fn degrees(angles: &[f32]) -> Vec<f32> {
        angles.iter().map(|a| a * DEGREE).collect()
    }

    fn views(mics: &[Vec<f32>]) -> Vec<&[f32]> {
        mics.iter().map(Vec::as_slice).collect()
    }

    /// What `beams` writes for `mics`, a stream from frame 0, consumed over
    /// `[from, to)` in spans of at most `step` frames, read and written
    /// through pieces of at most `most` frames: the frame the first span
    /// written starts at, and from there one vector per beam as long as what
    /// was written. Asserts that each span written starts where the last
    /// ended.
    fn run(
        beams: &mut FixedBeams,
        mics: &[Vec<f32>],
        (from, to): (u64, u64),
        step: u64,
        most: u64,
    ) -> (u64, Vec<Vec<f32>>) {
        let lag = beams.timing().lag;
        let views = views(mics);
        let source = Pieces::new(Planar::new(STREAM, 0, &views).unwrap(), most);
        let room = from.saturating_sub(lag);
        let mut out = vec![vec![0.0; (to - room) as usize]; beams.beams()];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let mut sink = Pieces::new(PlanarMut::new(room, &mut slices).unwrap(), most);
        let mut first = None;
        let mut end = 0;
        let mut at = from;
        while at < to {
            let next = (at + step).min(to);
            let written = beams
                .process(&source, Span::new(at, next).unwrap(), &mut sink)
                .unwrap();
            if first.is_some() {
                assert_eq!(written.start(), end, "spans written follow on");
            }
            first.get_or_insert(written.start());
            end = written.end();
            at = next;
        }
        let first = first.unwrap();
        let out = out
            .iter()
            .map(|c| c[(first - room) as usize..(end - room) as usize].to_vec())
            .collect();
        (first, out)
    }

    /// Every beam's output for `mics`, a stream from frame 0, consumed as one
    /// span by fresh beams: `len - lag` frames each, from frame 0.
    fn beam_outputs(angles: &[f32], mics: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut beams = FixedBeams::new(test_array(), angles).unwrap();
        let len = mics[0].len() as u64;
        let (first, out) = run(&mut beams, mics, (0, len), len, u64::MAX);
        assert_eq!(first, 0);
        out
    }

    /// The formula's amplitude response of the beam at `phi` to a plane
    /// wave from `theta` at `f` cycles per frame.
    fn formula(f: f64, theta: f64, phi: f64) -> f64 {
        let (mics, spacing) = (4.0, 1.54f32);
        let x = 2.0 * PI * f * f64::from(spacing) * (theta.cos() - phi.cos());
        let below = mics * (x / 2.0).sin();
        if below.abs() < 1e-9 {
            1.0
        } else {
            ((mics * x / 2.0).sin() / below).abs()
        }
    }

    #[test]
    fn the_lag_is_the_half_line_rounded_up_plus_the_half_filter() {
        let beams = FixedBeams::new(test_array(), &degrees(&[30.0, 90.0])).unwrap();
        assert_eq!(
            beams.timing(),
            Timing {
                lag: 19,
                context: 19
            }
        );
        assert_eq!(beams.beams(), 2);
        assert_eq!(beams.angles(), degrees(&[30.0, 90.0]).as_slice());
        let long = LineArray::new(2, 1024.0).unwrap();
        assert_eq!(FixedBeams::new(long, &[0.0]).unwrap().timing().lag, 528);
    }

    #[test]
    fn a_beam_follows_its_formula() {
        let angles = degrees(&[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]);
        for f in [0.02, 0.05, 0.1, 0.2, 0.3, 0.4] {
            for &theta in &angles {
                let mics = plane_tone(&test_array(), theta, f, 1500);
                let out = beam_outputs(&angles, &mics);
                for (&phi, channel) in angles.iter().zip(&out) {
                    let got = amplitude(channel, f, 20);
                    let want = formula(f, f64::from(theta), f64::from(phi));
                    assert!(
                        (got - want).abs() <= 0.01,
                        "f {f}, source {theta}, beam {phi}: got {got:.4}, want {want:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_beam_favours_its_direction_over_independent_noise() {
        let angles = degrees(&[30.0, 60.0, 90.0, 120.0, 150.0]);
        let len = 16384;
        let noise: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 401 + m)).collect();
        let noise_out = beam_outputs(&angles, &noise);
        for (b, &angle) in angles.iter().enumerate() {
            let wave = plane_wave(&test_array(), angle, (0.0, 0.5), len, 0.1, 411);
            let out = beam_outputs(&angles, &wave.mics);
            let before = power_db(&wave.mics[0]) - power_db(&noise[0]);
            let after = power_db(&out[b][20..]) - power_db(&noise_out[b][20..]);
            let gain = after - before;
            assert!(gain >= 5.5, "beam at {angle}: {gain:.2} dB");
        }
    }

    #[test]
    fn the_broadside_beam_rejects_a_source_on_the_axis_above_the_low_band() {
        for axis in [0.0, std::f32::consts::PI] {
            let angles = [axis, std::f32::consts::FRAC_PI_2];
            let wave = plane_wave(&test_array(), axis, (0.1, 0.4), 16384, 0.1, 421);
            let out = beam_outputs(&angles, &wave.mics);
            let rejection = power_db(&out[0][20..]) - power_db(&out[1][20..]);
            assert!(rejection >= 8.0, "axis {axis}: {rejection:.2} dB");
        }
    }

    #[test]
    fn every_beam_is_near_omnidirectional_low_down() {
        for axis in [0.0, std::f32::consts::PI] {
            let angles = [axis, std::f32::consts::FRAC_PI_2];
            let mics = plane_tone(&test_array(), axis, 0.02, 1500);
            let out = beam_outputs(&angles, &mics);
            let own = amplitude(&out[0], 0.02, 20);
            let broadside = amplitude(&out[1], 0.02, 20);
            let difference = 20.0 * (own / broadside).log10();
            assert!(difference.abs() <= 1.0, "axis {axis}: {difference:.2} dB");
        }
    }

    #[test]
    fn a_source_on_a_beam_comes_out_at_its_own_indices() {
        let angles = degrees(&[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]);
        let lag = FixedBeams::new(test_array(), &angles).unwrap().timing().lag as usize;
        for (b, &angle) in angles.iter().enumerate() {
            let wave = plane_wave(&test_array(), angle, (0.0, 0.4), 8192, 0.1, 431);
            let out = beam_outputs(&angles, &wave.mics);
            let residual: Vec<f32> = out[b][lag..]
                .iter()
                .zip(&wave.centre[lag..])
                .map(|(y, s)| y - s)
                .collect();
            let below = 10.0 * (mean_square(&wave.centre) / mean_square(&residual)).log10();
            assert!(below >= 60.0, "beam at {angle}: {below:.1} dB");
        }
    }

    #[test]
    fn any_cut_into_spans_and_pieces_gives_the_same_output() {
        let angles = degrees(&[30.0, 60.0, 90.0, 120.0, 150.0]);
        let len = 3000;
        let wave = plane_wave(&test_array(), 50.0 * DEGREE, (0.0, 0.5), 4096, 0.1, 441);
        let mics: Vec<Vec<f32>> = wave
            .mics
            .iter()
            .enumerate()
            .map(|(m, c)| {
                let noise = white(len, 0.01, 451 + m as u64);
                c[..len].iter().zip(&noise).map(|(x, n)| x + n).collect()
            })
            .collect();
        let whole = beam_outputs(&angles, &mics);
        for (step, most) in [
            (1, u64::MAX),
            (7, u64::MAX),
            (160, u64::MAX),
            (333, 5),
            (3000, 13),
        ] {
            let mut beams = FixedBeams::new(test_array(), &angles).unwrap();
            let (first, out) = run(&mut beams, &mics, (0, len as u64), step, most);
            assert_eq!(first, 0);
            for (b, (got, want)) in out.iter().zip(&whole).enumerate() {
                assert_eq!(
                    bits(got),
                    bits(want),
                    "spans of {step}, pieces of {most}, beam {b}"
                );
            }
        }
    }

    #[test]
    fn a_bad_configuration_is_refused() {
        assert_eq!(
            FixedBeams::new(test_array(), &[]).err(),
            Some(BeamError::NoBeams)
        );
        for bad in [f32::NAN, f32::INFINITY, -0.01, 3.15] {
            assert_eq!(
                FixedBeams::new(test_array(), &[0.5, 1.0, bad]).err(),
                Some(BeamError::AngleOutOfRange { index: 2 }),
                "angle {bad}"
            );
        }
        assert!(FixedBeams::new(test_array(), &[0.0, std::f32::consts::PI]).is_ok());
    }

    /// The microphones of `a_bad_block…`: frames 0 to 100 from seeds 461 on,
    /// 100 to 200 from seeds 471 on.
    fn two_blocks() -> Vec<Vec<f32>> {
        (0..4)
            .map(|m| {
                let mut channel = white(100, 0.1, 461 + m);
                channel.extend(white(100, 0.1, 471 + m));
                channel
            })
            .collect()
    }

    // A block whose microphone channels differ in length is no longer a case:
    // a source has one length for all its channels, and `Planar::new` refuses
    // such slices, as `brenn_stage`'s tests hold. An output of another length
    // is kept, as an output without room.
    #[test]
    fn a_bad_block_is_refused_and_changes_nothing() {
        let angles = degrees(&[60.0, 120.0]);
        let mics = two_blocks();
        let mut clean = FixedBeams::new(test_array(), &angles).unwrap();
        let mut refused = FixedBeams::new(test_array(), &angles).unwrap();
        run(&mut clean, &mics, (0, 100), 100, u64::MAX);
        run(&mut refused, &mics, (0, 100), 100, u64::MAX);

        let mut nan = mics.clone();
        nan[2][150] = f32::NAN;
        let mut infinite = mics.clone();
        infinite[1][100] = f32::NEG_INFINITY;
        let held = Span::new(0, 150).unwrap();
        let asked = Span::new(81, 181).unwrap();
        let short: Vec<Vec<f32>> = mics.iter().map(|c| c[..150].to_vec()).collect();
        // The microphones, the span, the count of outputs, the output's room
        // and the error.
        type Case<'a> = (&'a [Vec<f32>], (u64, u64), usize, usize, BeamError);
        let cases: Vec<Case> = vec![
            (
                &mics[..3],
                (100, 200),
                2,
                100,
                BeamError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                &mics[..],
                (100, 200),
                3,
                100,
                BeamError::OutputCount {
                    expected: 2,
                    got: 3,
                },
            ),
            (
                &mics[..],
                (101, 200),
                2,
                100,
                BeamError::Span(SpanError::NotContinuous {
                    expected: 100,
                    got: 101,
                }),
            ),
            (
                &short,
                (100, 200),
                2,
                100,
                BeamError::Span(SpanError::NotHeld {
                    asked: Span::new(100, 200).unwrap(),
                    held,
                }),
            ),
            (
                &mics[..],
                (100, 200),
                2,
                99,
                BeamError::Span(SpanError::NoRoom {
                    asked,
                    room: Span::new(81, 180).unwrap(),
                }),
            ),
            (&nan[..], (100, 200), 2, 100, BeamError::NonFinite),
            (&infinite[..], (100, 200), 2, 100, BeamError::NonFinite),
        ];
        for (inputs, (from, to), outputs, room, error) in cases {
            let views = views(inputs);
            let source = Planar::new(STREAM, 0, &views).unwrap();
            let mut out = vec![vec![7.0f32; room]; outputs];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = PlanarMut::new(81, &mut slices).unwrap();
            assert_eq!(
                refused.process(&source, Span::new(from, to).unwrap(), &mut sink),
                Err(error)
            );
            assert!(
                out.iter().flatten().all(|&y| y == 7.0),
                "{error:?}: the output was touched"
            );
        }
        let (_, want) = run(&mut clean, &mics, (100, 200), 100, u64::MAX);
        let (first, got) = run(&mut refused, &mics, (100, 200), 100, u64::MAX);
        assert_eq!(first, 81);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn an_empty_span_writes_nothing_at_the_frame_written_next() {
        let mics = two_blocks();
        let views = views(&mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let mut out = vec![vec![7.0f32; 200]; 2];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let mut sink = PlanarMut::new(0, &mut slices).unwrap();
        let mut beams = FixedBeams::new(test_array(), &degrees(&[60.0, 120.0])).unwrap();
        let empty = |at| Span::new(at, at).unwrap();
        assert_eq!(beams.process(&source, empty(5), &mut sink), Ok(empty(5)));
        assert_eq!(
            beams.process(&source, Span::new(0, 10).unwrap(), &mut sink),
            Ok(empty(0))
        );
        assert_eq!(beams.process(&source, empty(10), &mut sink), Ok(empty(0)));
        assert_eq!(
            beams.process(&source, Span::new(10, 100).unwrap(), &mut sink),
            Ok(Span::new(0, 81).unwrap())
        );
        assert_eq!(beams.process(&source, empty(100), &mut sink), Ok(empty(81)));
    }

    /// A white source at 50 degrees over independent noise, 4096 frames.
    fn retained() -> Vec<Vec<f32>> {
        let wave = plane_wave(&test_array(), 50.0 * DEGREE, (0.0, 0.5), 4096, 0.1, 481);
        with_noise(&wave.mics, 0.01, 491)
    }

    #[test]
    fn a_beam_steered_later_over_a_past_span_is_the_beam_built_there() {
        let mics = retained();
        let at = 120.0 * DEGREE;
        let want = beam_outputs(&[at], &mics);
        let (s, e) = (2000, 2500);
        let mut fresh = FixedBeams::new(test_array(), &[30.0 * DEGREE]).unwrap();
        let mut used = fresh.clone();
        run(&mut used, &mics, (0, 1000), 333, u64::MAX);
        let mut sink_out = [0.0f32; 100];
        let mut slices = [&mut sink_out[..]];
        used.lost(&mut PlanarMut::new(900, &mut slices).unwrap())
            .unwrap();
        for (name, beams) in [("fresh", &mut fresh), ("used", &mut used)] {
            beams.set_angle(0, at).unwrap();
            let Timing { lag, context } = beams.timing();
            let (first, out) = run(beams, &mics, (s - context, e + lag), 64, 7);
            assert_eq!(first, s - context, "{name}");
            let from = (s - first) as usize;
            assert_eq!(
                bits(&out[0][from..from + (e - s) as usize]),
                bits(&want[0][s as usize..e as usize]),
                "{name}"
            );
        }
    }

    #[test]
    fn an_angle_set_mid_stream_applies_to_every_frame_written_after() {
        let mics = retained();
        let before = degrees(&[30.0, 90.0]);
        let after = degrees(&[30.0, 150.0]);
        let old = beam_outputs(&before, &mics);
        let new = beam_outputs(&after, &mics);
        let mut beams = FixedBeams::new(test_array(), &before).unwrap();
        let (_, first) = run(&mut beams, &mics, (0, 1500), 1500, u64::MAX);
        beams.set_angle(1, after[1]).unwrap();
        assert_eq!(beams.angles(), after.as_slice());
        let (at, second) = run(&mut beams, &mics, (1500, 4096), 250, 11);
        assert_eq!(at, 1481);
        assert_eq!(bits(&first[0]), bits(&old[0][..1481]));
        assert_eq!(bits(&first[1]), bits(&old[1][..1481]));
        assert_eq!(bits(&second[0]), bits(&old[0][1481..]));
        assert_eq!(bits(&second[1]), bits(&new[1][1481..]));
    }

    fn saved(beams: &FixedBeams) -> Vec<u8> {
        let mut out = Vec::new();
        beams.save(&mut Put::new(&mut out));
        out
    }

    /// Fixed beams part way through [`retained`], with frames waiting and
    /// beam 1 steered away from where it was built.
    fn running_beams() -> FixedBeams {
        let mut beams = FixedBeams::new(test_array(), &degrees(&[30.0, 90.0])).unwrap();
        run(&mut beams, &retained(), (0, 1500), 250, 7);
        beams.set_angle(1, 150.0 * DEGREE).unwrap();
        beams
    }

    /// Asserts that `beams` and `control` write the same bits over the rest
    /// of [`retained`] from frame 1500 and at `lost`.
    fn assert_beams_alike(beams: &mut FixedBeams, control: &mut FixedBeams) {
        let mics = retained();
        let (at, got) = run(beams, &mics, (1500, 4096), 333, 11);
        let (want_at, want) = run(control, &mics, (1500, 4096), 4096, u64::MAX);
        assert_eq!(at, want_at);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
        let tail = |b: &mut FixedBeams| {
            let mut out = vec![vec![0.0f32; 4096]; 2];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let span = b
                .lost(&mut PlanarMut::new(0, &mut slices).unwrap())
                .unwrap();
            assert!(!span.is_empty());
            out
        };
        let (got, want) = (tail(beams), tail(control));
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn restored_beams_continue_as_the_saved_ones() {
        let mut beams = running_beams();
        let bytes = saved(&beams);
        // Built at the first angles; the saved ones are steered on restore.
        let mut restored = FixedBeams::new(test_array(), &degrees(&[30.0, 90.0])).unwrap();
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(restored.angles(), beams.angles());
        assert_eq!(saved(&restored), bytes);
        assert_beams_alike(&mut restored, &mut beams);
    }

    #[test]
    fn bytes_of_other_beams_are_refused_and_change_nothing() {
        let bytes = saved(&running_beams());
        let three = saved(&FixedBeams::new(test_array(), &degrees(&[30.0, 90.0, 150.0])).unwrap());
        let five = saved(&FixedBeams::new(LineArray::new(5, 1.54).unwrap(), &[1.0, 2.0]).unwrap());
        let wider = saved(&FixedBeams::new(LineArray::new(4, 3.0).unwrap(), &[1.0, 2.0]).unwrap());
        let mut wrong_angle = bytes.clone();
        wrong_angle[28..32].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
        let mut wrong_mark = bytes.clone();
        wrong_mark[0] ^= 1;
        // The count waiting is the `u64` before the cursor (mark, end, anchor).
        let mut past_lag = bytes.clone();
        let waiting = bytes.len() - 21;
        let lag = running_beams().bank.lag as u64;
        past_lag[waiting..waiting + 8].copy_from_slice(&(lag + 1).to_le_bytes());
        let cases: [(&[u8], Refused); 7] = [
            (
                &three,
                Refused::Value {
                    what: "count of beams",
                },
            ),
            (
                &five,
                Refused::Value {
                    what: "count of microphones",
                },
            ),
            (&wider, Refused::Value { what: "lag" }),
            (&wrong_angle, Refused::Value { what: "angle" }),
            (
                &past_lag,
                Refused::Value {
                    what: "frames waiting",
                },
            ),
            (
                &wrong_mark,
                Refused::Mark {
                    expected: FIXED_BEAMS_MARK,
                    found: FIXED_BEAMS_MARK ^ 1,
                },
            ),
            (
                &bytes[..bytes.len() - 1],
                Refused::Short { wanted: 1, left: 0 },
            ),
        ];
        for (offered, refused) in cases {
            let mut beams = running_beams();
            let control = beams.clone();
            let before = saved(&beams);
            let mut take = Take::new(offered);
            assert_eq!(beams.restore(&mut take), Err(refused));
            assert_eq!(take.left(), offered.len());
            assert_eq!(saved(&beams), before);
            assert_beams_alike(&mut beams, &mut control.clone());
        }
    }

    #[test]
    fn a_bad_angle_is_refused_and_changes_nothing() {
        let mics = retained();
        let angles = degrees(&[30.0, 90.0]);
        let want = beam_outputs(&angles, &mics);
        let mut beams = FixedBeams::new(test_array(), &angles).unwrap();
        assert_eq!(
            beams.set_angle(2, 1.0),
            Err(BeamError::BeamOutOfRange { beam: 2, beams: 2 })
        );
        for bad in [f32::NAN, f32::INFINITY, -0.01, 3.15] {
            assert_eq!(
                beams.set_angle(1, bad),
                Err(BeamError::AngleOutOfRange { index: 1 }),
                "angle {bad}"
            );
        }
        assert_eq!(beams.angles(), angles.as_slice());
        let (_, got) = run(&mut beams, &mics, (0, 4096), 4096, u64::MAX);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn lost_writes_the_waiting_frames_with_zeros_after_them() {
        let short = test_array();
        let long = LineArray::new(2, 1024.0).unwrap();
        for array in [short, long] {
            let len = 1000;
            let mics: Vec<Vec<f32>> = (0..array.mics())
                .map(|m| white(len, 0.1, 501 + m as u64))
                .collect();
            let mut beams = FixedBeams::new(array, &degrees(&[45.0, 100.0])).unwrap();
            let lag = beams.timing().lag;
            let padded: Vec<Vec<f32>> = mics
                .iter()
                .map(|c| c.iter().copied().chain(vec![0.0; lag as usize]).collect())
                .collect();
            let mut reference = beams.clone();
            let total = (len as u64) + lag;
            let (_, want) = run(&mut reference, &padded, (0, total), total, u64::MAX);
            let (_, first) = run(&mut beams, &mics, (0, len as u64), 97, u64::MAX);

            let mut tail = vec![vec![7.0f32; len]; 2];
            let mut slices: Vec<&mut [f32]> = tail.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = Pieces::new(PlanarMut::new(0, &mut slices).unwrap(), 3);
            let waiting = Span::new(len as u64 - lag.min(len as u64), len as u64).unwrap();
            assert_eq!(beams.lost(&mut sink), Ok(waiting));
            let end = Span::new(len as u64, len as u64).unwrap();
            assert_eq!(beams.lost(&mut sink), Ok(end), "twice");
            for b in 0..2 {
                let from = waiting.start() as usize;
                assert_eq!(bits(&first[b]), bits(&want[b][..from]));
                assert_eq!(bits(&tail[b][from..]), bits(&want[b][from..len]));
                assert!(tail[b][..from].iter().all(|&y| y == 7.0));
            }
            // The next span may start lower, and the history is cleared.
            let (at, again) = run(&mut beams, &mics, (0, len as u64), 333, u64::MAX);
            assert_eq!(at, 0);
            for b in 0..2 {
                assert_eq!(bits(&again[b]), bits(&first[b]));
            }
        }
    }

    #[test]
    fn lost_before_anything_is_consumed_writes_nothing() {
        let mut beams = FixedBeams::new(test_array(), &[1.0]).unwrap();
        let mut out = [0.0f32; 0];
        let mut slices = [&mut out[..]];
        let mut sink = PlanarMut::new(0, &mut slices).unwrap();
        assert_eq!(beams.lost(&mut sink), Ok(Span::new(0, 0).unwrap()));
    }

    #[test]
    fn a_bad_output_for_lost_is_refused_and_changes_nothing() {
        let mics = two_blocks();
        let angles = degrees(&[60.0, 120.0]);
        let mut beams = FixedBeams::new(test_array(), &angles).unwrap();
        run(&mut beams, &mics, (0, 100), 100, u64::MAX);
        let mut out = vec![vec![7.0f32; 19]; 3];
        {
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            assert_eq!(
                beams.lost(&mut PlanarMut::new(81, &mut slices).unwrap()),
                Err(BeamError::OutputCount {
                    expected: 2,
                    got: 3
                })
            );
            let mut two: Vec<&mut [f32]> = slices.into_iter().take(2).collect();
            assert_eq!(
                beams.lost(&mut PlanarMut::new(82, &mut two).unwrap()),
                Err(BeamError::Span(SpanError::NoRoom {
                    asked: Span::new(81, 100).unwrap(),
                    room: Span::new(82, 101).unwrap(),
                }))
            );
        }
        assert!(out.iter().flatten().all(|&y| y == 7.0));
        let (_, want) = run(
            &mut FixedBeams::new(test_array(), &angles).unwrap(),
            &mics,
            (0, 200),
            100,
            u64::MAX,
        );
        let (at, got) = run(&mut beams, &mics, (100, 200), 100, u64::MAX);
        assert_eq!(at, 81);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(&w[81..]));
        }
    }

    #[test]
    fn a_beam_error_reads_as_the_span_error() {
        let error = SpanError::NotContinuous {
            expected: 4,
            got: 9,
        };
        assert_eq!(BeamError::from(error).to_string(), error.to_string());
    }

    const DIRECTION: DirectionConfig = DirectionConfig {
        window: 1024,
        hop: 256,
        min_peak: 0.2,
    };

    const HOLD: usize = 4;

    const FADE: usize = 160;

    /// `window + hold * hop`: by this frame a steady source has been
    /// followed.
    const SETTLED: usize = 1024 + 4 * 256;

    /// The index of the broadside beam among [`selection_angles`].
    const BROADSIDE: usize = 2;

    fn selection_angles() -> Vec<f32> {
        degrees(&[30.0, 60.0, 90.0, 120.0, 150.0])
    }

    /// The glue that puts a fade where a reading completes a move: a
    /// direction estimate, a selector and a selected beam, the last two built
    /// from one list of angles.
    struct Glue {
        direction: Direction,
        selector: Selector,
        output: SelectedBeam,
    }

    impl Glue {
        fn new() -> Glue {
            let angles = selection_angles();
            Glue {
                direction: Direction::new(test_array(), DIRECTION).unwrap(),
                selector: Selector::new(&angles, HOLD).unwrap(),
                output: SelectedBeam::new(test_array(), &angles, FADE).unwrap(),
            }
        }

        /// Consumes `span` of `mics`, writing the output to `out`, in the
        /// order [`SelectedBeam`]'s documentation gives.
        fn feed(
            &mut self,
            mics: &(impl FrameSource<f32> + ?Sized),
            span: Span,
            out: &mut (impl FrameSink<f32> + ?Sized),
        ) {
            let mut readings = Vec::new();
            self.direction
                .process(mics, span, &mut |m| readings.push(m))
                .unwrap();
            let mut at = span.start();
            for reading in &readings {
                let mut moved = None;
                self.selector
                    .vote(reading, &mut |m: Message<Selection>| moved = Some(m.body))
                    .unwrap();
                if let Some(selection) = moved {
                    let end = reading.span.end();
                    self.output
                        .process(mics, Span::new(at, end).unwrap(), out)
                        .unwrap();
                    at = end;
                    self.output.select(selection.beam).unwrap();
                }
            }
            self.output
                .process(mics, Span::new(at, span.end()).unwrap(), out)
                .unwrap();
        }
    }

    /// The selected output for `mics`, a stream from frame 0, fed in spans
    /// of `block`, read and written through pieces of at most `most`: the
    /// output from frame 0, `len - lag` frames, and after each span the
    /// count of frames fed and the beam selected.
    fn select_in(mics: &[Vec<f32>], block: usize, most: u64) -> (Vec<f32>, Vec<(usize, usize)>) {
        let mut glue = Glue::new();
        let len = mics[0].len();
        let lag = glue.output.timing().lag as usize;
        let views = views(mics);
        let source = Pieces::new(Planar::new(STREAM, 0, &views).unwrap(), most);
        let mut out = vec![0.0; len - lag];
        let mut channel = [out.as_mut_slice()];
        let mut sink = Pieces::new(PlanarMut::new(0, &mut channel).unwrap(), most);
        let mut trace = Vec::new();
        for start in (0..len).step_by(block) {
            let end = (start + block).min(len);
            let span = Span::new(start as u64, end as u64).unwrap();
            glue.feed(&source, span, &mut sink);
            trace.push((end, glue.output.selected()));
        }
        (out, trace)
    }

    fn select(mics: &[Vec<f32>], block: usize) -> (Vec<f32>, Vec<(usize, usize)>) {
        select_in(mics, block, u64::MAX)
    }

    /// A white source at 10 dB over independent noise that jumps from 60
    /// degrees to 120 at frame `JUMP`.
    fn jumping_source() -> Vec<Vec<f32>> {
        let len = 8192;
        let before = plane_wave(&test_array(), 60.0 * DEGREE, (0.0, 0.5), len, 0.1, 701);
        let after = plane_wave(&test_array(), 120.0 * DEGREE, (0.0, 0.5), len, 0.1, 711);
        let mics: Vec<Vec<f32>> = before
            .mics
            .iter()
            .zip(&after.mics)
            .map(|(a, b)| a[..JUMP].iter().chain(&b[JUMP..]).copied().collect())
            .collect();
        with_noise(&mics, 0.01, 721)
    }

    const JUMP: usize = 4096;

    /// The output's lag for the test array.
    const LAG: usize = 19;

    #[test]
    fn the_selection_starts_on_the_beam_nearest_broadside() {
        let pick = |angles: &[f32]| {
            let output = SelectedBeam::new(test_array(), angles, FADE)
                .unwrap()
                .selected();
            assert_eq!(Selector::new(angles, HOLD).unwrap().selected(), output);
            output
        };
        assert_eq!(pick(&selection_angles()), 2);
        assert_eq!(pick(&degrees(&[150.0, 100.0, 10.0])), 1);
        // Both a quarter turn from broadside: the tie goes to the lower index.
        assert_eq!(pick(&[std::f32::consts::PI, 0.0]), 0);
        assert_eq!(pick(&[0.0]), 0);
    }

    #[test]
    fn a_steady_source_is_followed_and_held() {
        let angles = selection_angles();
        for (b, &beam) in angles.iter().enumerate() {
            for off in [0.0, 5.0, -5.0] {
                let source = beam + off * DEGREE;
                let wave = plane_wave(&test_array(), source, (0.0, 0.5), 8192, 0.1, 731 + b as u64);
                let mics = with_noise(&wave.mics, 0.01, 741);
                let (out, trace) = select(&mics, 128);
                for &(fed, selected) in &trace {
                    let allowed = fed >= SETTLED && selected == b
                        || fed < SETTLED && (selected == b || selected == BROADSIDE);
                    assert!(allowed, "beam {b}, off {off}: beam {selected} at {fed}");
                }
                let fixed = beam_outputs(&angles, &mics);
                let from = if b == BROADSIDE {
                    0
                } else {
                    SETTLED + 160 - LAG
                };
                assert_eq!(
                    bits(&out[from..]),
                    bits(&fixed[b][from..]),
                    "beam {b}, off {off}"
                );
            }
        }
    }

    #[test]
    fn a_source_between_two_beams_leaves_the_output_where_it_is() {
        let wave = plane_wave(&test_array(), 75.0 * DEGREE, (0.0, 0.5), 8192, 0.1, 751);
        let (_, trace) = select(&with_noise(&wave.mics, 0.01, 761), 128);
        assert!(trace.iter().all(|&(_, s)| s == BROADSIDE), "{trace:?}");
    }

    #[test]
    fn a_jump_of_the_source_is_followed_with_a_smooth_fade() {
        let angles = selection_angles();
        let mics = jumping_source();
        let (out, trace) = select(&mics, 1);
        let fixed = beam_outputs(&angles, &mics);
        for &(fed, selected) in &trace {
            if (SETTLED..=JUMP).contains(&fed) {
                assert_eq!(selected, 1, "before the jump, at {fed}");
            }
        }
        let start = trace
            .iter()
            .find(|&&(fed, s)| fed > JUMP && s == 3)
            .map(|&(fed, _)| fed)
            .expect("the jump was never followed");
        assert!(start <= JUMP + SETTLED, "followed at {start}");
        for &(fed, selected) in &trace {
            if fed > JUMP {
                let want = if fed < start { 1 } else { 3 };
                assert_eq!(selected, want, "after the jump, at {fed}");
            }
        }
        let at = start - LAG;
        let largest_step = |signal: &[f32]| {
            (at..=at + 160)
                .map(|t| (signal[t] - signal[t - 1]).abs())
                .fold(0.0, f32::max)
        };
        let fade = largest_step(&out);
        let beams = largest_step(&fixed[1]).max(largest_step(&fixed[3]));
        assert!(fade <= 1.1 * beams, "fade {fade}, beams {beams}");
        assert_eq!(
            bits(&out[SETTLED + 160 - LAG..at]),
            bits(&fixed[1][SETTLED + 160 - LAG..at])
        );
        assert_eq!(bits(&out[at + 160..]), bits(&fixed[3][at + 160..]));
    }

    #[test]
    fn silence_and_independent_noise_leave_the_first_beam() {
        let len = 8192;
        let zeros = vec![vec![0.0; len]; 4];
        let whites: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 771 + m)).collect();
        let lows: Vec<Vec<f32>> = (0..4).map(|m| low_passed(len, 0.1, 781 + m)).collect();
        for (name, mics) in [("silence", zeros), ("white", whites), ("low-passed", lows)] {
            let (_, trace) = select(&mics, 256);
            assert!(trace.iter().all(|&(_, s)| s == BROADSIDE), "{name}");
        }
    }

    #[test]
    fn a_weaker_second_source_does_not_move_the_selection() {
        for (strong, weak, beam) in [(60.0, 120.0, 1), (150.0, 30.0, 4), (90.0, 30.0, 2)] {
            let len = 8192;
            let a = plane_wave(&test_array(), strong * DEGREE, (0.0, 0.5), len, 0.1, 791);
            let b = plane_wave(&test_array(), weak * DEGREE, (0.0, 0.5), len, 0.025, 801);
            let both: Vec<Vec<f32>> = a.mics.iter().zip(&b.mics).map(|(x, y)| sum(x, y)).collect();
            let (_, trace) = select(&with_noise(&both, 0.01, 811), 128);
            for &(fed, selected) in &trace {
                let allowed = selected == beam || fed < SETTLED && selected == BROADSIDE;
                assert!(allowed, "{strong} over {weak}: beam {selected} at {fed}");
            }
        }
    }

    /// A reading of `angle`, if any, whose span ends at `end`.
    fn reading(angle: Option<f32>, end: u64) -> Message<Reading> {
        Message {
            stream: STREAM,
            span: Span::new(end.saturating_sub(1024), end).unwrap(),
            body: Reading { angle, peak: 0.5 },
        }
    }

    #[test]
    fn hold_readings_in_a_row_move_the_output_and_others_restart_the_count() {
        let angles = selection_angles();
        let mut selector = Selector::new(&angles, HOLD).unwrap();
        let mut end = 0;
        let mut vote = |degrees: f32| {
            end += 1;
            selector
                .vote(&reading(Some(degrees * DEGREE), end), &mut |_| {})
                .unwrap();
            selector.selected()
        };
        // Three for 30, one for 90 (the current beam), three for 30.
        for angle in [30.0, 30.0, 30.0, 90.0, 30.0, 30.0, 30.0] {
            assert_eq!(vote(angle), BROADSIDE);
        }
        // One for 150, a third beam, then three for 30.
        for angle in [150.0, 30.0, 30.0, 30.0] {
            assert_eq!(vote(angle), BROADSIDE);
        }
        // 80 is nearest 90; 72 is nearest 60 but within the quarter; then
        // four for 30.
        for angle in [80.0, 72.0, 72.0, 72.0, 72.0, 30.0, 30.0, 30.0] {
            assert_eq!(vote(angle), BROADSIDE);
        }
        assert_eq!(vote(30.0), 0);
        // After the move the count starts afresh.
        for angle in [150.0, 150.0, 150.0] {
            assert_eq!(vote(angle), 0);
        }
        assert_eq!(vote(150.0), 4);
    }

    #[test]
    fn a_move_is_said_once_stamped_with_the_reading_that_completed_it() {
        let mut selector = Selector::new(&selection_angles(), HOLD).unwrap();
        assert_eq!(selector.timing(), Timing { lag: 0, context: 0 });
        let mut said = Vec::new();
        let mut end = 1024;
        for angle in [Some(30.0 * DEGREE), None, Some(30.0 * DEGREE), None] {
            selector
                .vote(&reading(angle, end), &mut |m| said.push(m))
                .unwrap();
            end += 256;
        }
        assert!(said.is_empty(), "{said:?}");
        let last = reading(Some(31.0 * DEGREE), 3000);
        selector
            .vote(&reading(Some(30.0 * DEGREE), 2000), &mut |m| said.push(m))
            .unwrap();
        assert!(said.is_empty(), "{said:?}");
        selector.vote(&last, &mut |m| said.push(m)).unwrap();
        assert_eq!(
            said,
            vec![Message {
                stream: STREAM,
                span: last.span,
                body: Selection {
                    beam: 0,
                    previous: BROADSIDE
                },
            }]
        );
    }

    #[test]
    fn a_reading_out_of_order_is_refused_and_changes_nothing() {
        let mut selector = Selector::new(&selection_angles(), HOLD).unwrap();
        let mut said = Vec::new();
        for end in [1100, 1200, 1300] {
            selector
                .vote(&reading(Some(30.0 * DEGREE), end), &mut |m| said.push(m))
                .unwrap();
        }
        for got_end in [1300, 1250] {
            assert_eq!(
                selector.vote(&reading(Some(30.0 * DEGREE), got_end), &mut |m| said
                    .push(m)),
                Err(BeamError::ReadingOutOfOrder {
                    last_end: 1300,
                    got_end
                })
            );
            assert_eq!(selector.selected(), BROADSIDE);
        }
        // Neither refused reading counted, nor restarted the count.
        selector
            .vote(&reading(Some(30.0 * DEGREE), 1301), &mut |m| said.push(m))
            .unwrap();
        assert_eq!(said.len(), 1);
        assert_eq!(selector.selected(), 0);
    }

    #[test]
    fn a_reading_angle_out_of_range_is_refused_and_changes_nothing() {
        let mut selector = Selector::new(&selection_angles(), HOLD).unwrap();
        let mut said = Vec::new();
        for end in [1100, 1200, 1300] {
            selector
                .vote(&reading(Some(30.0 * DEGREE), end), &mut |m| said.push(m))
                .unwrap();
        }
        // Out of order is refused first.
        assert_eq!(
            selector.vote(&reading(Some(f32::NAN), 1300), &mut |m| said.push(m)),
            Err(BeamError::ReadingOutOfOrder {
                last_end: 1300,
                got_end: 1300
            })
        );
        for angle in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.01,
            std::f32::consts::PI + 0.01,
        ] {
            assert_eq!(
                selector.vote(&reading(Some(angle), 1400), &mut |m| said.push(m)),
                Err(BeamError::ReadingAngleOutOfRange)
            );
            assert_eq!(selector.selected(), BROADSIDE);
        }
        // No refused reading counted, restarted the count or moved the last
        // end: a reading ending at 1301 is the fourth in a row.
        selector
            .vote(&reading(Some(30.0 * DEGREE), 1301), &mut |m| said.push(m))
            .unwrap();
        assert_eq!(said.len(), 1);
        assert_eq!(selector.selected(), 0);
    }

    #[test]
    fn lost_restarts_the_count_and_keeps_the_selection() {
        let mut selector = Selector::new(&selection_angles(), HOLD).unwrap();
        let vote = |selector: &mut Selector, degrees: f32, end: u64| {
            selector
                .vote(&reading(Some(degrees * DEGREE), end), &mut |_| {})
                .unwrap();
            selector.selected()
        };
        for end in 1..=4 {
            vote(&mut selector, 30.0, end);
        }
        assert_eq!(selector.selected(), 0);
        for end in 5..=7 {
            assert_eq!(vote(&mut selector, 150.0, end), 0);
        }
        selector.lost();
        assert_eq!(selector.selected(), 0);
        // The next reading may end anywhere; the count starts afresh.
        for end in 1..=3 {
            assert_eq!(vote(&mut selector, 150.0, end), 0);
        }
        assert_eq!(vote(&mut selector, 150.0, 4), 4);
    }

    // Two assertions of the selection as one stage are not kept. A bad
    // direction configuration is refused by `Direction::new`, held by
    // `doa`'s `a_bad_configuration_is_refused`. A fade longer than
    // `hold * hop` is no longer refused at construction, since no value
    // knows both; a move during a fade is refused instead, held by
    // `a_move_during_a_fade_or_to_no_beam_is_refused_and_changes_nothing`.
    #[test]
    fn a_bad_selection_is_refused() {
        let angles = selection_angles();
        let selector = |angles: &[f32], hold| Selector::new(angles, hold).err();
        assert_eq!(selector(&[], HOLD), Some(BeamError::NoBeams));
        assert_eq!(
            selector(&[0.5, f32::NAN], HOLD),
            Some(BeamError::AngleOutOfRange { index: 1 })
        );
        assert_eq!(selector(&angles, 0), Some(BeamError::HoldOutOfRange));
        let output = |angles: &[f32], fade| SelectedBeam::new(test_array(), angles, fade).err();
        assert_eq!(output(&[], FADE), Some(BeamError::NoBeams));
        assert_eq!(
            output(&[0.5, f32::NAN], FADE),
            Some(BeamError::AngleOutOfRange { index: 1 })
        );
        assert_eq!(
            output(&angles, 0),
            Some(BeamError::FadeOutOfRange { fade: 0 })
        );
        assert_eq!(output(&angles, 1024), None);
    }

    #[test]
    fn any_cut_into_spans_and_pieces_gives_the_same_selected_output() {
        let mics = jumping_source();
        let (whole, whole_trace) = select(&mics, mics[0].len());
        for (block, most) in [(1, u64::MAX), (7, u64::MAX), (160, u64::MAX), (333, 5)] {
            let (out, trace) = select_in(&mics, block, most);
            assert_eq!(
                bits(&out),
                bits(&whole),
                "blocks of {block}, pieces of {most}"
            );
            assert_eq!(trace.last(), whole_trace.last(), "blocks of {block}");
        }
    }

    // A block whose microphone channels differ in length is no longer a case,
    // as for the fixed beams. An output of another length is kept, as an
    // output without room.
    #[test]
    fn a_bad_block_is_refused_and_changes_no_selection() {
        let wave = plane_wave(&test_array(), 30.0 * DEGREE, (0.0, 0.5), 4096, 0.1, 821);
        let mics = with_noise(&wave.mics, 0.01, 831);
        let (want, want_trace) = select(&mics, 1000);
        let mut glue = Glue::new();
        let mut got = vec![0.0; 4096 - LAG];
        let all = views(&mics);
        let source = Planar::new(STREAM, 0, &all).unwrap();
        let feed = |glue: &mut Glue, got: &mut [f32], start: u64, end: u64| {
            let mut channel = [got];
            let mut sink = PlanarMut::new(0, &mut channel).unwrap();
            glue.feed(&source, Span::new(start, end).unwrap(), &mut sink);
        };
        feed(&mut glue, &mut got, 0, 1000);

        let short: Vec<&[f32]> = all.iter().map(|c| &c[..1500]).collect();
        let mut nan = mics.clone();
        nan[2][1050] = f32::NAN;
        let nan_views = views(&nan);
        let asked = Span::new(1000 - LAG as u64, 2000 - LAG as u64).unwrap();
        // The microphones, the span, the output's room and the error.
        type Case<'a> = (Vec<&'a [f32]>, (u64, u64), usize, BeamError);
        let cases: Vec<Case> = vec![
            (
                all[..3].to_vec(),
                (1000, 2000),
                1000,
                BeamError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                all.clone(),
                (1001, 2000),
                1000,
                BeamError::Span(SpanError::NotContinuous {
                    expected: 1000,
                    got: 1001,
                }),
            ),
            (
                short,
                (1000, 2000),
                1000,
                BeamError::Span(SpanError::NotHeld {
                    asked: Span::new(1000, 2000).unwrap(),
                    held: Span::new(0, 1500).unwrap(),
                }),
            ),
            (
                all.clone(),
                (1000, 2000),
                999,
                BeamError::Span(SpanError::NoRoom {
                    asked,
                    room: Span::new(asked.start(), asked.end() - 1).unwrap(),
                }),
            ),
            (nan_views, (1000, 2000), 1000, BeamError::NonFinite),
        ];
        for (inputs, (from, to), room, error) in cases {
            let source = Planar::new(STREAM, 0, &inputs).unwrap();
            let mut out = vec![7.0f32; room];
            let mut channel = [out.as_mut_slice()];
            let mut sink = PlanarMut::new(asked.start(), &mut channel).unwrap();
            assert_eq!(
                glue.output
                    .process(&source, Span::new(from, to).unwrap(), &mut sink),
                Err(error)
            );
            assert!(out.iter().all(|&y| y == 7.0), "{error:?}: output touched");
        }
        let (mut left, mut right) = ([7.0f32; 1], [7.0f32; 1]);
        let mut wide = [&mut left[..], &mut right[..]];
        assert_eq!(
            glue.output.process(
                &source,
                Span::new(1000, 2000).unwrap(),
                &mut PlanarMut::new(0, &mut wide).unwrap()
            ),
            Err(BeamError::OutputCount {
                expected: 1,
                got: 2
            })
        );
        for start in (1000..4096).step_by(1000) {
            let end = (start + 1000).min(4096);
            feed(&mut glue, &mut got, start, end);
        }
        assert_eq!(bits(&got), bits(&want));
        assert_eq!(
            Some(glue.output.selected()),
            want_trace.last().map(|&(_, s)| s)
        );
        assert_eq!(glue.output.selected(), 0);
    }

    /// Consumes `[from, to)` of `mics`, a stream from frame 0, into `output`,
    /// written through pieces of at most 3 frames into `out` from frame 0.
    fn output_over(
        output: &mut SelectedBeam,
        mics: &[Vec<f32>],
        (from, to): (u64, u64),
        out: &mut [f32],
    ) {
        let views = views(mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let mut channel = [out];
        let mut sink = Pieces::new(PlanarMut::new(0, &mut channel).unwrap(), 3);
        output
            .process(&source, Span::new(from, to).unwrap(), &mut sink)
            .unwrap();
    }

    #[test]
    fn a_move_fades_from_the_next_frame_written() {
        let angles = selection_angles();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(2000, 0.1, 841 + m)).collect();
        let fixed = beam_outputs(&angles, &mics);
        let mut output = SelectedBeam::new(test_array(), &angles, FADE).unwrap();
        let mut out = vec![0.0f32; 2000];
        output_over(&mut output, &mics, (0, 1000), &mut out);
        output.select(0).unwrap();
        assert_eq!(output.selected(), 0);
        output_over(&mut output, &mics, (1000, 2000), &mut out);
        let at = 1000 - LAG;
        assert_eq!(bits(&out[..at]), bits(&fixed[BROADSIDE][..at]));
        for k in 0..FADE {
            let w = k as f32 / FADE as f32;
            let want = fixed[BROADSIDE][at + k] * (1.0 - w) + fixed[0][at + k] * w;
            assert_eq!(out[at + k].to_bits(), want.to_bits(), "{k} into the fade");
        }
        assert_eq!(
            bits(&out[at + FADE..2000 - LAG]),
            bits(&fixed[0][at + FADE..])
        );
    }

    #[test]
    fn a_move_during_a_fade_or_to_no_beam_is_refused_and_changes_nothing() {
        let angles = selection_angles();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(2000, 0.1, 851 + m)).collect();
        let mut output = SelectedBeam::new(test_array(), &angles, FADE).unwrap();
        // Selecting the beam it is on starts no fade.
        output.select(BROADSIDE).unwrap();
        assert_eq!(
            output.select(5),
            Err(BeamError::BeamOutOfRange { beam: 5, beams: 5 })
        );
        let mut want = vec![0.0f32; 2000];
        let mut got = vec![0.0f32; 2000];
        let mut clean = output.clone();
        output_over(&mut clean, &mics, (0, 1000), &mut want);
        output_over(&mut output, &mics, (0, 1000), &mut got);
        clean.select(0).unwrap();
        output.select(0).unwrap();
        output_over(&mut clean, &mics, (1000, 1100), &mut want);
        output_over(&mut output, &mics, (1000, 1100), &mut got);
        assert_eq!(output.select(4), Err(BeamError::FadeRunning));
        assert_eq!(output.select(0), Err(BeamError::FadeRunning));
        assert_eq!(output.selected(), 0);
        output_over(&mut clean, &mics, (1100, 2000), &mut want);
        output_over(&mut output, &mics, (1100, 2000), &mut got);
        assert_eq!(bits(&got), bits(&want));
        // The fade over, a move is taken.
        output.select(4).unwrap();
        assert_eq!(output.selected(), 4);
    }

    /// Spans of at most `most` frames from the first of `points` to the
    /// last, one starting at each point.
    fn spans_through(points: &[u64], most: u64) -> Vec<Span> {
        let mut spans = Vec::new();
        for pair in points.windows(2) {
            let mut at = pair[0];
            while at < pair[1] {
                let end = (at + most).min(pair[1]);
                spans.push(Span::new(at, end).unwrap());
                at = end;
            }
        }
        spans
    }

    /// Glue in a plain fixed order per span, the spans cut at `points` into
    /// spans of at most 100 frames: for each span, vote the readings that end
    /// in it, select on a move, then process the span. A selector held 4
    /// readings and readings every 256 frames move the output to beam 0 at
    /// the reading ending at 1792 and to beam 4 at the one ending at 2816.
    /// The beam the output ends on, or the first refusal of a select.
    fn selected_per_span(fade: usize, points: &[u64]) -> Result<usize, BeamError> {
        let angles = selection_angles();
        let mut selector = Selector::new(&angles, HOLD).unwrap();
        let mut output = SelectedBeam::new(test_array(), &angles, fade).unwrap();
        let len = 3000;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 871 + m)).collect();
        let mut out = vec![0.0f32; len];
        let readings: Vec<Message<Reading>> = [30.0f32; 4]
            .iter()
            .chain(&[150.0f32; 4])
            .zip((1024u64..).step_by(256))
            .map(|(&angle, end)| reading(Some(angle * DEGREE), end))
            .collect();
        let mut next = readings.iter().peekable();
        for span in spans_through(points, 100) {
            while let Some(r) = next.next_if(|r| r.span.end() <= span.end()) {
                let mut moved = None;
                selector
                    .vote(r, &mut |m: Message<Selection>| moved = Some(m.body))
                    .unwrap();
                if let Some(selection) = moved {
                    output.select(selection.beam)?;
                }
            }
            output_over(&mut output, &mics, (span.start(), span.end()), &mut out);
        }
        assert_eq!(selector.selected(), 4);
        Ok(output.selected())
    }

    #[test]
    fn per_span_glue_meets_no_running_fade_within_its_bound() {
        // Two moves `HOLD * 256` frames of readings apart. Cut so the first
        // is selected at frame 1791 and the second at 2716, 925 frames
        // written apart, which is `HOLD * 256 - 100 + 1`: the nearest spans
        // of at most 100 frames put them.
        let worst = [0, 1791, 2716, 2816, 3000];
        assert_eq!(selected_per_span(925, &worst), Ok(4));
        assert_eq!(selected_per_span(926, &worst), Err(BeamError::FadeRunning));
    }

    #[test]
    fn lost_continues_the_fade_over_the_waiting_frames_then_ends_it() {
        let angles = selection_angles();
        let len = 1050;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 861 + m)).collect();
        let padded: Vec<Vec<f32>> = mics
            .iter()
            .map(|c| c.iter().copied().chain([0.0; LAG]).collect())
            .collect();
        let mut output = SelectedBeam::new(test_array(), &angles, FADE).unwrap();
        let mut got = vec![7.0f32; len];
        output_over(&mut output, &mics, (0, 1000), &mut got);
        output.select(0).unwrap();
        let mut reference = output.clone();
        output_over(&mut output, &mics, (1000, len as u64), &mut got);
        let mut want = vec![0.0f32; len];
        output_over(
            &mut reference,
            &padded,
            (1000, (len + LAG) as u64),
            &mut want,
        );

        let mut channel = [&mut got[..]];
        let mut sink = Pieces::new(PlanarMut::new(0, &mut channel).unwrap(), 3);
        let waiting = Span::new((len - LAG) as u64, len as u64).unwrap();
        assert_eq!(output.lost(&mut sink), Ok(waiting));
        assert_eq!(bits(&got[981..]), bits(&want[981..]));
        // The fade ended with the gap: a move is taken at once.
        output.clone().select(4).unwrap();
        // The next span anchors afresh, at a lower index, on the new beam
        // alone.
        let mut again = vec![0.0f32; len];
        output_over(&mut output, &mics, (0, len as u64), &mut again);
        let fixed = beam_outputs(&angles, &mics);
        assert_eq!(bits(&again[..len - LAG]), bits(&fixed[0]));
    }

    #[test]
    fn a_selected_beam_refuses_a_bad_output_for_lost() {
        let mut output = SelectedBeam::new(test_array(), &selection_angles(), FADE).unwrap();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(100, 0.1, 871 + m)).collect();
        let mut out = vec![0.0f32; 100];
        output_over(&mut output, &mics, (0, 100), &mut out);
        let (mut left, mut right) = ([0.0f32; 19], [0.0f32; 19]);
        let mut two = [&mut left[..], &mut right[..]];
        assert_eq!(
            output.lost(&mut PlanarMut::new(81, &mut two).unwrap()),
            Err(BeamError::OutputCount {
                expected: 1,
                got: 2
            })
        );
        let mut short = [0.0f32; 18];
        let mut one = [&mut short[..]];
        assert_eq!(
            output.lost(&mut PlanarMut::new(81, &mut one).unwrap()),
            Err(BeamError::Span(SpanError::NoRoom {
                asked: Span::new(81, 100).unwrap(),
                room: Span::new(81, 99).unwrap(),
            }))
        );
        assert_eq!(
            output.timing(),
            Timing {
                lag: 19,
                context: 19
            }
        );
    }
}
