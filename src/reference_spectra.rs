//! The loudspeaker reference's pre-processing for an echo canceller: each
//! block's transform, its history and its per-bin powers, computed once
//! whatever the number of microphones cancelled against it.
//!
//! [`ReferenceSpectra`] is a stage on the stage protocol, [`brenn_stage`]. It
//! reads one channel, the reference, through a [`FrameSource`], cuts it into
//! blocks of [`BLOCK`] frames and, for each block it completes, hands a
//! [`ReferenceBlock`] to a function its caller passes: the block's spectrum
//! and the spectra of the blocks before it, each with its powers, and whether
//! the block is quiet enough that a canceller adapts nothing. It writes no
//! frames and emits no message. The stage's state is the caller's: it
//! creates it with [`ReferenceSpectra::new`], owns it and passes it to every
//! call, and a clone is a snapshot that continues exactly as the original
//! would.
//!
//! # What it computes
//!
//! For block `k`, counted from the first block after construction or after
//! [`ReferenceSpectra::lost`], with `r` its `BLOCK` reference frames:
//!
//! ```text
//! held  = sum r^2 < BLOCK * 1e-10
//! R(k)  = FFT [previous block's r ; r]        zeros before the first
//! S(k)  = |R(k)|^2                            per bin
//! ```
//!
//! `R(k)` is the `2 BLOCK`-point discrete Fourier transform, unnormalised,
//! bins `0..=BLOCK`. It is the transform a partitioned-block filter reads:
//! the block and the one before it, so that a filter partition of `BLOCK`
//! taps applied to it gives the block's output by overlap-save. It is *not*
//! [`crate::spectrum`]'s block transform, which is of `[BLOCK zeros ; r]`,
//! and so it is not a [`crate::spectrum::Spectra`]: a reader that wants the
//! reference in that form runs [`crate::spectrum::BlockTransform`] on the
//! reference's frames. `S(k)` is each bin's squared magnitude, `re^2 + im^2`
//! in `f32`, the computation [`bin_powers`] makes. The stage keeps the last
//! `history` spectra and their powers; a spectrum of a block that has not
//! been consumed since the start or the last `lost` is all zeros, and so are
//! its powers. `held` is the hold a canceller applies: a block whose own
//! reference is that quiet adapts nothing. [`ReferenceBlock::mean_square`]
//! is `sum r^2 / BLOCK`, the figure the hold was decided from.
//!
//! **The views are plain data.** [`ReferenceBlock`] and [`ReferenceTail`]
//! each have a public constructor from parts their caller holds, so that
//! the spectra can come from somewhere other than this stage: the other side
//! of a transport, a replay, a test that chose them. A constructor checks
//! lengths, the span's length, that every value is finite and that no power
//! is below zero. It does not check, and its producer holds: that each power
//! is its spectrum's squared magnitude ([`bin_powers`] computes them as this
//! stage does, to the bit), that the spectra are this module's transform of
//! consecutive blocks of one stream, and that `held` is the hold the
//! producer means. `held` is taken, not derived from `mean_square`, so a
//! producer that knows by other means that nothing is playing can say so.
//!
//! # Clocks
//!
//! One stream, so one clock: every span handed to
//! [`ReferenceSpectra::process`] is indices of the reference's clock in one
//! epoch, and a block is a span of it whose spectrum describes those frames
//! and the block before them. The stage reads no rate and compares no stream
//! key; [`BLOCK`] and the history are counts of frames and blocks. Each view
//! is stamped with the reference's stream and the block's span, on the
//! reference's clock. A canceller reads microphone frame `n` against
//! reference frame `n`, so the reference and the microphones it is set
//! against share a clock and an epoch; that is the glue's to hold, and
//! nothing here checks it. A view built from parts is on whatever clock its
//! builder states, and nothing checks it either. A break, a loss or a new
//! epoch is told through [`ReferenceSpectra::lost`].
//!
//! **The block and the lag.** Blocks sit on a grid anchored at the first
//! span consumed after construction or `lost`; each next block starts where
//! the last ended. A block is handed during the call that consumes its last
//! frame, so the stage lags its input by up to `BLOCK - 1` frames; its
//! context is `BLOCK` frames, since a block's spectrum reads the block
//! before it. What it hands depends on the frames consumed, in order, and
//! not on how calls cut them.
//!
//! # The discontinuity and the tail
//!
//! [`ReferenceSpectra::lost`] states frames the stage will not be given: a
//! loss, a break or a new epoch. Where frames wait in a block still filling,
//! it first hands a [`ReferenceTail`] to its caller's function: the spectrum
//! of `[previous block ; the waiting frames, then zeros]` and the history
//! behind it, stamped with the waiting frames' span. That is a departure
//! from convention 10 of `brenn_stage`, under which a producer hands nothing
//! for frames its discontinuity operation flushes: a canceller downstream
//! holds the microphones' frames of that partial block, and with the tail it
//! cancels and writes them with its filter as it stands, where otherwise it
//! would lose them or write them with their echo in. The tail is not a
//! block's transform, carries no hold and no powers, and is handed through
//! its own function, not the blocks function. Then the history, the previous
//! block and the waiting frames are cleared and the grid is un-anchored.
//!
//! # Memory and cost
//!
//! With `H` the history, in bytes: spectra `8 * 257 * H`, powers
//! `4 * 257 * H`, the transform's twiddles and working space `6 * 1024`,
//! and the frames `4 * 512`. Everything is allocated at construction: no
//! call allocates. Per block, one transform of 512 points and 257 squared
//! magnitudes, whatever the number of cancellers that read it.
//!
//! # Saved state
//!
//! [`ReferenceSpectra::save`] writes the stage to bytes by the rules of
//! `brenn_stage::saved`, and [`ReferenceSpectra::restore`] reads them into a
//! stage of the same history, which then hands what the saved one would
//! have, to the bit. The powers are not saved: they are recomputed from the
//! spectra on restore, as on [`ReferenceSpectra::set`], so a restored or a
//! chosen state cannot hold powers that disagree with its spectra.

use crate::fft::Fft;
use crate::spectrum::{Complex, put_complex};
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{F32s, Put, Refused, Take};
use brenn_stage::{Cursor, FrameSource, Span, SpanError, StreamKey, Timing, check_held};
use std::fmt;

/// [`ReferenceSpectra`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"ref1");

/// The block the reference is cut into, in frames of the reference's clock.
pub const BLOCK: usize = 256;

/// The transform's length.
const M: usize = 2 * BLOCK;
/// The bins kept of a transform of real samples.
const BINS: usize = BLOCK + 1;
/// A block whose reference's mean square is under this is held.
const HOLD: f32 = 1e-10;
/// The longest history.
pub(crate) const MAX_HISTORY: usize = 64;

/// Why [`ReferenceSpectra`], a view's constructor or [`ReferenceSpectra::set`]
/// refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceError {
    /// A history, given or read from a length of spectra, is not within
    /// `1..=64` spectra.
    HistoryOutOfRange { history: usize },
    /// The reference has other than one channel.
    ReferenceChannels { got: usize },
    /// A span does not continue, or the source does not hold it: indices of
    /// the reference's clock.
    Span(SpanError),
    /// A sample or a value is NaN or infinite.
    NonFinite,
    /// A block's span is not [`BLOCK`] frames.
    BlockSpan { got: u64 },
    /// A tail's span holds no frame, or [`BLOCK`] frames or more.
    TailSpan { got: u64 },
    /// Spectra whose length is not a whole number of spectra of
    /// `BLOCK + 1` values.
    SpectraLength { got: usize },
    /// A slice is not of the length its other arguments or the stage fix.
    Length { expected: usize, got: usize },
    /// A power or a mean square is below zero.
    Negative,
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReferenceError::HistoryOutOfRange { history } => write!(
                f,
                "a history of {history} spectra is not within 1 to {MAX_HISTORY}"
            ),
            ReferenceError::ReferenceChannels { got } => {
                write!(f, "a reference of {got} channels where there is one")
            }
            ReferenceError::Span(error) => error.fmt(f),
            ReferenceError::NonFinite => write!(f, "a sample or a value is not finite"),
            ReferenceError::BlockSpan { got } => {
                write!(f, "a block of {got} frames where there are {BLOCK}")
            }
            ReferenceError::TailSpan { got } => {
                write!(f, "a tail of {got} frames is not within 1 to {}", BLOCK - 1)
            }
            ReferenceError::SpectraLength { got } => write!(
                f,
                "{got} spectral values are not a whole number of spectra of {BINS}"
            ),
            ReferenceError::Length { expected, got } => {
                write!(f, "{got} values where there are {expected}")
            }
            ReferenceError::Negative => write!(f, "a power or a mean square is below zero"),
        }
    }
}

impl std::error::Error for ReferenceError {}

impl From<SpanError> for ReferenceError {
    fn from(error: SpanError) -> ReferenceError {
        ReferenceError::Span(error)
    }
}

/// Writes each value's squared magnitude, `re^2 + im^2` in `f32`, into
/// `powers`: the computation [`ReferenceSpectra`] makes of each spectrum, so
/// powers written here from a stage's spectra are its own, to the bit.
///
/// # Panics
///
/// Where the two slices differ in length, as `copy_from_slice` does.
pub fn bin_powers(spectrum: &[Complex], powers: &mut [f32]) {
    assert_eq!(
        spectrum.len(),
        powers.len(),
        "powers of a spectrum to its length"
    );
    for (power, value) in powers.iter_mut().zip(spectrum) {
        *power = value.norm_sqr();
    }
}

/// The history of spectra a view lends: `history` spectra of `BINS` values,
/// spectrum `p` back at slot `(head + p) % history`.
#[derive(Clone, Copy, Debug)]
struct Ring<'a, T> {
    values: &'a [T],
    head: usize,
    history: usize,
}

impl<'a, T> Ring<'a, T> {
    fn get(&self, p: usize) -> &'a [T] {
        assert!(
            p < self.history,
            "spectrum {p} back of a history of {}",
            self.history
        );
        let at = (self.head + p) % self.history * BINS;
        &self.values[at..at + BINS]
    }
}

/// The history a length of spectra holds, refused as a constructor refuses.
fn history_of(len: usize) -> Result<usize, ReferenceError> {
    if len == 0 || !len.is_multiple_of(BINS) {
        return Err(ReferenceError::SpectraLength { got: len });
    }
    let history = len / BINS;
    if history > MAX_HISTORY {
        return Err(ReferenceError::HistoryOutOfRange { history });
    }
    Ok(history)
}

/// The reference's spectra for one block, what [`ReferenceSpectra::process`]
/// hands for each block it completes or what a caller builds with
/// [`ReferenceBlock::new`]. Lent for the length of one call: a taker keeps
/// only what it copies. The [module documentation](self) says what each
/// quantity is.
///
/// **Clocks.** Everything describes the block of [`ReferenceBlock::span`],
/// frames of the reference's clock in one epoch, and the blocks before it on
/// that clock, stamped with the reference's stream; it names no epoch.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceBlock<'a> {
    stream: StreamKey,
    span: Span,
    held: bool,
    mean_square: f32,
    spectra: Ring<'a, Complex>,
    powers: Ring<'a, f32>,
}

impl<'a> ReferenceBlock<'a> {
    /// A view of a block from parts its caller holds: `spectra`,
    /// `history * (BLOCK + 1)` values newest first, `R(k)` first, then
    /// `R(k - 1)` and so on, the layout [`ReferenceSpectra::set`] takes;
    /// `powers`, as many reals in the same order. The history is read from
    /// the length.
    ///
    /// Refuses, in this order: a span of other than [`BLOCK`] frames
    /// ([`ReferenceError::BlockSpan`]), spectra of no values or of a length
    /// not a multiple of `BLOCK + 1` ([`ReferenceError::SpectraLength`]), a
    /// history above 64 ([`ReferenceError::HistoryOutOfRange`]), powers of
    /// another length than the spectra ([`ReferenceError::Length`]), a value
    /// or `mean_square` not finite ([`ReferenceError::NonFinite`]), and a
    /// power or `mean_square` below zero ([`ReferenceError::Negative`]).
    ///
    /// `span` is the block's frames on the reference's clock as `stream`
    /// counts them; the producer holds that the spectra are of that block
    /// and the blocks before it, as the [module documentation](self) states.
    pub fn new(
        stream: StreamKey,
        span: Span,
        held: bool,
        mean_square: f32,
        spectra: &'a [Complex],
        powers: &'a [f32],
    ) -> Result<ReferenceBlock<'a>, ReferenceError> {
        if span.len() != BLOCK as u64 {
            return Err(ReferenceError::BlockSpan { got: span.len() });
        }
        let history = history_of(spectra.len())?;
        if powers.len() != spectra.len() {
            return Err(ReferenceError::Length {
                expected: spectra.len(),
                got: powers.len(),
            });
        }
        if !(mean_square.is_finite()
            && spectra.iter().all(|v| v.is_finite())
            && powers.iter().all(|p| p.is_finite()))
        {
            return Err(ReferenceError::NonFinite);
        }
        if mean_square < 0.0 || powers.iter().any(|p| *p < 0.0) {
            return Err(ReferenceError::Negative);
        }
        Ok(ReferenceBlock {
            stream,
            span,
            held,
            mean_square,
            spectra: Ring {
                values: spectra,
                head: 0,
                history,
            },
            powers: Ring {
                values: powers,
                head: 0,
                history,
            },
        })
    }

    /// The reference's stream.
    pub fn stream(&self) -> StreamKey {
        self.stream
    }

    /// The block's frames, [`BLOCK`] of them: indices of the reference's
    /// clock in one epoch.
    pub fn span(&self) -> Span {
        self.span
    }

    /// The spectra the view holds, the block's and those before it.
    pub fn history(&self) -> usize {
        self.spectra.history
    }

    /// `R(k - p)`, `BLOCK + 1` values: the spectrum of the block `p` blocks
    /// before this one, `p = 0` this block's. All zeros where no such block
    /// was consumed since the start or a discontinuity. Panics on a `p` not
    /// below [`ReferenceBlock::history`], as a slice index does.
    pub fn spectrum(&self, p: usize) -> &'a [Complex] {
        self.spectra.get(p)
    }

    /// `S(k - p)`, `BLOCK + 1` values: the squared magnitude of each value
    /// of [`ReferenceBlock::spectrum`]`(p)`. Panics as it does.
    pub fn power(&self, p: usize) -> &'a [f32] {
        self.powers.get(p)
    }

    /// Whether the block is held: its own reference too quiet for a
    /// canceller to adapt on it.
    pub fn held(&self) -> bool {
        self.held
    }

    /// The block's reference's mean square, the figure the hold was decided
    /// from.
    pub fn mean_square(&self) -> f32 {
        self.mean_square
    }
}

/// The reference's spectra for the frames of a partial block,
/// what [`ReferenceSpectra::lost`] hands where frames waited, or what a
/// caller builds with [`ReferenceTail::new`]. Lent for the length of one
/// call. [`ReferenceTail::spectrum`]`(0)` is the transform of
/// `[previous block ; the waiting frames, then zeros]`; the rest are the
/// blocks before, as a [`ReferenceBlock`]'s are. It carries no hold and no
/// powers: a canceller finishing a partial block adapts nothing.
///
/// **Clocks.** [`ReferenceTail::span`] is the waiting frames, fewer than
/// [`BLOCK`], on the reference's clock in one epoch, starting on the grid of
/// the blocks before it; stamped with the reference's stream.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceTail<'a> {
    stream: StreamKey,
    span: Span,
    spectra: Ring<'a, Complex>,
}

impl<'a> ReferenceTail<'a> {
    /// A view of a tail from parts its caller holds: `spectra` as
    /// [`ReferenceBlock::new`] takes them, newest first. Refuses, in this
    /// order: a span of no frames or of [`BLOCK`] or more
    /// ([`ReferenceError::TailSpan`]), then the spectra as
    /// [`ReferenceBlock::new`] refuses them.
    pub fn new(
        stream: StreamKey,
        span: Span,
        spectra: &'a [Complex],
    ) -> Result<ReferenceTail<'a>, ReferenceError> {
        if span.is_empty() || span.len() >= BLOCK as u64 {
            return Err(ReferenceError::TailSpan { got: span.len() });
        }
        let history = history_of(spectra.len())?;
        if !spectra.iter().all(|v| v.is_finite()) {
            return Err(ReferenceError::NonFinite);
        }
        Ok(ReferenceTail {
            stream,
            span,
            spectra: Ring {
                values: spectra,
                head: 0,
                history,
            },
        })
    }

    /// The reference's stream.
    pub fn stream(&self) -> StreamKey {
        self.stream
    }

    /// The waiting frames, `1..BLOCK` of them: indices of the reference's
    /// clock in one epoch.
    pub fn span(&self) -> Span {
        self.span
    }

    /// The spectra the view holds.
    pub fn history(&self) -> usize {
        self.spectra.history
    }

    /// As [`ReferenceBlock::spectrum`], with `p = 0` the tail's own.
    pub fn spectrum(&self, p: usize) -> &'a [Complex] {
        self.spectra.get(p)
    }
}

/// The reference's pre-processing as a stage. The
/// [module documentation](self) says what it computes, its clocks, its
/// discontinuity and its saved state.
#[derive(Clone, Debug)]
pub struct ReferenceSpectra {
    history: usize,
    fft: Fft,
    /// The transform's working space, `M` values.
    scratch: Vec<Complex>,
    /// Where the last span consumed ended, and whether one has been since
    /// construction or the last `lost`.
    cursor: Cursor,
    /// The stream last consumed.
    stream: Option<StreamKey>,
    /// The block being filled: slots below `fill` hold its frames.
    line: Vec<f32>,
    fill: usize,
    /// The previous block's frames.
    previous: Vec<f32>,
    /// The ring of `history` spectra, `BINS` each: spectrum `p` back is at
    /// slot `(head + p) % history`.
    spectra: Vec<Complex>,
    /// The powers of `spectra`, slot for slot.
    powers: Vec<f32>,
    head: usize,
}

impl ReferenceSpectra {
    /// A stage keeping `history` spectra, nothing consumed, every spectrum
    /// zero. Refuses a `history` not within `1..=64`.
    pub fn new(history: usize) -> Result<ReferenceSpectra, ReferenceError> {
        if !(1..=MAX_HISTORY).contains(&history) {
            return Err(ReferenceError::HistoryOutOfRange { history });
        }
        Ok(ReferenceSpectra {
            history,
            fft: Fft::new(M),
            scratch: vec![Complex::ZERO; M],
            cursor: Cursor::new(),
            stream: None,
            line: vec![0.0; BLOCK],
            fill: 0,
            previous: vec![0.0; BLOCK],
            spectra: vec![Complex::ZERO; history * BINS],
            powers: vec![0.0; history * BINS],
            head: 0,
        })
    }

    /// The count of spectra kept.
    pub fn history(&self) -> usize {
        self.history
    }

    /// The stage's lag, `BLOCK - 1`, and its context, `BLOCK`: frames of the
    /// reference's clock.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: BLOCK as u64 - 1,
            context: BLOCK as u64,
        }
    }

    /// Consumes `span` of `reference`, one channel, continuing from the last
    /// span consumed, and for each block it completes calls `blocks` once
    /// with the block's [`ReferenceBlock`], stamped with `reference.stream()`
    /// and the block's span, lent for that call. A call over `n` frames hands
    /// at most `n / BLOCK + 1`. It writes no frames and emits no message. A
    /// span of no frames returns at once, having checked and changed
    /// nothing.
    ///
    /// Refuses, in this order and before anything changes or is handed: a
    /// source of other than one channel, a span that does not start where
    /// the last ended (unless it is the first since construction or
    /// [`ReferenceSpectra::lost`]), a source that does not hold the span,
    /// and a sample in the span that is not finite.
    ///
    /// `span` is indices of the reference's clock in one epoch, holding no
    /// break and no lost frame (convention 6 of `brenn_stage`).
    pub fn process(
        &mut self,
        reference: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        blocks: &mut impl FnMut(ReferenceBlock<'_>),
    ) -> Result<(), ReferenceError> {
        if span.is_empty() {
            return Ok(());
        }
        if reference.channels() != 1 {
            return Err(ReferenceError::ReferenceChannels {
                got: reference.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(reference, span)?;
        if !all_finite(reference, 1, span) {
            return Err(ReferenceError::NonFinite);
        }

        // Unanchored, `fill` is zero and the grid starts at the span.
        let stream = reference.stream();
        self.stream = Some(stream);
        let mut at = span.start();
        while at < span.end() {
            let fill = self.fill;
            let take = ((BLOCK - fill) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            copy_from(
                reference,
                0,
                piece,
                &mut self.line[fill..fill + take as usize],
            );
            self.fill += take as usize;
            at += take;
            if self.fill == BLOCK {
                self.fill = 0;
                let energy: f32 = self.line.iter().map(|r| r * r).sum();
                let held = energy < BLOCK as f32 * HOLD;
                self.push();
                let at_head = self.head * BINS;
                bin_powers(
                    &self.spectra[at_head..at_head + BINS],
                    &mut self.powers[at_head..at_head + BINS],
                );
                self.previous.copy_from_slice(&self.line);
                let block =
                    Span::new(at - BLOCK as u64, at).expect("a block ends where it completes");
                blocks(ReferenceBlock {
                    stream,
                    span: block,
                    held,
                    mean_square: energy / BLOCK as f32,
                    spectra: self.ring(),
                    powers: Ring {
                        values: &self.powers,
                        head: self.head,
                        history: self.history,
                    },
                });
            }
        }
        self.cursor.advance(span);
        Ok(())
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index. Where frames wait in a partial block,
    /// calls `tail` once with their [`ReferenceTail`], stamped with the
    /// stream last consumed and the waiting frames' span; where none wait it
    /// calls nothing. Then it clears the history, the previous block and the
    /// waiting frames, and the next span consumed anchors a new grid at
    /// whatever index it starts, earlier ones included. It hands no
    /// [`ReferenceBlock`]: no block's transform is handed for the flushed
    /// frames. Called twice, or before anything is consumed, it calls nothing
    /// and changes nothing further.
    pub fn lost(&mut self, tail: &mut impl FnMut(ReferenceTail<'_>)) {
        let fill = self.fill;
        if fill > 0 {
            let stream = self
                .stream
                .expect("frames wait only once a span was consumed");
            let end = self.cursor.end();
            let span = Span::new(end - fill as u64, end).expect("the waiting frames end the input");
            self.line[fill..].fill(0.0);
            self.push();
            tail(ReferenceTail {
                stream,
                span,
                spectra: self.ring(),
            });
        }
        self.fill = 0;
        self.cursor.lost();
        self.line.fill(0.0);
        self.previous.fill(0.0);
        self.spectra.fill(Complex::ZERO);
        self.powers.fill(0.0);
        self.head = 0;
    }

    /// Sets the previous block's frames, `BLOCK` of them, and the history,
    /// `history * (BLOCK + 1)` values newest first, and recomputes their
    /// powers. The cursor and the waiting frames are kept. Refuses frames or
    /// spectra of another length ([`ReferenceError::Length`]) and a value not
    /// finite ([`ReferenceError::NonFinite`]), before anything changes.
    ///
    /// The frames and spectra are taken as of the reference's clock before
    /// the block being filled; nothing checks it.
    pub fn set(&mut self, previous: &[f32], spectra: &[Complex]) -> Result<(), ReferenceError> {
        if previous.len() != BLOCK {
            return Err(ReferenceError::Length {
                expected: BLOCK,
                got: previous.len(),
            });
        }
        if spectra.len() != self.spectra.len() {
            return Err(ReferenceError::Length {
                expected: self.spectra.len(),
                got: spectra.len(),
            });
        }
        if !(previous.iter().all(|x| x.is_finite()) && spectra.iter().all(|v| v.is_finite())) {
            return Err(ReferenceError::NonFinite);
        }
        self.previous.copy_from_slice(previous);
        self.spectra.copy_from_slice(spectra);
        self.head = 0;
        bin_powers(&self.spectra, &mut self.powers);
        Ok(())
    }

    /// The previous block's frames, `BLOCK` of them, all zeros before the
    /// first block and after a discontinuity.
    pub fn previous(&self) -> &[f32] {
        &self.previous
    }

    /// The spectrum `p` blocks before the newest, as
    /// [`ReferenceBlock::spectrum`] reads it. Panics on a `p` not below the
    /// history.
    pub fn spectrum(&self, p: usize) -> &[Complex] {
        self.ring().get(p)
    }

    /// The powers of [`ReferenceSpectra::spectrum`]`(p)`. Panics as it does.
    pub fn power(&self, p: usize) -> &[f32] {
        Ring {
            values: &self.powers,
            head: self.head,
            history: self.history,
        }
        .get(p)
    }

    /// The frames of the block being filled, fewer than `BLOCK`: indices of
    /// the reference's clock, ending where the last span consumed ended.
    pub fn waiting(&self) -> &[f32] {
        &self.line[..self.fill]
    }

    /// Where the last span consumed ended, on the reference's clock, and
    /// whether one has been since construction or the last `lost`.
    pub(crate) fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Saves the stage, as `brenn_stage::saved` states: its mark, `ref1`;
    /// the history, for the check; the cursor; the stream last consumed, as
    /// an option; the fill and the frames below it; the previous block; then
    /// the spectra, oldest first. The powers, the transform's tables and its
    /// working space are not saved. Allocates nothing where `put`'s vector
    /// has room.
    ///
    /// The cursor's end is an index of the reference's clock in the epoch it
    /// was counting in; the bytes name no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(MARK);
        put.usize(self.history);
        self.cursor.save(put);
        put.option(self.stream, |put, stream| put.stream(stream));
        put.usize(self.fill);
        put.f32s(&self.line[..self.fill]);
        put.f32s(&self.previous);
        for p in (0..self.history).rev() {
            put_complex(put, self.spectrum(p));
        }
    }

    /// Restores a stage [`ReferenceSpectra::save`] saved into this one, of
    /// the same history, which then hands what the saved one would have, to
    /// the bit, and saves to the same bytes. Refuses, changing nothing:
    /// another mark ([`Refused::Mark`]), bytes that end early
    /// ([`Refused::Short`]), and as [`Refused::Value`] another history
    /// (`"reference history"`), a fill of a block or more
    /// (`"reference fill"`), frames waiting with no stream or no anchor
    /// (`"reference fill"`), more frames waiting than the cursor's end, which
    /// would start them below index zero (`"reference fill"`), and a frame or
    /// a spectral value not finite
    /// (`"reference values"`). Allocates nothing.
    ///
    /// The reference handed next continues the saved stream in the saved
    /// epoch from where the saved stage stood, or
    /// [`ReferenceSpectra::lost`] is called first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let saved = read(self.history, &mut ahead)?;
        *take = ahead;
        self.cursor = saved.cursor;
        self.stream = saved.stream;
        self.fill = saved.fill;
        saved.line.copy_to(&mut self.line[..saved.fill]);
        self.line[saved.fill..].fill(0.0);
        saved.previous.copy_to(&mut self.previous);
        // Saved oldest first; the ring holds the newest at slot 0.
        let mut parts = saved.spectra.iter();
        for slot in self.spectra.as_chunks_mut::<BINS>().0.iter_mut().rev() {
            for value in slot {
                let re = parts.next().expect("a real part for each value");
                let im = parts.next().expect("an imaginary part for each value");
                *value = Complex::new(re, im);
            }
        }
        self.head = 0;
        bin_powers(&self.spectra, &mut self.powers);
        Ok(())
    }

    /// Reads past a stage [`ReferenceSpectra::save`] saved, refusing what
    /// [`ReferenceSpectra::restore`] refuses and changing nothing; returns
    /// the saved cursor and the count of frames waiting.
    pub(crate) fn check(&self, take: &mut Take<'_>) -> Result<(Cursor, usize), Refused> {
        let saved = read(self.history, take)?;
        Ok((saved.cursor, saved.fill))
    }

    /// The ring of spectra as a view lends it.
    fn ring(&self) -> Ring<'_, Complex> {
        Ring {
            values: &self.spectra,
            head: self.head,
            history: self.history,
        }
    }

    /// Transforms `[previous ; line]` into the ring as the newest spectrum,
    /// over the oldest.
    fn push(&mut self) {
        let (previous, current) = self.scratch.split_at_mut(BLOCK);
        for (value, r) in previous.iter_mut().zip(&self.previous) {
            *value = Complex::new(*r, 0.0);
        }
        for (value, r) in current.iter_mut().zip(&self.line) {
            *value = Complex::new(*r, 0.0);
        }
        self.fft.forward(&mut self.scratch);
        self.head = (self.head + self.history - 1) % self.history;
        let at = self.head * BINS;
        self.spectra[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
    }
}

/// A saved [`ReferenceSpectra`], read and checked, not yet copied.
struct Saved<'a> {
    cursor: Cursor,
    stream: Option<StreamKey>,
    fill: usize,
    line: F32s<'a>,
    previous: F32s<'a>,
    spectra: F32s<'a>,
}

/// Reads a stage of `history` that [`ReferenceSpectra::save`] saved.
fn read<'a>(history: usize, take: &mut Take<'a>) -> Result<Saved<'a>, Refused> {
    take.mark(MARK)?;
    if take.usize("reference history")? != history {
        return Err(Refused::Value {
            what: "reference history",
        });
    }
    let mut cursor = Cursor::new();
    cursor.restore(take)?;
    let stream = take.option("reference stream", Take::stream)?;
    let fill = take.usize("reference fill")?;
    if fill >= BLOCK
        || (fill > 0 && (stream.is_none() || !cursor.anchored()))
        || cursor.end() < fill as u64
    {
        return Err(Refused::Value {
            what: "reference fill",
        });
    }
    let line = take.f32s(fill)?;
    let previous = take.f32s(BLOCK)?;
    let spectra = take.f32s(2 * history * BINS)?;
    if !(line.iter().all(f32::is_finite)
        && previous.iter().all(f32::is_finite)
        && spectra.iter().all(f32::is_finite))
    {
        return Err(Refused::Value {
            what: "reference values",
        });
    }
    Ok(Saved {
        cursor,
        stream,
        fill,
        line,
        previous,
        spectra,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{complex_bits, reference_transform, white};
    use brenn_stage::{Pieces, Planar};

    /// The stream the tests hand the reference on.
    const STREAM: StreamKey = StreamKey(7);

    /// Everything a view hands, as bits.
    #[derive(Debug, PartialEq)]
    struct Handed {
        stream: StreamKey,
        span: Span,
        held: bool,
        mean_square: u32,
        spectra: Vec<Vec<(u32, u32)>>,
        powers: Vec<Vec<u32>>,
    }

    fn handed(view: ReferenceBlock<'_>) -> Handed {
        Handed {
            stream: view.stream(),
            span: view.span(),
            held: view.held(),
            mean_square: view.mean_square().to_bits(),
            spectra: (0..view.history())
                .map(|p| complex_bits(view.spectrum(p)))
                .collect(),
            powers: (0..view.history())
                .map(|p| view.power(p).iter().map(|x| x.to_bits()).collect())
                .collect(),
        }
    }

    /// Runs `stage` over `reference`, held from frame `first`, in calls of
    /// the given lengths from `from`, through pieces of at most `most`
    /// frames, asserting each call's bound on blocks handed.
    fn run(
        stage: &mut ReferenceSpectra,
        reference: &[f32],
        first: u64,
        from: u64,
        cuts: &[u64],
        most: u64,
    ) -> Vec<Handed> {
        let channels = [reference];
        let source = Pieces::new(Planar::new(STREAM, first, &channels).unwrap(), most);
        let mut said = Vec::new();
        let mut at = from;
        for &len in cuts {
            let before = said.len();
            stage
                .process(&source, Span::from_len(at, len).unwrap(), &mut |view| {
                    said.push(handed(view))
                })
                .unwrap();
            assert!(said.len() - before <= len as usize / BLOCK + 1);
            at += len;
        }
        said
    }

    /// The saved bytes of `stage`.
    fn saved(stage: &ReferenceSpectra) -> Vec<u8> {
        let mut bytes = Vec::new();
        stage.save(&mut Put::new(&mut bytes));
        bytes
    }

    /// `R(k - p)` for every `p` below `history`, newest first, of block `k`
    /// of `reference` cut from its start.
    fn expected_spectra(reference: &[f32], k: usize, history: usize) -> Vec<Vec<Complex>> {
        let zeros = [0.0f32; BLOCK];
        (0..history)
            .map(|p| {
                if p > k {
                    return vec![Complex::ZERO; BINS];
                }
                let at = (k - p) * BLOCK;
                let previous = if at == 0 {
                    &zeros[..]
                } else {
                    &reference[at - BLOCK..at]
                };
                reference_transform(previous, &reference[at..at + BLOCK])
            })
            .collect()
    }

    #[test]
    fn each_spectrum_is_the_transform_of_its_block_and_the_one_before() {
        let history = 3;
        let reference = white(6 * BLOCK, 0.01, 3);
        let mut stage = ReferenceSpectra::new(history).unwrap();
        let said = run(&mut stage, &reference, 1000, 1000, &[6 * BLOCK as u64], 64);
        assert_eq!(said.len(), 6);
        for (k, view) in said.iter().enumerate() {
            assert_eq!(view.stream, STREAM);
            assert_eq!(
                view.span,
                Span::from_len(1000 + (k * BLOCK) as u64, BLOCK as u64).unwrap()
            );
            let expected = expected_spectra(&reference, k, history);
            assert_eq!(expected.len(), history);
            for (p, spectrum) in expected.iter().enumerate() {
                assert_eq!(
                    view.spectra[p],
                    complex_bits(spectrum),
                    "block {k}, {p} back"
                );
                let powers: Vec<u32> = spectrum
                    .iter()
                    .map(|v| (v.re * v.re + v.im * v.im).to_bits())
                    .collect();
                assert_eq!(view.powers[p], powers, "block {k}, {p} back");
            }
        }
        // The accessors read the newest block's view.
        let last = said.last().unwrap();
        for p in 0..history {
            assert_eq!(complex_bits(stage.spectrum(p)), last.spectra[p]);
            let powers: Vec<u32> = stage.power(p).iter().map(|x| x.to_bits()).collect();
            assert_eq!(powers, last.powers[p]);
        }
        assert_eq!(stage.previous(), &reference[5 * BLOCK..]);
        assert!(stage.waiting().is_empty());
    }

    #[test]
    fn the_hold_and_the_mean_square_are_of_the_blocks_frames() {
        for (level, held) in [(2e-10f32, false), (0.5e-10, true), (0.0, true)] {
            let amplitude = level.sqrt();
            let reference: Vec<f32> = (0..BLOCK)
                .map(|n| if n % 2 == 0 { amplitude } else { -amplitude })
                .collect();
            let mut stage = ReferenceSpectra::new(1).unwrap();
            let said = run(&mut stage, &reference, 0, 0, &[BLOCK as u64], 1000);
            let energy: f32 = reference.iter().map(|r| r * r).sum();
            assert_eq!(said[0].held, held, "level {level}");
            assert_eq!(said[0].mean_square, (energy / BLOCK as f32).to_bits());
        }
    }

    #[test]
    fn a_view_built_from_its_parts_reads_back_the_same() {
        let history = 4;
        let reference = white(5 * BLOCK + 70, 0.01, 5);
        let mut stage = ReferenceSpectra::new(history).unwrap();
        let channels = [reference.as_slice()];
        let source = Planar::new(STREAM, 0, &channels).unwrap();
        let mut blocks = 0;
        let span = Span::from_len(0, reference.len() as u64).unwrap();
        stage
            .process(&source, span, &mut |view| {
                blocks += 1;
                let spectra: Vec<Complex> = (0..history)
                    .flat_map(|p| view.spectrum(p).iter().copied())
                    .collect();
                let powers: Vec<f32> = (0..history)
                    .flat_map(|p| view.power(p).iter().copied())
                    .collect();
                let built = ReferenceBlock::new(
                    view.stream(),
                    view.span(),
                    view.held(),
                    view.mean_square(),
                    &spectra,
                    &powers,
                )
                .unwrap();
                assert_eq!(handed(built), handed(view));
                let mut computed = vec![0.0f32; BINS];
                for p in 0..history {
                    bin_powers(view.spectrum(p), &mut computed);
                    assert_eq!(
                        computed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        view.power(p)
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            })
            .unwrap();
        assert_eq!(blocks, 5);
        let mut tails = 0;
        stage.lost(&mut |tail| {
            tails += 1;
            let spectra: Vec<Complex> = (0..history)
                .flat_map(|p| tail.spectrum(p).iter().copied())
                .collect();
            let built = ReferenceTail::new(tail.stream(), tail.span(), &spectra).unwrap();
            assert_eq!(built.stream(), tail.stream());
            assert_eq!(built.span(), tail.span());
            assert_eq!(built.history(), tail.history());
            for p in 0..history {
                assert_eq!(
                    complex_bits(built.spectrum(p)),
                    complex_bits(tail.spectrum(p))
                );
            }
        });
        assert_eq!(tails, 1);
    }

    #[test]
    fn the_constructors_refuse_what_cannot_be_a_view() {
        let block = Span::from_len(0, BLOCK as u64).unwrap();
        let spectra = vec![Complex::new(1.0, 1.0); 2 * BINS];
        let powers = vec![2.0f32; 2 * BINS];
        let build = |span, mean_square, spectra: &[Complex], powers: &[f32]| {
            ReferenceBlock::new(STREAM, span, false, mean_square, spectra, powers).map(|_| ())
        };
        assert_eq!(build(block, 1.0, &spectra, &powers), Ok(()));
        assert_eq!(
            build(Span::from_len(0, 255).unwrap(), 1.0, &spectra, &powers),
            Err(ReferenceError::BlockSpan { got: 255 })
        );
        assert_eq!(
            build(block, 1.0, &spectra[1..], &powers[1..]),
            Err(ReferenceError::SpectraLength { got: 2 * BINS - 1 })
        );
        assert_eq!(
            build(block, 1.0, &[], &[]),
            Err(ReferenceError::SpectraLength { got: 0 })
        );
        let long = vec![Complex::ZERO; 65 * BINS];
        assert_eq!(
            build(block, 1.0, &long, &vec![0.0; 65 * BINS]),
            Err(ReferenceError::HistoryOutOfRange { history: 65 })
        );
        assert_eq!(
            build(block, 1.0, &spectra, &powers[..BINS]),
            Err(ReferenceError::Length {
                expected: 2 * BINS,
                got: BINS
            })
        );
        let mut bad = spectra.clone();
        bad[3].im = f32::NAN;
        assert_eq!(
            build(block, 1.0, &bad, &powers),
            Err(ReferenceError::NonFinite)
        );
        let mut bad = powers.clone();
        bad[BINS + 1] = f32::INFINITY;
        assert_eq!(
            build(block, 1.0, &spectra, &bad),
            Err(ReferenceError::NonFinite)
        );
        assert_eq!(
            build(block, f32::NAN, &spectra, &powers),
            Err(ReferenceError::NonFinite)
        );
        let mut bad = powers.clone();
        bad[0] = -1e-30;
        assert_eq!(
            build(block, 1.0, &spectra, &bad),
            Err(ReferenceError::Negative)
        );
        assert_eq!(
            build(block, -1.0, &spectra, &powers),
            Err(ReferenceError::Negative)
        );

        let tail = |len, spectra: &[Complex]| {
            ReferenceTail::new(STREAM, Span::from_len(10, len).unwrap(), spectra).map(|_| ())
        };
        assert_eq!(tail(1, &spectra), Ok(()));
        assert_eq!(tail(255, &spectra), Ok(()));
        assert_eq!(tail(0, &spectra), Err(ReferenceError::TailSpan { got: 0 }));
        assert_eq!(
            tail(256, &spectra),
            Err(ReferenceError::TailSpan { got: 256 })
        );
        assert_eq!(
            tail(5, &spectra[..BINS + 3]),
            Err(ReferenceError::SpectraLength { got: BINS + 3 })
        );
        assert_eq!(
            tail(5, &long),
            Err(ReferenceError::HistoryOutOfRange { history: 65 })
        );
        let mut bad = spectra.clone();
        bad[0].re = f32::INFINITY;
        assert_eq!(tail(5, &bad), Err(ReferenceError::NonFinite));
    }

    #[test]
    fn any_cut_of_the_input_hands_the_same_blocks() {
        let reference = white(9 * BLOCK + 13, 0.01, 7);
        let whole = run(
            &mut ReferenceSpectra::new(5).unwrap(),
            &reference,
            40,
            40,
            &[reference.len() as u64],
            100_000,
        );
        let cuts: Vec<u64> = [1u64, 333, 97, 600, 0, 255, 256, 257]
            .iter()
            .cycle()
            .scan(0u64, |done, &len| {
                let left = reference.len() as u64 - *done;
                (left > 0).then(|| {
                    let len = len.min(left);
                    *done += len;
                    len
                })
            })
            .collect();
        let cut = run(
            &mut ReferenceSpectra::new(5).unwrap(),
            &reference,
            40,
            40,
            &cuts,
            7,
        );
        assert_eq!(whole.len(), 9);
        assert_eq!(cut, whole);
    }

    #[test]
    fn lost_hands_the_waiting_frames_tail_and_clears_the_history() {
        let history = 3;
        let reference = white(4 * BLOCK, 0.01, 9);
        let mut stage = ReferenceSpectra::new(history).unwrap();
        let said = run(
            &mut stage,
            &reference,
            0,
            0,
            &[2 * BLOCK as u64 + 100],
            1000,
        );
        assert_eq!(said.len(), 2);
        assert_eq!(stage.waiting(), &reference[2 * BLOCK..2 * BLOCK + 100]);

        let mut padded = reference[2 * BLOCK..2 * BLOCK + 100].to_vec();
        padded.resize(BLOCK, 0.0);
        let expected = reference_transform(&reference[BLOCK..2 * BLOCK], &padded);
        let mut tails = Vec::new();
        stage.lost(&mut |tail| {
            assert_eq!(tail.history(), history);
            tails.push((
                tail.stream(),
                tail.span(),
                complex_bits(tail.spectrum(0)),
                complex_bits(tail.spectrum(1)),
                complex_bits(tail.spectrum(2)),
            ))
        });
        assert_eq!(
            tails,
            [(
                STREAM,
                Span::new(2 * BLOCK as u64, 2 * BLOCK as u64 + 100).unwrap(),
                complex_bits(&expected),
                said[1].spectra[0].clone(),
                said[1].spectra[1].clone(),
            )]
        );
        for p in 0..history {
            assert!(stage.spectrum(p).iter().all(|v| *v == Complex::ZERO));
            assert!(stage.power(p).iter().all(|x| *x == 0.0));
        }
        assert!(stage.previous().iter().all(|x| *x == 0.0));
        assert!(stage.waiting().is_empty());

        // Twice is once; with nothing waiting nothing is handed.
        let mut called = false;
        stage.lost(&mut |_| called = true);
        assert!(!called);

        // The next span may start lower, and its first block reads zeros
        // before it.
        let again = run(&mut stage, &reference, 0, 10, &[BLOCK as u64], 1000);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].span, Span::from_len(10, BLOCK as u64).unwrap());
        assert_eq!(
            again[0].spectra[0],
            complex_bits(&reference_transform(
                &[0.0; BLOCK],
                &reference[10..10 + BLOCK]
            ))
        );
        assert!(again[0].spectra[1].iter().all(|v| *v == (0, 0)));
    }

    #[test]
    fn refusals_change_nothing() {
        assert_eq!(
            ReferenceSpectra::new(0).map(|_| ()),
            Err(ReferenceError::HistoryOutOfRange { history: 0 })
        );
        assert_eq!(
            ReferenceSpectra::new(65).map(|_| ()),
            Err(ReferenceError::HistoryOutOfRange { history: 65 })
        );
        let reference = white(3 * BLOCK, 0.01, 11);
        let mut stage = ReferenceSpectra::new(2).unwrap();
        run(&mut stage, &reference, 0, 0, &[BLOCK as u64 + 30], 1000);
        let before = saved(&stage);
        let mut handed = 0;

        let two = [reference.as_slice(), reference.as_slice()];
        let source = Planar::new(STREAM, 0, &two).unwrap();
        let span = Span::from_len(BLOCK as u64 + 30, 300).unwrap();
        assert_eq!(
            stage.process(&source, span, &mut |_| handed += 1),
            Err(ReferenceError::ReferenceChannels { got: 2 })
        );

        let one = [reference.as_slice()];
        let source = Planar::new(STREAM, 0, &one).unwrap();
        assert!(matches!(
            stage.process(
                &source,
                Span::from_len(BLOCK as u64 + 31, 300).unwrap(),
                &mut |_| handed += 1
            ),
            Err(ReferenceError::Span(SpanError::NotContinuous { .. }))
        ));
        assert!(matches!(
            stage.process(
                &source,
                Span::from_len(BLOCK as u64 + 30, 3 * BLOCK as u64).unwrap(),
                &mut |_| handed += 1
            ),
            Err(ReferenceError::Span(SpanError::NotHeld { .. }))
        ));

        let mut bad = reference.clone();
        bad[BLOCK + 250] = f32::NAN;
        let bad = [bad.as_slice()];
        let source = Planar::new(STREAM, 0, &bad).unwrap();
        assert_eq!(
            stage.process(&source, span, &mut |_| handed += 1),
            Err(ReferenceError::NonFinite)
        );
        assert_eq!(handed, 0);
        assert_eq!(saved(&stage), before);
    }

    #[test]
    fn a_clone_and_a_restored_state_continue_as_the_original() {
        let history = 4;
        let reference = white(10 * BLOCK, 0.01, 13);
        let mut original = ReferenceSpectra::new(history).unwrap();
        run(
            &mut original,
            &reference,
            0,
            0,
            &[3 * BLOCK as u64 + 77],
            1000,
        );
        let bytes = saved(&original);
        let clone = original.clone();
        let mut restored = ReferenceSpectra::new(history).unwrap();
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(&restored), bytes);

        let rest = [10 * BLOCK as u64 - (3 * BLOCK as u64 + 77)];
        let from = 3 * BLOCK as u64 + 77;
        let expected = run(&mut original, &reference, 0, from, &rest, 1000);
        assert_eq!(expected.len(), 7);
        for mut other in [clone, restored] {
            assert_eq!(run(&mut other, &reference, 0, from, &rest, 1000), expected);
        }
    }

    #[test]
    fn saved_bytes_that_cannot_be_the_stages_are_refused_and_change_nothing() {
        let reference = white(3 * BLOCK, 0.01, 15);
        let mut source = ReferenceSpectra::new(2).unwrap();
        run(&mut source, &reference, 0, 0, &[BLOCK as u64 + 30], 1000);
        let bytes = saved(&source);

        let mut stage = ReferenceSpectra::new(2).unwrap();
        run(&mut stage, &reference, 0, 0, &[2 * BLOCK as u64 + 5], 1000);
        let before = saved(&stage);
        let refused = |stage: &mut ReferenceSpectra, bytes: &[u8]| {
            stage.restore(&mut Take::new(bytes)).unwrap_err()
        };

        let mut other = bytes.clone();
        other[0] ^= 1;
        assert!(matches!(refused(&mut stage, &other), Refused::Mark { .. }));
        assert!(matches!(
            refused(&mut stage, &bytes[..bytes.len() - 1]),
            Refused::Short { .. }
        ));
        assert_eq!(
            refused(&mut stage, &saved(&ReferenceSpectra::new(3).unwrap())),
            Refused::Value {
                what: "reference history"
            }
        );

        // Layouts of the stage's own, with a fill of a whole block, and with
        // more frames waiting than the cursor's end.
        let layout = |end: u64, fill: usize| {
            let mut bytes = Vec::new();
            let mut put = Put::new(&mut bytes);
            put.mark(MARK);
            put.usize(2);
            let mut cursor = Cursor::new();
            cursor.advance(Span::from_len(0, end).unwrap());
            cursor.save(&mut put);
            put.option(Some(STREAM), |put, stream| put.stream(stream));
            put.usize(fill);
            put.f32s(&vec![0.0; fill]);
            put.f32s(&[0.0; BLOCK]);
            put.f32s(&vec![0.0; 4 * BINS]);
            bytes
        };
        for (end, fill) in [(BLOCK as u64, BLOCK), (10, 100)] {
            assert_eq!(
                refused(&mut stage, &layout(end, fill)),
                Refused::Value {
                    what: "reference fill"
                }
            );
        }
        let mut taken = ReferenceSpectra::new(2).unwrap();
        taken.restore(&mut Take::new(&layout(100, 100))).unwrap();
        assert_eq!(taken.waiting().len(), 100);

        // The last value saved is a spectral one; the one before the
        // previous block's frames is the last waiting frame.
        let mut nan = bytes.clone();
        let at = nan.len() - 4;
        nan[at..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            refused(&mut stage, &nan),
            Refused::Value {
                what: "reference values"
            }
        );
        let mut nan = bytes.clone();
        let at = nan.len() - 4 * (2 * 2 * BINS + BLOCK) - 4;
        nan[at..at + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            refused(&mut stage, &nan),
            Refused::Value {
                what: "reference values"
            }
        );
        assert_eq!(saved(&stage), before);
    }

    #[test]
    fn a_state_set_continues_as_one_that_reached_it() {
        let history = 3;
        let reference = white(8 * BLOCK, 0.01, 17);
        let mut reached = ReferenceSpectra::new(history).unwrap();
        run(&mut reached, &reference, 0, 0, &[4 * BLOCK as u64], 1000);
        let spectra: Vec<Complex> = (0..history)
            .flat_map(|p| reached.spectrum(p).iter().copied())
            .collect();
        let previous = reached.previous().to_vec();

        let mut set = ReferenceSpectra::new(history).unwrap();
        set.set(&previous, &spectra).unwrap();
        assert_eq!(set.previous(), previous.as_slice());
        for p in 0..history {
            assert_eq!(
                complex_bits(set.spectrum(p)),
                complex_bits(reached.spectrum(p))
            );
            assert_eq!(set.power(p), reached.power(p));
        }
        let from = 4 * BLOCK as u64;
        let rest = [4 * BLOCK as u64];
        assert_eq!(
            run(&mut set, &reference, 0, from, &rest, 1000),
            run(&mut reached, &reference, 0, from, &rest, 1000)
        );

        let before = saved(&set);
        assert_eq!(
            set.set(&previous[1..], &spectra),
            Err(ReferenceError::Length {
                expected: BLOCK,
                got: BLOCK - 1
            })
        );
        assert_eq!(
            set.set(&previous, &spectra[BINS..]),
            Err(ReferenceError::Length {
                expected: 3 * BINS,
                got: 2 * BINS
            })
        );
        let mut bad = spectra.clone();
        bad[7].re = f32::NAN;
        assert_eq!(set.set(&previous, &bad), Err(ReferenceError::NonFinite));
        let mut bad = previous.clone();
        bad[0] = f32::INFINITY;
        assert_eq!(set.set(&bad, &spectra), Err(ReferenceError::NonFinite));
        assert_eq!(saved(&set), before);
    }

    #[test]
    fn its_timing_is_a_block_of_lag_and_of_context() {
        let stage = ReferenceSpectra::new(8).unwrap();
        assert_eq!(stage.history(), 8);
        assert_eq!(
            stage.timing(),
            Timing {
                lag: BLOCK as u64 - 1,
                context: BLOCK as u64
            }
        );
    }
}
