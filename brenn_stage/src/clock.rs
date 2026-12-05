//! The identities of clocks and epochs, the full address of a span, and the
//! table by which glue knows which clock each stream is on.
//!
//! Every item here is glue's: a stage is handed stream keys and spans and
//! never an epoch, a clock identity or a rate. Plain data; nothing here
//! allocates.

use crate::saved::{Put, Refused, Take};
use crate::{Span, StreamKey};
use core::fmt;
use core::num::NonZeroU32;

/// Which clock. Opaque to a stage.
///
/// Assigned by whoever configures the system: the same clock has the same
/// identity after a reboot of the device or host it is on and after a
/// restart of the process that reads it, and no two clocks among devices that
/// exchange streams share one. Two clocks on one oscillator that start at
/// different moments are two clocks, with two identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClockId(pub u32);

/// Which epoch: one start of whatever began a clock's count, identified by 64
/// random bits minted where the counting starts.
///
/// It needs no storage, no host and no wall clock to mint. It is not ordered
/// in time: its `Ord` is for use as a key and says nothing of which epoch came
/// first. Whoever first sees an identity records its own wall time beside it,
/// which also tells two epochs apart in the unlikely case their bits collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EpochId(pub u64);

/// A clock's description: its identity and its nominal rate.
///
/// `nominal_hz` is counts per second: 16 000 for a 16 kHz sample clock,
/// 1 000 000 for a clock that counts microseconds. It is what the clock was
/// asked to run at, not a measurement against any other clock; zero cannot be
/// built. Nothing here relates one clock to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockSpec {
    /// Which clock.
    pub id: ClockId,
    /// Its nominal rate, in counts per second.
    pub nominal_hz: NonZeroU32,
}

/// The full address of a span of frames: which stream, which epoch of that
/// stream's clock, and which indices in that epoch.
///
/// Glue builds one from a stream's key, the identity of the epoch the
/// stream's clock is in, which glue holds, and a span; a reader of a record
/// builds one from what the record states. It is the form a span or a message
/// takes when it leaves the memory its indices mean something in: a record, a
/// wire. The span is in that one epoch. The type cannot tell whether a break
/// lies inside the span: that is known to whoever built it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Address {
    /// The stream; through glue's [`StreamClocks`], its clock.
    pub stream: StreamKey,
    /// The epoch of the stream's clock the span's indices count in.
    pub epoch: EpochId,
    /// The indices.
    pub span: Span,
}

/// A body under its full address: the form a [`Message`] takes when it
/// leaves the memory its indices mean something in, a record or a wire.
///
/// The span is indices of the stream's clock in the one epoch the address
/// names. A message a stage emits covers no break; the envelope neither
/// checks that nor does anything at one. It compares nothing: two values of
/// different epochs or streams are told apart by their addresses and by
/// nothing else. Glue's: no stage takes or emits one. Glue makes one with
/// [`Message::addressed`].
///
/// [`Message`]: crate::Message
/// [`Message::addressed`]: crate::Message::addressed
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Addressed<B> {
    /// Which stream, which epoch of its clock, and which indices in it.
    pub address: Address,
    /// What is said: what its type says. The envelope assumes nothing of it.
    pub body: B,
}

/// Why [`StreamClocks::register`], [`StreamClocks::shared`] or
/// [`ClockEpochs::began`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockError {
    /// The table holds as many entries as it can: streams in a
    /// [`StreamClocks`], clocks in a [`ClockEpochs`].
    Full {
        /// The most entries it holds.
        capacity: usize,
    },
    /// The stream is registered already, on whatever clock.
    StreamRegistered {
        /// The stream.
        stream: StreamKey,
    },
    /// The clock is registered already with another nominal rate.
    NominalRateDiffers {
        /// The clock.
        clock: ClockId,
        /// The rate it is registered with.
        registered: NonZeroU32,
        /// The rate it was offered with.
        got: NonZeroU32,
    },
    /// No stream was named.
    NoStreams,
    /// A stream named is not registered.
    UnknownStream {
        /// The first stream named that is not.
        stream: StreamKey,
    },
    /// The streams named are not all on one clock.
    ClocksDiffer {
        /// The first stream named.
        stream: StreamKey,
        /// Its clock.
        clock: ClockId,
        /// The first stream named that is on another clock.
        other: StreamKey,
        /// That stream's clock.
        other_clock: ClockId,
    },
}

impl fmt::Display for ClockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClockError::Full { capacity } => {
                write!(f, "the table holds {capacity} entries and has no room")
            }
            ClockError::StreamRegistered { stream } => {
                write!(f, "stream {} is registered already", stream.0)
            }
            ClockError::NominalRateDiffers {
                clock,
                registered,
                got,
            } => write!(
                f,
                "clock {} is registered at {registered} Hz and was offered at {got} Hz",
                clock.0
            ),
            ClockError::NoStreams => write!(f, "no stream was named"),
            ClockError::UnknownStream { stream } => {
                write!(f, "stream {} is not registered", stream.0)
            }
            ClockError::ClocksDiffer {
                stream,
                clock,
                other,
                other_clock,
            } => write!(
                f,
                "stream {} is on clock {} and stream {} on clock {}",
                stream.0, clock.0, other.0, other_clock.0
            ),
        }
    }
}

impl std::error::Error for ClockError {}

/// Which clock each stream is on, for at most `N` streams: the table glue
/// holds, and asks before it hands streams to one call.
///
/// An entry never changes and none is removed. Which clock a stream is on is
/// configuration, the same after a reboot, since a stream's key and a clock's
/// identity are both stable across one; nothing that happens while a system
/// runs, a break or a new epoch of any clock included, changes the table.
/// Within one table a clock has one description.
///
/// The table holds no epoch. A clock is in one epoch at a time, so two
/// streams on one clock are in one epoch unless glue still holds frames of an
/// earlier one, which a table cannot see: glue holds the identity of the
/// epoch of each clock whose frames it holds beside the table, and hands one
/// call only frames of that clock's current epoch. Glue asks
/// [`StreamClocks::shared`] when it wires a call, not on every span.
///
/// It allocates nothing; a table of capacity 0 refuses every registration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamClocks<const N: usize> {
    entries: [Option<(StreamKey, ClockSpec)>; N],
}

impl<const N: usize> Default for StreamClocks<N> {
    fn default() -> StreamClocks<N> {
        StreamClocks::new()
    }
}

impl<const N: usize> StreamClocks<N> {
    /// An empty table.
    pub const fn new() -> StreamClocks<N> {
        StreamClocks { entries: [None; N] }
    }

    /// Records that `stream` is on the clock `on`.
    ///
    /// Refuses, changing nothing: a stream already registered, whatever it is
    /// offered on ([`ClockError::StreamRegistered`]); a clock identity already
    /// registered with another nominal rate
    /// ([`ClockError::NominalRateDiffers`]); a full table
    /// ([`ClockError::Full`]).
    pub fn register(&mut self, stream: StreamKey, on: ClockSpec) -> Result<(), ClockError> {
        for (key, spec) in self.entries.iter().flatten() {
            if *key == stream {
                return Err(ClockError::StreamRegistered { stream });
            }
            if spec.id == on.id && spec.nominal_hz != on.nominal_hz {
                return Err(ClockError::NominalRateDiffers {
                    clock: on.id,
                    registered: spec.nominal_hz,
                    got: on.nominal_hz,
                });
            }
        }
        let free = self
            .entries
            .iter_mut()
            .find(|entry| entry.is_none())
            .ok_or(ClockError::Full { capacity: N })?;
        *free = Some((stream, on));
        Ok(())
    }

    /// The one clock every stream of `streams` is on.
    ///
    /// Refuses an empty list ([`ClockError::NoStreams`]); a list naming a
    /// stream not registered ([`ClockError::UnknownStream`], the first such);
    /// and streams on more than one clock ([`ClockError::ClocksDiffer`],
    /// naming the first stream and the first on another clock than its). It
    /// says nothing of epochs: that the streams' frames are of one epoch is
    /// glue's to hold.
    pub fn shared(&self, streams: &[StreamKey]) -> Result<ClockSpec, ClockError> {
        let (&first, rest) = streams.split_first().ok_or(ClockError::NoStreams)?;
        if let Some(&stream) = streams.iter().find(|&&s| self.clock_of(s).is_none()) {
            return Err(ClockError::UnknownStream { stream });
        }
        let clock = self.clock_of(first).expect("every stream is registered");
        for &other in rest {
            let other_clock = self.clock_of(other).expect("every stream is registered");
            if other_clock.id != clock.id {
                return Err(ClockError::ClocksDiffer {
                    stream: first,
                    clock: clock.id,
                    other,
                    other_clock: other_clock.id,
                });
            }
        }
        Ok(clock)
    }

    /// The clock `stream` is registered on, if it is.
    fn clock_of(&self, stream: StreamKey) -> Option<ClockSpec> {
        self.entries
            .iter()
            .flatten()
            .find(|(key, _)| *key == stream)
            .map(|&(_, spec)| spec)
    }
}

/// The identity of the epoch each clock is in, for at most `N` clocks: what
/// glue holds beside its [`StreamClocks`].
///
/// It is asked by clock. Glue gets a stream's clock from
/// [`StreamClocks::shared`], so asking by stream is two calls, and the table
/// still holds no epoch. It does not know which clocks a table registers: glue
/// that must refuse a clock none of its streams is on asks its table first.
///
/// An identity is compared and never ordered. Nothing here says when an epoch
/// began, and nothing relates two clocks or two epochs. What the frames of an
/// epoch that ended become is its holder's: this states only which epoch is
/// current. It reads no clock and allocates nothing; one of capacity 0
/// refuses every clock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClockEpochs<const N: usize> {
    entries: [Option<(ClockId, EpochId)>; N],
}

impl<const N: usize> Default for ClockEpochs<N> {
    fn default() -> ClockEpochs<N> {
        ClockEpochs::new()
    }
}

impl<const N: usize> ClockEpochs<N> {
    /// No clock in any epoch.
    pub const fn new() -> ClockEpochs<N> {
        ClockEpochs { entries: [None; N] }
    }

    /// States that `clock` is in `epoch`.
    ///
    /// `Ok(None)`: the first epoch stated for the clock, or the identity
    /// already stated. `Ok(Some(ended))`: the epoch this one ends, which the
    /// clock is no longer in. Refuses a clock that would be one more than the
    /// capacity ([`ClockError::Full`]), changing nothing.
    pub fn began(&mut self, clock: ClockId, epoch: EpochId) -> Result<Option<EpochId>, ClockError> {
        if let Some((_, current)) = self.entries.iter_mut().flatten().find(|(c, _)| *c == clock) {
            let ended = (*current != epoch).then_some(*current);
            *current = epoch;
            return Ok(ended);
        }
        let free = self
            .entries
            .iter_mut()
            .find(|entry| entry.is_none())
            .ok_or(ClockError::Full { capacity: N })?;
        *free = Some((clock, epoch));
        Ok(None)
    }

    /// The epoch `clock` is in; `None` before one is stated.
    pub fn of(&self, clock: ClockId) -> Option<EpochId> {
        self.entries
            .iter()
            .flatten()
            .find(|(c, _)| *c == clock)
            .map(|&(_, epoch)| epoch)
    }

    /// Saves the table after its mark: the count of clocks stated, then each
    /// clock's identity and its epoch's, in the order they were first
    /// stated, as [`saved`](crate::saved) states.
    ///
    /// It reads no clock: the identities are written as the table holds them.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(CLOCK_EPOCHS_MARK);
        put.usize(self.entries.iter().flatten().count());
        for (clock, epoch) in self.entries.iter().flatten() {
            put.u32(clock.0);
            put.epoch(*epoch);
        }
    }

    /// Restores a table [`ClockEpochs::save`] saved, in place of what this
    /// one holds. Refuses another mark, bytes that end early, more clocks
    /// than `N` and a clock stated twice, changing nothing.
    ///
    /// Each clock restored is in the epoch it was in when saved; the table
    /// does not ask whether that is still so.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        ahead.mark(CLOCK_EPOCHS_MARK)?;
        let count = ahead.usize("count of clocks")?;
        if count > N {
            return Err(Refused::Value {
                what: "count of clocks",
            });
        }
        let mut entries = [None; N];
        for slot in 0..count {
            let clock = ClockId(ahead.u32()?);
            let epoch = ahead.epoch()?;
            if entries[..slot]
                .iter()
                .flatten()
                .any(|(c, _): &(ClockId, EpochId)| *c == clock)
            {
                return Err(Refused::Value {
                    what: "clock stated twice",
                });
            }
            entries[slot] = Some((clock, epoch));
        }
        *take = ahead;
        self.entries = entries;
        Ok(())
    }
}

/// [`ClockEpochs`]' mark in saved bytes.
const CLOCK_EPOCHS_MARK: u32 = u32::from_le_bytes(*b"cep1");
