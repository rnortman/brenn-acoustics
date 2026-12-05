//! A state saved to bytes and restored from them: the rules, and the two
//! helpers a state's `save` and `restore` are written with.
//!
//! Saving is an option a state type implements where it makes sense, not a
//! rule for every stage, and there is no trait: glue calls each state's
//! `save` and `restore` by name. A state that implements it has
//!
//! ```text
//! pub fn save(&self, put: &mut Put<'_>)
//! pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused>
//! ```
//!
//! and `restore`, called on a state built from the configuration the saved
//! one was built from, leaves a state that continues exactly as the saved one
//! would: given the same calls, it emits the same messages and writes the
//! same frames, to the bit.
//!
//! **What is saved** is every value that carries from one call to the next.
//! Configuration is not saved, nor scratch, nor a table that is a function of
//! configuration alone; a table that is a function of saved state is rebuilt
//! on restore by the code that built it. A state saves only what it reads
//! later (a partial block's frames below its fill, not the slots above), so a
//! restored state can differ from the saved one in bytes no call reads, and
//! saving it again gives the first save's bytes.
//!
//! **The mark.** A state's bytes open with a `u32` its type owns, changed
//! whenever its layout changes. `restore` refuses bytes whose mark is not its
//! own ([`Refused::Mark`]).
//!
//! **Refusals.** `restore` refuses bytes that cannot be a state of its
//! configuration: a length its configuration fixes that differs, a value
//! outside its range ([`Refused::Value`]), bytes that end early
//! ([`Refused::Short`]). A refusal changes nothing (convention 6 of the crate
//! documentation): a state reads everything it restores before it changes
//! any of it.
//!
//! **The layout.** Little-endian at fixed widths; a `usize` is written as a
//! `u64`; a float is written by its bits, so a restored float is the saved
//! one exactly, a NaN's payload included. Text is its UTF-8 bytes after their
//! count; a [`Duration`] is its whole seconds as a `u64`, then its
//! nanoseconds as a `u32`. A value that may be absent is a `bool`, then the
//! value only where it is present ([`Put::option`]): nothing stands in for
//! an absent value. Saved bytes are for a build whose
//! layouts are the writer's: they are no interchange format and carry no
//! version beyond the marks.
//!
//! **Allocation.** [`Put`] appends to a vector its caller owns and allocates
//! only where the vector's capacity is short; [`Take`] reads from a slice and
//! allocates nothing. A state whose calls allocate nothing saves into a
//! vector with room, and restores, allocating nothing.
//!
//! **Clocks.** A saved state is of the streams, clocks and epochs its values
//! were counted in, and the bytes name none of them unless a state saves a
//! [`StreamKey`], an [`EpochId`] or an [`Address`] it holds. Saving and
//! restoring read no clock and move no index. Who restores a state answers
//! for handing it, next, frames of the same stream in the same epoch from
//! where the saved state stood, or for stating a discontinuity first.

use crate::{Address, EpochId, Span, StreamKey};
use core::fmt;
use core::time::Duration;

/// Why saved bytes were refused.
///
/// It carries no index and names no stream: where it names a value, the word
/// says which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The bytes open with another type's mark, or another layout's.
    Mark {
        /// The mark of the type restoring.
        expected: u32,
        /// The mark the bytes hold.
        found: u32,
    },
    /// The bytes end before the value read.
    Short {
        /// Bytes the value needs.
        wanted: usize,
        /// Bytes left.
        left: usize,
    },
    /// A value cannot be one of this state's: out of its range, or a length
    /// the state's configuration fixes that differs.
    Value {
        /// Which value.
        what: &'static str,
    },
    /// Bytes are left after the whole state was read.
    LeftOver {
        /// How many.
        bytes: usize,
    },
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refused::Mark { expected, found } => write!(
                f,
                "saved bytes marked {found:#010x} where {expected:#010x} is read"
            ),
            Refused::Short { wanted, left } => write!(
                f,
                "saved bytes end with {left} left where {wanted} are read"
            ),
            Refused::Value { what } => write!(f, "the saved {what} cannot be this state's"),
            Refused::LeftOver { bytes } => {
                write!(f, "{bytes} saved bytes are left after the state")
            }
        }
    }
}

impl std::error::Error for Refused {}

/// Appends a saved state to a vector its caller owns, in the layout the
/// [module documentation](self) states.
///
/// It allocates only where the vector's capacity is short. It reads no clock
/// and writes indices, keys and epochs as given.
#[derive(Debug)]
pub struct Put<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> Put<'a> {
    /// Appends to `out`, after what it already holds.
    pub fn new(out: &'a mut Vec<u8>) -> Put<'a> {
        Put { out }
    }

    /// A type's mark.
    pub fn mark(&mut self, mark: u32) {
        self.u32(mark);
    }

    /// A `u8`: a value on no clock.
    pub fn u8(&mut self, value: u8) {
        self.out.push(value);
    }

    /// An `i16`, as given: a value on no clock.
    pub fn i16(&mut self, value: i16) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    /// A `u32`, as given: a count, a key or an index alike.
    pub fn u32(&mut self, value: u32) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    /// A `u64`, as given: an index is written as the index it is.
    pub fn u64(&mut self, value: u64) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    /// An `i64`, as given.
    pub fn i64(&mut self, value: i64) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    /// A `usize`, as a `u64`.
    pub fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    /// A `bool`, as one byte, 0 or 1.
    pub fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    /// An `f32`, by its bits.
    pub fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    /// An `f64`, by its bits.
    pub fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    /// Each value of `values` by its bits, without their count: the reader
    /// knows it from its configuration or from a value saved before.
    pub fn f32s(&mut self, values: &[f32]) {
        self.out.reserve(values.len() * 4);
        for value in values {
            self.f32(*value);
        }
    }

    /// `bytes`, after their count.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.usize(bytes.len());
        self.out.extend_from_slice(bytes);
    }

    /// Text: its UTF-8 bytes, after their count.
    pub fn str(&mut self, text: &str) {
        self.bytes(text.as_bytes());
    }

    /// A duration: its whole seconds, then its nanoseconds. It is on no
    /// clock of its own; where it is a clock's reading, the state saving it
    /// states which clock and from what origin.
    pub fn duration(&mut self, value: Duration) {
        self.u64(value.as_secs());
        self.u32(value.subsec_nanos());
    }

    /// A value that may be absent: whether it is present, then, only where it
    /// is, the value as `put` writes it.
    pub fn option<T>(&mut self, value: Option<T>, put: impl FnOnce(&mut Self, T)) {
        self.bool(value.is_some());
        if let Some(value) = value {
            put(self, value);
        }
    }

    /// A span: its start and its end, indices as given.
    pub fn span(&mut self, span: Span) {
        self.u64(span.start());
        self.u64(span.end());
    }

    /// A stream key, as given.
    pub fn stream(&mut self, stream: StreamKey) {
        self.u32(stream.0);
    }

    /// An epoch's identity, as given.
    pub fn epoch(&mut self, epoch: EpochId) {
        self.u64(epoch.0);
    }

    /// An address: its stream, its epoch and its span, as given.
    pub fn address(&mut self, address: Address) {
        self.stream(address.stream);
        self.epoch(address.epoch);
        self.span(address.span);
    }
}

/// Reads a saved state back from bytes, in the layout the
/// [module documentation](self) states.
///
/// Each read takes its value from the front of the bytes left, or answers
/// [`Refused::Short`] and takes nothing. It allocates nothing, reads no clock
/// and gives indices, keys and epochs as they were written.
#[derive(Clone, Debug)]
pub struct Take<'a> {
    bytes: &'a [u8],
}

impl<'a> Take<'a> {
    /// Reads `bytes` from their start.
    pub fn new(bytes: &'a [u8]) -> Take<'a> {
        Take { bytes }
    }

    /// The bytes not yet read.
    pub fn left(&self) -> usize {
        self.bytes.len()
    }

    /// Refuses any bytes left: [`Refused::LeftOver`].
    pub fn finish(&self) -> Result<(), Refused> {
        match self.bytes.len() {
            0 => Ok(()),
            bytes => Err(Refused::LeftOver { bytes }),
        }
    }

    /// The next `n` bytes.
    fn front(&mut self, n: usize) -> Result<&'a [u8], Refused> {
        if n > self.bytes.len() {
            return Err(Refused::Short {
                wanted: n,
                left: self.bytes.len(),
            });
        }
        let (front, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(front)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Refused> {
        Ok(self.front(N)?.try_into().expect("N bytes"))
    }

    /// A mark, refused where it is not `expected`: [`Refused::Mark`].
    pub fn mark(&mut self, expected: u32) -> Result<(), Refused> {
        let found = self.u32()?;
        if found != expected {
            return Err(Refused::Mark { expected, found });
        }
        Ok(())
    }

    /// A `u8`.
    pub fn u8(&mut self) -> Result<u8, Refused> {
        Ok(self.array::<1>()?[0])
    }

    /// An `i16`, as it was written.
    pub fn i16(&mut self) -> Result<i16, Refused> {
        Ok(i16::from_le_bytes(self.array()?))
    }

    /// A `u32`, as it was written.
    pub fn u32(&mut self) -> Result<u32, Refused> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// A `u64`, as it was written: an index comes back the index it was.
    pub fn u64(&mut self) -> Result<u64, Refused> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// An `i64`, as it was written.
    pub fn i64(&mut self) -> Result<i64, Refused> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    /// A `usize` written as a `u64`; one a `usize` cannot hold is refused as
    /// `what`.
    pub fn usize(&mut self, what: &'static str) -> Result<usize, Refused> {
        usize::try_from(self.u64()?).map_err(|_| Refused::Value { what })
    }

    /// A `bool`; a byte other than 0 or 1 is refused as `what`.
    pub fn bool(&mut self, what: &'static str) -> Result<bool, Refused> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Refused::Value { what }),
        }
    }

    /// An `f32`, from its bits.
    pub fn f32(&mut self) -> Result<f32, Refused> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// An `f64`, from its bits.
    pub fn f64(&mut self) -> Result<f64, Refused> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// The next `n` values written by [`Put::f32s`], as a view to copy from
    /// once everything else is read.
    pub fn f32s(&mut self, n: usize) -> Result<F32s<'a>, Refused> {
        let wanted = n.saturating_mul(4);
        Ok(F32s {
            bytes: self.front(wanted)?,
        })
    }

    /// Bytes written by [`Put::bytes`].
    pub fn bytes(&mut self) -> Result<&'a [u8], Refused> {
        let mut ahead = self.clone();
        let len = usize::try_from(ahead.u64()?).unwrap_or(usize::MAX);
        let bytes = ahead.front(len)?;
        *self = ahead;
        Ok(bytes)
    }

    /// Text written by [`Put::str`], borrowed from the bytes; text that is
    /// not UTF-8 is refused as `what`.
    pub fn str(&mut self, what: &'static str) -> Result<&'a str, Refused> {
        let mut ahead = self.clone();
        let text = core::str::from_utf8(ahead.bytes()?).map_err(|_| Refused::Value { what })?;
        *self = ahead;
        Ok(text)
    }

    /// A duration written by [`Put::duration`], as it was written;
    /// nanoseconds not below a second are refused as `what`.
    pub fn duration(&mut self, what: &'static str) -> Result<Duration, Refused> {
        let mut ahead = self.clone();
        let secs = ahead.u64()?;
        let nanos = ahead.u32()?;
        if nanos >= 1_000_000_000 {
            return Err(Refused::Value { what });
        }
        *self = ahead;
        Ok(Duration::new(secs, nanos))
    }

    /// A value written by [`Put::option`]: where it is present, the value as
    /// `take` reads it. A presence byte other than 0 or 1 is refused as
    /// `what`, and `take`'s refusal is this read's.
    pub fn option<T>(
        &mut self,
        what: &'static str,
        take: impl FnOnce(&mut Self) -> Result<T, Refused>,
    ) -> Result<Option<T>, Refused> {
        let mut ahead = self.clone();
        let value = match ahead.bool(what)? {
            true => Some(take(&mut ahead)?),
            false => None,
        };
        *self = ahead;
        Ok(value)
    }

    /// A span; one whose end is before its start is refused as `span`.
    pub fn span(&mut self) -> Result<Span, Refused> {
        let mut ahead = self.clone();
        let start = ahead.u64()?;
        let end = ahead.u64()?;
        let span = Span::new(start, end).ok_or(Refused::Value { what: "span" })?;
        *self = ahead;
        Ok(span)
    }

    /// A stream key, as it was written.
    pub fn stream(&mut self) -> Result<StreamKey, Refused> {
        Ok(StreamKey(self.u32()?))
    }

    /// An epoch's identity, as it was written.
    pub fn epoch(&mut self) -> Result<EpochId, Refused> {
        Ok(EpochId(self.u64()?))
    }

    /// An address, as it was written; a span in it whose end is before its
    /// start is refused as `span`.
    pub fn address(&mut self) -> Result<Address, Refused> {
        let mut ahead = self.clone();
        let address = Address {
            stream: ahead.stream()?,
            epoch: ahead.epoch()?,
            span: ahead.span()?,
        };
        *self = ahead;
        Ok(address)
    }
}

/// Values written by [`Put::f32s`] and read by [`Take::f32s`], not yet
/// copied out.
///
/// It lets a state read every value it restores, and so refuse bytes before
/// it changes anything, then copy the floats into its own buffers without
/// allocating.
#[derive(Clone, Copy, Debug)]
pub struct F32s<'a> {
    bytes: &'a [u8],
}

impl F32s<'_> {
    /// The count of values.
    pub fn len(&self) -> usize {
        self.bytes.len() / 4
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The values, in order.
    pub fn iter(&self) -> impl Iterator<Item = f32> + '_ {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from_le_bytes(*b)))
    }

    /// Copies the values into `to`.
    ///
    /// # Panics
    ///
    /// Where `to` is not as long as the values.
    pub fn copy_to(&self, to: &mut [f32]) {
        assert_eq!(
            to.len(),
            self.len(),
            "a copy of saved values to their length"
        );
        for (slot, value) in to.iter_mut().zip(self.iter()) {
            *slot = value;
        }
    }
}
