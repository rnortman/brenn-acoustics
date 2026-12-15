//! The evidence of where sound is coming from: a cross-spectrum per pair of
//! microphones and frequency bin, summed over blocks ([`PairSums`]), with the
//! room's own cross-spectrum, learned over blocks its caller says hold no
//! source ([`NoiseCross`]), subtracted where its caller hands it.
//!
//! `M` microphones; `B` frames per block; `X_m[k]` microphone `m`'s block
//! transform ([`crate::spectrum`]), bins `0..=B`; the band is bins
//! `k_0..=k_1`, `K` of them. A kept pair `p = (i, j)`, `i < j`; `Q` of them,
//! in the order a [`PairBand`] holds them.
//!
//! **The noise** is a one-pole average of the cross-spectrum over the blocks
//! handed to [`NoiseCross::learn`], with `a = 1 - 1/tau`, `tau` in blocks:
//!
//! ```text
//! first block learned:   N_p[k]  =  X_i[k] conj(X_j[k])
//! each later one:        N_p[k]  =  a N_p[k] + (1 - a) X_i[k] conj(X_j[k])
//! ```
//!
//! for every bin of the band and every kept pair.
//!
//! **A block's evidence.** A bin of the band is used in a block when it is
//! marked and no microphone's value in it is zero. For each used bin and kept
//! pair, with `N` the noise handed, or zero where none is:
//!
//! ```text
//! C_p[k]  +=  X_i[k] conj(X_j[k])  -  N_p[k]            W  +=  1 per used bin
//! ```
//!
//! `C` is a sum: a group's is its blocks' added, a reading's is its groups'
//! added ([`PairSums::add`]). Nothing is normalised before the sum, and the
//! values are kept in `f32`. Every value either type holds is finite: a
//! block or a sum that would make one not finite is refused, so what either
//! saves it restores. A sum is a value, not a place in a stream; what
//! it says about where is read by `pair_response`'s rules.
//!
//! Both types hold their values pair by pair, `K` per pair, pair `p` bin `k`
//! at `p K + k - k_0`; a slice of noise handed to [`PairSums::add_block`] is
//! laid out the same way.
//!
//! **Clocks.** [`PairSums`] reads a block's length and no index, keeps no
//! cursor and assumes nothing of the order of the blocks it is handed: a sum
//! under a label is handed some blocks of a stream and not others. This is in
//! place of `brenn_stage`'s convention 6. [`NoiseCross`] likewise reads no
//! index; its average weighs later blocks more, so it assumes the blocks come
//! in the stream's order, with any gaps between them. Both are on the
//! clock of the stream whose spectra they are handed, and read no rate.
//!
//! Nothing is allocated after `new`: no call of either type allocates, and a
//! save into a vector with room allocates nothing. No thread, no runtime.

use crate::spectrum::{Complex, MAX_BLOCK, Spectra, copy_complex, put_complex};
use brenn_stage::saved::{F32s, Put, Refused, Take};
use core::fmt;

/// The most microphones a band is of.
pub const MAX_MICS: usize = 64;

const SUMS_MARK: u32 = u32::from_le_bytes(*b"prs1");
const NOISE_MARK: u32 = u32::from_le_bytes(*b"nxs1");

/// The shape every block of evidence shares: microphones, the block's
/// length in frames, the band and the kept pairs, in order.
///
/// **Clocks.** `block` is a length in frames of the clock of the stream the
/// spectra are of; the band is of that block's bins. It reads no rate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairBand {
    mics: usize,
    block: usize,
    first_bin: usize,
    last_bin: usize,
    pairs: Vec<(usize, usize)>,
}

/// Why a block of evidence refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairError {
    /// The block is below 2 frames or above 32768, the longest block the
    /// block transform makes.
    Block,
    /// The band is not `1 <= first_bin <= last_bin <= block - 1`.
    Band,
    /// The microphones are not within `2..=64`.
    Mics { mics: usize },
    /// No pair is kept.
    NoPairs,
    /// Pair `index` is not `i < j < mics`.
    Pair { index: usize },
    /// Pair `index` names a pair named earlier.
    PairTwice { index: usize },
    /// A noise memory not finite or below 1 block.
    Memory,
    /// The spectra's channels are not the band's microphones.
    MicCount { expected: usize, got: usize },
    /// The spectra's span is not the band's block.
    BlockLength { expected: usize, got: u64 },
    /// The marks are not `block + 1` values.
    MarksLength { expected: usize, got: usize },
    /// Values (noise, or a state's contents) of another count than
    /// `Q K`.
    Length { expected: usize, got: usize },
    /// A value in the band, of the spectra, the noise or the contents set,
    /// is not finite.
    NonFinite,
    /// A sum of another band.
    OtherBand,
    /// The block or sum, each of its values finite, would make a value of
    /// the sum or of the noise's mean that is not finite.
    Overflow,
}

impl fmt::Display for PairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use PairError as E;
        match self {
            E::Block => write!(f, "a block of fewer than 2 or more than {MAX_BLOCK} frames"),
            E::Band => write!(f, "the band is not within the block's bins"),
            E::Mics { mics } => write!(f, "{mics} microphones, not 2 to {MAX_MICS}"),
            E::NoPairs => write!(f, "no pair of microphones is kept"),
            E::Pair { index } => write!(f, "pair {index} is not two microphones in order"),
            E::PairTwice { index } => write!(f, "pair {index} is named twice"),
            E::Memory => write!(
                f,
                "the noise memory is not a finite count of blocks of 1 or more"
            ),
            E::MicCount { expected, got } => write!(
                f,
                "spectra of {got} channels where there are {expected} microphones"
            ),
            E::BlockLength { expected, got } => {
                write!(f, "spectra of {got} frames where blocks are {expected}")
            }
            E::MarksLength { expected, got } => {
                write!(f, "{got} marks where there are {expected} bins")
            }
            E::Length { expected, got } => {
                write!(f, "{got} pair values where there are {expected}")
            }
            E::NonFinite => write!(f, "a value in the band is not finite"),
            E::OtherBand => write!(f, "a sum of another band"),
            E::Overflow => write!(
                f,
                "the block or sum would make a value held that is not finite"
            ),
        }
    }
}

impl std::error::Error for PairError {}

impl PairBand {
    /// The band of bins `first_bin..=last_bin` of blocks of `block` frames
    /// of `mics` microphones, keeping `pairs` in the order given. Refuses a
    /// block below 2 or above 32768, the longest block the block transform
    /// makes ([`PairError::Block`]), a band not within
    /// `1 <= first_bin <= last_bin <= block - 1` ([`PairError::Band`]),
    /// microphones not within `2..=64` ([`PairError::Mics`]), no pair
    /// ([`PairError::NoPairs`]), a pair not `i < j < mics`
    /// ([`PairError::Pair`]) and a pair named twice
    /// ([`PairError::PairTwice`]), in that order.
    pub fn new(
        mics: usize,
        block: usize,
        first_bin: usize,
        last_bin: usize,
        pairs: &[(usize, usize)],
    ) -> Result<PairBand, PairError> {
        if !(2..=MAX_BLOCK).contains(&block) {
            return Err(PairError::Block);
        }
        if !(1 <= first_bin && first_bin <= last_bin && last_bin < block) {
            return Err(PairError::Band);
        }
        if !(2..=MAX_MICS).contains(&mics) {
            return Err(PairError::Mics { mics });
        }
        if pairs.is_empty() {
            return Err(PairError::NoPairs);
        }
        for (index, &(i, j)) in pairs.iter().enumerate() {
            if !(i < j && j < mics) {
                return Err(PairError::Pair { index });
            }
            if pairs[..index].contains(&(i, j)) {
                return Err(PairError::PairTwice { index });
            }
        }
        Ok(PairBand {
            mics,
            block,
            first_bin,
            last_bin,
            pairs: pairs.to_vec(),
        })
    }

    /// The band keeping every pair, `(0, 1), (0, 2), …, (1, 2), …`. Refuses
    /// as [`PairBand::new`] does.
    pub fn all(
        mics: usize,
        block: usize,
        first_bin: usize,
        last_bin: usize,
    ) -> Result<PairBand, PairError> {
        let kept = mics.min(MAX_MICS);
        let pairs: Vec<(usize, usize)> = (0..kept)
            .flat_map(|i| (i + 1..kept).map(move |j| (i, j)))
            .collect();
        PairBand::new(mics, block, first_bin, last_bin, &pairs)
    }

    /// Microphones.
    pub fn mics(&self) -> usize {
        self.mics
    }

    /// Frames per block, of the spectra's stream's clock.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The band's first bin, `k_0`.
    pub fn first_bin(&self) -> usize {
        self.first_bin
    }

    /// The band's last bin, `k_1`.
    pub fn last_bin(&self) -> usize {
        self.last_bin
    }

    /// Bins of the band, `K`.
    pub fn bins(&self) -> usize {
        self.last_bin - self.first_bin + 1
    }

    /// The kept pairs, in order.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// Values of a sum or a noise of this band, `Q K`.
    pub fn len(&self) -> usize {
        self.pairs.len() * self.bins()
    }

    /// Whether a sum of this band holds no value; never, since a band keeps
    /// a pair and a bin.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes the band, for a restore's check.
    pub(crate) fn save(&self, put: &mut Put<'_>) {
        put.usize(self.mics);
        put.usize(self.block);
        put.usize(self.first_bin);
        put.usize(self.last_bin);
        put.usize(self.pairs.len());
        for &(i, j) in &self.pairs {
            put.usize(i);
            put.usize(j);
        }
    }

    /// Reads a band [`PairBand::save`] wrote and refuses one other than
    /// this, as [`Refused::Value`] `"pair band"`.
    pub(crate) fn check(&self, take: &mut Take<'_>) -> Result<(), Refused> {
        let other = Refused::Value { what: "pair band" };
        let head = [self.mics, self.block, self.first_bin, self.last_bin];
        for expected in head {
            if take.usize("pair band")? != expected {
                return Err(other);
            }
        }
        if take.usize("pair band")? != self.pairs.len() {
            return Err(other);
        }
        for &(i, j) in &self.pairs {
            if take.usize("pair band")? != i || take.usize("pair band")? != j {
                return Err(other);
            }
        }
        Ok(())
    }

    /// Refuses spectra of other channels or another block length, and a
    /// value in the band that is not finite.
    fn check_spectra(&self, spectra: &Spectra<'_>) -> Result<(), PairError> {
        if spectra.channels() != self.mics {
            return Err(PairError::MicCount {
                expected: self.mics,
                got: spectra.channels(),
            });
        }
        if spectra.span().len() != self.block as u64 {
            return Err(PairError::BlockLength {
                expected: self.block,
                got: spectra.span().len(),
            });
        }
        for c in 0..self.mics {
            if !spectra.channel(c)[self.first_bin..=self.last_bin]
                .iter()
                .all(|x| x.is_finite())
            {
                return Err(PairError::NonFinite);
            }
        }
        Ok(())
    }

    /// Every kept pair and band bin: its place in a sum's values, the pair
    /// and the bin.
    fn places(&self) -> impl Iterator<Item = (usize, (usize, usize), usize)> + '_ {
        let bins = self.bins();
        self.pairs.iter().enumerate().flat_map(move |(p, &pair)| {
            (self.first_bin..=self.last_bin).map(move |k| (p * bins + k - self.first_bin, pair, k))
        })
    }

    /// Refuses `values` of another count than `Q K`, or one not finite.
    fn check_values(&self, values: &[Complex]) -> Result<(), PairError> {
        if values.len() != self.len() {
            return Err(PairError::Length {
                expected: self.len(),
                got: values.len(),
            });
        }
        if !values.iter().all(|x| x.is_finite()) {
            return Err(PairError::NonFinite);
        }
        Ok(())
    }
}

/// The cross-spectrum of pair `(i, j)` at bin `k`: `X_i[k] conj(X_j[k])`.
fn cross(spectra: &Spectra<'_>, (i, j): (usize, usize), k: usize) -> Complex {
    spectra.channel(i)[k].mul(spectra.channel(j)[k].conj())
}

/// Hands `visit` each value a block adds, with its place in a sum: for each
/// marked bin of `band` at which no microphone's value is zero, every kept
/// pair's cross-spectrum less `noise`'s value. Stops where `visit` returns
/// false and returns `None`; otherwise returns the bins used.
fn block_values(
    band: &PairBand,
    spectra: &Spectra<'_>,
    marks: &[bool],
    noise: Option<&[Complex]>,
    mut visit: impl FnMut(usize, Complex) -> bool,
) -> Option<usize> {
    let bins = band.bins();
    let mut used = 0;
    for (k, &marked) in marks
        .iter()
        .enumerate()
        .take(band.last_bin + 1)
        .skip(band.first_bin)
    {
        let zero = (0..band.mics).any(|c| {
            let x = spectra.channel(c)[k];
            x.re == 0.0 && x.im == 0.0
        });
        if !marked || zero {
            continue;
        }
        used += 1;
        let i = k - band.first_bin;
        for (p, &pair) in band.pairs.iter().enumerate() {
            let at = p * bins + i;
            let mut value = cross(spectra, pair, k);
            if let Some(noise) = noise {
                value = value.sub(noise[at]);
            }
            if !visit(at, value) {
                return None;
            }
        }
    }
    Some(used)
}

/// Reads `2 len` saved floats as `len` finite complex values; refuses one
/// not finite as [`Refused::Value`] `what`.
pub(crate) fn saved_values<'a>(
    take: &mut Take<'a>,
    len: usize,
    what: &'static str,
) -> Result<F32s<'a>, Refused> {
    let floats = take.f32s(2 * len)?;
    if !floats.iter().all(f32::is_finite) {
        return Err(Refused::Value { what });
    }
    Ok(floats)
}

/// The evidence of some blocks: per kept pair and band bin, the sum of the
/// cross-spectrum less the noise, and the count of bins used, `W`.
///
/// **Clocks.** A value and not a place in a stream: it keeps no index and
/// no cursor, reads a block's length and no index, and assumes nothing of
/// the order of the blocks it is handed or of what lies between them. Its
/// blocks are of one stream's clock at the band's block length; it reads no
/// rate.
#[derive(Clone, Debug)]
pub struct PairSums {
    band: PairBand,
    values: Vec<Complex>,
    used: u64,
}

impl PairSums {
    /// An empty sum of `band`.
    pub fn new(band: &PairBand) -> PairSums {
        PairSums {
            band: band.clone(),
            values: vec![Complex::ZERO; band.len()],
            used: 0,
        }
    }

    /// The band.
    pub fn band(&self) -> &PairBand {
        &self.band
    }

    /// The sums, `Q K`, pair `p` bin `k` at `p K + k - k_0`.
    pub fn values(&self) -> &[Complex] {
        &self.values
    }

    /// Bins used, `W`, over every block added.
    pub fn used(&self) -> u64 {
        self.used
    }

    /// Empties the sum.
    pub fn clear(&mut self) {
        self.values.fill(Complex::ZERO);
        self.used = 0;
    }

    /// Adds one block and returns the bins it used: each marked bin of the
    /// band at which no microphone's value is zero adds every kept pair's
    /// cross-spectrum less `noise`'s value, and 1 to `W`.
    ///
    /// `marks` are `block + 1` values, one per bin. `noise` is `Q K` values
    /// laid out as [`PairSums::values`], [`NoiseCross::mean`] or a caller's
    /// own; `None` subtracts nothing. Refuses, changing nothing, spectra of
    /// channels other than the band's microphones
    /// ([`PairError::MicCount`]), of a span other than the band's block
    /// ([`PairError::BlockLength`]), marks of another count
    /// ([`PairError::MarksLength`]), noise of another count
    /// ([`PairError::Length`]), a value of the band, spectra or noise, that
    /// is not finite ([`PairError::NonFinite`]), and a block that would make
    /// a value of the sum not finite ([`PairError::Overflow`]). Every value
    /// the block adds is worked out and checked before any is added, so the
    /// block costs twice its `Q K` complex multiplies.
    ///
    /// **Clocks.** Reads the span's length and no index; the block may be
    /// any of the stream's, in any order with the others added.
    pub fn add_block(
        &mut self,
        spectra: Spectra<'_>,
        marks: &[bool],
        noise: Option<&[Complex]>,
    ) -> Result<usize, PairError> {
        let band = &self.band;
        band.check_spectra(&spectra)?;
        if marks.len() != band.block + 1 {
            return Err(PairError::MarksLength {
                expected: band.block + 1,
                got: marks.len(),
            });
        }
        if let Some(noise) = noise {
            band.check_values(noise)?;
        }
        let values = &mut self.values;
        if block_values(band, &spectra, marks, noise, |at, value| {
            values[at].add(value).is_finite()
        })
        .is_none()
        {
            return Err(PairError::Overflow);
        }
        let used = block_values(band, &spectra, marks, noise, |at, value| {
            values[at] = values[at].add(value);
            true
        })
        .expect("every value was checked");
        self.used = self.used.saturating_add(used as u64);
        Ok(used)
    }

    /// Adds another sum of the same band, its values and its `W`. Refuses,
    /// changing nothing, a sum of another band ([`PairError::OtherBand`])
    /// and one that would make a value not finite ([`PairError::Overflow`]).
    pub fn add(&mut self, other: &PairSums) -> Result<(), PairError> {
        if other.band != self.band {
            return Err(PairError::OtherBand);
        }
        self.add_values(&other.values, other.used)
    }

    /// Adds `values`, laid out as [`PairSums::values`] and of its count, and
    /// `used` bins. Refuses, changing nothing, one that would make a value
    /// not finite ([`PairError::Overflow`]).
    pub(crate) fn add_values(&mut self, values: &[Complex], used: u64) -> Result<(), PairError> {
        debug_assert_eq!(values.len(), self.values.len());
        if !self
            .values
            .iter()
            .zip(values)
            .all(|(sum, value)| sum.add(*value).is_finite())
        {
            return Err(PairError::Overflow);
        }
        for (sum, value) in self.values.iter_mut().zip(values) {
            *sum = sum.add(*value);
        }
        self.used = self.used.saturating_add(used);
        Ok(())
    }

    /// Sets the contents: `values`, `Q K` laid out as
    /// [`PairSums::values`], and `used` bins. Refuses values of another
    /// count ([`PairError::Length`]) and one not finite
    /// ([`PairError::NonFinite`]), changing nothing.
    pub fn set(&mut self, values: &[Complex], used: u64) -> Result<(), PairError> {
        self.band.check_values(values)?;
        self.values.copy_from_slice(values);
        self.used = used;
        Ok(())
    }

    /// Saves the sum by the layout rules of `brenn_stage::saved`: its mark,
    /// `prs1`; the band, for the check; `W`; the values, `re` then `im`.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(SUMS_MARK);
        self.band.save(put);
        put.u64(self.used);
        put_complex(put, &self.values);
    }

    /// Restores a sum [`PairSums::save`] saved of this band. Refuses another
    /// mark ([`Refused::Mark`]), bytes that end early ([`Refused::Short`]),
    /// another band ([`Refused::Value`] `"pair band"`) and a value not
    /// finite ([`Refused::Value`] `"pair sums"`). Everything is read before
    /// anything changes, so a refusal changes nothing; it allocates nothing.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let (used, values) = self.saved(&mut ahead)?;
        copy_complex(&values, &mut self.values);
        self.used = used;
        *take = ahead;
        Ok(())
    }

    /// Reads past a sum [`PairSums::save`] saved, refusing as
    /// [`PairSums::restore`] does and changing nothing of `self`.
    pub(crate) fn check(&self, take: &mut Take<'_>) -> Result<(), Refused> {
        self.saved(take).map(|_| ())
    }

    fn saved<'a>(&self, take: &mut Take<'a>) -> Result<(u64, F32s<'a>), Refused> {
        take.mark(SUMS_MARK)?;
        self.band.check(take)?;
        let used = take.u64()?;
        let values = saved_values(take, self.values.len(), "pair sums")?;
        Ok((used, values))
    }
}

/// The room's own cross-spectrum per kept pair and band bin: a one-pole
/// average over the blocks its caller hands it as holding no source.
///
/// **Clocks.** Reads a block's length and no index. Its average weighs later
/// blocks more, so it assumes the blocks it is handed come in the stream's
/// order, with any gaps between them; a gap is not detected and needs no
/// call. Its memory is in blocks learned, not in frames; it reads no rate.
#[derive(Clone, Debug)]
pub struct NoiseCross {
    band: PairBand,
    keep: f32,
    mean: Vec<Complex>,
    seen: u64,
}

impl NoiseCross {
    /// An average of nothing learned over `band`, with time constant
    /// `memory` blocks: each block after the first is learned at weight
    /// `1 / memory`. Refuses a memory not finite or below 1
    /// ([`PairError::Memory`]).
    pub fn new(band: &PairBand, memory: f32) -> Result<NoiseCross, PairError> {
        if !(memory.is_finite() && memory >= 1.0) {
            return Err(PairError::Memory);
        }
        Ok(NoiseCross {
            band: band.clone(),
            keep: 1.0 - 1.0 / memory,
            mean: vec![Complex::ZERO; band.len()],
            seen: 0,
        })
    }

    /// The band.
    pub fn band(&self) -> &PairBand {
        &self.band
    }

    /// Learns one block, every band bin of every kept pair: the first block
    /// learned is taken as the mean, each later one is averaged in. Refuses,
    /// changing nothing, what [`PairSums::add_block`] refuses of spectra,
    /// and a block that would make a value of the mean not finite
    /// ([`PairError::Overflow`]). Every new value is worked out and checked
    /// before any is kept, so the block costs twice its `Q K` complex
    /// multiplies.
    ///
    /// **Clocks.** Reads the span's length and no index; blocks are taken
    /// in the stream's order.
    pub fn learn(&mut self, spectra: Spectra<'_>) -> Result<(), PairError> {
        let band = &self.band;
        band.check_spectra(&spectra)?;
        let (seen, keep) = (self.seen, self.keep);
        let learned = |mean: Complex, value: Complex| {
            if seen == 0 {
                value
            } else {
                mean.scale(keep).add(value.scale(1.0 - keep))
            }
        };
        if !band
            .places()
            .all(|(at, pair, k)| learned(self.mean[at], cross(&spectra, pair, k)).is_finite())
        {
            return Err(PairError::Overflow);
        }
        for (at, pair, k) in band.places() {
            self.mean[at] = learned(self.mean[at], cross(&spectra, pair, k));
        }
        self.seen = self.seen.saturating_add(1);
        Ok(())
    }

    /// The mean, `Q K` laid out as [`PairSums::values`]; zero before a
    /// block is learned.
    pub fn mean(&self) -> &[Complex] {
        &self.mean
    }

    /// Blocks learned, saturating.
    pub fn seen(&self) -> u64 {
        self.seen
    }

    /// Forgets every block learned.
    pub fn forget(&mut self) {
        self.mean.fill(Complex::ZERO);
        self.seen = 0;
    }

    /// Sets the mean, `Q K` values, and the blocks learned. With `seen` 0
    /// the next block learned replaces the mean. Refuses values of another
    /// count ([`PairError::Length`]) and one not finite
    /// ([`PairError::NonFinite`]), changing nothing.
    pub fn set(&mut self, mean: &[Complex], seen: u64) -> Result<(), PairError> {
        self.band.check_values(mean)?;
        self.mean.copy_from_slice(mean);
        self.seen = seen;
        Ok(())
    }

    /// Saves the average by the layout rules of `brenn_stage::saved`: its
    /// mark, `nxs1`; the band, for the check; the blocks learned; the mean,
    /// `re` then `im`. The memory is configuration and is not saved.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(NOISE_MARK);
        self.band.save(put);
        put.u64(self.seen);
        put_complex(put, &self.mean);
    }

    /// Restores an average [`NoiseCross::save`] saved of this band. Refuses
    /// as [`PairSums::restore`] does, a value not finite as
    /// [`Refused::Value`] `"noise cross"`. A refusal changes nothing; it
    /// allocates nothing.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let (seen, mean) = self.saved(&mut ahead)?;
        copy_complex(&mean, &mut self.mean);
        self.seen = seen;
        *take = ahead;
        Ok(())
    }

    /// Reads past an average [`NoiseCross::save`] saved, refusing as
    /// [`NoiseCross::restore`] does and changing nothing of `self`.
    pub(crate) fn check(&self, take: &mut Take<'_>) -> Result<(), Refused> {
        self.saved(take).map(|_| ())
    }

    fn saved<'a>(&self, take: &mut Take<'a>) -> Result<(u64, F32s<'a>), Refused> {
        take.mark(NOISE_MARK)?;
        self.band.check(take)?;
        let seen = take.u64()?;
        let mean = saved_values(take, self.mean.len(), "noise cross")?;
        Ok((seen, mean))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::noise;
    use brenn_stage::{Span, StreamKey};

    const MICS: usize = 3;
    const BLOCK: usize = 16;
    const BINS: usize = BLOCK + 1;

    /// `blocks` blocks of random spectra, `MICS` channels of `BINS` bins.
    fn blocks(blocks: usize, seed: u64) -> Vec<Complex> {
        noise(2 * blocks * MICS * BINS, 1.0, seed)
            .chunks(2)
            .map(|pair| Complex::new(pair[0], pair[1]))
            .collect()
    }

    fn spectra(values: &[Complex], l: usize) -> Spectra<'_> {
        let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
        Spectra::new(
            StreamKey(1),
            span,
            MICS,
            &values[l * MICS * BINS..(l + 1) * MICS * BINS],
        )
        .unwrap()
    }

    fn band() -> PairBand {
        PairBand::new(MICS, BLOCK, 2, 9, &[(0, 2), (1, 2)]).unwrap()
    }

    fn bits(values: &[Complex]) -> Vec<(u32, u32)> {
        values
            .iter()
            .map(|x| (x.re.to_bits(), x.im.to_bits()))
            .collect()
    }

    fn saved(save: impl FnOnce(&mut Put<'_>)) -> Vec<u8> {
        let mut out = Vec::new();
        save(&mut Put::new(&mut out));
        out
    }

    #[test]
    fn a_band_refuses_each_bad_shape_in_order() {
        use PairError as E;
        assert_eq!(PairBand::new(3, 1, 1, 1, &[(0, 1)]), Err(E::Block));
        assert_eq!(
            PairBand::new(3, MAX_BLOCK + 1, 1, 1, &[(0, 1)]),
            Err(E::Block)
        );
        assert_eq!(PairBand::new(3, usize::MAX, 1, 1, &[(0, 1)]), Err(E::Block));
        assert!(PairBand::new(3, MAX_BLOCK, 1, 1, &[(0, 1)]).is_ok());
        assert_eq!(PairBand::new(3, 16, 0, 4, &[(0, 1)]), Err(E::Band));
        assert_eq!(PairBand::new(3, 16, 5, 4, &[(0, 1)]), Err(E::Band));
        assert_eq!(PairBand::new(3, 16, 1, 16, &[(0, 1)]), Err(E::Band));
        assert_eq!(
            PairBand::new(1, 16, 1, 15, &[(0, 1)]),
            Err(E::Mics { mics: 1 })
        );
        assert_eq!(
            PairBand::new(65, 16, 1, 15, &[(0, 1)]),
            Err(E::Mics { mics: 65 })
        );
        assert_eq!(PairBand::new(3, 16, 1, 15, &[]), Err(E::NoPairs));
        assert_eq!(
            PairBand::new(3, 16, 1, 15, &[(0, 1), (1, 1)]),
            Err(E::Pair { index: 1 })
        );
        assert_eq!(
            PairBand::new(3, 16, 1, 15, &[(2, 1)]),
            Err(E::Pair { index: 0 })
        );
        assert_eq!(
            PairBand::new(3, 16, 1, 15, &[(0, 3)]),
            Err(E::Pair { index: 0 })
        );
        assert_eq!(
            PairBand::new(3, 16, 1, 15, &[(0, 1), (1, 2), (0, 1)]),
            Err(E::PairTwice { index: 2 })
        );
        let band = PairBand::new(3, 16, 1, 15, &[(1, 2)]).unwrap();
        assert_eq!((band.bins(), band.len()), (15, 15));
    }

    #[test]
    fn all_keeps_every_pair_in_order() {
        let band = PairBand::all(4, 16, 1, 15).unwrap();
        assert_eq!(
            band.pairs(),
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        );
        assert_eq!(
            PairBand::all(1, 16, 1, 15),
            Err(PairError::Mics { mics: 1 })
        );
        assert_eq!(PairBand::all(4, 1, 1, 15), Err(PairError::Block));
    }

    #[test]
    fn a_block_adds_the_marked_bins_cross_products_less_the_noise() {
        let mut values = blocks(1, 7);
        // Microphone 1 at zero in bin 4.
        values[BINS + 4] = Complex::ZERO;
        let band = band();
        let noise: Vec<Complex> = noise(2 * band.len(), 0.1, 9)
            .chunks(2)
            .map(|pair| Complex::new(pair[0], pair[1]))
            .collect();
        let mut marks = [true; BINS];
        marks[6] = false;
        // Bins outside the band are marked and must add nothing.
        let mut sums = PairSums::new(&band);
        let used = sums
            .add_block(spectra(&values, 0), &marks, Some(&noise))
            .unwrap();
        // Bins 2..=9 less bin 4 (a zero) and bin 6 (unmarked).
        assert_eq!(used, 6);
        assert_eq!(sums.used(), 6);
        let mut plain = PairSums::new(&band);
        plain.add_block(spectra(&values, 0), &marks, None).unwrap();
        for (p, &(i, j)) in band.pairs().iter().enumerate() {
            for k in 2..=9 {
                let at = p * band.bins() + k - 2;
                let x = values[i * BINS + k].mul(values[j * BINS + k].conj());
                let (want, want_plain) = if k == 4 || k == 6 {
                    (Complex::ZERO, Complex::ZERO)
                } else {
                    (x.sub(noise[at]), x)
                };
                assert_eq!(sums.values()[at], want, "pair {p} bin {k}");
                assert_eq!(plain.values()[at], want_plain, "pair {p} bin {k}");
            }
        }
    }

    #[test]
    fn digital_silence_adds_nothing_against_any_noise() {
        let band = band();
        let values = vec![Complex::ZERO; MICS * BINS];
        let noise = vec![Complex::new(1.0, -1.0); band.len()];
        let mut sums = PairSums::new(&band);
        let used = sums
            .add_block(spectra(&values, 0), &[true; BINS], Some(&noise))
            .unwrap();
        assert_eq!((used, sums.used()), (0, 0));
        assert!(sums.values().iter().all(|x| *x == Complex::ZERO));
    }

    #[test]
    fn two_blocks_in_one_sum_equal_two_sums_added() {
        let values = blocks(2, 11);
        let band = band();
        let marks = [true; BINS];
        let mut one = PairSums::new(&band);
        one.add_block(spectra(&values, 0), &marks, None).unwrap();
        one.add_block(spectra(&values, 1), &marks, None).unwrap();
        let mut first = PairSums::new(&band);
        first.add_block(spectra(&values, 0), &marks, None).unwrap();
        let mut second = PairSums::new(&band);
        second.add_block(spectra(&values, 1), &marks, None).unwrap();
        first.add(&second).unwrap();
        assert_eq!(bits(one.values()), bits(first.values()));
        assert_eq!(one.used(), first.used());
        assert_eq!(one.used(), 16);
        first.clear();
        assert_eq!((first.used(), first.values()[0]), (0, Complex::ZERO));
    }

    #[test]
    fn each_refusal_of_a_sum_changes_nothing() {
        use PairError as E;
        let values = blocks(1, 13);
        let band = band();
        let marks = [true; BINS];
        let mut sums = PairSums::new(&band);
        sums.add_block(spectra(&values, 0), &marks, None).unwrap();
        let before = (bits(sums.values()), sums.used());
        let unchanged = |sums: &PairSums| {
            assert_eq!((bits(sums.values()), sums.used()), before);
        };

        let two = PairBand::new(2, BLOCK, 2, 9, &[(0, 1)]).unwrap();
        let narrow = Spectra::new(
            StreamKey(1),
            Span::from_len(0, BLOCK as u64).unwrap(),
            2,
            &values[..2 * BINS],
        )
        .unwrap();
        assert_eq!(
            sums.add_block(narrow, &marks, None),
            Err(E::MicCount {
                expected: 3,
                got: 2
            })
        );
        unchanged(&sums);
        let short = Spectra::new(
            StreamKey(1),
            Span::from_len(0, 8).unwrap(),
            MICS,
            &values[..MICS * 9],
        )
        .unwrap();
        assert_eq!(
            sums.add_block(short, &marks, None),
            Err(E::BlockLength {
                expected: BLOCK,
                got: 8
            })
        );
        unchanged(&sums);
        assert_eq!(
            sums.add_block(spectra(&values, 0), &marks[..BLOCK], None),
            Err(E::MarksLength {
                expected: BINS,
                got: BLOCK
            })
        );
        unchanged(&sums);
        let noise = vec![Complex::ZERO; band.len() - 1];
        assert_eq!(
            sums.add_block(spectra(&values, 0), &marks, Some(&noise)),
            Err(E::Length {
                expected: band.len(),
                got: band.len() - 1
            })
        );
        unchanged(&sums);
        let mut noise = vec![Complex::ZERO; band.len()];
        noise[3].im = f32::NAN;
        assert_eq!(
            sums.add_block(spectra(&values, 0), &marks, Some(&noise)),
            Err(E::NonFinite)
        );
        unchanged(&sums);
        let mut bad = values.clone();
        bad[2 * BINS + 9].re = f32::INFINITY;
        assert_eq!(
            sums.add_block(spectra(&bad, 0), &marks, None),
            Err(E::NonFinite)
        );
        unchanged(&sums);
        // A value not finite outside the band is not read.
        let mut outside = values.clone();
        outside[2 * BINS + 10].re = f32::NAN;
        assert!(sums.add_block(spectra(&outside, 0), &marks, None).is_ok());
        let mut sums = PairSums::new(&band);
        sums.add_block(spectra(&values, 0), &marks, None).unwrap();

        assert_eq!(sums.add(&PairSums::new(&two)), Err(E::OtherBand));
        unchanged(&sums);
        let other_pairs = PairBand::new(MICS, BLOCK, 2, 9, &[(1, 2), (0, 2)]).unwrap();
        assert_eq!(sums.add(&PairSums::new(&other_pairs)), Err(E::OtherBand));
        unchanged(&sums);
        assert_eq!(
            sums.set(&[Complex::ZERO; 3], 1),
            Err(E::Length {
                expected: band.len(),
                got: 3
            })
        );
        unchanged(&sums);
        let mut contents = vec![Complex::new(1.0, 2.0); band.len()];
        contents[0].re = f32::NEG_INFINITY;
        assert_eq!(sums.set(&contents, 1), Err(E::NonFinite));
        unchanged(&sums);
        contents[0].re = 3.0;
        sums.set(&contents, 41).unwrap();
        assert_eq!((sums.values(), sums.used()), (contents.as_slice(), 41));
    }

    #[test]
    fn a_value_that_would_not_be_finite_is_refused_changing_nothing() {
        let values = blocks(2, 19);
        let band = band();
        let marks = [true; BINS];
        // Finite spectra whose cross-spectrum of pair (1, 2) at the band's
        // last bin is beyond `f32::MAX`, after every other value is added.
        let mut loud = values.clone();
        loud[BINS + 9] = Complex::new(2e19, 0.0);
        loud[2 * BINS + 9] = Complex::new(2e19, 0.0);

        let mut sums = PairSums::new(&band);
        sums.add_block(spectra(&values, 0), &marks, None).unwrap();
        let before = (bits(sums.values()), sums.used());
        assert_eq!(
            sums.add_block(spectra(&loud, 0), &marks, None),
            Err(PairError::Overflow)
        );
        assert_eq!((bits(sums.values()), sums.used()), before);
        let mut large = PairSums::new(&band);
        large
            .set(&vec![Complex::new(2e38, 0.0); band.len()], 1)
            .unwrap();
        let held = bits(large.values());
        assert_eq!(large.add(&large.clone()), Err(PairError::Overflow));
        assert_eq!(bits(large.values()), held);

        let mut noise = NoiseCross::new(&band, 8.0).unwrap();
        assert_eq!(noise.learn(spectra(&loud, 0)), Err(PairError::Overflow));
        assert_eq!(
            (bits(noise.mean()), noise.seen()),
            (bits(&[Complex::ZERO; 16]), 0)
        );
        noise.learn(spectra(&values, 1)).unwrap();
        let learned = (bits(noise.mean()), noise.seen());
        assert_eq!(noise.learn(spectra(&loud, 0)), Err(PairError::Overflow));
        assert_eq!((bits(noise.mean()), noise.seen()), learned);
        // What is held restores, and a block is still added against it.
        let mut again = NoiseCross::new(&band, 8.0).unwrap();
        again
            .restore(&mut Take::new(&saved(|put| noise.save(put))))
            .unwrap();
        assert!(
            sums.add_block(spectra(&values, 1), &marks, Some(again.mean()))
                .is_ok()
        );
    }

    #[test]
    fn the_first_block_learned_is_the_mean_and_a_steady_field_is_converged_to() {
        let values = blocks(1, 17);
        let band = band();
        let mut noise = NoiseCross::new(&band, 8.0).unwrap();
        assert_eq!(noise.seen(), 0);
        assert!(noise.mean().iter().all(|x| *x == Complex::ZERO));
        noise.learn(spectra(&values, 0)).unwrap();
        assert_eq!(noise.seen(), 1);
        let mut once = PairSums::new(&band);
        once.add_block(spectra(&values, 0), &[true; BINS], None)
            .unwrap();
        assert_eq!(bits(noise.mean()), bits(once.values()));

        // A steady field: every block the same spectra, after one other.
        let other = blocks(1, 19);
        let mut noise = NoiseCross::new(&band, 8.0).unwrap();
        noise.learn(spectra(&other, 0)).unwrap();
        for _ in 0..400 {
            noise.learn(spectra(&values, 0)).unwrap();
        }
        assert_eq!(noise.seen(), 401);
        for (mean, want) in noise.mean().iter().zip(once.values()) {
            assert!(mean.sub(*want).norm() <= 1e-4 * (1.0 + want.norm()));
        }
        // One block more moves the mean by a weight of 1/8.
        let before = noise.mean().to_vec();
        noise.learn(spectra(&other, 0)).unwrap();
        let mut first = PairSums::new(&band);
        first
            .add_block(spectra(&other, 0), &[true; BINS], None)
            .unwrap();
        for ((after, was), x) in noise.mean().iter().zip(&before).zip(first.values()) {
            let want = was.scale(0.875).add(x.scale(0.125));
            assert!(after.sub(want).norm() <= 1e-6 * (1.0 + want.norm()));
        }
    }

    #[test]
    fn a_noise_learns_every_band_bin_whatever_its_values() {
        let mut values = blocks(1, 23);
        values[4] = Complex::ZERO;
        let band = band();
        let mut noise = NoiseCross::new(&band, 2.0).unwrap();
        noise.learn(spectra(&values, 0)).unwrap();
        let at = 4 - 2;
        // Pair (0, 2) at bin 4 is zero; pair (1, 2) is not.
        assert_eq!(noise.mean()[at], Complex::ZERO);
        assert_ne!(noise.mean()[band.bins() + at], Complex::ZERO);
    }

    #[test]
    fn a_noise_is_set_forgotten_and_refuses_changing_nothing() {
        use PairError as E;
        let band = band();
        assert_eq!(NoiseCross::new(&band, 0.5).err(), Some(E::Memory));
        assert_eq!(NoiseCross::new(&band, f32::NAN).err(), Some(E::Memory));
        assert_eq!(NoiseCross::new(&band, f32::INFINITY).err(), Some(E::Memory));
        let values = blocks(1, 29);
        let mut noise = NoiseCross::new(&band, 1.0).unwrap();
        noise.learn(spectra(&values, 0)).unwrap();
        let before = (bits(noise.mean()), noise.seen());
        let mut bad = values.clone();
        bad[BINS + 5].im = f32::NAN;
        assert_eq!(noise.learn(spectra(&bad, 0)), Err(E::NonFinite));
        assert_eq!(
            noise.set(&[Complex::ZERO], 3),
            Err(E::Length {
                expected: band.len(),
                got: 1
            })
        );
        let mut contents = vec![Complex::new(0.5, 0.25); band.len()];
        contents[1].re = f32::NAN;
        assert_eq!(noise.set(&contents, 3), Err(E::NonFinite));
        assert_eq!((bits(noise.mean()), noise.seen()), before);
        contents[1].re = 0.5;
        noise.set(&contents, 3).unwrap();
        assert_eq!((noise.mean(), noise.seen()), (contents.as_slice(), 3));
        noise.forget();
        assert_eq!(noise.seen(), 0);
        assert!(noise.mean().iter().all(|x| *x == Complex::ZERO));
        // Memory 1 keeps nothing of the past: each block learned is the mean.
        noise.learn(spectra(&values, 0)).unwrap();
        let other = blocks(1, 31);
        noise.learn(spectra(&other, 0)).unwrap();
        let mut last = PairSums::new(&band);
        last.add_block(spectra(&other, 0), &[true; BINS], None)
            .unwrap();
        assert_eq!(bits(noise.mean()), bits(last.values()));
    }

    #[test]
    fn a_clone_and_a_restored_state_continue_as_the_original() {
        let values = blocks(8, 37);
        let band = band();
        let mut marks = [true; BINS];
        marks[3] = false;
        let mut sums = PairSums::new(&band);
        let mut noise = NoiseCross::new(&band, 4.0).unwrap();
        for l in 0..4 {
            sums.add_block(spectra(&values, l), &marks, Some(noise.mean()))
                .unwrap();
            noise.learn(spectra(&values, l)).unwrap();
        }
        let saved_sums = saved(|put| sums.save(put));
        let saved_noise = saved(|put| noise.save(put));
        let mut cloned = (sums.clone(), noise.clone());
        let mut restored = (PairSums::new(&band), NoiseCross::new(&band, 4.0).unwrap());
        let mut take = Take::new(&saved_sums);
        restored.0.restore(&mut take).unwrap();
        take.finish().unwrap();
        let mut take = Take::new(&saved_noise);
        restored.1.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(|put| restored.0.save(put)), saved_sums);
        assert_eq!(saved(|put| restored.1.save(put)), saved_noise);
        for l in 4..8 {
            for (s, n) in [
                (&mut sums, &mut noise),
                (&mut cloned.0, &mut cloned.1),
                (&mut restored.0, &mut restored.1),
            ] {
                s.add_block(spectra(&values, l), &marks, Some(n.mean()))
                    .unwrap();
                n.learn(spectra(&values, l)).unwrap();
            }
        }
        for (s, n) in [(&cloned.0, &cloned.1), (&restored.0, &restored.1)] {
            assert_eq!(bits(s.values()), bits(sums.values()));
            assert_eq!(s.used(), sums.used());
            assert_eq!(bits(n.mean()), bits(noise.mean()));
            assert_eq!(n.seen(), noise.seen());
        }
    }

    #[test]
    fn a_restore_refuses_bad_bytes_changing_nothing() {
        let values = blocks(1, 41);
        let band = band();
        let mut sums = PairSums::new(&band);
        sums.add_block(spectra(&values, 0), &[true; BINS], None)
            .unwrap();
        let mut noise = NoiseCross::new(&band, 4.0).unwrap();
        noise.learn(spectra(&values, 0)).unwrap();
        let good_sums = saved(|put| sums.save(put));
        let good_noise = saved(|put| noise.save(put));

        let mut target = PairSums::new(&band);
        target
            .set(&vec![Complex::new(1.0, 1.0); band.len()], 5)
            .unwrap();
        let before = saved(|put| target.save(put));
        let refuse = |target: &mut PairSums, bytes: &[u8], want: Refused| {
            assert_eq!(target.restore(&mut Take::new(bytes)), Err(want));
            assert_eq!(saved(|put| target.save(put)), before);
        };
        refuse(
            &mut target,
            &good_noise,
            Refused::Mark {
                expected: SUMS_MARK,
                found: NOISE_MARK,
            },
        );
        let cut = &good_sums[..good_sums.len() - 1];
        assert!(matches!(
            target.restore(&mut Take::new(cut)),
            Err(Refused::Short { .. })
        ));
        assert_eq!(saved(|put| target.save(put)), before);
        let other = PairBand::new(MICS, BLOCK, 2, 9, &[(0, 1), (1, 2)]).unwrap();
        let mut elsewhere = PairSums::new(&other);
        assert_eq!(
            elsewhere.restore(&mut Take::new(&good_sums)),
            Err(Refused::Value { what: "pair band" })
        );
        assert_eq!(elsewhere.used(), 0);
        let mut nan = good_sums.clone();
        let at = nan.len() - 4;
        nan[at..].copy_from_slice(&f32::NAN.to_le_bytes());
        refuse(&mut target, &nan, Refused::Value { what: "pair sums" });

        let mut target = NoiseCross::new(&band, 4.0).unwrap();
        assert_eq!(
            target.restore(&mut Take::new(&good_sums)),
            Err(Refused::Mark {
                expected: NOISE_MARK,
                found: SUMS_MARK
            })
        );
        let mut nan = good_noise.clone();
        let at = nan.len() - 8;
        nan[at..at + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            target.restore(&mut Take::new(&nan)),
            Err(Refused::Value {
                what: "noise cross"
            })
        );
        let mut elsewhere = NoiseCross::new(&other, 4.0).unwrap();
        assert_eq!(
            elsewhere.restore(&mut Take::new(&good_noise)),
            Err(Refused::Value { what: "pair band" })
        );
        assert_eq!(target.seen(), 0);
        assert!(target.mean().iter().all(|x| *x == Complex::ZERO));
    }
}
