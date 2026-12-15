//! The memory of recent groups of direction evidence and the rule that sums
//! them for a reading ([`Tally`]).
//!
//! A group is a [`PairSums`] its caller filled from some blocks, with the
//! span those blocks cover and, optionally, the group's own place: where the
//! group's sums read alone, as `pair_response`'s scans give it. A tally keeps
//! the last `window` groups of one label. It holds no label, no layout and no
//! calibration: a caller keeps one tally per label, and reads where the
//! evidence says a source is by `pair_response`'s rules over the sums a
//! reading hands out.
//!
//! **Voters.** A group *votes* where its sums used at least `min_marked`
//! bins (`W`, [`PairSums::used`]). A voter's values, `W` and own place are
//! kept; a group that does not vote keeps its span and `W` alone, so every
//! group covers its span whether or not it voted.
//!
//! **A reading** over the last `n` groups, or those held where fewer: its
//! span runs from the first group's start to the last group's end, and it
//! counts the groups and the voters. Where the voters are at least
//! `min_voters`, their sums are added, oldest first, into the caller's
//! [`PairSums`]; otherwise that is left empty. A reading changes nothing
//! held, so readings overlap. The sum is in `f32` in a fixed order, so a
//! clone and a restored tally read to the bit.
//!
//! **Clocks.** The groups' spans are of one stream's clock in one epoch, each
//! starting where the last ended: [`Tally::push`] refuses one that does not,
//! and the first after [`Tally::new`] or [`Tally::lost`] anchors.
//! [`Tally::lost`] states a discontinuity and drops every group. It takes
//! groups' spans and sums and no frames; the spans' frames are not read and
//! their lengths are not compared. It reads no rate and compares no stream key.
//!
//! **Memory.** Everything is allocated in [`Tally::new`]: `window (8 Q K +
//! S)` bytes, `Q K` the band's values ([`PairBand::len`]) at 8 bytes each and
//! `S` the size of a group's slot without its values, its span, its `W` and
//! its own place: 104 bytes on a target whose `usize` is 64 bits. Nothing is
//! allocated after `new`: no call allocates, and a save into a vector with
//! room allocates nothing. No thread, no runtime.

use crate::pair_spectra::{PairBand, PairError, PairSums, saved_values};
use crate::region::Region;
use crate::spectrum::{Complex, copy_complex, put_complex};
use brenn_stage::Span;
use brenn_stage::saved::{F32s, Put, Refused, Take};
use core::fmt;

/// The most groups a tally keeps.
pub const MAX_WINDOW: usize = 4096;

const TALLY_MARK: u32 = u32::from_le_bytes(*b"tly1");

/// How a [`Tally`] is configured.
///
/// **Clocks.** Counts of groups and of bins; no frames and no rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TallyConfig {
    /// The groups kept, `1..=4096`.
    pub window: usize,
    /// The bins a group's sums must have used to vote, at least 1.
    pub min_marked: u64,
    /// The voters a reading needs to be summed, `1..=window`.
    pub min_voters: usize,
}

/// Why a [`Tally`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TallyError {
    /// The window is not within `1..=4096`.
    Window,
    /// `min_marked` is 0.
    MinMarked,
    /// `min_voters` is not within `1..=window`.
    MinVoters,
    /// Sums of another band than the tally's.
    OtherBand,
    /// A group's span does not start where the last group's ended, at
    /// `expected`.
    Gap { expected: u64, start: u64 },
    /// A reading over 0 groups or more than the window.
    Groups { groups: usize },
    /// The voters' sum would hold a value that is not finite.
    Overflow,
}

impl fmt::Display for TallyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use TallyError as E;
        match self {
            E::Window => write!(f, "a window not of 1 to {MAX_WINDOW} groups"),
            E::MinMarked => write!(f, "a group votes from no bin"),
            E::MinVoters => write!(f, "the voters a reading needs are not 1 to the window"),
            E::OtherBand => write!(f, "sums of another band"),
            E::Gap { expected, start } => write!(
                f,
                "a group starting at frame {start} where the last ended at {expected}"
            ),
            E::Groups { groups } => {
                write!(f, "a reading over {groups} groups, not 1 to the window")
            }
            E::Overflow => write!(f, "the voters' sum would hold a value not finite"),
        }
    }
}

impl std::error::Error for TallyError {}

/// What a reading covered.
///
/// **Clocks.** `span` is of the groups' stream's clock, from the first
/// group's start to the last group's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// The frames the reading's groups cover.
    pub span: Span,
    /// The groups read.
    pub groups: usize,
    /// The groups among them that voted.
    pub voters: usize,
    /// Whether the voters were at least `min_voters` and their sums were
    /// added into the reading's [`PairSums`].
    pub summed: bool,
}

/// One group held, as [`Tally::groups`] hands it out.
///
/// **Clocks.** `span` is of the groups' stream's clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group<'a> {
    /// The frames the group covers.
    pub span: Span,
    /// The bins its sums used, `W`.
    pub used: u64,
    /// Its sums, laid out as [`PairSums::values`], where it voted.
    pub values: Option<&'a [Complex]>,
    /// Its own place, where it voted and its caller gave one.
    pub own: Option<Region>,
}

/// A group's slot without its values.
#[derive(Clone, Copy, Debug)]
struct Slot {
    span: Span,
    used: u64,
    own: Option<Region>,
}

/// The last `window` groups of one label's evidence.
#[derive(Clone, Debug)]
pub struct Tally {
    band: PairBand,
    config: TallyConfig,
    /// `window` slots, `held` of them in use, the oldest at `first`.
    slots: Vec<Slot>,
    /// `window` groups' values, `Q K` per slot.
    values: Vec<Complex>,
    first: usize,
    held: usize,
}

impl Tally {
    /// A tally of nothing over `band`. Refuses, in the order of the fields,
    /// a window not within `1..=4096` ([`TallyError::Window`]), a
    /// `min_marked` of 0 ([`TallyError::MinMarked`]) and a `min_voters` not
    /// within `1..=window` ([`TallyError::MinVoters`]).
    pub fn new(band: &PairBand, config: TallyConfig) -> Result<Tally, TallyError> {
        if !(1..=MAX_WINDOW).contains(&config.window) {
            return Err(TallyError::Window);
        }
        if config.min_marked == 0 {
            return Err(TallyError::MinMarked);
        }
        if !(1..=config.window).contains(&config.min_voters) {
            return Err(TallyError::MinVoters);
        }
        let empty = Slot {
            span: Span::new(0, 0).expect("an empty span"),
            used: 0,
            own: None,
        };
        Ok(Tally {
            band: band.clone(),
            config,
            slots: vec![empty; config.window],
            values: vec![Complex::ZERO; config.window * band.len()],
            first: 0,
            held: 0,
        })
    }

    /// The band.
    pub fn band(&self) -> &PairBand {
        &self.band
    }

    /// The configuration.
    pub fn config(&self) -> TallyConfig {
        self.config
    }

    /// The groups held, at most the window.
    pub fn held(&self) -> usize {
        self.held
    }

    /// Keeps one group, the oldest held dropped where the window is full,
    /// and returns whether it voted: `sums.used()` at least `min_marked`. A
    /// voter's values, `W` and `own` are kept; a group that does not vote
    /// keeps its span and `W`, and `own` is not kept. Refuses, changing
    /// nothing, sums of another band ([`TallyError::OtherBand`]) and a span
    /// that does not start where the last group's ended
    /// ([`TallyError::Gap`]).
    ///
    /// **Clocks.** `span` is of the groups' stream's clock in the epoch of
    /// the groups held; the first after `new` or [`Tally::lost`] anchors.
    pub fn push(
        &mut self,
        span: Span,
        sums: &PairSums,
        own: Option<Region>,
    ) -> Result<bool, TallyError> {
        if sums.band() != &self.band {
            return Err(TallyError::OtherBand);
        }
        if let Some(last) = self.newest()
            && span.start() != last.span.end()
        {
            return Err(TallyError::Gap {
                expected: last.span.end(),
                start: span.start(),
            });
        }
        let window = self.config.window;
        let at = if self.held < window {
            self.held += 1;
            (self.first + self.held - 1) % window
        } else {
            let at = self.first;
            self.first = (self.first + 1) % window;
            at
        };
        let voted = sums.used() >= self.config.min_marked;
        self.slots[at] = Slot {
            span,
            used: sums.used(),
            own: if voted { own } else { None },
        };
        let len = self.band.len();
        if voted {
            self.values[at * len..(at + 1) * len].copy_from_slice(sums.values());
        }
        Ok(voted)
    }

    /// Reads the last `groups` groups, or those held where fewer: `None`
    /// with none held. `into` is cleared, and where the groups' voters are at
    /// least `min_voters` it is set to their sum, oldest first, and the
    /// reading is `summed`. Changes nothing held. Refuses `groups` of 0 or
    /// above the window ([`TallyError::Groups`]) and `into` of another band
    /// ([`TallyError::OtherBand`]), changing nothing, `into` included; and,
    /// leaving `into` empty, a sum that would hold a value not finite
    /// ([`TallyError::Overflow`]).
    ///
    /// **Clocks.** The reading's span is of the groups' stream's clock.
    pub fn read(&self, groups: usize, into: &mut PairSums) -> Result<Option<Reading>, TallyError> {
        if groups == 0 || groups > self.config.window {
            return Err(TallyError::Groups { groups });
        }
        if into.band() != &self.band {
            return Err(TallyError::OtherBand);
        }
        into.clear();
        let n = groups.min(self.held);
        if n == 0 {
            return Ok(None);
        }
        let voters = self.groups(n).filter(|g| g.values.is_some()).count();
        let summed = voters >= self.config.min_voters;
        if summed {
            for group in self.groups(n) {
                if let Some(values) = group.values {
                    into.add_values(values, group.used).map_err(|e| {
                        debug_assert_eq!(e, PairError::Overflow);
                        into.clear();
                        TallyError::Overflow
                    })?;
                }
            }
        }
        let start = self.groups(n).next().expect("a group").span.start();
        let end = self.newest().expect("a group").span.end();
        Ok(Some(Reading {
            span: Span::new(start, end).expect("groups held continue"),
            groups: n,
            voters,
            summed,
        }))
    }

    /// The last `groups` groups, or those held where fewer, oldest first:
    /// the groups [`Tally::read`] reads over that many.
    pub fn groups(&self, groups: usize) -> impl Iterator<Item = Group<'_>> {
        let n = groups.min(self.held);
        let skip = self.held - n;
        let len = self.band.len();
        (skip..self.held).map(move |i| {
            let at = (self.first + i) % self.config.window;
            let slot = &self.slots[at];
            let voted = slot.used >= self.config.min_marked;
            Group {
                span: slot.span,
                used: slot.used,
                values: voted.then(|| &self.values[at * len..(at + 1) * len]),
                own: slot.own,
            }
        })
    }

    /// Drops every group: the stream had a discontinuity, and the next
    /// group's span anchors.
    pub fn lost(&mut self) {
        self.first = 0;
        self.held = 0;
    }

    /// The newest group's slot.
    fn newest(&self) -> Option<&Slot> {
        (self.held > 0).then(|| &self.slots[(self.first + self.held - 1) % self.config.window])
    }

    /// Saves the tally by the layout rules of `brenn_stage::saved`: its
    /// mark, `tly1`; the band and the configuration, for the check; the
    /// groups held; then each group, oldest first: its span, `W`, its own
    /// place as an option of a [`Region`] and, where it voted, its values,
    /// `re` then `im`.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(TALLY_MARK);
        self.band.save(put);
        put.usize(self.config.window);
        put.u64(self.config.min_marked);
        put.usize(self.config.min_voters);
        put.usize(self.held);
        for group in self.groups(self.held) {
            put.span(group.span);
            put.u64(group.used);
            put.option(group.own, |put, own| own.save(put));
            if let Some(values) = group.values {
                put_complex(put, values);
            }
        }
    }

    /// Restores a tally [`Tally::save`] saved of this band and
    /// configuration. Refuses another mark ([`Refused::Mark`]), bytes that
    /// end early ([`Refused::Short`]), another band ([`Refused::Value`]
    /// `"pair band"`), another configuration (`"tally config"`), more groups
    /// than the window (`"tally groups"`), a span that does not start where
    /// the last ended (`"tally span"`), an own place on a group that did
    /// not vote (`"tally own"`), a region [`Region::restored`] refuses, and a
    /// value not finite (`"tally values"`). Everything is read before
    /// anything changes, so a refusal changes nothing; it allocates nothing.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let held = saved_groups(&self.band, self.config, &mut ahead, |_, _, _| Ok(()))?;
        let len = self.band.len();
        let (slots, values) = (&mut self.slots, &mut self.values);
        saved_groups(
            &self.band,
            self.config,
            &mut take.clone(),
            |i, slot, saved| {
                slots[i] = slot;
                if let Some(saved) = saved {
                    copy_complex(saved, &mut values[i * len..(i + 1) * len]);
                }
                Ok(())
            },
        )
        .expect("read once already");
        self.first = 0;
        self.held = held;
        *take = ahead;
        Ok(())
    }

    /// Reads past a tally [`Tally::save`] saved, refusing as
    /// [`Tally::restore`] does and an own place `places` does not accept
    /// (`"tally own"`), changing nothing of `self`. Returns the newest
    /// group's end, `None` with no group held.
    pub(crate) fn check(
        &self,
        take: &mut Take<'_>,
        mut places: impl FnMut(&Region) -> bool,
    ) -> Result<Option<u64>, Refused> {
        let mut newest = None;
        saved_groups(&self.band, self.config, take, |_, slot, _| {
            if slot.own.as_ref().is_some_and(|own| !places(own)) {
                return Err(Refused::Value { what: "tally own" });
            }
            newest = Some(slot.span.end());
            Ok(())
        })?;
        Ok(newest)
    }
}

/// Reads a tally of `band` and `config` that [`Tally::save`] saved, handing
/// each group to `keep` with its index from the oldest, and returns the
/// groups held; refuses what `keep` refuses.
fn saved_groups<'a>(
    band: &PairBand,
    config: TallyConfig,
    take: &mut Take<'a>,
    mut keep: impl FnMut(usize, Slot, Option<&F32s<'a>>) -> Result<(), Refused>,
) -> Result<usize, Refused> {
    take.mark(TALLY_MARK)?;
    band.check(take)?;
    let saved = TallyConfig {
        window: take.usize("tally config")?,
        min_marked: take.u64()?,
        min_voters: take.usize("tally config")?,
    };
    if saved != config {
        return Err(Refused::Value {
            what: "tally config",
        });
    }
    let held = take.usize("tally groups")?;
    if held > config.window {
        return Err(Refused::Value {
            what: "tally groups",
        });
    }
    let mut end = None;
    for i in 0..held {
        let span = take.span()?;
        if end.is_some_and(|end| span.start() != end) {
            return Err(Refused::Value { what: "tally span" });
        }
        end = Some(span.end());
        let used = take.u64()?;
        let own = take.option("tally own", Region::restored)?;
        let voted = used >= config.min_marked;
        if own.is_some() && !voted {
            return Err(Refused::Value { what: "tally own" });
        }
        let values = if voted {
            Some(saved_values(take, band.len(), "tally values")?)
        } else {
            None
        };
        keep(i, Slot { span, used, own }, values.as_ref())?;
    }
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::Cone;

    const MICS: usize = 3;
    const BLOCK: usize = 16;
    const GROUP: u64 = 32;

    fn band() -> PairBand {
        PairBand::new(MICS, BLOCK, 2, 6, &[(0, 1), (1, 2)]).unwrap()
    }

    fn config() -> TallyConfig {
        TallyConfig {
            window: 4,
            min_marked: 3,
            min_voters: 2,
        }
    }

    /// A group's sums whose every value is `(seed, -seed / 4)` scaled by its
    /// place, with `used` bins.
    fn sums(seed: f32, used: u64) -> PairSums {
        let band = band();
        let values: Vec<Complex> = (0..band.len())
            .map(|i| Complex::new(seed * (i + 1) as f32, -seed / 4.0 + i as f32 * 0.125))
            .collect();
        let mut sums = PairSums::new(&band);
        sums.set(&values, used).unwrap();
        sums
    }

    fn span(group: u64) -> Span {
        Span::from_len(group * GROUP, GROUP).unwrap()
    }

    fn own(angle_deg: f32) -> Region {
        Cone::new([0.0; 3], [1.0, 0.0, 0.0], angle_deg.to_radians(), 0.0)
            .unwrap()
            .into()
    }

    fn bits(sums: &PairSums) -> Vec<(u32, u32)> {
        sums.values()
            .iter()
            .map(|x| (x.re.to_bits(), x.im.to_bits()))
            .collect()
    }

    /// The sum of `groups`, oldest first, as `PairSums::add` makes it.
    fn summed(groups: &[&PairSums]) -> PairSums {
        let mut out = PairSums::new(&band());
        for g in groups {
            out.add(g).unwrap();
        }
        out
    }

    #[test]
    fn new_refuses_each_field_in_order() {
        let at = |window, min_marked, min_voters| {
            Tally::new(
                &band(),
                TallyConfig {
                    window,
                    min_marked,
                    min_voters,
                },
            )
            .err()
        };
        assert_eq!(at(0, 0, 0), Some(TallyError::Window));
        assert_eq!(at(MAX_WINDOW + 1, 1, 1), Some(TallyError::Window));
        assert_eq!(at(4, 0, 0), Some(TallyError::MinMarked));
        assert_eq!(at(4, 1, 0), Some(TallyError::MinVoters));
        assert_eq!(at(4, 1, 5), Some(TallyError::MinVoters));
        assert_eq!(at(4, 1, 4), None);
        assert_eq!(at(MAX_WINDOW, 1, 1), None);
    }

    #[test]
    fn a_group_votes_from_min_marked_used_bins_and_not_below() {
        let mut t = Tally::new(&band(), config()).unwrap();
        assert!(!t.push(span(0), &sums(1.0, 2), Some(own(10.0))).unwrap());
        assert!(t.push(span(1), &sums(2.0, 3), Some(own(20.0))).unwrap());
        let held: Vec<Group<'_>> = t.groups(4).collect();
        assert_eq!(held.len(), 2);
        assert_eq!((held[0].span, held[0].used), (span(0), 2));
        assert_eq!((held[0].values, held[0].own), (None, None));
        assert_eq!((held[1].span, held[1].used), (span(1), 3));
        assert_eq!(held[1].values, Some(sums(2.0, 3).values()));
        assert_eq!(held[1].own, Some(own(20.0)));
    }

    #[test]
    fn a_reading_sums_exactly_its_voters_and_needs_min_voters() {
        let mut t = Tally::new(&band(), config()).unwrap();
        let (a, b, c) = (sums(1.0, 5), sums(0.5, 1), sums(3.0, 4));
        t.push(span(0), &a, None).unwrap();
        t.push(span(1), &b, None).unwrap();
        let mut into = sums(9.0, 9);
        let r = t.read(2, &mut into).unwrap().unwrap();
        assert_eq!(
            r,
            Reading {
                span: Span::new(0, 2 * GROUP).unwrap(),
                groups: 2,
                voters: 1,
                summed: false,
            }
        );
        assert_eq!(bits(&into), bits(&PairSums::new(&band())));
        assert_eq!(into.used(), 0);

        t.push(span(2), &c, None).unwrap();
        let r = t.read(3, &mut into).unwrap().unwrap();
        assert_eq!((r.groups, r.voters, r.summed), (3, 2, true));
        assert_eq!(r.span, Span::new(0, 3 * GROUP).unwrap());
        assert_eq!(bits(&into), bits(&summed(&[&a, &c])));
        assert_eq!(into.used(), 9);
    }

    #[test]
    fn readings_change_nothing_overlap_and_cover_what_is_held() {
        let mut t = Tally::new(&band(), config()).unwrap();
        let mut into = PairSums::new(&band());
        assert_eq!(t.read(4, &mut into).unwrap(), None);
        let groups: Vec<PairSums> = (0..3).map(|g| sums(1.0 + g as f32, 3)).collect();
        for (g, s) in groups.iter().enumerate() {
            t.push(span(g as u64), s, Some(own(g as f32))).unwrap();
        }
        let before = t.clone();
        let wide = t.read(4, &mut into).unwrap().unwrap();
        assert_eq!(
            (wide.groups, wide.span),
            (3, Span::new(0, 3 * GROUP).unwrap())
        );
        assert_eq!(
            bits(&into),
            bits(&summed(&[&groups[0], &groups[1], &groups[2]]))
        );
        let last = t.read(2, &mut into).unwrap().unwrap();
        assert_eq!(last.span, Span::new(GROUP, 3 * GROUP).unwrap());
        assert_eq!(bits(&into), bits(&summed(&[&groups[1], &groups[2]])));
        let again = t.read(4, &mut into).unwrap().unwrap();
        assert_eq!(again, wide);
        assert_eq!(t.held(), before.held());
        assert!(t.groups(4).eq(before.groups(4)));
        assert_eq!(
            t.groups(2).map(|g| g.own).collect::<Vec<_>>(),
            [Some(own(1.0)), Some(own(2.0))]
        );
    }

    #[test]
    fn the_window_drops_the_oldest() {
        let mut t = Tally::new(&band(), config()).unwrap();
        let groups: Vec<PairSums> = (0..7).map(|g| sums(1.0 + g as f32, 3 + g)).collect();
        for (g, s) in groups.iter().enumerate() {
            t.push(span(g as u64), s, Some(own(g as f32))).unwrap();
        }
        assert_eq!(t.held(), 4);
        let spans: Vec<Span> = t.groups(MAX_WINDOW).map(|g| g.span).collect();
        assert_eq!(spans, [span(3), span(4), span(5), span(6)]);
        let mut into = PairSums::new(&band());
        let r = t.read(4, &mut into).unwrap().unwrap();
        assert_eq!(r.span, Span::new(3 * GROUP, 7 * GROUP).unwrap());
        let want = summed(&[&groups[3], &groups[4], &groups[5], &groups[6]]);
        assert_eq!(bits(&into), bits(&want));
        assert_eq!(into.used(), want.used());
    }

    #[test]
    fn refusals_change_nothing() {
        let mut t = Tally::new(&band(), config()).unwrap();
        t.push(span(0), &sums(1.0, 3), None).unwrap();
        let before = t.clone();
        let other = PairBand::new(MICS, BLOCK, 2, 6, &[(0, 2)]).unwrap();
        assert_eq!(
            t.push(span(1), &PairSums::new(&other), None),
            Err(TallyError::OtherBand)
        );
        assert_eq!(
            t.push(span(2), &sums(1.0, 3), None),
            Err(TallyError::Gap {
                expected: GROUP,
                start: 2 * GROUP
            })
        );
        assert_eq!(
            t.push(
                Span::new(GROUP - 1, 2 * GROUP).unwrap(),
                &sums(1.0, 3),
                None
            ),
            Err(TallyError::Gap {
                expected: GROUP,
                start: GROUP - 1
            })
        );
        assert!(t.groups(4).eq(before.groups(4)));
        let mut into = sums(7.0, 7);
        assert_eq!(t.read(0, &mut into), Err(TallyError::Groups { groups: 0 }));
        assert_eq!(t.read(5, &mut into), Err(TallyError::Groups { groups: 5 }));
        assert_eq!(bits(&into), bits(&sums(7.0, 7)));
        let mut wrong = PairSums::new(&other);
        assert_eq!(t.read(1, &mut wrong), Err(TallyError::OtherBand));
    }

    #[test]
    fn a_sum_that_would_not_be_finite_is_refused_leaving_into_empty() {
        let mut t = Tally::new(&band(), config()).unwrap();
        let mut big = PairSums::new(&band());
        big.set(&vec![Complex::new(f32::MAX, 0.0); band().len()], 3)
            .unwrap();
        t.push(span(0), &big, None).unwrap();
        t.push(span(1), &big, None).unwrap();
        let mut into = sums(1.0, 1);
        assert_eq!(t.read(2, &mut into), Err(TallyError::Overflow));
        assert_eq!(bits(&into), bits(&PairSums::new(&band())));
        assert_eq!(into.used(), 0);
    }

    #[test]
    fn lost_drops_the_groups_and_the_next_span_anchors() {
        let mut t = Tally::new(&band(), config()).unwrap();
        t.push(span(0), &sums(1.0, 3), None).unwrap();
        t.push(span(1), &sums(1.0, 3), None).unwrap();
        t.lost();
        assert_eq!(t.held(), 0);
        assert_eq!(t.read(4, &mut PairSums::new(&band())).unwrap(), None);
        assert!(t.push(span(9), &sums(1.0, 3), None).unwrap());
        assert_eq!(t.groups(4).map(|g| g.span).collect::<Vec<_>>(), [span(9)]);
    }

    fn saved(t: &Tally) -> Vec<u8> {
        let mut out = Vec::new();
        t.save(&mut Put::new(&mut out));
        out
    }

    /// A reading and its sum's bits.
    type Read = (Option<Reading>, Vec<(u32, u32)>);

    /// Pushes groups `from..to`, every third short of `min_marked`, and
    /// reads after each.
    fn run(t: &mut Tally, from: u64, to: u64) -> Vec<Read> {
        let mut into = PairSums::new(&band());
        (from..to)
            .map(|g| {
                let used = if g % 3 == 0 { 1 } else { 3 + g };
                let place = (g % 2 == 0).then(|| own(g as f32));
                t.push(span(g), &sums(0.1 + g as f32 * 0.37, used), place)
                    .unwrap();
                let r = t.read(3, &mut into).unwrap();
                (r, bits(&into))
            })
            .collect()
    }

    #[test]
    fn a_clone_and_a_restored_tally_continue_as_the_original() {
        let mut t = Tally::new(&band(), config()).unwrap();
        run(&mut t, 0, 6);
        let mut cloned = t.clone();
        let bytes = saved(&t);
        let mut restored = Tally::new(&band(), config()).unwrap();
        run(&mut restored, 40, 43);
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(&restored), bytes);
        let want = run(&mut t, 6, 13);
        assert_eq!(run(&mut cloned, 6, 13), want);
        assert_eq!(run(&mut restored, 6, 13), want);
    }

    #[test]
    fn restore_refuses_and_changes_nothing() {
        let mut t = Tally::new(&band(), config()).unwrap();
        run(&mut t, 0, 5);
        let bytes = saved(&t);
        let mut target = Tally::new(&band(), config()).unwrap();
        run(&mut target, 20, 22);
        let before = saved(&target);
        let refused = |target: &mut Tally, bytes: &[u8]| {
            let r = target.restore(&mut Take::new(bytes)).unwrap_err();
            assert_eq!(saved(target), before);
            r
        };

        let mut marked = bytes.clone();
        marked[0] ^= 1;
        assert!(matches!(
            refused(&mut target, &marked),
            Refused::Mark { .. }
        ));
        assert!(matches!(
            refused(&mut target, &bytes[..bytes.len() - 1]),
            Refused::Short { .. }
        ));

        let other = PairBand::new(MICS, BLOCK, 2, 7, &[(0, 1), (1, 2)]).unwrap();
        let mut elsewhere = Tally::new(&other, config()).unwrap();
        assert_eq!(
            elsewhere.restore(&mut Take::new(&bytes)),
            Err(Refused::Value { what: "pair band" })
        );
        let mut configured = Tally::new(
            &band(),
            TallyConfig {
                min_voters: 1,
                ..config()
            },
        )
        .unwrap();
        assert_eq!(
            configured.restore(&mut Take::new(&bytes)),
            Err(Refused::Value {
                what: "tally config"
            })
        );

        // The bytes after the configuration: the groups held, then the
        // first group's span.
        let head = {
            let mut out = Vec::new();
            let mut put = Put::new(&mut out);
            put.mark(TALLY_MARK);
            band().save(&mut put);
            put.usize(4);
            put.u64(3);
            put.usize(2);
            out.len()
        };
        let mut many = bytes.clone();
        many[head..head + 8].copy_from_slice(&5u64.to_le_bytes());
        assert_eq!(
            refused(&mut target, &many),
            Refused::Value {
                what: "tally groups"
            }
        );
        let mut gapped = bytes.clone();
        let second = {
            let mut probe = Take::new(&bytes[head + 8..]);
            probe.span().unwrap();
            probe.u64().unwrap();
            probe.option("tally own", Region::restored).unwrap();
            let first = t.groups(4).next().unwrap();
            if first.values.is_some() {
                probe.f32s(2 * band().len()).unwrap();
            }
            bytes.len() - probe.left()
        };
        let start = u64::from_le_bytes(gapped[second..second + 8].try_into().unwrap());
        gapped[second..second + 8].copy_from_slice(&(start + 1).to_le_bytes());
        assert_eq!(
            refused(&mut target, &gapped),
            Refused::Value { what: "tally span" }
        );

        let mut values = bytes.clone();
        let last = values.len() - 4;
        values[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            refused(&mut target, &values),
            Refused::Value {
                what: "tally values"
            }
        );
    }

    #[test]
    fn an_own_place_on_a_group_that_did_not_vote_is_refused() {
        let mut t = Tally::new(&band(), config()).unwrap();
        t.push(span(0), &sums(1.0, 1), None).unwrap();
        let mut bytes = Vec::new();
        let mut put = Put::new(&mut bytes);
        put.mark(TALLY_MARK);
        band().save(&mut put);
        put.usize(4);
        put.u64(3);
        put.usize(2);
        put.usize(1);
        put.span(span(0));
        put.u64(1);
        put.option(Some(own(5.0)), |put, own| own.save(put));
        let before = saved(&t);
        assert_eq!(
            t.restore(&mut Take::new(&bytes)),
            Err(Refused::Value { what: "tally own" })
        );
        assert_eq!(saved(&t), before);
    }

    #[test]
    fn a_slot_is_the_size_the_documentation_states() {
        assert_eq!(core::mem::size_of::<Slot>(), 104);
    }
}
