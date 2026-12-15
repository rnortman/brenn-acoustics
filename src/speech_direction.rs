//! Where sound standing above the room's steady background is arriving from:
//! [`SpeechDirection`], a ready-made assembly of the direction blocks.
//!
//! A stage on the stage protocol, the `brenn_stage` crate. It takes, block by
//! block, the spectra of a layout's microphones under convention 10
//! ([`Spectra`], by the block transform of [`crate::spectrum`]), a mark per
//! bin saying which bins stand above the stream's floor
//! ([`crate::vad::Vad::marks`]), the label its caller files the block under
//! and whether the block is the room's noise. On request it reports, per
//! label, as [`Report`] messages, the places the label's recent evidence
//! reads, each a [`Sighting`] whose region is on no list and reaches the
//! layout's lobe, widened by the scatter the stage measured where that is
//! the wider, and which states the scatter, the lobe, the merge reach and
//! the peak it observed each as its own claim. It computes no transform: behind
//! [`crate::kalman_echo::KalmanCanceller`] it reads the canceller's residual,
//! and elsewhere the spectra of [`crate::spectrum::BlockTransform`].
//!
//! # The blocks it wires
//!
//! Every part is public and usable on its own; the stage holds:
//!
//! - one [`NoiseCross`], the room's cross-spectrum per kept pair of
//!   microphones and band bin, learned from the blocks its caller flags as
//!   noise;
//! - one [`Scan`], the phase transform's steered response of summed evidence
//!   and the search of it, a [`crate::pair_response::LineScan`] on a line of
//!   microphones and a [`crate::pair_response::DirectionScan`] on a plane or
//!   in a volume;
//! - per label, a [`PairSums`] for the group of blocks in flight and a
//!   [`Tally`] of the last `window` groups.
//!
//! The rules of the evidence, the response, the peaks and the widths are
//! those blocks', stated in [`crate::pair_spectra`],
//! [`crate::pair_response`] and [`crate::direction_tally`]. The stage adds
//! no rule of locating. It holds four choices no block holds: how many
//! blocks make a group ([`SpeechDirectionConfig::group`]); which label a
//! block is summed under (the `label` of [`SpeechDirection::process`]);
//! whether a label's blocks are scored against the noise
//! ([`Label::subtract`]); and that a label scored against the noise is not
//! scored before [`SpeechDirectionConfig::min_noise_blocks`] noise blocks
//! are learned. A caller that wants another choice drives the blocks itself.
//!
//! # What a call does
//!
//! **A block.** [`SpeechDirection::process`] adds the block to its label's
//! group: for a label that subtracts, the block's cross-spectrum less the
//! noise's mean as it stands before this block, and only once
//! [`NoiseCross::seen`] is at least `min_noise_blocks`; for a label that does
//! not, the cross-spectrum alone. Only marked bins at which no microphone is
//! zero are added. Where the block is flagged as noise it is then learned.
//!
//! **A group**, once `group` blocks are taken, for every label: where its
//! sums used at least `min_marked` bins, they are scanned and the first peak
//! with no prior is the group's own place; the group, with that place, is
//! pushed to the label's tally, and its sums are cleared. A label given no
//! block in the group pushes a group that does not vote, so every tally
//! covers the same spans.
//!
//! **A reading.** [`SpeechDirection::read`] reads one label's tally over its
//! last groups. Where its voters are at least `min_voters`, their sums are
//! added and scanned, at most `sources` peaks taken under the reading's
//! priors, each at least `apart` from the others; each peak's spread is read
//! from the voters' own places under the same priors ([`Scan::scatters`]),
//! its lobe from the reading's sum ([`Scan::resolutions`]), and its region is
//! the lobe widened by the spread ([`crate::region::Extents::widened`]), each
//! extent the larger of the two. Each peak is a
//! [`Report::Source`], then one [`Report::Reading`] closes the reading.
//!
//! **Later sightings.** A sighting names no earlier sighting and no source:
//! the stage holds no source from one reading to the next. A reader that
//! joins sightings goes by what each states and by its message:
//!
//! - each message's stream and span. Two sightings whose spans overlap share
//!   evidence: at the tested cadence consecutive readings share 27 of their
//!   31 groups, so they are not independent looks, nor are the groups of
//!   one reading, which share the room's reflections;
//! - the deviation. A later sighting near the same place whose scatter is of
//!   more looks rests on more groups. It states no estimate more precise
//!   than the earlier one's: a sighting of this stage states how many looks
//!   its scatter is of and no error that falls as evidence is added;
//! - the closing [`Report::Reading`]. A reading that reports no source near
//!   a place sighted before, or one at a lower confidence or of fewer looks,
//!   is what a reader has to go on for a sighting not borne out. Saying that
//!   of a talker is the reader's.
//!
//! # What a sighting says
//!
//! As [`crate::region`] asks of a producer:
//!
//! - *The region* is the place the summed evidence reads, on no list: on a
//!   line, the cone about the line at its angle, with a side toward the
//!   line's axis and one away from it; on a plane, a
//!   [`crate::region::AngleBox`] about the direction with `up` toward the
//!   plane's normal, and its mirror image in the plane (a
//!   [`crate::region::Mirrored`]), the box stating the lobe's extents
//!   toward the plane, away from it and along it to either side; in a
//!   volume, a direction, a cone at angle 0 about it, both sides the largest
//!   extent the scan found. A volume has no plane to give two axes, and the
//!   axes the scan searches along there are the frame's and not the
//!   array's, so it states one extent all round
//!   ([`crate::pair_response`], "What the geometry resolves at a peak").
//!   The region reaches, on each side, as far as the larger of the spread
//!   and the lobe's extent on that side, the geometry setting the least
//!   reach and the room's scatter widening it where the room is worse than
//!   the model.
//!
//!   What the region claims is that rule and what was measured of it. On
//!   six recordings of loudspeakers in two furnished rooms, a synthesised
//!   voice alone or with an interferer from another place (a second voice,
//!   music or pink noise), over the readings in which a marked source
//!   sounds and some sighting is reported, the region of the sighting
//!   nearest that source's marker held the marker in 0.93 to 0.98 of them
//!   for each of the four voices, 0.98 for the music and 0.51 for the pink
//!   noise ("On recorded rooms", **The widths**). In four of the six a
//!   second source sounds 66° or 73° from the voice, so the share is of a
//!   region about the sighting nearest a marker while another source often
//!   sounds elsewhere; in none do two sources lie close enough to make one
//!   sighting. That is a share measured on those recordings, against a
//!   marker that is not the truth, and no coverage stated of any other
//!   room. It does not cover two sources that make one peak: on generated
//!   speech the nearer lay as far from the peak as the merge reach, which
//!   at broadside, for a reading that used every bin of the band, is wider
//!   than the lobe, 16.6° against 14.4°, so the region does not hold the
//!   nearer source's worst case there, and nothing holds a farther one's
//!   ("Why the region reaches the lobe"). The region is no bound.
//! - *Its deviation* is a [`Deviation::Scatter`]. Its `spread` is the
//!   dispersion of the own places of the reading's voting groups that
//!   belong to the peak, each group's read alone, and no less than the
//!   distance from the place reported to those own places' middle, so a
//!   place the summed evidence reads away from where its groups read alone
//!   carries that distance as its spread. Its `looks` is how many of the
//!   reading's voting groups have an own place that belongs to the peak.
//!   The spread is the scatter of single groups' readings and not the error
//!   of the reading that sums them, so it does not fall as groups are
//!   added; it is not a bound, not a standard error and not calibrated, and
//!   it is `pi`, the whole range, where `looks` is under two. It is one
//!   angle, measured the same on every side. A reading told to report one
//!   source where two sounded gives that one a spread from both sources'
//!   groups: a caller that wants each source's own asks for two.
//! - *Its resolution*'s `lobe` is the peak's lobe ([`crate::pair_response`],
//!   "The lobe"): the main lobe of a model plane wave from the peak, filling
//!   the bins this reading used, cut at half its value at the peak. It is a
//!   resolution by that definition, neither a standard deviation nor a
//!   coverage, a model of the layout and band fitted to no recording. It is
//!   stated in the region's own shape: on a line two sides, on a plane four
//!   extents. On the tested line, where a reading used every bin of its
//!   band, it is 14.4° either side at broadside; at 60° from the line 18.5°
//!   toward the nearer end and 15.4° toward broadside; its wider side grows
//!   toward the line's ends, 41.3° at the end itself; a reading whose bins
//!   lean low states a wider one, 28° at broadside for the band's lower
//!   half.
//!
//!   On a planar layout a source in the plane is read some angle out of it
//!   ([`crate::pair_response`], "In or near the plane"), and the spread has
//!   no term for that angle. The lobe has: where the peak's lobe reaches
//!   the plane, its extent toward the plane is the peak's angle out of it
//!   and a margin of `1e-5` rad past the plane, so the angle box holds the
//!   plane on that side, as far along it as the box reaches to either side. The figures are of the tested square,
//!   a 50 mm aperture read below 4 kHz, every pair holding every bin of the
//!   band, as the scan's tests compute the lobe. A peak in the plane at
//!   20° from a side of the square states 37.2° along the plane to one side
//!   and 38.5° to the other, and 69.3° away from the plane; at 0° and 45°,
//!   on two of the square's mirror planes, its two sides along the plane
//!   are equal, 37.7° and 38.0°. At 20°, a peak 30° out of the plane states
//!   30° toward it, 47.3° away from it, and 37.7° and 39.0° along it. The
//!   lobe of a peak up to about 69° out of the plane reaches the plane, 68°
//!   to 70° by azimuth. Near that angle the extent toward the plane steps
//!   down where the lobe first falls short of it, on a model nearly flat
//!   along the last of the way: at 20°, from 69.0° for a peak 69° out to
//!   64.6° for one 69.5° out, and on to 40.6° for one 89° out. No recording
//!   of a planar layout was read.
//! - *Its resolution*'s `merge` is the merge reach at the peak
//!   ([`crate::pair_response`], "The merge reach"): how far to each side of
//!   the sighting's place the two of a
//!   pair of equal sources lie at the widest separation that still makes
//!   this one peak, by the layout, pairs, weights and the bins this reading
//!   used. It is a model of the array, fitted to no recording, and no claim
//!   about this sighting's sources nor a bound on where they are. It is in
//!   the region's shape, about the sighting's own axes: on a line two
//!   sides, the sum of which is the separation under which two sources are
//!   one sighting; on a plane an angle box; in a volume none. On the tested
//!   line, where a reading used every bin of its band, it is 16.6° either
//!   side at broadside, a separation of 33.2°, wider than the lobe's 28.8°;
//!   at 60° from the line 21.8° toward the nearer end and 17.6° toward
//!   broadside. A peak whose width is near the lobe's can still be two
//!   sources closer than that ([`crate::pair_response`], "What the merge
//!   reach claims").
//! - *Its observed peak* is the peak's extents in the reading's own map, cut
//!   at half the peak's value, in the lobe's shape and about the same axes
//!   ([`crate::pair_response`], "A peak as observed"). The lobe is what one
//!   point source would make there by the model; the observed peak is what
//!   the reading made. It is measured on one reading, and is no bound, no
//!   error and no model; no stage grades it against the lobe. A peak wider
//!   than its lobe is a sign of a source far from an ideal point or of more
//!   than one source in the peak, in degrees and not at a threshold; a peak
//!   no wider is no sign of one source: two generated voices made peaks as
//!   narrow as one's ("Why the region reaches the lobe"). Where the map
//!   between two reported peaks does not fall below half, each states
//!   extents reaching across the other. On the tested line, by test code
//!   not in the tree and held by no test, read once on readings of about
//!   1 s: one generated voice alone, put on the array as a computed plane
//!   wave, made a peak whose half width at half its value was 1.000 of the
//!   lobe's in the cosine at the median, 1.000 to 1.032 between the 5th and
//!   95th percentiles; one recorded talker alone, on the stage's own map,
//!   1.03, 0.98 to 1.24. Over the stage's sightings on six recordings of
//!   loudspeakers in two rooms, its full width over the lobe's was 1.01 at
//!   the median, 0.83 to 1.36 ("On recorded rooms", **The widths**).
//! - *Its confidence* is the map's value at the peak, held within `[0, 1]`:
//!   not a probability. [`Source::value`] carries it as read and
//!   [`Source::height`] the peak's height over the map's mean against the
//!   first peak's. It does not follow from how much evidence the sighting
//!   rests on: a reader that wants that reads the deviation's `looks`. Read
//!   once as the figures above were, one generated voice alone made a value
//!   of 0.999 at the median, 0.910 to 1.000 between the 5th and 95th
//!   percentiles; one recorded talker alone, on the stage's own map, 0.74,
//!   0.50 to 0.93. On a map of every bin of the band and not the stage's,
//!   the median value of one recorded talker alone ran from 0.54 to 0.94
//!   across 15 loudspeaker positions and sessions, and whether that follows
//!   the angle from the line or the loudspeaker's place was not separated;
//!   so a low confidence is no sign of a second source.
//! - *Its kind* is its label's [`Label::kind`], and its observer
//!   [`SpeechDirectionConfig::observer`]; the stage cannot check either.
//!   [`Kind::Unclassified`] where the label's blocks are chosen by no
//!   detector, or by [`crate::vad::Vad`], which reads music as speech;
//!   [`Kind::Talker`] and [`Kind::NotTalker`] where a detector that tells
//!   speech from other sound chose them.
//!
//! # Why the region reaches the lobe
//!
//! None of the figures in this section is held by a test. Each was read
//! once, on the tested line (the outer pair over bins 10 to 128), on
//! readings of about 1 s, by test code that is not in the tree, and every
//! voice in them is synthesised. Each figure says which of two kinds it
//! is: *generated*, the clips put on the array as computed plane waves, with
//! no room and no loudspeaker; or *recorded*, the same kind of clips played
//! by loudspeakers in rooms and recorded by the array, one talker at a time,
//! and for the sums two such recordings added.
//!
//! A sighting's deviation says how far the place may be off on its
//! evidence, and nothing of a displacement that more evidence does not
//! remove. Such a displacement exists wherever a second source shares the
//! peak: a bin that holds both has a phase between theirs. Of the peak's
//! sources, the nearer and the farther were read apart.
//!
//! | what was read | figure | kind |
//! |---|---|---|
//! | two voices at one level making one peak: the nearer's distance from it, greatest, 95th percentile, median, about broadside | 15.4°, 11.3°, 4.6° | generated |
//! | the same about 60° | 18.3°, 11.2°, 3.4° | generated |
//! | the same with one voice 12 dB down | 10.3° to 10.5°, 5.2° to 5.9°, 0.6° to 1.5° | generated |
//! | the same nearer the line's end, the greatest | at least 29.9°, the pairs tried stopping at the end | generated |
//! | of those peaks, the ones no wider than a recorded talker's median: the 95th percentile about broadside | 8.1°, from 11.3° | generated, against a recorded threshold |
//! | the farther voice: two at one level 60° apart about broadside still made one peak in some readings, at a median value of | 0.96, a count made once and not repeated | generated |
//! | sums of two one-talker recordings, 6006 readings of four pairs: the nearer talker's distance, greatest | 69.6° | recorded, summed |
//! | the same, the 2543 with a value no lower than a single talker's median: greatest and 95th percentile, from the talker's place as its own recording reads it | 13.3°, 5.2° | recorded, summed |
//! | the same from its place as a calibration signal reads it; how far the two references differ | 16.9°, 10.2°; up to 0.13 in the cosine | recorded, summed |
//! | a fit of two copies of the lobe, with no least separation and no penalty: the share of a single talker's readings it split, under one rule, and under a stricter one that fired seldom | 45 %; 4.0 % | recorded |
//!
//! The peak's half width at half its value over the lobe's, its value, and
//! the residual of a fit of one copy of the model lobe were the figures of
//! the observed peak tried. None of them bounds how far the farther source
//! lies. The nearer lay within about the merge reach of the peak on
//! generated speech, 16.6° at broadside and 21.8° and 17.6° at 60° for a
//! reading that used every bin, and the peak's shape narrowed that little.
//! On summed recordings a high value kept out the peaks at a wrong place;
//! whether it bounds the nearer source below the lobe there is not known,
//! since the two references differ by more than the distance being judged.
//!
//! So a region narrower than the array resolves would claim more than was
//! measured, and the region reaches the lobe. The lobe is the stated
//! resolution: neither a bound on where the nearer source is nor on where a
//! farther one may be, and no standard deviation. The sighting states the
//! peak it observed beside it, an observation and no bound.
//!
//! No fit of two copies of the lobe is made: the one tried split a share of
//! a single talker's readings in two under one rule and fired seldom under
//! a stricter one (the table's last row). Whether a fit with a least
//! separation and a penalty does better is not known.
//!
//! # Labels and the noise
//!
//! A label that subtracts reads what sounds over the noise its caller flags,
//! as far as the marks allow. The noise average is of every band bin and the
//! evidence is of the marked bins; marks that choose a bin by its power, as
//! [`crate::vad::Vad`]'s do, choose the bins in which a steady source is
//! loud, and the subtraction then leaves the steady source's phase in them.
//! On the tested line, a talker at 138.9° in bursts over a steady source at
//! 90°, under the detector's marks and flag, read at three seeds each:
//!
//! - 7 dB under the talker, the tested setting and the same setting without
//!   subtraction both read the talker from 137.0° to 138.8°, toward the
//!   steady source by at most 1.9°. That is more than the sighting's
//!   spread, which is no bound, in 4 of 12 readings of the tested setting
//!   and 2 of 15 without subtraction.
//! - Just under the talker's level, the first sighting lies within 10° of
//!   the steady source in 1 of 12 readings of the tested setting and 7 of 15
//!   without subtraction; the tested setting's first sightings lie from
//!   97.8° to 136.0°.
//! - At twice the talker's power the tested setting reads the steady source,
//!   at 91.5° to 101.2°.
//!
//! With every bin marked, at twice the talker's power, the form without
//! subtraction reads the steady source, at 88.0° to 89.3°; the subtracting
//! form, its noise flagged in the talker's silences, reads the talker first,
//! at 136.2° to 145.6°, and in every reading a second sighting at 79.7° to
//! 86.8°. So a caller with a steady source at a talker's level can hand
//! every bin marked; in the one case a test reads, the steady source at 90°
//! at twice the talker's power, it is then still reported, second and off
//! its place, and no test holds whether it is reported at another level or
//! place. This form was measured on no recording, and with every bin marked
//! every group votes.
//!
//! On the two recordings with a steady interferer, music 14 dB over the
//! talker and pink noise at its level, the tested setting and the same
//! setting without subtraction read the talker within 10° in about as many
//! readings, the form without subtraction in a few more under the pink noise
//! ("On recorded rooms").
//!
//! A label whose own blocks are the noise's must not subtract: a source with
//! a fixed place that sounds through the noise blocks is in the noise
//! average at its own phase, and subtracting the average from those blocks
//! leaves a remainder that still reads near the source, off its place and at
//! a low value: a steady source at 32.4°, every bin marked, read at 35.1° to
//! 36.1° at values of 0.25 to 0.31 in four readings of five, with other
//! peaks where nothing sounds. That is the not-talker label of a caller that
//! sorts blocks by a detector, files the blocks it calls speech under one
//! label and the rest under another, and flags the rest as noise: the first
//! label subtracts, and reads the talker over the room; the second does
//! not, and reads where the room's own sources are, where those sources are
//! marked, with the pull toward broadside of the form without subtraction.
//! Under a detector's marks a steady source is marked in few bins and that
//! label reports nothing; a caller that wants its place marks every bin of
//! that label's blocks. The stage refuses neither choice.
//!
//! With `min_noise_blocks` 0 a label that subtracts is scored from its first
//! block, against a mean of zero until a noise block is learned: the form
//! without subtraction, which reads a talker over a steady source common to
//! every microphone toward broadside. A caller chooses that knowingly.
//!
//! # What it cannot do
//!
//! - **A label that subtracts scores nothing** until `min_noise_blocks`
//!   noise blocks are learned, and a source that never pauses is learned as
//!   noise under the tested flag; under marks that choose bins by their
//!   power the subtraction lessens its pull and does not remove it: near the
//!   talker's level it takes some readings, and at twice the talker's power
//!   it takes the reading ("Labels and the noise").
//! - **A second voice is carried weakly**, and a louder interfering voice
//!   takes the reading in a share of readings: on a recording of a talker
//!   3 dB under another voice, the first sighting lay within 10° of the
//!   other voice in 0.42 of readings ("On recorded rooms").
//! - **A reading in which two sources sound**, at once or one after the
//!   other as across a change of talker, places each toward the other: a
//!   bin of the sum that holds both has a phase between theirs
//!   ([`crate::pair_response`], "Two sources in one sum"). On the tested
//!   line, two sources at 45° and 120° at one level, a reading across the
//!   change, 32 groups of each, reads them at 48.5° and 117.1°; of two
//!   unequal ones the quieter is pulled further. Each sighting's spread is no
//!   less than the distance from its place to its own groups' middle, which
//!   on a line is that distance where its groups each held one talker: here
//!   3.5° and 2.9°, inside the lobe. On a planar layout the groups read a
//!   talker in the plane some degrees out of it ("Its resolution"), and the spread
//!   falls short of the distance to the talker by as much. On the tested
//!   square, two sources along two of its sides at one level, a reading
//!   across the change reads each 25.8° to 30.3° from its source and out of
//!   the plane, and its spread falls short of that by 0.55° to 3.41°; the
//!   lobe there is wider than the pull. Those are figures of a
//!   generated signal at eight seeds; they move with the seed, and no test
//!   holds them. A reading inside one talker's turn is not pulled. A
//!   caller that needs each place across a change sums each sighting's own
//!   groups, which [`Scan::belonging`] names from [`Tally::groups`], and
//!   scans that sum.
// TODO(peak-place-pulled-toward-second-source): read a peak's place again
// from the sum of the groups that belong to it alone.
//! - **Two sources sounding inside every group** pull each group's own place
//!   as they pull the reading's, so the spread does not show the pull, and
//!   nothing in a reading tells this case from one source.
//! - **A source among or near the microphones** has no direction, and
//!   nothing here searches over range:
//!   [`crate::pair_response::PairResponse::at`] gives the response at a
//!   place a caller names.
// TODO(place-scan-for-wide-layouts): search over places at a distance.
//! - **Microphones nearly on a line** beyond the layout's tolerance are a
//!   plane whose map barely changes about the line; a peak's direction about
//!   the line is whatever the small offsets and the noise make it, and the
//!   spread says so only as far as the groups' own places scatter or their
//!   middle lies from the peak; the lobe is of the plane the scan takes them
//!   for.
//!
//! # A direction for a past span
//!
//! 1. *The stage was running on the stream.* [`SpeechDirection::read`] over
//!    the last groups, up to `window` of them.
//! 2. *A [`crate::vad::Vad`] was running and the stage was not.* Its caller
//!    kept each block's marks, label and noise flag beside the frames it
//!    retained. A fresh state, or one after [`SpeechDirection::lost`] and
//!    [`NoiseCross::forget`], handed the blocks from at least
//!    `min_noise_blocks` noise blocks before the span with the kept marks
//!    and flags, reads for that span.
//! 3. *Neither was running.* A fresh block transform and a fresh
//!    [`crate::vad::Vad`] run over retained frames from at least twice the
//!    detector's window before the span, 3 s at its tested setting, and the
//!    stage is handed those blocks with that detector's marks and flags.
//!
//! # The tested setting
//!
//! At a nominal 16 kHz, on the line of four microphones 33 mm apart:
//! `block` 256 (16 ms); band bins `10..=128`, 312.5 to 4000 Hz, as
//! [`crate::vad::Vad`]'s; the outer pair `(0, 3)` at weight 1; `group` 2
//! (32 ms); `min_marked` 3; `noise_memory` 187 blocks (3 s);
//! `min_noise_blocks` 20; `points` 401; `apart` 15°; `sources` 2; `window`
//! 64 (about 2 s); `min_voters` 3; one label, [`Kind::Unclassified`],
//! subtracting, every block labelled; `noise` true on the blocks
//! [`crate::vad::Vad`] at its tested setting does not call speech; readings
//! over 31 groups (about 1 s), one every 4 groups (128 ms, 7.8 a second).
//! The cadence is the caller's: the stage reads when asked and holds no
//! rate of its own ("How soon a reading comes"). The other form measured is
//! every pair weighted by its length squared, which costs six times the
//! scan and the memory below. Off a line the tests use, and no more is claimed of it, a
//! square of four microphones 50 mm on a side, every pair at weight 1,
//! `points` 800 (a mean spacing of 5.1°), the rest as on the line.
//!
//! # On recorded rooms
//!
//! The tested setting, read on recordings of that line in two furnished
//! rooms, the sources loudspeakers in the room: a synthesised voice reading
//! short commands, alone or with an interferer from another place. Each
//! recording is two plays of about 69 s; the block transform, the
//! [`crate::vad::Vad`] and the stage start afresh at each play, and a
//! reading is taken every 16 groups; the tested cadence is a reading every
//! 4, at which a reading's precision is the same ("How soon a reading
//! comes"). The readings whose span lies inside
//! one command's span are scored, 113 per recording, by the first sighting.
//! Each figure is against one of two references, neither of which is the
//! truth: the marker's angle, the angle a calibration signal from the
//! loudspeaker reads on the array, and the array chip's own direction
//! output, its median over the reading's span. Each cell gives the tested
//! setting and then the same setting without subtraction, over the readings
//! in which the tested setting has a first sighting.
//!
//! Against the marker, with the share of first sightings within 10° of the
//! interferer's angle:
//!
//! | recording | median error | within 5° | within 10° | at the interferer |
//! |---|---|---|---|---|
//! | voice alone at 98°, room A | 1.0° / 1.1° | 1.00 / 1.00 | 1.00 / 1.00 | |
//! | voice alone at 139°, room B | 4.9° / 4.7° | 0.52 / 0.56 | 0.96 / 0.96 | |
//! | voice at 98°, a second voice 3 dB over it from 32°, room A | 4.7° / 4.7° | 0.50 / 0.50 | 0.56 / 0.56 | 0.42 / 0.42 |
//! | voice at 139°, a second voice 4.5 dB under it from 66°, room B | 6.2° / 6.0° | 0.39 / 0.40 | 0.75 / 0.75 | 0.19 / 0.19 |
//! | voice at 98°, music 14 dB over it from 32°, room A | 7.3° / 7.6° | 0.21 / 0.19 | 0.70 / 0.69 | 0.12 / 0.12 |
//! | voice at 139°, pink noise at its level from 66°, room B | 12.3° / 11.5° | 0.07 / 0.07 | 0.34 / 0.38 | 0.03 / 0.03 |
//!
//! Against the chip:
//!
//! | recording | median error | within 5° | within 10° |
//! |---|---|---|---|
//! | voice alone at 98°, room A | 1.0° / 1.0° | 1.00 / 1.00 | 1.00 / 1.00 |
//! | voice alone at 139°, room B | 5.1° / 5.0° | 0.50 / 0.52 | 0.91 / 0.91 |
//! | a second voice 3 dB over, room A | 14.7° / 10.7° | 0.26 / 0.27 | 0.49 / 0.50 |
//! | a second voice 4.5 dB under, room B | 7.6° / 7.3° | 0.28 / 0.30 | 0.63 / 0.63 |
//! | music 14 dB over, room A | 56.3° / 55.7° | 0.21 / 0.21 | 0.35 / 0.35 |
//! | pink noise at its level, room B | 59.6° / 60.1° | 0.01 / 0.01 | 0.03 / 0.03 |
//!
//! Under an interferer the chip's direction follows the interferer, so the
//! figures against it there say how far the stage reads from where the chip
//! points and not from the talker. On the two recordings of two voices, over
//! the readings in which both voices sound in at least half the groups, 79
//! and 76, the first two sightings lie within 10° of the two voices, one
//! each, in 0.68 / 0.72 and 0.86 / 0.87 of them, 0.77 / 0.79 of the 155
//! together. On the pink noise one reading of the 113 reports no sighting.
//!
//! **The widths.** The tested setting at its own cadence, a reading every 4
//! groups, was read on the same six recordings, and in every reading in
//! which a marked source sounds and some sighting is reported, the sighting
//! nearest the source's marker is taken. A width holds the marker where the
//! marker lies between the sighting's angle less its side toward the axis
//! and its angle plus its side away from it. The region's and the lobe's
//! cells give the share of those readings in which that width holds the
//! marker, then the median of its wider side and of its narrower side; the
//! spread's, one number either side, the share and its median. The region
//! is the one the sighting states; then its deviation's `spread` alone,
//! then its resolution's `lobe` alone.
//!
//! | source | readings, with a sighting / with none | median error | region | spread | lobe |
//! |---|---|---|---|---|---|
//! | voice at 98°, room A, three recordings | 2388 / 78 | 2.9° | 0.93, 14.8° / 14.3° | 0.82, 7.3° | 0.92, 14.7° / 14.3° |
//! | second voice from 32°, room A | 1052 / 0 | 5.5° | 0.98, 27.4° / 22.5° | 0.79, 10.5° | 0.98, 27.3° / 22.3° |
//! | second voice from 66°, room B | 1052 / 0 | 1.8° | 0.94, 16.9° / 15.0° | 0.90, 8.8° | 0.94, 16.8° / 14.8° |
//! | music from 32°, room A | 1052 / 0 | 14.1° | 0.98, 27.6° / 20.6° | 0.55, 14.6° | 0.98, 27.3° / 18.3° |
//! | pink noise from 66°, room B | 839 / 213 | 24.9° | 0.51, 30.2° / 22.6° | 0.40, 16.3° | 0.49, 28.3° / 20.5° |
//! | voice at 139°, room B, three recordings | 2295 / 171 | 6.6° | 0.93, 28.3° / 18.4° | 0.73, 12.4° | 0.93, 27.8° / 17.9° |
//!
//! The figures are against the marker, which is not the truth (above); the
//! chip states no width, and its direction output was not read in these
//! runs. The voice at 139° is set apart: there the readings and its marker differ by about 5° with no
//! interferer, which these recordings cannot lay to the stage or to the
//! marker. The lobe stated over every sighting
//! of the six recordings, 9070 of them, has a median wider side of 24.2° and
//! a median narrower side of 16.7°, and its wider side is as narrow as 8.9°,
//! under the 14.4° of a reading that used every bin of the band in 1148 of
//! them: a reading whose bins lean high states the narrower lobe of those
//! bins. The region covers the marker about as often as the lobe alone
//! does, and in more readings than the spread alone, at about twice the
//! spread's median width. These are coverages measured, not a stated
//! coverage: the lobe is the layout's main lobe at half its value, set from the
//! geometry and fitted to no recording.
//!
//! Over the same 9070 sightings, the merge reach each sighting's resolution
//! stated, on its own reading's bins, gives a median separation of 36.0°,
//! against 33.2° at broadside for a reading that used every bin; its median
//! wider side is 20.5° and its median narrower side 16.4°. The greatest
//! separation is 140.3°. 192 sightings lie at an end of the line and state
//! none; of the rest the least is 5.8°. In 3295 of the 9070 a side is
//! clipped at the line's end: no two sources about that peak are ever two
//! maxima. Over the sightings of the eight recordings at all four plays
//! whose merge pair and lobe both stop short of the line's ends, the merge
//! separation over the lobe's full width, both in the cosine, ranges from
//! 0.35 to 1.50 with a median of 1.15, the ratio of a reading that used
//! every bin; it moves with which bins a reading used. These are figures of
//! the model on the recordings' bins: no two recorded sources that sound
//! together lie close enough to show whether two make one sighting there.
//!
//! Over the same 9070 sightings, the deviation's `looks` is 13 at the
//! median, 0 at the least and 31 at the greatest; 367 state fewer than two
//! looks, and so a spread and a region of the whole range. The observed
//! peak's full width in the cosine over the lobe's, in the 6015 sightings
//! in which neither has a side at the line's end, is 1.01 at the median and
//! 0.83 to 1.36 between the 5th and 95th percentiles; in the other 3055 a
//! side of one or the other reaches an end. By recording the median runs
//! from 0.98 to 1.05 and the 95th percentile from 1.05, room A with no
//! interferer, to 2.17, under the pink noise. These were read once, as the
//! rest of this section, and are held by no test; none is a bar.
//!
//! A tracker that placed sightings at watched places was fed the tested
//! setting's readings, watching thirteen places 15° apart along the line,
//! and picked for the 24 commands of each recording: at 98°, alone, 105° 16 times, 90° 6 times and none twice; under the second
//! voice 90° 20 times and 105° 4 times; under the music 90° every time. At
//! 139°, alone, 135° 22 times and none twice; under the second voice 135°
//! every time; under the pink noise 135° 22 times and 120° twice.
//!
//! # How soon a reading comes
//!
//! The stage reads when its caller asks, and a reading changes nothing
//! held, so how often readings come and over how many groups is the
//! caller's. For a caller that reads `s` groups every `h`, by construction:
//! the mean wait for the next reading is `h / 2` groups, 64 ms at the tested
//! setting; a reading's span is centred `s / 2` groups before it is handed,
//! so the centre of the newest reading, with a sighting or not, is on
//! average `(s + h) / 2` groups old, 560 ms at the tested setting and 752 ms
//! at a reading every 16 groups. That is the least the age below can be.
//!
//! On recordings of the tested line in the same two rooms: 990 utterances
//! of a synthesised voice reading short commands, 2.8 to 4.0 s each, from
//! two places, alone and with speech, music or noise from another place.
//! A reading is scored from the moment its span ends inside an utterance.
//! Every reading of a cadence is taken from the same state, so the
//! cadences differ only in which readings are taken. The **age of the
//! newest sighted reading** is, at moments 10 ms apart inside an utterance,
//! the mean time since the centre of the span of the newest reading that
//! has a sighting; it exceeds `(s + h) / 2` because a reading with no
//! sighting is passed over for the last that had one. The **onset delay**
//! is the time from the talker's start to the end of the first reading
//! with a sighting within 5° of the talker's marked angle, by any of the
//! reading's sightings or by the first alone: the median and the 90th
//! percentile, an utterance it never reaches before the utterance ends
//! counted as never, then the mean over the utterances it reaches, and in
//! brackets the share it never reaches. The error is the distance from the
//! talker's marked angle to the reading's nearest sighting, over every
//! reading handed while an utterance sounds.
//!
//! | over 31 groups, one every | readings a second | age of the newest sighted reading | onset delay, any sighting | onset delay, first sighting | median error |
//! |---|---|---|---|---|---|
//! | 16 groups | 1.95 | 817 ms | 429 / 1163 / 521 ms (0.04) | 544 / 1645 / 604 ms (0.06) | 2.30° |
//! | 4 groups, the tested setting | 7.81 | 588 ms | 188 / 507 / 300 ms (0.02) | 232 / 877 / 367 ms (0.03) | 2.28° |
//!
//! Reading four times as often costs no precision. A shorter span gives a
//! younger reading and costs precision, for little earlier onset; a longer
//! one the reverse. At a reading every 4 groups:
//!
//! | span | age of the newest sighted reading | median onset delay, any sighting | median error |
//! |---|---|---|---|
//! | 8 groups | 279 ms | 192 ms | 3.85° |
//! | 16 groups | 369 ms | 193 ms | 2.98° |
//! | 31 groups | 588 ms | 188 ms | 2.28° |
//! | 64 groups | not measured; at least 1088 ms by construction | 179 ms | 1.65° |
//!
//! Why the longest span reads best, whether by the length of evidence it
//! carries or by keeping the opening of an utterance in its sum, these
//! recordings do not settle.
//!
//! Against the array chip's own direction, logged 20 times a second, at the
//! tested setting and by the first sighting: the onset delay to within 5°
//! of the talker is a median 232 ms, never reached in 0.03 of utterances,
//! against the chip's 198 ms and 0.17; to within 10°, 197 ms and 0.01
//! against 173 ms and 0.04. The chip's figure counts from the end of the
//! interval its direction covers and leaves out its own internal delay,
//! which is not known. The paired difference in error, the stage's less the
//! chip's, median with a 95% interval over plays, where a second voice
//! counts as a valid target: over readings whose span lies wholly inside an
//! utterance, against the chip's median over the same span, +0.30°
//! [+0.12, +0.46]; at the moment each reading is handed, against the chip's
//! newest direction then, +0.15° [+0.03, +0.29]; and over readings inside
//! an utterance with the 139° place left out, +0.01° [−0.09, +0.11]. The
//! marked angle these are scored against scatters by about 3° from play to
//! play, so no difference here says which of the two is the more precise.
//!
//! # Cost and memory
//!
//! At the tested setting, `Q` kept pairs, `K` band bins and `G` grid
//! points: per block at most `2 Q K` complex multiplies for its label's
//! evidence, as many for the noise and a copy of `Q K` values; per group,
//! one scan per label that votes, `G Q K` complex multiply-adds (48 000 on
//! the line) and the first peak's refinement; per reading one scan and the
//! refinement of each peak taken. Memory, all allocated in
//! [`SpeechDirection::new`]: per label a tally of
//! `window (8 Q K + S)` bytes, 67 kB on the line at `S` 88, and a group's
//! sums of `8 Q K` bytes; the noise and a reading's sum, `8 Q K` bytes each;
//! the scan's tables, 6 kB on the line; `window` regions for the voters'
//! own places. With all six pairs: 286 000 multiply-adds per scan and
//! 371 kB per label. On the square: 571 000 per scan, and a peak's
//! refinement at most 46 000 more. At the tested setting a label that votes
//! is scanned 31.25 times a second for its groups and 7.8 times for its
//! readings, where a reading every 16 groups scanned 1.95 times for them.
//!
//! # Clocks
//!
//! One stream, the spectra's. A block is a span of that stream's clock in one
//! epoch, and reports are stamped with that stream and a span of it and name
//! no epoch. The stage reads no rate: the band is in bins, a group in blocks,
//! a window in groups and the noise's memory in blocks learned, and the
//! figures in hertz and seconds above are at a nominal 16 kHz and a block of
//! 256. The layout's scale is frames of the microphones' clock per metre, as
//! [`Layout`] states it, and every microphone is on that one clock; a
//! calibration's frequencies are cycles per frame of that clock at its
//! nominal rate. Marks, the label and the noise flag describe the spectra's
//! block. Blocks are taken in order, each starting where the last ended; a
//! break, a loss or a new epoch is told through [`SpeechDirection::lost`].
//! The noise's average has no edge and is not in [`SpeechDirection::timing`].

use crate::array::Layout;
use crate::calibration::Calibration;
use crate::direction_tally::{MAX_WINDOW, Tally, TallyConfig, TallyError};
use crate::pair_response::{Peak, ResponseError, Scan, Scatter};
use crate::pair_spectra::{NoiseCross, PairBand, PairError, PairSums};
use crate::region::{Deviation, Extents, Kind, Observer, Region, Resolution, Sighting};
use crate::spectrum::{MAX_BLOCK, Spectra};
use brenn_stage::saved::{Put, Refused, Take};
use brenn_stage::{Cursor, Message, MessageSink, Span, SpanError, StreamKey, Timing};
use std::f32::consts::PI;
use std::fmt;

/// The most blocks [`SpeechDirectionConfig::group`] accepts.
const MAX_GROUP: usize = 64;

/// The most peaks [`SpeechDirectionConfig::sources`] accepts.
const MAX_SOURCES: usize = 8;

/// The most labels [`SpeechDirection::new`] accepts.
const MAX_LABELS: usize = 8;

/// The mark a saved [`SpeechDirection`] opens with.
const MARK: u32 = u32::from_le_bytes(*b"spd2");

/// How [`SpeechDirection`] reads its blocks. There is no default; the tested
/// setting is in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechDirectionConfig {
    /// Frames per block, of the stream's clock, `2..=32768`: spectra of
    /// another span length are refused.
    pub block: usize,
    /// The band's first bin: `1 <= first_bin <= last_bin`.
    pub first_bin: usize,
    /// The band's last bin: `last_bin <= block - 1`.
    pub last_bin: usize,
    /// Blocks per group: `1..=64`.
    pub group: usize,
    /// The least used bins, over a group's blocks under one label, for the
    /// group to vote: at least 1.
    pub min_marked: u64,
    /// The noise average's time constant, in blocks learned: finite and at
    /// least 1.
    pub noise_memory: f32,
    /// Noise blocks learned before a block of a label that subtracts is
    /// scored; 0 allowed.
    pub min_noise_blocks: u64,
    /// The scan's grid points: odd within `3..=4097` on a line, within
    /// `16..=16384` otherwise, refused by the scan.
    pub points: usize,
    /// The least angle between two peaks of a reading, radians: within
    /// `[0, pi]`.
    pub apart: f32,
    /// The most sources a reading reports: `1..=8`.
    pub sources: usize,
    /// The most groups a reading covers, `1..=4096`: the groups kept per
    /// label.
    pub window: usize,
    /// The least voters for a reading to be summed: `1..=window`.
    pub min_voters: usize,
    /// The observer every sighting is stamped with.
    pub observer: Observer,
}

/// A label blocks are summed under: what its sightings are stamped, and
/// whether its blocks are scored against the noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label {
    /// The kind every sighting of the label is stamped with.
    pub kind: Kind,
    /// Whether the label's blocks are scored against the noise's mean.
    pub subtract: bool,
}

/// The body of a [`Message`] from [`SpeechDirection::read`], stamped with the
/// stream of the spectra last consumed and the span the reading covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Report {
    /// One per peak reported, in falling order of value.
    Source(Source),
    /// One per reading, after its sources.
    Reading(Counts),
}

/// A peak a reading reports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    /// The label read, an index into [`SpeechDirection::labels`].
    pub label: usize,
    /// The peak's place with its lobe widened by its spread: on a line a
    /// cone with two sides, on a plane a mirrored angle box, in a volume a
    /// cone at angle 0. Its deviation is a [`Deviation::Scatter`], the
    /// peak's spread from the voters' own places, one angle, with the count
    /// of those places; its resolution the peak's lobe and merge reach,
    /// `None` for the merge reach in a volume; its observed peak the peak's
    /// extents in the reading's map at half its value; each
    /// [`crate::region::Extents`] of the region's own shape; the label's
    /// kind; the configured observer; confidence the peak's value held
    /// within `[0, 1]`. What each says is under "What a sighting says".
    pub sighting: Sighting,
    /// The map's value at the peak, as read.
    pub value: f32,
    /// The peak's height over the map's mean against the first peak's: 1
    /// for the first.
    pub height: f32,
}

/// What a reading counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    /// The label read.
    pub label: usize,
    /// Groups the reading covers.
    pub groups: usize,
    /// Of them, the groups that voted.
    pub voters: usize,
    /// Sources reported.
    pub sources: usize,
}

/// Why [`SpeechDirection`] refused its configuration, a block, a reading or
/// a calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpeechDirectionError {
    /// [`SpeechDirectionConfig::block`] is not within `2..=32768`.
    Block,
    /// The band is not `1 <= first_bin <= last_bin <= block - 1`.
    Band,
    /// [`SpeechDirectionConfig::group`] is not within `1..=64`.
    Group,
    /// [`SpeechDirectionConfig::min_marked`] is 0.
    MinMarked,
    /// [`SpeechDirectionConfig::noise_memory`] is not finite or below 1.
    NoiseMemory,
    /// [`SpeechDirectionConfig::apart`] is not within `[0, pi]`.
    Apart,
    /// [`SpeechDirectionConfig::sources`] is not within `1..=8`.
    Sources,
    /// [`SpeechDirectionConfig::window`] is not within `1..=4096`.
    Window,
    /// [`SpeechDirectionConfig::min_voters`] is not within `1..=window`.
    MinVoters,
    /// `count` labels, not within `1..=8`.
    Labels { count: usize },
    /// The pairs or the layout's microphones, as [`PairBand::new`] refuses
    /// them; or a block whose evidence or noise would not be finite.
    Pairs(PairError),
    /// The layout, calibration, weights or points, as [`Scan::new`]
    /// refuses them; a calibration [`Scan::set_calibration`] refuses; or a
    /// prior a reading cannot place.
    Response(ResponseError),
    /// The spectra's channels are not the layout's microphones.
    MicCount { expected: usize, got: usize },
    /// The spectra's span is not [`SpeechDirectionConfig::block`] frames.
    BlockLength { expected: usize, got: u64 },
    /// The spectra's span does not start where the last ended: indices of
    /// the stream's clock.
    Span(SpanError),
    /// The marks are not `block + 1` values.
    MarksLength { expected: usize, got: usize },
    /// A value in the band is not finite.
    NonFinite,
    /// Label `label` where there are `labels`.
    Label { label: usize, labels: usize },
    /// A reading over `groups`, not within `1..=window`.
    Groups { groups: usize },
    /// The voters' sum would hold a value that is not finite.
    Overflow,
}

impl fmt::Display for SpeechDirectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SpeechDirectionError as E;
        match self {
            E::Block => write!(f, "a block not of 2 to {MAX_BLOCK} frames"),
            E::Band => write!(f, "the band is not within the block's bins"),
            E::Group => write!(f, "a group not of 1 to {MAX_GROUP} blocks"),
            E::MinMarked => write!(f, "the least used bins is 0"),
            E::NoiseMemory => write!(f, "the noise memory is not finite and at least 1 block"),
            E::Apart => write!(f, "the separation of peaks is not within [0, pi]"),
            E::Sources => write!(f, "the most sources is not 1 to {MAX_SOURCES}"),
            E::Window => write!(f, "the window is not 1 to {MAX_WINDOW} groups"),
            E::MinVoters => write!(f, "the least voters is not within the window"),
            E::Labels { count } => write!(f, "{count} labels, not 1 to {MAX_LABELS}"),
            E::Pairs(error) => error.fmt(f),
            E::Response(error) => error.fmt(f),
            E::MicCount { expected, got } => write!(
                f,
                "spectra of {got} channels where there are {expected} microphones"
            ),
            E::BlockLength { expected, got } => {
                write!(f, "spectra of {got} frames where blocks are {expected}")
            }
            E::Span(error) => error.fmt(f),
            E::MarksLength { expected, got } => {
                write!(f, "{got} marks where there are {expected} bins")
            }
            E::NonFinite => write!(f, "a spectral value in the band is not finite"),
            E::Label { label, labels } => write!(f, "label {label} of {labels}"),
            E::Groups { groups } => write!(f, "a reading over {groups} groups"),
            E::Overflow => write!(f, "the voters' sum would hold a value not finite"),
        }
    }
}

impl std::error::Error for SpeechDirectionError {}

impl From<SpanError> for SpeechDirectionError {
    fn from(error: SpanError) -> SpeechDirectionError {
        SpeechDirectionError::Span(error)
    }
}

/// The stage's state: the noise, the scan, and per label the group in
/// flight and the tally.
///
/// The state is `Clone`, and a clone continues exactly as the original.
/// Nothing is allocated after [`SpeechDirection::new`].
///
/// **Clocks.** It reads one stream's blocks, spans of that stream's clock in
/// one epoch, each starting where the last ended; it compares no stream key
/// and reads no rate. The layout's scale is frames of the microphones' clock
/// per metre. Its caller tells it of every block it will not be given with
/// [`SpeechDirection::lost`].
#[derive(Clone, Debug)]
pub struct SpeechDirection {
    config: SpeechDirectionConfig,
    labels: Vec<Label>,
    cursor: Cursor,
    /// The stream of the spectra last consumed.
    stream: Option<StreamKey>,
    /// The calibration the scan holds, kept to be restored in place.
    calibration: Calibration,
    noise: NoiseCross,
    scan: Scan,
    /// Per label, the group in flight.
    groups: Vec<PairSums>,
    tallies: Vec<Tally>,
    /// Blocks of the group in flight.
    blocks: usize,
    /// The first frame of the group in flight.
    group_start: u64,
    /// Working space: a block's sums before they are kept, and a reading's
    /// sum.
    scratch: PairSums,
    peaks: Vec<Peak>,
    scatters: Vec<Scatter>,
    resolutions: Vec<Resolution>,
    observed: Vec<Extents>,
    own: Vec<Region>,
    work: Vec<f32>,
}

impl SpeechDirection {
    /// A stage on `layout`, its microphones as `calibration` states them,
    /// keeping `pairs` at `weights`, summing under `labels`, reading as
    /// `config` says, nothing consumed. A label is an index into `labels`.
    /// The layout and the calibration are cloned and nothing is borrowed. A
    /// caller with no calibration to state hands
    /// [`Calibration::identity`]`(layout.mics(), 2)`; one that will hand
    /// [`SpeechDirection::set_calibration`] a calibration at more grid points
    /// builds the stage with one at that many. A line of microphones takes
    /// the line's scan, any other layout the scan of directions.
    ///
    /// Refuses, in this order: each configuration field out of its range, in
    /// the order of the fields, `points` excepted; a count of labels not
    /// within `1..=8`; what [`PairBand::new`] refuses of the layout's
    /// microphones and `pairs` ([`SpeechDirectionError::Pairs`]); what
    /// [`Scan::new`] refuses of the layout, the calibration, `weights` and
    /// `points` ([`SpeechDirectionError::Response`]).
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        pairs: &[(usize, usize)],
        weights: &[f32],
        labels: &[Label],
        config: SpeechDirectionConfig,
    ) -> Result<SpeechDirection, SpeechDirectionError> {
        use SpeechDirectionError as E;
        let c = &config;
        if !(2..=MAX_BLOCK).contains(&c.block) {
            return Err(E::Block);
        }
        if !(1 <= c.first_bin && c.first_bin <= c.last_bin && c.last_bin < c.block) {
            return Err(E::Band);
        }
        if !(1..=MAX_GROUP).contains(&c.group) {
            return Err(E::Group);
        }
        if c.min_marked == 0 {
            return Err(E::MinMarked);
        }
        if !(c.noise_memory.is_finite() && c.noise_memory >= 1.0) {
            return Err(E::NoiseMemory);
        }
        if !(0.0..=PI).contains(&c.apart) {
            return Err(E::Apart);
        }
        if !(1..=MAX_SOURCES).contains(&c.sources) {
            return Err(E::Sources);
        }
        if !(1..=MAX_WINDOW).contains(&c.window) {
            return Err(E::Window);
        }
        if !(1..=c.window).contains(&c.min_voters) {
            return Err(E::MinVoters);
        }
        if !(1..=MAX_LABELS).contains(&labels.len()) {
            return Err(E::Labels {
                count: labels.len(),
            });
        }
        let band = PairBand::new(layout.mics(), c.block, c.first_bin, c.last_bin, pairs)
            .map_err(E::Pairs)?;
        let scan = Scan::new(layout, calibration, &band, weights, c.points).map_err(E::Response)?;
        let noise = NoiseCross::new(&band, c.noise_memory).expect("a memory checked above");
        let tally = Tally::new(
            &band,
            TallyConfig {
                window: c.window,
                min_marked: c.min_marked,
                min_voters: c.min_voters,
            },
        )
        .expect("a window and counts checked above");
        let nowhere = Peak {
            place: crate::region::Ball::new([0.0; 3], 0.0)
                .expect("a ball of no width")
                .into(),
            value: 0.0,
            height: 0.0,
        };
        Ok(SpeechDirection {
            config,
            labels: labels.to_vec(),
            cursor: Cursor::new(),
            stream: None,
            calibration: calibration.clone(),
            noise,
            scan,
            groups: vec![PairSums::new(&band); labels.len()],
            tallies: vec![tally; labels.len()],
            blocks: 0,
            group_start: 0,
            scratch: PairSums::new(&band),
            peaks: vec![nowhere; c.sources],
            scatters: vec![
                Scatter {
                    spread: 0.0,
                    looks: 0,
                };
                c.sources
            ],
            resolutions: vec![
                Resolution {
                    lobe: Extents::Metres(0.0),
                    merge: None,
                };
                c.sources
            ],
            observed: vec![Extents::Metres(0.0); c.sources],
            own: vec![nowhere.place; c.window],
            work: vec![0.0; c.window],
        })
    }

    /// The configuration it was built with.
    pub fn config(&self) -> SpeechDirectionConfig {
        self.config
    }

    /// The labels, in the order given: a label is an index into them.
    pub fn labels(&self) -> &[Label] {
        &self.labels
    }

    /// The noise average.
    pub fn noise(&self) -> &NoiseCross {
        &self.noise
    }

    /// The noise average, to forget or set; the next block scored against
    /// it reads it as it then is.
    pub fn noise_mut(&mut self) -> &mut NoiseCross {
        &mut self.noise
    }

    /// Label `label`'s tally: its groups and their own places, which a caller
    /// reads to sum a peak's groups alone. Panics where `label` is not below
    /// the count of labels, as a slice does.
    pub fn tally(&self, label: usize) -> &Tally {
        &self.tallies[label]
    }

    /// The scan. After a [`SpeechDirection::read`] that summed, its map is
    /// that reading's; after a group closes, it may be a group's.
    pub fn scan(&self) -> &Scan {
        &self.scan
    }

    /// The stage's lag, `group * block - 1` frames, and its context,
    /// `window * group * block` frames, of the spectra's stream's clock: a
    /// block is in a tally once its group's last block has been taken, and a
    /// reading looks back at most a window of groups. The noise's average
    /// has no edge and is in neither.
    pub fn timing(&self) -> Timing {
        let group = (self.config.group as u64).saturating_mul(self.config.block as u64);
        Timing {
            lag: group - 1,
            context: (self.config.window as u64).saturating_mul(group),
        }
    }

    /// Takes one block: `spectra` of the layout's microphones, channel `m`
    /// microphone `m`; `marks`, `block + 1` values as
    /// [`crate::vad::Vad::marks`] returns them, of this block; `label`, the
    /// label the block is summed under, `None` for none; and `noise`,
    /// whether the block is the room's noise, to be learned. Marks outside
    /// the band are not read. It emits nothing; a group is pushed to every
    /// label's tally when its last block is taken.
    ///
    /// The spectra's span is of their stream's clock in one epoch, and starts
    /// where the last one ended unless it is the first since construction or
    /// [`SpeechDirection::lost`]: that one starts a new grid of groups.
    /// Marks, label and flag describe the spectra's block; nothing can check
    /// that they do.
    ///
    /// Refuses, in this order and before anything changes: channels other
    /// than the layout's microphones, a span of other than `block` frames, a
    /// span that does not start where the last ended, marks of another
    /// length, a value in the band that is not finite, a label not below the
    /// count of labels, and a block whose evidence or noise would hold a
    /// value not finite ([`PairError::Overflow`]).
    pub fn process(
        &mut self,
        spectra: Spectra<'_>,
        marks: &[bool],
        label: Option<usize>,
        noise: bool,
    ) -> Result<(), SpeechDirectionError> {
        use SpeechDirectionError as E;
        let SpeechDirectionConfig {
            block,
            first_bin,
            last_bin,
            ..
        } = self.config;
        let mics = self.calibration.mics();
        if spectra.channels() != mics {
            return Err(E::MicCount {
                expected: mics,
                got: spectra.channels(),
            });
        }
        let span = spectra.span();
        if span.len() != block as u64 {
            return Err(E::BlockLength {
                expected: block,
                got: span.len(),
            });
        }
        self.cursor.check(span)?;
        if marks.len() != block + 1 {
            return Err(E::MarksLength {
                expected: block + 1,
                got: marks.len(),
            });
        }
        if !(0..mics).all(|c| {
            spectra.channel(c)[first_bin..=last_bin]
                .iter()
                .all(|x| x.is_finite())
        }) {
            return Err(E::NonFinite);
        }
        if let Some(label) = label
            && label >= self.labels.len()
        {
            return Err(E::Label {
                label,
                labels: self.labels.len(),
            });
        }

        // The label's sums with this block are worked out beside the ones
        // held, and kept only once the noise has taken the block too.
        let scored = label.filter(|&l| {
            !self.labels[l].subtract || self.noise.seen() >= self.config.min_noise_blocks
        });
        if let Some(l) = scored {
            let held = &self.groups[l];
            self.scratch
                .set(held.values(), held.used())
                .expect("sums held are of the band and finite");
            let against = self.labels[l].subtract.then(|| self.noise.mean());
            self.scratch
                .add_block(spectra, marks, against)
                .map_err(E::Pairs)?;
        }
        if noise {
            self.noise.learn(spectra).map_err(E::Pairs)?;
        }
        if let Some(l) = scored {
            std::mem::swap(&mut self.scratch, &mut self.groups[l]);
        }

        if self.blocks == 0 {
            self.group_start = span.start();
        }
        self.blocks += 1;
        self.cursor.advance(span);
        self.stream = Some(spectra.stream());
        if self.blocks == self.config.group {
            self.close_group(span.end());
        }
        Ok(())
    }

    /// Reads label `label` over its last `groups` groups, or over those held
    /// where fewer are, under the priors `look` (regions to look in; none
    /// looks everywhere) and `discounted` (regions to pass over): one
    /// [`Report::Source`] per peak, in falling order of value, then one
    /// [`Report::Reading`]. Each message is stamped with the stream of the
    /// spectra last consumed and the span from the first frame of the oldest
    /// group read to the end of the newest. With no group held it emits
    /// nothing. A call emits at most `sources + 1` messages.
    ///
    /// It changes nothing held: readings may overlap, and a priors' set
    /// belongs to this reading alone. A partial group is in no reading. The
    /// groups held are read under the calibration held now.
    ///
    /// Refuses, emitting nothing and changing nothing: a label not below the
    /// count of labels; `groups` of 0 or above `window`; a prior the scan
    /// cannot place ([`ResponseError::Prior`], naming its list and index);
    /// and a sum of the voters that would hold a value not finite.
    pub fn read(
        &mut self,
        label: usize,
        groups: usize,
        look: &[Region],
        discounted: &[Region],
        messages: &mut impl MessageSink<Message<Report>>,
    ) -> Result<(), SpeechDirectionError> {
        use SpeechDirectionError as E;
        if label >= self.labels.len() {
            return Err(E::Label {
                label,
                labels: self.labels.len(),
            });
        }
        if !(1..=self.config.window).contains(&groups) {
            return Err(E::Groups { groups });
        }
        self.scan
            .check_priors(look, discounted)
            .map_err(E::Response)?;
        let tally = &self.tallies[label];
        let reading = match tally.read(groups, &mut self.scratch) {
            Ok(Some(reading)) => reading,
            Ok(None) => return Ok(()),
            Err(TallyError::Overflow) => return Err(E::Overflow),
            Err(error) => unreachable!("a reading checked above: {error}"),
        };
        let stream = self.stream.expect("a group held is of a block consumed");
        let mut sources = 0;
        if reading.summed {
            self.scan.scan(&self.scratch).expect("sums of the band");
            sources = self
                .scan
                .peaks(
                    look,
                    discounted,
                    self.config.apart,
                    &mut self.peaks[..self.config.sources],
                )
                .expect("priors and a separation checked");
            let mut voters = 0;
            for group in tally.groups(groups) {
                if let Some(own) = group.own {
                    self.own[voters] = own;
                    voters += 1;
                }
            }
            self.scan
                .scatters(
                    &self.peaks[..sources],
                    &self.own[..voters],
                    look,
                    discounted,
                    &mut self.work[..voters],
                    &mut self.scatters[..sources],
                )
                .expect("places the scan reported and priors checked");
            self.scan
                .resolutions(&self.peaks[..sources], &mut self.resolutions[..sources])
                .expect("places the scan reported");
            self.scan
                .observed(&self.peaks[..sources], &mut self.observed[..sources])
                .expect("places the scan reported");
            let kind = self.labels[label].kind;
            for (((peak, &Scatter { spread, looks }), resolution), observed) in self.peaks
                [..sources]
                .iter()
                .zip(&self.scatters)
                .zip(&self.resolutions)
                .zip(&self.observed)
            {
                let region = self
                    .scan
                    .sighted(peak, resolution.lobe.widened(spread))
                    .expect("a place the scan reported, extents of its shape in range");
                let sighting = Sighting::new(
                    region,
                    Some(Deviation::Scatter { spread, looks }),
                    Some(*resolution),
                    Some(*observed),
                    kind,
                    peak.value.clamp(0.0, 1.0),
                    self.config.observer,
                )
                .expect(
                    "a confidence held within [0, 1], a spread within the region, \
                     extents of its shape in range",
                );
                messages.emit(Message {
                    stream,
                    span: reading.span,
                    body: Report::Source(Source {
                        label,
                        sighting,
                        value: peak.value,
                        height: peak.height,
                    }),
                });
            }
        }
        messages.emit(Message {
            stream,
            span: reading.span,
            body: Report::Reading(Counts {
                label,
                groups: reading.groups,
                voters: reading.voters,
                sources,
            }),
        });
        Ok(())
    }

    /// The calibration the scan holds.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Replaces the calibration, as [`Scan::set_calibration`] does;
    /// allocates nothing. Evidence held is of the microphones' signals and is
    /// read under the new calibration at the next reading; the own places of
    /// groups already pushed were read under the old one, and a caller that
    /// wants neither calls [`SpeechDirection::lost`] first. It takes effect
    /// by the order of calls, at no index of the stream. Refuses, changing
    /// nothing, a calibration of other microphones or other grid points.
    pub fn set_calibration(
        &mut self,
        calibration: &Calibration,
    ) -> Result<(), SpeechDirectionError> {
        self.scan
            .set_calibration(calibration)
            .map_err(SpeechDirectionError::Response)?;
        self.calibration
            .replace(calibration)
            .expect("a calibration the scan took");
        Ok(())
    }

    /// States a discontinuity: blocks after the last one consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index and emits nothing. The groups in flight
    /// and every tally are dropped, so that no reading spans a gap; the
    /// noise is kept, being an average of the room with no edge, and a
    /// caller that wants it gone calls [`NoiseCross::forget`] through
    /// [`SpeechDirection::noise_mut`]. The next spectra may start anywhere
    /// and start a new grid of groups.
    pub fn lost(&mut self) {
        self.cursor.lost();
        for sums in &mut self.groups {
            sums.clear();
        }
        for tally in &mut self.tallies {
            tally.lost();
        }
        self.blocks = 0;
    }

    /// Saves the state by the layout rules of `brenn_stage::saved`: its
    /// mark, `spd2`; the shape, for the check (the block, the band, the
    /// group, the window, the labels, each its kind as a `u8`, 0 talker,
    /// 1 not talker, 2 unclassified, and whether it subtracts, and the
    /// layout: the count of microphones, each position and the frames per
    /// metre, by their bits); the cursor;
    /// the stream last consumed, an option; the blocks counted in the group
    /// in flight and its first frame; the calibration; the noise; then per
    /// label the group's sums and the tally, each by its own `save`.
    /// Allocates only where `put`'s vector is short of room.
    pub fn save(&self, put: &mut Put<'_>) {
        let c = &self.config;
        put.mark(MARK);
        for value in [c.block, c.first_bin, c.last_bin, c.group, c.window] {
            put.usize(value);
        }
        put.usize(self.labels.len());
        for label in &self.labels {
            put.u8(label.kind.byte());
            put.bool(label.subtract);
        }
        let layout = self.scan.response().layout();
        put.usize(layout.mics());
        for position in layout.positions() {
            put.f32s(position);
        }
        put.f32(layout.frames_per_metre());
        self.cursor.save(put);
        put.option(self.stream, |put, stream| put.stream(stream));
        put.usize(self.blocks);
        put.u64(self.group_start);
        self.calibration.save(put);
        self.noise.save(put);
        for (sums, tally) in self.groups.iter().zip(&self.tallies) {
            sums.save(put);
            tally.save(put);
        }
    }

    /// Restores a state [`SpeechDirection::save`] saved of this shape: on a
    /// stage of another layout, however near, it is refused. Refuses another
    /// mark, bytes that end early, another shape (`"speech direction
    /// shape"`), a count of blocks not below the group (`"group blocks"`),
    /// what each part's restore refuses, an own place the scan does not
    /// report (`"tally own"`), and parts that do not continue one another
    /// (`"speech direction parts"`): a group in flight that does not end
    /// where the cursor does, or a tally holding groups where the stream is
    /// not saved or whose newest group does not end where the next starts.
    /// Everything is read before anything changes, so a refusal changes
    /// nothing; it allocates nothing.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let (cursor, stream, blocks, group_start) = self.saved_head(&mut ahead)?;
        self.calibration.check(&mut ahead)?;
        self.noise.check(&mut ahead)?;
        // The next group starts where the group in flight started, or where
        // the cursor ends; every tally's newest group ends there.
        let parts = Refused::Value {
            what: "speech direction parts",
        };
        let in_flight = blocks as u64 * self.config.block as u64;
        if blocks > 0
            && !(cursor.anchored() && group_start.checked_add(in_flight) == Some(cursor.end()))
        {
            return Err(parts);
        }
        let next = if blocks > 0 {
            group_start
        } else {
            cursor.end()
        };
        let scan = &mut self.scan;
        for (sums, tally) in self.groups.iter().zip(&self.tallies) {
            sums.check(&mut ahead)?;
            let newest = tally.check(&mut ahead, |own| scan.reports(own))?;
            if newest.is_some_and(|end| !(cursor.anchored() && stream.is_some() && end == next)) {
                return Err(parts);
            }
        }

        let mut parts = take.clone();
        self.saved_head(&mut parts).expect("read once already");
        self.calibration
            .restore(&mut parts)
            .expect("read once already");
        self.scan
            .set_calibration(&self.calibration)
            .expect("a calibration of the scan's shape");
        self.noise.restore(&mut parts).expect("read once already");
        for (sums, tally) in self.groups.iter_mut().zip(&mut self.tallies) {
            sums.restore(&mut parts).expect("read once already");
            tally.restore(&mut parts).expect("read once already");
        }
        self.cursor = cursor;
        self.stream = stream;
        self.blocks = blocks;
        self.group_start = group_start;
        *take = ahead;
        Ok(())
    }

    /// Reads the saved state up to its calibration.
    fn saved_head(
        &self,
        take: &mut Take<'_>,
    ) -> Result<(Cursor, Option<StreamKey>, usize, u64), Refused> {
        let c = &self.config;
        let shape = Refused::Value {
            what: "speech direction shape",
        };
        take.mark(MARK)?;
        for value in [c.block, c.first_bin, c.last_bin, c.group, c.window] {
            if take.usize("speech direction shape")? != value {
                return Err(shape);
            }
        }
        if take.usize("speech direction shape")? != self.labels.len() {
            return Err(shape);
        }
        for label in &self.labels {
            let kind = take.u8()?;
            let subtract = take.bool("speech direction shape")?;
            if kind != label.kind.byte() || subtract != label.subtract {
                return Err(shape);
            }
        }
        let layout = self.scan.response().layout();
        if take.usize("speech direction shape")? != layout.mics() {
            return Err(shape);
        }
        for position in layout.positions() {
            for value in position {
                if take.f32()?.to_bits() != value.to_bits() {
                    return Err(shape);
                }
            }
        }
        if take.f32()?.to_bits() != layout.frames_per_metre().to_bits() {
            return Err(shape);
        }
        let mut cursor = Cursor::new();
        cursor.restore(take)?;
        let stream = take.option("stream", |take| take.stream())?;
        let blocks = take.usize("group blocks")?;
        if blocks >= c.group {
            return Err(Refused::Value {
                what: "group blocks",
            });
        }
        let group_start = take.u64()?;
        Ok((cursor, stream, blocks, group_start))
    }

    /// Pushes the group that ends at `end` to every label's tally, each with
    /// its own place where it votes, and starts the next.
    fn close_group(&mut self, end: u64) {
        let span = Span::new(self.group_start, end).expect("a group ends after it starts");
        for (sums, tally) in self.groups.iter_mut().zip(&mut self.tallies) {
            let own = if sums.used() >= self.config.min_marked {
                self.scan.scan(sums).expect("sums of the band");
                let found = self
                    .scan
                    .peaks(&[], &[], 0.0, &mut self.peaks[..1])
                    .expect("no prior and a separation of 0");
                (found == 1).then(|| self.peaks[0].place)
            } else {
                None
            };
            tally
                .push(span, sums, own)
                .expect("groups of one cursor continue");
            sums.clear();
        }
        self.blocks = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::LineArray;
    use crate::pair_response::DirectionScan;
    use crate::region::{AngleBox, Ball, Cone, Side};
    use crate::spectrum::{BlockTransform, BlockTransformConfig, Complex};
    use crate::test_signals::{
        DEGREE, TESTED_SPEECH_DIRECTION_LABEL, at, erred, gain_and_delay, identity, moving, source,
        sum, test_array, tested_speech_direction_config, tested_vad_config, tilted_plane_wave,
        views, with_noise,
    };
    use crate::vad::{Reading, Vad};
    use crate::vec3::{between, norm, sub, unit, widen};
    use brenn_stage::Planar;

    const SCALE: f32 = 16000.0 / 343.0;
    const STREAM: StreamKey = StreamKey(6);
    const BLOCK: usize = 256;
    /// 64 groups, about 2 s.
    const LEN: usize = 1 << 15;
    const FULL: (f64, f64) = (0.02, 0.25);
    const LOWER: (f64, f64) = (0.02, 0.13);
    const UPPER: (f64, f64) = (0.14, 0.25);
    const OUTER: [(usize, usize); 1] = [(0, 3)];

    /// Per block: its marks, its label and whether it is noise.
    type Decide = Box<dyn FnMut(Spectra<'_>) -> (Vec<bool>, Option<usize>, bool)>;
    type Said = Vec<Message<Report>>;

    fn layout() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    const TESTED: Label = TESTED_SPEECH_DIRECTION_LABEL;

    const PLAIN: Label = Label {
        kind: Kind::Unclassified,
        subtract: false,
    };

    fn built(labels: &[Label], config: SpeechDirectionConfig) -> SpeechDirection {
        SpeechDirection::new(&layout(), &identity(4), &OUTER, &[1.0], labels, config).unwrap()
    }

    /// The tested setting.
    fn stage() -> SpeechDirection {
        built(&[TESTED], tested_speech_direction_config())
    }

    /// One label that does not subtract: what a block adds is its own.
    fn plain() -> SpeechDirection {
        built(&[PLAIN], tested_speech_direction_config())
    }

    fn add(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
        a.iter().zip(b).map(|(a, b)| sum(a, b)).collect()
    }

    /// `mics` silent for `off` frames and sounding for `on`, over and over.
    fn gated(mics: Vec<Vec<f32>>, off: usize, on: usize) -> Vec<Vec<f32>> {
        mics.into_iter()
            .map(|m| {
                m.iter()
                    .enumerate()
                    .map(|(t, &x)| if t % (off + on) >= off { x } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    /// Every bin marked, every block under `label` and flagged `noise`.
    fn all(label: Option<usize>, noise: bool) -> Decide {
        Box::new(move |_| (vec![true; BLOCK + 1], label, noise))
    }

    /// The tested decision: [`Vad`]'s marks, every block under label 0, and
    /// the blocks it does not call speech flagged as noise.
    fn by_vad() -> Decide {
        let mut vad = Vad::new(tested_vad_config()).unwrap();
        Box::new(move |spectra| {
            let mut speech = false;
            vad.process(spectra, None, &mut |m: Message<Reading>| {
                speech = m.body.speech;
            })
            .unwrap();
            (vad.marks().to_vec(), Some(0), !speech)
        })
    }

    /// Every block of `mics`, a stream from frame 0, as the block transform
    /// hands it: its span and its values, channel after channel.
    fn blocks(mics: &[Vec<f32>]) -> Vec<(Span, Vec<Complex>)> {
        let views = views(mics);
        let frames = Planar::new(STREAM, 0, &views).unwrap();
        let mut transform = BlockTransform::new(BlockTransformConfig {
            channels: mics.len(),
            block: BLOCK,
        })
        .unwrap();
        let mut out = Vec::new();
        transform
            .process(
                &frames,
                Span::new(0, mics[0].len() as u64).unwrap(),
                &mut |spectra| {
                    let values = (0..spectra.channels())
                        .flat_map(|c| spectra.channel(c).iter().copied())
                        .collect();
                    out.push((spectra.span(), values));
                },
            )
            .unwrap();
        out
    }

    /// Hands `blocks` to `stage` as `decide` says of each, calling `after`
    /// with the stage and the count of blocks taken so far.
    fn feed(
        stage: &mut SpeechDirection,
        blocks: &[(Span, Vec<Complex>)],
        decide: &mut Decide,
        after: &mut dyn FnMut(&mut SpeechDirection, usize),
    ) {
        for (taken, (span, values)) in blocks.iter().enumerate() {
            let spectra = Spectra::new(STREAM, *span, 4, values).unwrap();
            let (marks, label, noise) = decide(spectra);
            stage.process(spectra, &marks, label, noise).unwrap();
            after(stage, taken + 1);
        }
    }

    fn fed(stage: &mut SpeechDirection, mics: &[Vec<f32>], decide: &mut Decide) {
        feed(stage, &blocks(mics), decide, &mut |_, _| {});
    }

    fn read_with(
        stage: &mut SpeechDirection,
        label: usize,
        groups: usize,
        discounted: &[Region],
    ) -> Said {
        let mut said = Vec::new();
        stage
            .read(label, groups, &[], discounted, &mut |m| said.push(m))
            .unwrap();
        for source in sources(&said) {
            stated(&source);
        }
        said
    }

    /// A source's sighting's wider extent and its deviation's `spread`, in
    /// radians, and its resolution's `lobe`, once it is checked that it
    /// states a [`Deviation::Scatter`], a resolution and an observed peak,
    /// and that its region reaches, in each extent, the larger of the spread
    /// and the lobe's same extent: the finder's region is never narrower
    /// than its lobe, nor its widest than its spread.
    fn stated(source: &Source) -> (f32, f32, Extents) {
        let s = source.sighting;
        let (Some(Deviation::Scatter { spread, .. }), Some(resolution), Some(_)) =
            (s.deviation(), s.resolution(), s.observed())
        else {
            panic!("not every claim stated: {source:?}");
        };
        let floor = resolution.lobe;
        let extents = s.region().extents();
        assert_eq!(extents, floor.widened(spread), "{source:?}");
        assert!(widest(&extents) >= spread, "{source:?}");
        if let Extents::Sides {
            toward_axis,
            from_axis,
        } = extents
        {
            let Extents::Sides {
                toward_axis: low,
                from_axis: high,
            } = floor
            else {
                panic!("{source:?}");
            };
            assert_eq!(toward_axis, spread.max(low).min(PI), "{source:?}");
            assert_eq!(from_axis, spread.max(high).min(PI), "{source:?}");
        }
        (widest(&extents), spread, floor)
    }

    /// The largest of `extents`' figures.
    fn widest(extents: &Extents) -> f32 {
        match *extents {
            Extents::Sides {
                toward_axis,
                from_axis,
            } => toward_axis.max(from_axis),
            Extents::Rectangle {
                ahead,
                behind,
                to_side,
                from_side,
            } => ahead.max(behind).max(to_side).max(from_side),
            Extents::Metres(r) => r,
        }
    }

    fn read(stage: &mut SpeechDirection, groups: usize) -> Said {
        read_with(stage, 0, groups, &[])
    }

    fn sources(said: &Said) -> Vec<Source> {
        said.iter()
            .filter_map(|m| match m.body {
                Report::Source(s) => Some(s),
                Report::Reading(_) => None,
            })
            .collect()
    }

    fn counts(said: &Said) -> Counts {
        match said.last().map(|m| m.body) {
            Some(Report::Reading(c)) => c,
            other => panic!("no counts last: {other:?}"),
        }
    }

    /// A cone's angle from the line, and its sighting's spread, in degrees.
    fn cone_deg(source: &Source) -> (f32, f32) {
        let (_, spread, _) = stated(source);
        match source.sighting.region() {
            Region::Cone(cone) => (cone.angle() / DEGREE, spread / DEGREE),
            other => panic!("not a cone: {other:?}"),
        }
    }

    /// The angles in degrees of a reading's sightings.
    fn angles(said: &Said) -> Vec<f32> {
        sources(said).iter().map(|s| cone_deg(s).0).collect()
    }

    /// Readings over 31 groups, the first once 63 groups are complete and
    /// then every 16.
    fn readings(stage: &mut SpeechDirection, mics: &[Vec<f32>], decide: &mut Decide) -> Vec<Said> {
        let mut said = Vec::new();
        feed(stage, &blocks(mics), decide, &mut |s, taken| {
            let groups = taken / 2;
            if taken % 2 == 0 && groups >= 63 && (groups - 63) % 16 == 0 {
                said.push(read(s, 31));
            }
        });
        said
    }

    #[test]
    fn one_source_is_read_where_it_is_on_no_list() {
        let len = 1 << 16;
        let mut degrees: Vec<f32> = (2..=10).map(|i| i as f32 * 15.0).collect();
        degrees.extend([98.3, 138.9]);
        for (i, &degrees) in degrees.iter().enumerate() {
            for tilted in [false, true] {
                let seed = 7 + i as u64;
                let clean = if tilted {
                    tilted_plane_wave(&test_array(), degrees * DEGREE, len, 0.1, seed).mics
                } else {
                    source(&layout(), &at(degrees), FULL, len, 0.1, seed)
                };
                let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 50 + i as u64);
                let said = readings(&mut stage(), &mics, &mut by_vad());
                assert_eq!(said.len(), 5);
                for reading in &said {
                    let first = sources(reading)[0];
                    let (angle, _) = cone_deg(&first);
                    let what = format!("{degrees}, tilted {tilted}: {:?}", angles(reading));
                    assert!((angle - degrees).abs() < 1.0, "{what}");
                    assert!(
                        matches!(first.sighting.deviation(), Some(Deviation::Scatter { .. })),
                        "{what}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_source_near_the_lines_end_states_a_wider_sighting_than_one_at_broadside() {
        let len = 1 << 16;
        let mut halves = Vec::new();
        for (i, degrees) in [30.0, 90.0].into_iter().enumerate() {
            let clean = source(&layout(), &at(degrees), FULL, len, 0.1, 7 + i as u64);
            let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 50 + i as u64);
            let said = readings(&mut stage(), &mics, &mut by_vad());
            let half: Vec<f32> = said
                .iter()
                .map(|r| stated(&sources(r)[0]).0 / DEGREE)
                .collect();
            halves.push(half);
        }
        let (near_end, broadside) = (&halves[0], &halves[1]);
        let widest_at_broadside = broadside.iter().copied().fold(0.0, f32::max);
        assert!(
            near_end.iter().all(|&h| h > widest_at_broadside),
            "30°: {near_end:?}, 90°: {broadside:?}"
        );
    }

    /// What a [`Scan`] of `layout` over pairs `pairs` weighted `weights` at
    /// `points` gives as the scatter, the resolution and the observed peak
    /// of each of `sources`' places, on `stage`'s label 0's sum over its
    /// last `groups` groups and the own places of those groups, re-read from
    /// its tally under no priors.
    fn claims_re_read(
        stage: &SpeechDirection,
        layout: &Layout,
        weights: &[f32],
        points: usize,
        groups: usize,
        sources: &[Source],
    ) -> Vec<(Scatter, Resolution, Extents)> {
        let tally = stage.tally(0);
        let band = tally.band().clone();
        let mut sums = PairSums::new(&band);
        tally.read(groups, &mut sums).unwrap().unwrap();
        let mut scan = Scan::new(layout, &identity(4), &band, weights, points).unwrap();
        scan.scan(&sums).unwrap();
        let peaks: Vec<Peak> = sources
            .iter()
            .map(|s| Peak {
                place: s.sighting.region().place(),
                value: s.value,
                height: s.height,
            })
            .collect();
        let own: Vec<Region> = tally.groups(groups).filter_map(|g| g.own).collect();
        let mut work = vec![0.0; own.len()];
        let mut scatters = vec![
            Scatter {
                spread: -1.0,
                looks: u32::MAX,
            };
            peaks.len()
        ];
        scan.scatters(&peaks, &own, &[], &[], &mut work, &mut scatters)
            .unwrap();
        let unwritten = Resolution {
            lobe: Extents::Metres(-1.0),
            merge: None,
        };
        let mut resolutions = vec![unwritten; peaks.len()];
        scan.resolutions(&peaks, &mut resolutions).unwrap();
        let mut observed = vec![Extents::Metres(-1.0); peaks.len()];
        scan.observed(&peaks, &mut observed).unwrap();
        (0..peaks.len())
            .map(|k| (scatters[k], resolutions[k], observed[k]))
            .collect()
    }

    /// `got` within `tolerance` of `want` in every figure, of one kind.
    fn near(got: &Extents, want: &Extents, tolerance: f32) -> bool {
        let figures = |e: &Extents| match *e {
            Extents::Sides {
                toward_axis,
                from_axis,
            } => (0, vec![toward_axis, from_axis]),
            Extents::Rectangle {
                ahead,
                behind,
                to_side,
                from_side,
            } => (1, vec![ahead, behind, to_side, from_side]),
            Extents::Metres(r) => (2, vec![r]),
        };
        let ((a, g), (b, w)) = (figures(got), figures(want));
        a == b && g.iter().zip(&w).all(|(g, w)| (g - w).abs() <= tolerance)
    }

    /// A reading's sighting states each claim as the scan gives it at its
    /// peak on the reading's own sum: its scatter and count of looks, its
    /// lobe and merge reach, and its observed peak. On the tested line two
    /// sides each, equal to the bit; on the square, a source 40° out of its
    /// plane, angle boxes, the merge reach's two sides equal; on the
    /// tetrahedron, a volume, sides and no merge reach.
    #[test]
    fn a_sighting_states_each_claim_the_scan_gives_at_its_peak() {
        let len = 1 << 16;
        let clean = source(&layout(), &at(60.0), FULL, len, 0.1, 7);
        let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 50);
        let mut line = stage();
        fed(&mut line, &mics, &mut by_vad());
        let said = sources(&read(&mut line, 31));
        assert!(!said.is_empty());
        let points = tested_speech_direction_config().points;
        let again = claims_re_read(&line, &layout(), &[1.0], points, 31, &said);
        for (source, (scatter, resolution, observed)) in said.iter().zip(&again) {
            let s = source.sighting;
            assert!(
                matches!(
                    s.resolution(),
                    Some(Resolution {
                        lobe: Extents::Sides { .. },
                        merge: Some(Extents::Sides { .. })
                    })
                ),
                "{source:?}"
            );
            assert!(
                matches!(s.observed(), Some(Extents::Sides { .. })),
                "{source:?}"
            );
            assert!(scatter.looks >= 2, "{source:?}");
            assert_eq!(
                s.deviation(),
                Some(Deviation::Scatter {
                    spread: scatter.spread,
                    looks: scatter.looks
                }),
                "{source:?}"
            );
            assert_eq!(s.resolution(), Some(*resolution), "{source:?}");
            assert_eq!(s.observed(), Some(*observed), "{source:?}");
        }

        let rise = 40.0 * DEGREE;
        let u = [rise.cos(), 0.0, rise.sin()];
        let region: Region = Cone::new([0.0; 3], u, 0.0, 0.0).unwrap().into();
        let clean = source(&square(), &region, FULL, len, 0.1, 8);
        let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 51);
        let mut plane = on_the_square();
        fed(&mut plane, &mics, &mut by_vad());
        let said = sources(&read(&mut plane, 31));
        assert!(!said.is_empty());
        let again = claims_re_read(&plane, &square(), &[1.0; 6], 800, 31, &said);
        for (source, (scatter, resolution, observed)) in said.iter().zip(&again) {
            let s = source.sighting;
            let (
                Some(Deviation::Scatter { spread, looks }),
                Some(Resolution {
                    lobe,
                    merge:
                        Some(
                            merge @ Extents::Rectangle {
                                ahead,
                                behind,
                                to_side,
                                from_side,
                            },
                        ),
                }),
                Some(seen @ Extents::Rectangle { .. }),
            ) = (s.deviation(), s.resolution(), s.observed())
            else {
                panic!("not every claim an angle box's: {source:?}");
            };
            assert_eq!(to_side, from_side, "{source:?}");
            assert!(ahead > 0.0 && behind > 0.0, "{source:?}");
            // The scan reads the sighting's direction from its box's axis,
            // which `f32` rounding keeps within a few ulps of the peak's.
            let what = format!("{source:?} {scatter:?} {resolution:?} {observed:?}");
            assert_eq!(looks, scatter.looks, "{what}");
            assert!((spread - scatter.spread).abs() < 1e-5, "{what}");
            assert!(near(&lobe, &resolution.lobe, 1e-5), "{what}");
            assert!(near(&merge, &resolution.merge.unwrap(), 1e-5), "{what}");
            assert!(near(&seen, observed, 1e-5), "{what}");
        }

        let s = 0.05 / (2.0 * 2.0f32.sqrt());
        let tetrahedron =
            Layout::new(&[[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], SCALE).unwrap();
        let config = SpeechDirectionConfig {
            points: 800,
            ..tested_speech_direction_config()
        };
        let mut volume = SpeechDirection::new(
            &tetrahedron,
            &identity(4),
            &SIX,
            &[1.0; 6],
            &[TESTED],
            config,
        )
        .unwrap();
        let clean = source(&tetrahedron, &region, FULL, len, 0.1, 9);
        let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 52);
        fed(&mut volume, &mics, &mut by_vad());
        let said = sources(&read(&mut volume, 31));
        assert!(!said.is_empty());
        let again = claims_re_read(&volume, &tetrahedron, &[1.0; 6], 800, 31, &said);
        for (source, (scatter, resolution, observed)) in said.iter().zip(&again) {
            let s = source.sighting;
            let what = format!("{source:?} {scatter:?} {resolution:?} {observed:?}");
            let (
                Some(Deviation::Scatter { spread, looks }),
                Some(Resolution { lobe, merge: None }),
                Some(seen @ Extents::Sides { .. }),
            ) = (s.deviation(), s.resolution(), s.observed())
            else {
                panic!("{what}");
            };
            assert_eq!(looks, scatter.looks, "{what}");
            assert!((spread - scatter.spread).abs() < 1e-5, "{what}");
            assert!(near(&lobe, &resolution.lobe, 1e-5), "{what}");
            assert!(near(&seen, observed, 1e-5), "{what}");
        }
    }

    /// A source that starts part way through the tally's window, read after
    /// every block by a stage that sums a reading of one voter: the first
    /// sighting rests on fewer than two looks, every sighting of fewer than
    /// two states the whole range, its spread `pi`, and the first rests on
    /// fewer looks than the last.
    #[test]
    fn looks_grow_over_an_onset() {
        let len = 1 << 16;
        let onset = 1 << 15;
        let clean = source(&layout(), &at(80.0), FULL, len, 0.1, 11);
        let started: Vec<Vec<f32>> = clean
            .into_iter()
            .map(|m| {
                m.iter()
                    .enumerate()
                    .map(|(t, &x)| if t >= onset { x } else { 0.0 })
                    .collect()
            })
            .collect();
        let mics = with_noise(&started, 0.001, 53);
        let mut looks = Vec::new();
        let config = SpeechDirectionConfig {
            min_voters: 1,
            ..tested_speech_direction_config()
        };
        feed(
            &mut built(&[TESTED], config),
            &blocks(&mics),
            &mut by_vad(),
            &mut |s, _| {
                for source in sources(&read(s, 31)).iter().take(1) {
                    let Some(Deviation::Scatter { spread, looks: n }) = source.sighting.deviation()
                    else {
                        panic!("{source:?}");
                    };
                    if n < 2 {
                        assert_eq!(spread, PI, "{source:?}");
                        assert_eq!(widest(&source.sighting.region().extents()), PI);
                    }
                    looks.push(n);
                }
            },
        );
        let (first, last) = (looks[0], *looks.last().unwrap());
        assert!(first < 2, "{looks:?}");
        assert!(first < last, "{looks:?}");
    }

    /// The seed triples (talker, steady source, noise) the tests over a
    /// steady source read.
    const HUM_SEEDS: [(u64, u64, u64); 3] = [(131, 132, 133), (201, 202, 203), (301, 17, 909)];

    /// Whether every frame of a block lies in the talker's silences of
    /// [`gated`]`(…, 8000, 16000)`.
    fn in_silence(span: Span) -> bool {
        (span.start()..span.end()).all(|t| t % 24000 < 8000)
    }

    /// A talker at 138.9° at power 0.1, sounding for 16000 frames of every
    /// 24000, over a steady source of power `level` at 90°, the same on
    /// every microphone, and each microphone's own noise, read by `stage`
    /// under `decide`.
    fn over_a_hum(
        stage: &mut SpeechDirection,
        decide: &mut Decide,
        level: f64,
        (talker, hum, noise): (u64, u64, u64),
    ) -> Vec<Said> {
        let len = 1 << 16;
        let talker = gated(
            source(&layout(), &at(138.9), FULL, len, 0.1, talker),
            8000,
            16000,
        );
        let hum = source(&layout(), &at(90.0), FULL, len, level, hum);
        let mics = with_noise(&add(&talker, &hum), 0.001, noise);
        readings(stage, &mics, decide)
    }

    /// The assembly built with `min_noise_blocks` 0, whose label is scored
    /// from its first block: never told of a noise block, it is the form
    /// without subtraction.
    fn unsubtracted() -> SpeechDirection {
        built(
            &[TESTED],
            SpeechDirectionConfig {
                min_noise_blocks: 0,
                ..tested_speech_direction_config()
            },
        )
    }

    /// [`Vad`]'s marks, every block under label 0, no block flagged as noise.
    fn by_vad_never_noise() -> Decide {
        let mut vad = by_vad();
        Box::new(move |spectra| {
            let (marks, label, _) = vad(spectra);
            (marks, label, false)
        })
    }

    /// The first sighting of each reading that reports one, as a cone's
    /// angle and half width in degrees.
    fn firsts(said: &[Said]) -> Vec<(f32, f32)> {
        said.iter()
            .filter_map(|s| sources(s).first().map(cone_deg))
            .collect()
    }

    // The flag here is the test's own, true on exactly the blocks wholly in
    // the talker's silences, so the test holds the subtraction and not the
    // detector; every bin is marked, so no mark selects a bin by the steady
    // source's power. The 10° on the talker is set from the worst of fifteen
    // readings, 6.7° off, and is no figure of accuracy. The second sighting
    // the subtracting form reports is a remainder of the steady source the
    // subtraction leaves: a limit, not a behaviour anyone wants.
    #[test]
    fn the_subtraction_removes_a_steady_source_where_the_marks_do_not_select_on_it() {
        for seeds in HUM_SEEDS {
            let without = over_a_hum(&mut unsubtracted(), &mut all(Some(0), false), 0.2, seeds);
            let found = firsts(&without);
            assert!(!found.is_empty(), "{seeds:?}");
            for (angle, _) in &found {
                assert!((angle - 90.0).abs() < 5.0, "{seeds:?}: {found:?}");
            }

            let mut truth: Decide =
                Box::new(|spectra| (vec![true; BLOCK + 1], Some(0), in_silence(spectra.span())));
            let with = over_a_hum(&mut stage(), &mut truth, 0.2, seeds);
            assert!(!firsts(&with).is_empty(), "{seeds:?}");
            for said in &with {
                let read = angles(said);
                let what = format!("{seeds:?}: {read:?}");
                if let Some(first) = read.first() {
                    assert!((first - 138.9).abs() < 10.0, "{what}");
                }
                if let Some(second) = read.get(1) {
                    assert!((second - 90.0).abs() < 15.0, "{what}");
                }
            }
        }
    }

    // The halves at 0.09 and 0.2 hold a limit, not a behaviour anyone wants:
    // under the detector's marks the marked bins are those in which the
    // steady source is loud, and the subtraction leaves its phase in them. A
    // build that reads the talker there changes this test.
    #[test]
    fn the_tested_setting_over_a_steady_source() {
        let near = |found: &[(f32, f32)]| {
            found
                .iter()
                .filter(|(angle, _)| (angle - 90.0).abs() < 10.0)
                .count()
        };
        for seeds in HUM_SEEDS {
            let tested = firsts(&over_a_hum(&mut stage(), &mut by_vad(), 0.02, seeds));
            let other = firsts(&over_a_hum(
                &mut unsubtracted(),
                &mut by_vad_never_noise(),
                0.02,
                seeds,
            ));
            for found in [&tested, &other] {
                assert!(found.len() >= 3, "{seeds:?}: {found:?}");
                for (angle, _) in found {
                    assert!((angle - 138.9).abs() < 5.0, "{seeds:?}: {found:?}");
                }
            }

            let tested = firsts(&over_a_hum(&mut stage(), &mut by_vad(), 0.09, seeds));
            let other = firsts(&over_a_hum(
                &mut unsubtracted(),
                &mut by_vad_never_noise(),
                0.09,
                seeds,
            ));
            assert!(
                near(&tested) < near(&other),
                "{seeds:?}: {tested:?} against {other:?}"
            );

            let tested = firsts(&over_a_hum(&mut stage(), &mut by_vad(), 0.2, seeds));
            assert!(!tested.is_empty(), "{seeds:?}");
            for (angle, _) in &tested {
                assert!(*angle < 114.4, "{seeds:?}: {tested:?}");
            }
        }
    }

    #[test]
    fn one_state_reads_each_label_as_a_state_of_that_label_alone() {
        let mics = with_noise(
            &source(&layout(), &at(60.0), FULL, LEN, 0.1, 141),
            0.001,
            142,
        );
        let blocks = blocks(&mics);
        let talker = Label {
            kind: Kind::Talker,
            subtract: true,
        };
        let other = Label {
            kind: Kind::NotTalker,
            subtract: false,
        };
        let config = SpeechDirectionConfig {
            min_noise_blocks: 4,
            ..tested_speech_direction_config()
        };
        // Groups of two blocks hold blocks of both labels in turn.
        let label = |span: Span| {
            let n = span.start() / BLOCK as u64;
            usize::from(n.is_multiple_of(3))
        };
        let noise = |span: Span| (span.start() / BLOCK as u64).is_multiple_of(5);
        let mut both = built(&[talker, other], config);
        let mut alone = [built(&[talker], config), built(&[other], config)];
        let marks = vec![true; BLOCK + 1];
        for (n, (span, values)) in blocks.iter().enumerate() {
            let spectra = Spectra::new(STREAM, *span, 4, values).unwrap();
            let l = label(*span);
            both.process(spectra, &marks, Some(l), noise(*span))
                .unwrap();
            for (which, stage) in alone.iter_mut().enumerate() {
                let mine = (which == l).then_some(0);
                stage.process(spectra, &marks, mine, noise(*span)).unwrap();
            }
            if n % 32 != 31 {
                continue;
            }
            for (which, stage) in alone.iter_mut().enumerate() {
                let mut said = read_with(&mut both, which, 31, &[]);
                assert!(!sources(&said).is_empty(), "{n}, {which}: {said:?}");
                for m in &mut said {
                    match &mut m.body {
                        Report::Source(s) => {
                            assert_eq!(s.sighting.kind(), [talker, other][which].kind);
                            assert_eq!(s.sighting.observer(), Observer(4));
                            assert_eq!(s.sighting.confidence(), s.value.clamp(0.0, 1.0));
                            s.label = 0;
                        }
                        Report::Reading(c) => c.label = 0,
                    }
                }
                assert_eq!(said, read(stage, 31), "{n}, {which}");
            }
        }
    }

    // A talker in bursts and a steady source sounding throughout, sorted
    // block by block: a block the talker sounds in is the speech label's,
    // under the detector's marks; a block wholly in a silence is the other
    // label's and the noise's. The other label's blocks carry every bin: the
    // detector marks few bins of a steady source, and under its marks that
    // label reports no source. The last assertion holds what a label whose
    // blocks are the noise's reads when it subtracts: it still reports near
    // the source, at a low value.
    #[test]
    fn both_kinds_are_read_from_one_state() {
        let len = 1 << 16;
        let talker = gated(
            source(&layout(), &at(138.9), FULL, len, 0.1, 131),
            8000,
            16000,
        );
        let steady = source(&layout(), &at(32.4), FULL, len, 0.02, 132);
        let mics = with_noise(&add(&talker, &steady), 0.001, 133);
        let mut one = built(&[TESTED, PLAIN], tested_speech_direction_config());
        let mut two = built(&[TESTED, TESTED], tested_speech_direction_config());
        let mut vad = Vad::new(tested_vad_config()).unwrap();
        let mut said: [Vec<Said>; 3] = Default::default();
        for (n, (span, values)) in blocks(&mics).iter().enumerate() {
            let spectra = Spectra::new(STREAM, *span, 4, values).unwrap();
            vad.process(spectra, None, &mut |_: Message<Reading>| {})
                .unwrap();
            let (marks, label, noise) = if in_silence(*span) {
                (vec![true; BLOCK + 1], 1, true)
            } else {
                (vad.marks().to_vec(), 0, false)
            };
            one.process(spectra, &marks, Some(label), noise).unwrap();
            two.process(spectra, &marks, Some(label), noise).unwrap();
            let taken = n + 1;
            let groups = taken / 2;
            if taken % 2 == 0 && groups >= 63 && (groups - 63) % 16 == 0 {
                said[0].push(read_with(&mut one, 0, 31, &[]));
                said[1].push(read_with(&mut one, 1, 31, &[]));
                said[2].push(read_with(&mut two, 1, 31, &[]));
            }
        }
        let [speech, other, subtracting] = said;

        let found = firsts(&speech);
        assert!(!found.is_empty());
        for (angle, _) in &found {
            assert!((angle - 138.9).abs() < 5.0, "{found:?}");
        }
        let found = firsts(&other);
        assert!(found.len() >= 3, "{found:?}");
        for (angle, _) in &found {
            assert!((angle - 32.4).abs() < 5.0, "{found:?}");
        }
        for reading in &subtracting {
            if let Some(first) = sources(reading).first() {
                assert!(first.value < 0.5, "{:?}", sources(reading));
            }
        }
    }

    /// The seed triples (source `a`, source `b`, noise) of two sources
    /// taking turns. The line's tests and the re-read take the first; the
    /// square's reading across the change takes all eight.
    const TURN_SEEDS: [(u64, u64, u64); 8] = [
        (21, 22, 23),
        (1, 2, 3),
        (31, 32, 33),
        (41, 42, 43),
        (131, 132, 133),
        (201, 202, 203),
        (301, 17, 909),
        (7, 50, 99),
    ];

    /// Sources `a` and `b` on `stage`'s layout, each over [`FULL`] at power
    /// 0.1 sounding through 32 groups in turn, over each microphone's own
    /// noise, after twelve groups of the noise alone given no label and
    /// learned, under `seeds` (source `a`, source `b`, noise). The stage
    /// once the first turn is complete, and at the end.
    fn in_turns(
        mut stage: SpeechDirection,
        layout: &Layout,
        a: &Region,
        b: &Region,
        seeds: (u64, u64, u64),
    ) -> (SpeechDirection, SpeechDirection) {
        let lead = 24 * BLOCK;
        let len = lead + LEN;
        let a = source(layout, a, FULL, LEN, 0.1, seeds.0);
        let b = source(layout, b, FULL, LEN, 0.1, seeds.1);
        let turns: Vec<Vec<f32>> = a
            .iter()
            .zip(&b)
            .map(|(a, b)| {
                (0..len)
                    .map(|t| match t.checked_sub(lead) {
                        None => 0.0,
                        Some(t) if t < LEN / 2 => a[t],
                        Some(t) => b[t],
                    })
                    .collect()
            })
            .collect();
        let mics = with_noise(&turns, 0.001, seeds.2);
        let mut decide: Decide = Box::new(move |spectra| {
            let lead = spectra.span().start() < lead as u64;
            (vec![true; BLOCK + 1], (!lead).then_some(0), lead)
        });
        let mut first_turn = None;
        feed(&mut stage, &blocks(&mics), &mut decide, &mut |s, taken| {
            if taken == 24 + 64 {
                first_turn = Some(s.clone());
            }
        });
        (first_turn.unwrap(), stage)
    }

    /// Two sources at 45° and 120° on the line, taking turns as
    /// [`in_turns`] has them.
    fn taking_turns() -> SpeechDirection {
        let (mut first_turn, stage) =
            in_turns(stage(), &layout(), &at(45.0), &at(120.0), TURN_SEEDS[0]);
        let first = read(&mut first_turn, 32);
        let (angle, half) = cone_deg(&sources(&first)[0]);
        assert!((angle - 45.0).abs() < 2.0, "{:?}", angles(&first));
        assert!(half < 2.0, "{half}");
        stage
    }

    #[test]
    fn two_sources_taking_turns_are_each_read_in_their_turn_and_pulled_across_it() {
        let mut stage = taking_turns();
        let second = read(&mut stage, 32);
        let (angle, half) = cone_deg(&sources(&second)[0]);
        assert!((angle - 120.0).abs() < 2.0, "{:?}", angles(&second));
        assert!(half < 2.0, "{half}");

        let across = read(&mut stage, 64);
        let found: Vec<(f32, f32)> = sources(&across).iter().map(cone_deg).collect();
        assert_eq!(found.len(), 2, "{found:?}");
        for (source, range) in [(45.0, 44.0..=51.0), (120.0, 114.0..=121.0)] {
            let &(angle, half) = found
                .iter()
                .find(|(a, _)| range.contains(a))
                .unwrap_or_else(|| panic!("{source}: {found:?}"));
            let off = (angle - source).abs();
            assert!(off < 6.0 && half >= off - 1.0 && half < 8.0, "{found:?}");
        }

        // One source asked for: its width is of both sources' groups.
        let mut one = stage.clone();
        one.config.sources = 1;
        let (_, half) = cone_deg(&sources(&read(&mut one, 64))[0]);
        assert!(half > 10.0, "{half}");
    }

    #[test]
    fn a_discounted_cone_is_passed_over_at_that_reading_alone() {
        let mut stage = taking_turns();
        let cone = Region::from(test_array().cone(45.0 * DEGREE, 10.0 * DEGREE).unwrap());
        let said = read_with(&mut stage, 0, 64, &[cone]);
        let found: Vec<(f32, f32)> = sources(&said).iter().map(cone_deg).collect();
        assert!((114.0..=121.0).contains(&found[0].0), "{found:?}");
        assert!(
            found.iter().all(|(a, _)| (a - 45.0).abs() > 10.0),
            "{found:?}"
        );
        let (angle, half) = found[0];
        assert!(
            half < 8.0 && half >= (angle - 120.0).abs() - 1.0,
            "{found:?}"
        );

        let before = stage.clone();
        let ball = Region::from(Ball::new([1.0, 0.0, 0.0], 0.1).unwrap());
        let mut emitted = 0;
        assert_eq!(
            stage.read(0, 64, &[], &[cone, ball], &mut |_| emitted += 1),
            Err(SpeechDirectionError::Response(ResponseError::Prior {
                list: crate::pair_response::Priors::Discounted,
                index: 1
            }))
        );
        assert_eq!(emitted, 0);
        assert_eq!(saved(&stage), saved(&before));

        let open = angles(&read(&mut stage, 64));
        assert!(
            open[..2].iter().any(|a| (44.0..=51.0).contains(a)),
            "{open:?}"
        );
    }

    #[test]
    fn blocks_given_no_label_add_nothing() {
        let mics = source(&layout(), &at(90.0), FULL, LEN, 0.1, 5);
        let mut stage = plain();
        fed(&mut stage, &mics, &mut all(None, true));
        let said = read(&mut stage, 31);
        assert_eq!(
            said.iter().map(|m| m.body).collect::<Vec<_>>(),
            [Report::Reading(Counts {
                label: 0,
                groups: 31,
                voters: 0,
                sources: 0
            })]
        );
        assert_eq!(stage.noise().seen(), (LEN / BLOCK) as u64);
    }

    #[test]
    fn only_marked_bins_are_read() {
        let a = source(&layout(), &at(45.0), UPPER, LEN, 0.4, 41);
        let b = source(&layout(), &at(120.0), LOWER, LEN, 0.1, 42);
        let mut stage = plain();
        let mut lower: Decide = Box::new(|_| {
            let marks = (0..=BLOCK).map(|k| (10..=69).contains(&k)).collect();
            (marks, Some(0), false)
        });
        fed(&mut stage, &add(&a, &b), &mut lower);
        let found = angles(&read(&mut stage, 31));
        assert!((found[0] - 120.0).abs() < 3.0, "{found:?}");
        assert!(found.iter().all(|a| (a - 45.0).abs() > 10.0), "{found:?}");
    }

    #[test]
    fn digital_silence_adds_nothing() {
        for mut stage in [
            plain(),
            built(
                &[TESTED],
                SpeechDirectionConfig {
                    min_noise_blocks: 0,
                    ..tested_speech_direction_config()
                },
            ),
        ] {
            fed(
                &mut stage,
                &vec![vec![0.0; LEN]; 4],
                &mut all(Some(0), true),
            );
            let c = counts(&read(&mut stage, 31));
            assert_eq!((c.groups, c.voters, c.sources), (31, 0, 0));
        }
    }

    #[test]
    fn a_bin_with_a_microphone_at_zero_is_read_as_an_unmarked_one() {
        let a = source(&layout(), &at(45.0), LOWER, LEN, 0.4, 73);
        let b = source(&layout(), &at(120.0), UPPER, LEN, 0.1, 74);
        let (mut zeroed, mut unmarked) = (plain(), plain());
        let all = vec![true; BLOCK + 1];
        let mut upper = all.clone();
        upper[10..=69].fill(false);
        let cut = 2 * (BLOCK + 1);
        for (span, values) in blocks(&add(&a, &b)) {
            let mut zeros = values.clone();
            zeros[cut + 10..=cut + 69].fill(Complex::ZERO);
            let spectra = Spectra::new(STREAM, span, 4, &zeros).unwrap();
            zeroed.process(spectra, &all, Some(0), false).unwrap();
            let spectra = Spectra::new(STREAM, span, 4, &values).unwrap();
            unmarked.process(spectra, &upper, Some(0), false).unwrap();
            assert_eq!(read(&mut zeroed, 1), read(&mut unmarked, 1));
        }
        let found = angles(&read(&mut zeroed, 31));
        assert!((found[0] - 120.0).abs() < 3.0, "{found:?}");
        assert_eq!(saved(&zeroed), saved(&unmarked));
    }

    #[test]
    fn a_reading_changes_nothing_and_says_what_it_covers() {
        let mut stage = plain();
        assert!(read(&mut stage, 31).is_empty());
        let mics = with_noise(&source(&layout(), &at(90.0), FULL, LEN, 0.1, 61), 0.001, 62);
        fed(&mut stage, &mics, &mut all(Some(0), false));
        let first = read(&mut stage, 31);
        assert_eq!(read(&mut stage, 31), first);
        let c = counts(&first);
        assert_eq!(
            (c.groups, c.voters, c.sources),
            (31, 31, sources(&first).len())
        );
        assert!(c.sources > 0);
        let group = 2 * BLOCK as u64;
        for m in &first {
            assert_eq!(
                (m.stream, m.span),
                (STREAM, Span::new(33 * group, 64 * group).unwrap())
            );
        }
        let fewer = read(&mut stage, 10);
        assert_eq!(fewer[0].span, Span::new(54 * group, 64 * group).unwrap());
        assert_eq!(counts(&fewer).groups, 10);
        assert_eq!(counts(&read(&mut stage, 64)).groups, 64);
        for groups in [0, 65] {
            assert_eq!(
                stage.read(0, groups, &[], &[], &mut |_| {}),
                Err(SpeechDirectionError::Groups { groups })
            );
        }
        assert_eq!(
            stage.read(1, 31, &[], &[], &mut |_| {}),
            Err(SpeechDirectionError::Label {
                label: 1,
                labels: 1
            })
        );

        let mut early = plain();
        feed(
            &mut early,
            &blocks(&mics)[..4],
            &mut all(Some(0), false),
            &mut |_, _| {},
        );
        let c = counts(&read(&mut early, 31));
        assert_eq!((c.groups, c.voters, c.sources), (2, 2, 0));
    }

    fn saved(stage: &SpeechDirection) -> Vec<u8> {
        let mut bytes = Vec::new();
        stage.save(&mut Put::new(&mut bytes));
        bytes
    }

    #[test]
    fn refusals_change_nothing_and_lost_drops_the_groups() {
        use SpeechDirectionError as E;
        let mics = with_noise(
            &source(&layout(), &at(90.0), FULL, LEN, 0.1, 111),
            0.001,
            112,
        );
        let blocks = blocks(&mics);
        let mut decide = all(Some(0), true);
        let mut whole = stage();
        feed(&mut whole, &blocks, &mut decide, &mut |_, _| {});

        let mut tried = stage();
        feed(&mut tried, &blocks[..11], &mut decide, &mut |_, _| {});
        let before = saved(&tried);
        let marks = vec![true; BLOCK + 1];
        let (span, values) = &blocks[11];
        let spectra = Spectra::new(STREAM, *span, 4, values).unwrap();
        let three = Spectra::new(STREAM, *span, 3, &values[..3 * (BLOCK + 1)]).unwrap();
        assert_eq!(
            tried.process(three, &marks, Some(0), true),
            Err(E::MicCount {
                expected: 4,
                got: 3
            })
        );
        let short = Spectra::new(
            STREAM,
            Span::from_len(span.start(), 128).unwrap(),
            4,
            &values[..4 * 129],
        )
        .unwrap();
        assert_eq!(
            tried.process(short, &marks, Some(0), true),
            Err(E::BlockLength {
                expected: 256,
                got: 128
            })
        );
        let (later, later_values) = &blocks[12];
        let skipped = Spectra::new(STREAM, *later, 4, later_values).unwrap();
        assert!(matches!(
            tried.process(skipped, &marks, Some(0), true),
            Err(E::Span(_))
        ));
        assert_eq!(
            tried.process(spectra, &marks[..BLOCK], Some(0), true),
            Err(E::MarksLength {
                expected: 257,
                got: 256
            })
        );
        let mut nan = values.clone();
        nan[2 * (BLOCK + 1) + 50].im = f32::NAN;
        let nan = Spectra::new(STREAM, *span, 4, &nan).unwrap();
        assert_eq!(tried.process(nan, &marks, Some(0), true), Err(E::NonFinite));
        assert_eq!(
            tried.process(spectra, &marks, Some(1), true),
            Err(E::Label {
                label: 1,
                labels: 1
            })
        );
        let mut huge = values.clone();
        huge[50].re = 3e19;
        huge[3 * (BLOCK + 1) + 50].re = 3e19;
        let huge = Spectra::new(STREAM, *span, 4, &huge).unwrap();
        assert_eq!(
            tried.process(huge, &marks, None, true),
            Err(E::Pairs(PairError::Overflow))
        );
        assert_eq!(saved(&tried), before);

        let mut clone = tried.clone();
        feed(&mut tried, &blocks[11..], &mut decide, &mut |_, _| {});
        feed(&mut clone, &blocks[11..], &mut decide, &mut |_, _| {});
        let said = read(&mut whole, 64);
        assert!(!sources(&said).is_empty());
        assert_eq!(read(&mut tried, 64), said);
        assert_eq!(read(&mut clone, 64), said);

        let seen = tried.noise().seen();
        tried.lost();
        assert!(read(&mut tried, 64).is_empty());
        assert_eq!(tried.noise().seen(), seen);
        feed(&mut tried, &blocks[3..7], &mut decide, &mut |_, _| {});
        assert_eq!(counts(&read(&mut tried, 64)).groups, 2);
        assert_eq!(
            tried.timing(),
            Timing {
                lag: 511,
                context: 64 * 512
            }
        );
    }

    #[test]
    fn new_refuses_each_field_out_of_range_then_what_the_blocks_refuse() {
        use SpeechDirectionError as E;
        type Change<'a> = &'a dyn Fn(&mut SpeechDirectionConfig);
        let new = |change: Change<'_>| {
            let mut c = tested_speech_direction_config();
            change(&mut c);
            SpeechDirection::new(&layout(), &identity(4), &OUTER, &[1.0], &[TESTED], c).err()
        };
        let cases: [(Change<'_>, E); 20] = [
            (&|c| c.block = 1, E::Block),
            (&|c| c.block = 65536, E::Block),
            (&|c| c.first_bin = 0, E::Band),
            (&|c| c.last_bin = 256, E::Band),
            (&|c| c.first_bin = 129, E::Band),
            (&|c| c.group = 0, E::Group),
            (&|c| c.group = 65, E::Group),
            (&|c| c.min_marked = 0, E::MinMarked),
            (&|c| c.noise_memory = 0.5, E::NoiseMemory),
            (&|c| c.noise_memory = f32::NAN, E::NoiseMemory),
            (&|c| c.apart = -0.1, E::Apart),
            (&|c| c.apart = 3.2, E::Apart),
            (&|c| c.sources = 0, E::Sources),
            (&|c| c.sources = 9, E::Sources),
            (&|c| c.window = 0, E::Window),
            (&|c| c.window = 4097, E::Window),
            (&|c| c.min_voters = 0, E::MinVoters),
            (&|c| c.min_voters = 65, E::MinVoters),
            (
                &|c| c.points = 2,
                E::Response(ResponseError::Points { points: 2 }),
            ),
            (
                &|c| {
                    c.block = 1;
                    c.group = 0;
                },
                E::Block,
            ),
        ];
        for (change, error) in cases {
            assert_eq!(new(change), Some(error));
        }
        let with = |pairs: &[(usize, usize)], weights: &[f32], labels: &[Label], mics| {
            SpeechDirection::new(
                &layout(),
                &identity(mics),
                pairs,
                weights,
                labels,
                tested_speech_direction_config(),
            )
            .err()
        };
        assert_eq!(with(&OUTER, &[1.0], &[], 4), Some(E::Labels { count: 0 }));
        assert_eq!(
            with(&OUTER, &[1.0], &[TESTED; 9], 4),
            Some(E::Labels { count: 9 })
        );
        assert_eq!(
            with(&[(0, 4)], &[1.0], &[TESTED], 4),
            Some(E::Pairs(PairError::Pair { index: 0 }))
        );
        assert_eq!(
            with(&OUTER, &[1.0, 1.0], &[TESTED], 4),
            Some(E::Response(ResponseError::Weights {
                expected: 1,
                got: 2
            }))
        );
        assert_eq!(
            with(&OUTER, &[1.0], &[TESTED], 3),
            Some(E::Response(ResponseError::CalibrationMics {
                expected: 4,
                got: 3
            }))
        );
    }

    /// The blocks of a source at 90° on the line under a little noise.
    fn at_broadside() -> Vec<(Span, Vec<Complex>)> {
        blocks(&with_noise(
            &source(&layout(), &at(90.0), FULL, LEN, 0.1, 121),
            0.001,
            122,
        ))
    }

    /// Hands `blocks` to `stage`, every bin marked and every block under
    /// label 0, each block's spectra first multiplied by `error`'s response.
    fn erred_into(
        stage: &mut SpeechDirection,
        blocks: &[(Span, Vec<Complex>)],
        error: &Calibration,
    ) {
        let marks = vec![true; BLOCK + 1];
        for (span, values) in blocks {
            let mut values = values.clone();
            erred(&mut values, BLOCK, error);
            let spectra = Spectra::new(STREAM, *span, 4, &values).unwrap();
            stage.process(spectra, &marks, Some(0), false).unwrap();
        }
    }

    #[test]
    fn a_new_calibration_is_read_at_the_next_reading_over_the_groups_held() {
        use SpeechDirectionError as E;
        let blocks = at_broadside();
        // Delays that make the source, uncalibrated, arrive as one at 150°.
        let error = gain_and_delay(&[1.0; 4], &moving(&layout(), &at(90.0), &at(150.0)));
        let half = blocks.len() / 2;
        let mut stage = plain();
        erred_into(&mut stage, &blocks[..half], &error);
        let before = angles(&read(&mut stage, 64))[0];
        assert!((before - 90.0).abs() > 30.0, "{before}");
        stage.set_calibration(&error).unwrap();
        assert_eq!(stage.calibration(), &error);
        let after = angles(&read(&mut stage, 64))[0];
        assert!((after - 90.0).abs() < 1.0, "{after}");

        let held = saved(&stage);
        assert_eq!(
            stage.set_calibration(&identity(3)),
            Err(E::Response(ResponseError::CalibrationMics {
                expected: 4,
                got: 3
            }))
        );
        assert_eq!(
            stage.set_calibration(&Calibration::identity(4, 3).unwrap()),
            Err(E::Response(ResponseError::CalibrationPoints {
                expected: 2,
                got: 3
            }))
        );
        assert_eq!(saved(&stage), held);
        assert_eq!(angles(&read(&mut stage, 64))[0], after);
    }

    #[test]
    fn a_clone_and_a_restored_state_continue_as_the_original() {
        let mics = with_noise(
            &source(&layout(), &at(70.0), FULL, LEN, 0.1, 151),
            0.001,
            152,
        );
        let blocks = blocks(&mics);
        let two = [TESTED, PLAIN];
        let config = SpeechDirectionConfig {
            min_noise_blocks: 3,
            ..tested_speech_direction_config()
        };
        let mut decide: Decide = Box::new(|spectra| {
            let n = spectra.span().start() / BLOCK as u64;
            (
                vec![true; BLOCK + 1],
                Some((n % 2) as usize),
                n.is_multiple_of(4),
            )
        });
        let mut original = built(&two, config);
        // Midway through a group.
        feed(&mut original, &blocks[..41], &mut decide, &mut |_, _| {});
        let bytes = saved(&original);
        let mut clone = original.clone();
        let mut restored = built(&two, config);
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        assert_eq!(take.left(), 0);
        assert_eq!(saved(&restored), bytes);
        for stage in [&mut original, &mut clone, &mut restored] {
            feed(stage, &blocks[41..], &mut decide, &mut |_, _| {});
        }
        for label in 0..2 {
            let said = read_with(&mut original, label, 64, &[]);
            assert!(!sources(&said).is_empty());
            assert_eq!(read_with(&mut clone, label, 64, &[]), said);
            assert_eq!(read_with(&mut restored, label, 64, &[]), said);
        }
        assert_eq!(saved(&clone), saved(&original));
        assert_eq!(saved(&restored), saved(&original));

        let mut target = built(&two, config);
        let fresh = saved(&target);
        for end in [0, 3, 30, bytes.len() / 2, bytes.len() - 1] {
            assert!(
                target.restore(&mut Take::new(&bytes[..end])).is_err(),
                "{end}"
            );
        }
        let mut other_mark = bytes.clone();
        other_mark[3] ^= 1;
        assert!(matches!(
            target.restore(&mut Take::new(&other_mark)),
            Err(Refused::Mark { .. })
        ));
        let mut other_label = built(&[TESTED, TESTED], config);
        assert_eq!(
            other_label.restore(&mut Take::new(&bytes)),
            Err(Refused::Value {
                what: "speech direction shape"
            })
        );
        // The count of blocks in the group in flight: after the mark, five
        // shape values, the count of labels and two bytes a label, the
        // layout's count, twelve coordinates and scale, then the cursor's
        // 4 + 8 + 1 bytes and the stream's 1 + 4.
        let at = 4 + 6 * 8 + 2 * 2 + (8 + 12 * 4 + 4) + 13 + 5;
        let mut too_many = bytes.clone();
        too_many[at..at + 8].copy_from_slice(&2u64.to_le_bytes());
        assert_eq!(
            target.restore(&mut Take::new(&too_many)),
            Err(Refused::Value {
                what: "group blocks"
            })
        );
        let mut bad_tally = bytes.clone();
        let last = bad_tally.len() - 1;
        bad_tally[last] = 0xff;
        bad_tally[last - 1] = 0xff;
        bad_tally[last - 2] = 0xff;
        bad_tally[last - 3] = 0xff;
        assert!(target.restore(&mut Take::new(&bad_tally)).is_err());
        assert_eq!(saved(&target), fresh);
    }

    #[test]
    fn a_state_restores_only_onto_its_layout_with_its_parts_continuing() {
        let mics = with_noise(
            &source(&layout(), &at(70.0), FULL, LEN, 0.1, 161),
            0.001,
            162,
        );
        let blocks = blocks(&mics);
        let config = tested_speech_direction_config();
        let mut original = plain();
        // Whole groups, every one voting with an own place.
        feed(
            &mut original,
            &blocks[..40],
            &mut all(Some(0), false),
            &mut |_, _| {},
        );
        assert!(original.tally(0).groups(64).all(|g| g.own.is_some()));
        let refused = |target: &mut SpeechDirection, bytes: &[u8], what: &'static str| {
            let fresh = saved(target);
            assert_eq!(
                target.restore(&mut Take::new(bytes)),
                Err(Refused::Value { what })
            );
            assert_eq!(saved(target), fresh);
        };
        let on = |layout: &Layout, points: usize| {
            let config = SpeechDirectionConfig { points, ..config };
            SpeechDirection::new(layout, &identity(4), &OUTER, &[1.0], &[PLAIN], config).unwrap()
        };

        // Another layout, its band, labels and calibration alike.
        let bytes = saved(&original);
        let positions = layout().positions().to_vec();
        let turned: Vec<[f32; 3]> = positions
            .iter()
            .map(|&[x, y, z]| {
                let (s, c) = (2.0 * DEGREE).sin_cos();
                [c * x - s * y, s * x + c * y, z]
            })
            .collect();
        for other in [
            square(),
            Layout::new(&turned, SCALE).unwrap(),
            LineArray::new(4, 1.0).unwrap().layout(SCALE).unwrap(),
            Layout::new(&positions, SCALE * 1.01).unwrap(),
        ] {
            let points = if other.line().is_some() {
                config.points
            } else {
                800
            };
            refused(&mut on(&other, points), &bytes, "speech direction shape");
        }
        on(&layout(), config.points)
            .restore(&mut Take::new(&bytes))
            .unwrap();

        // Parts that do not continue one another.
        let mut target = plain();
        let mut unanchored = original.clone();
        unanchored.cursor.lost();
        refused(&mut target, &saved(&unanchored), "speech direction parts");
        let mut no_stream = original.clone();
        no_stream.stream = None;
        refused(&mut target, &saved(&no_stream), "speech direction parts");
        let mut in_flight = original.clone();
        feed(
            &mut in_flight,
            &blocks[40..41],
            &mut all(Some(0), false),
            &mut |_, _| {},
        );
        in_flight.group_start += 1;
        refused(&mut target, &saved(&in_flight), "speech direction parts");
        let mut ahead = original.clone();
        let end = ahead.cursor.end();
        ahead.cursor.advance(Span::new(end, end + 1).unwrap());
        refused(&mut target, &saved(&ahead), "speech direction parts");

        // An own place the scan does not report.
        let mut elsewhere = original.clone();
        let newest = elsewhere.tally(0).groups(1).next().unwrap();
        let mut sums = elsewhere.scratch.clone();
        sums.set(newest.values.unwrap(), newest.used).unwrap();
        let span = Span::new(newest.span.end(), newest.span.end() + 512).unwrap();
        let ball = Region::from(Ball::new([0.0; 3], 0.1).unwrap());
        assert!(elsewhere.tallies[0].push(span, &sums, Some(ball)).unwrap());
        elsewhere.cursor.advance(span);
        refused(&mut target, &saved(&elsewhere), "tally own");
    }

    #[test]
    fn a_past_span_reads_from_its_blocks_marks_and_flags_alone() {
        let len = 1 << 16;
        let clean = source(&layout(), &at(135.0), FULL, len, 0.1, 101);
        let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 102);
        let blocks = blocks(&mics);
        let s = 188;

        // A detector was running and the stage was not: each block's marks,
        // label and flag kept beside the frames.
        let mut vad = by_vad();
        let kept: Vec<_> = blocks
            .iter()
            .map(|(span, values)| vad(Spectra::new(STREAM, *span, 4, values).unwrap()))
            .collect();
        let kept_decide = || -> Decide {
            let kept = kept.clone();
            Box::new(move |spectra| kept[spectra.span().start() as usize / BLOCK].clone())
        };
        let mut running = stage();
        feed(
            &mut running,
            &blocks[..s],
            &mut kept_decide(),
            &mut |_, _| {},
        );
        running.lost();
        running.noise_mut().forget();
        feed(
            &mut running,
            &blocks[s..],
            &mut kept_decide(),
            &mut |_, _| {},
        );
        let mut fresh = stage();
        feed(&mut fresh, &blocks[s..], &mut kept_decide(), &mut |_, _| {});
        let said = read(&mut fresh, 64);
        let found = angles(&said);
        assert!((found[0] - 135.0).abs() < 1.0, "{found:?}");
        assert_eq!(read(&mut running, 64), said);

        // Neither was running: a fresh detector over the frames from 188
        // blocks before the span, and the stage handed the span's blocks.
        let mut vad = by_vad();
        let mut past = stage();
        for (n, (span, values)) in blocks.iter().enumerate() {
            let spectra = Spectra::new(STREAM, *span, 4, values).unwrap();
            let (marks, label, noise) = vad(spectra);
            if n >= s {
                past.process(spectra, &marks, label, noise).unwrap();
            }
        }
        assert_eq!(read(&mut past, 64), said);
    }

    /// Sources at angles that wander from group to group over 80° to 100°,
    /// or, with `wander` false, stay at 90°, every bin marked, read by one
    /// label that does not subtract over 31 groups: the first sighting.
    fn wandering(wander: bool) -> (f32, f32) {
        let steps: Vec<Vec<Vec<f32>>> = (0..11)
            .map(|k| {
                let degrees = if wander { 80.0 + 2.0 * k as f32 } else { 90.0 };
                source(&layout(), &at(degrees), FULL, LEN, 0.1, 31)
            })
            .collect();
        let group = 2 * BLOCK;
        let mics: Vec<Vec<f32>> = (0..4)
            .map(|m| {
                (0..LEN)
                    .map(|t| steps[(t / group * 7) % 11][m][t])
                    .collect()
            })
            .collect();
        let mut stage = plain();
        fed(
            &mut stage,
            &with_noise(&mics, 0.001, 32),
            &mut all(Some(0), false),
        );
        cone_deg(&sources(&read(&mut stage, 31))[0])
    }

    #[test]
    fn a_wandering_source_reads_wider_than_a_steady_one() {
        let (angle, half) = wandering(false);
        assert!((angle - 90.0).abs() < 1.0 && half < 2.0, "{angle}, {half}");
        let (angle, half) = wandering(true);
        assert!((angle - 90.0).abs() < 5.0 && half > 4.0, "{angle}, {half}");
    }

    /// Every pair of four microphones, the square's pairs.
    const SIX: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

    /// Four microphones on a square 50 mm on a side in the plane `z = 0`,
    /// microphone 0 to 1 along `x`: the setting the tests use off a line.
    fn square() -> Layout {
        let h = 0.025;
        Layout::new(
            &[[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]],
            SCALE,
        )
        .unwrap()
    }

    /// The tested setting on [`square`]: every pair at weight 1, 800 points.
    fn on_the_square() -> SpeechDirection {
        let config = SpeechDirectionConfig {
            points: 800,
            ..tested_speech_direction_config()
        };
        SpeechDirection::new(&square(), &identity(4), &SIX, &[1.0; 6], &[TESTED], config).unwrap()
    }

    /// The square's own scan of directions, to read a sighting's direction.
    fn square_directions() -> DirectionScan {
        let band = PairBand::new(4, BLOCK, 10, 128, &SIX).unwrap();
        DirectionScan::new(&square(), &identity(4), &band, &[1.0; 6], 800).unwrap()
    }

    /// The unit vector at `degrees` from `x` towards `y` in the plane
    /// `z = 0`, and the direction along it from the square's centre.
    fn in_the_plane(degrees: f32) -> ([f32; 3], Region) {
        let a = f64::from(degrees * DEGREE);
        let u = [a.cos() as f32, a.sin() as f32, 0.0];
        (u, Cone::new([0.0; 3], u, 0.0, 0.0).unwrap().into())
    }

    /// A place on the square, a [`crate::region::Mirrored`] about its
    /// normal, a sighting's an angle box whose `up` is along the normal's
    /// part across its axis: its direction folded above the plane, and its
    /// side.
    fn on_square(scan: &mut DirectionScan, place: &Region) -> ([f32; 3], Side) {
        let Region::Mirrored(m) = place else {
            panic!("not mirrored: {place:?}")
        };
        assert_eq!(m.normal(), [0.0, 0.0, 1.0]);
        if let Side::AngleBox(b) = m.side() {
            let axis = widen(b.axis());
            let rise = unit(sub([0.0, 0.0, 1.0], axis.map(|c| c * axis[2])));
            assert!(norm(sub(widen(b.up()), rise)) < 1e-5, "{b:?}");
        }
        let got = scan.direction_of(place).unwrap();
        assert!(got[2] >= 0.0);
        (got, m.side())
    }

    /// Whether the mirrored angle box on the square, `b` or its image in
    /// the plane `z = 0`, holds the direction `d` from the centre.
    fn square_holds(b: &AngleBox, d: [f32; 3]) -> bool {
        let d = widen(d);
        b.holds(d) || b.image([0.0; 3], [0.0, 0.0, 1.0]).holds(d)
    }

    /// The angle in degrees between two unit vectors.
    fn apart_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
        between(widen(a), widen(b)) as f32 / DEGREE
    }

    /// For a source `u` in the plane `z = 0` and the direction `got` read
    /// for it, folded above the plane: the angle in degrees along the plane,
    /// between `u` and `got`'s part in the plane, and the angle out of it.
    fn in_plane_parts(u: [f32; 3], got: [f32; 3]) -> (f32, f32) {
        let along = between(widen(u), unit(widen([got[0], got[1], 0.0])));
        let out = f64::from(got[2]).clamp(-1.0, 1.0).asin();
        (along as f32 / DEGREE, out as f32 / DEGREE)
    }

    /// The bars on one source in the square's plane read as `got`: along the
    /// plane under 3°, and out of it under 5°, a guard against the estimator
    /// leaving the plane and no figure of accuracy.
    fn held_in_the_plane(u: [f32; 3], got: [f32; 3], what: &str) {
        let (along, out) = in_plane_parts(u, got);
        assert!(
            along < 3.0 && out < 5.0,
            "{what}: {along}° along the plane, {out}° out of it"
        );
    }

    // The signal of the line's one-source test, its first signal: a source
    // over the scanned band in bursts over each microphone's own noise, under
    // the detector's marks and flag. The line's second signal, with a
    // speech-like tilt to its spectrum, is read on the line alone: what that
    // tilt does to a reading is held there.
    #[test]
    fn a_source_in_the_squares_plane_is_read_along_it_and_near_it() {
        let len = 1 << 16;
        let mut directions = square_directions();
        for (i, degrees) in [0.0, 30.0, 45.0, 100.0, 210.0].into_iter().enumerate() {
            let (u, region) = in_the_plane(degrees);
            let clean = source(&square(), &region, FULL, len, 0.1, 7 + i as u64);
            let mics = with_noise(&gated(clean, 8000, 16000), 0.001, 50 + i as u64);
            let said = readings(&mut on_the_square(), &mics, &mut by_vad());
            assert_eq!(said.len(), 5);
            for reading in &said {
                let first = sources(reading)[0];
                let (got, side) = on_square(&mut directions, &first.sighting.region());
                let Side::AngleBox(b) = side else {
                    panic!("not an angle box: {side:?}");
                };
                held_in_the_plane(u, got, &format!("{degrees}"));
                // The source, in the plane, lies within the sighting.
                let a = f64::from(degrees * DEGREE);
                let in_plane = [a.cos() as f32, a.sin() as f32, 0.0];
                assert!(
                    square_holds(&b, in_plane),
                    "{degrees}: {}° from the source, {b:?}",
                    apart_deg(got, u)
                );
            }
        }
    }

    /// Two sources along two sides of the square, `e_1` and `e_2`, taking
    /// turns as [`in_turns`] has them under `seeds`: the signal of
    /// `two_sources_taking_turns_are_each_read_in_their_turn_and_pulled_across_it`.
    fn taking_turns_on_the_square(seeds: (u64, u64, u64)) -> SpeechDirection {
        let ((e_1, a), (e_2, b)) = (in_the_plane(0.0), in_the_plane(90.0));
        let (mut first_turn, mut stage) = in_turns(on_the_square(), &square(), &a, &b, seeds);
        let mut directions = square_directions();
        for (stage, u) in [(&mut first_turn, e_1), (&mut stage, e_2)] {
            let first = sources(&read(stage, 32))[0];
            let (got, _) = on_square(&mut directions, &first.sighting.region());
            held_in_the_plane(u, got, &format!("{seeds:?}, in its turn"));
        }
        stage
    }

    // A sighting's spread across the change is the angle from the peak to its
    // voters' middle. The middle is one group's own place, read of one
    // source in the square's plane and so some degrees out of it, and the
    // width is short of the pull by that. How far short moves with the seed,
    // which is why eight are read; the module documentation states it and
    // nothing here holds it. The one check on the width is coarse on
    // purpose: at least half the distance tells a width that is the pull
    // from one that is the voters' dispersion, which on this signal is a
    // fraction of it, and is no figure of accuracy. It tells the two apart
    // only because this signal's pull is many times its dispersion, so it is
    // no check to carry to a signal where it is not.
    #[test]
    fn two_sources_on_the_square_are_each_read_in_their_turn_and_widened_across_it() {
        let (e_1, e_2) = (in_the_plane(0.0).0, in_the_plane(90.0).0);
        for seeds in TURN_SEEDS {
            let mut stage = taking_turns_on_the_square(seeds);
            let mut directions = square_directions();
            let across: Vec<([f32; 3], f32)> = sources(&read(&mut stage, 64))
                .iter()
                .map(|s| {
                    let (got, _) = on_square(&mut directions, &s.sighting.region());
                    (got, stated(s).1 / DEGREE)
                })
                .collect();
            assert_eq!(across.len(), 2, "{seeds:?}: {across:?}");
            let nearer_e_1 =
                |&(got, _): &([f32; 3], f32)| apart_deg(got, e_1) < apart_deg(got, e_2);
            assert!(
                nearer_e_1(&across[0]) != nearer_e_1(&across[1]),
                "{seeds:?}: {across:?}"
            );
            for sighting in &across {
                let (got, spread) = *sighting;
                let off = apart_deg(got, if nearer_e_1(sighting) { e_1 } else { e_2 });
                assert!(
                    spread >= 0.5 * off,
                    "{seeds:?}: {off}° off, spread {spread}°"
                );
            }
        }
    }

    /// A caller's own re-read of `stage`'s label 0 across its last 64
    /// groups: each sighting's voters, by a [`Scan`] of its own
    /// [`Scan::belonging`], summed and scanned alone. Each sighting's place
    /// and the first peak of its voters' own sum.
    fn re_read(
        stage: &mut SpeechDirection,
        layout: &Layout,
        weights: &[f32],
        points: usize,
    ) -> Vec<(Region, Region)> {
        let places: Vec<Region> = sources(&read(stage, 64))
            .iter()
            .map(|s| s.sighting.region())
            .collect();
        let tally = stage.tally(0);
        let band = tally.band().clone();
        let voters: Vec<(&[Complex], u64, Region)> = tally
            .groups(64)
            .filter_map(|g| Some((g.values?, g.used, g.own?)))
            .collect();
        let own: Vec<Region> = voters.iter().map(|v| v.2).collect();
        let mut scan = Scan::new(layout, &identity(4), &band, weights, points).unwrap();
        let mut belongs = vec![None; own.len()];
        scan.belonging(&places, &own, &[], &[], &mut belongs)
            .unwrap();
        let mut one = PairSums::new(&band);
        places
            .iter()
            .enumerate()
            .map(|(i, place)| {
                let mut sum = PairSums::new(&band);
                for ((values, used, _), _) in
                    voters.iter().zip(&belongs).filter(|(_, b)| **b == Some(i))
                {
                    one.set(values, *used).unwrap();
                    sum.add(&one).unwrap();
                }
                scan.scan(&sum).unwrap();
                let mut peak = [Peak {
                    place: *place,
                    value: 0.0,
                    height: 0.0,
                }];
                assert_eq!(scan.peaks(&[], &[], 0.0, &mut peak).unwrap(), 1);
                (*place, peak[0].place)
            })
            .collect()
    }

    #[test]
    fn a_caller_re_reads_each_sightings_own_groups_with_the_blocks() {
        let mut stage = taking_turns();
        let read = re_read(&mut stage, &layout(), &[1.0], 401);
        assert_eq!(read.len(), 2);
        let mut seen = Vec::new();
        for (place, again) in &read {
            let at = |r: &Region| match r {
                Region::Cone(c) => c.angle() / DEGREE,
                other => panic!("not a cone: {other:?}"),
            };
            let source = if (at(place) - 45.0).abs() < (at(place) - 120.0).abs() {
                45.0
            } else {
                120.0
            };
            seen.push(source);
            assert!((at(again) - source).abs() < 2.0, "{source}: {}", at(again));
        }
        seen.sort_by(f32::total_cmp);
        assert_eq!(seen, [45.0, 120.0]);

        let mut stage = taking_turns_on_the_square(TURN_SEEDS[0]);
        let read = re_read(&mut stage, &square(), &[1.0; 6], 800);
        assert_eq!(read.len(), 2);
        let mut directions = square_directions();
        let (e_1, e_2) = (in_the_plane(0.0).0, in_the_plane(90.0).0);
        let mut seen = Vec::new();
        for (place, again) in &read {
            let (got, _) = on_square(&mut directions, place);
            let u = if apart_deg(got, e_1) < apart_deg(got, e_2) {
                e_1
            } else {
                e_2
            };
            seen.push(u == e_1);
            let (again, _) = on_square(&mut directions, again);
            held_in_the_plane(u, again, "re-read");
        }
        assert!(seen[0] != seen[1], "{read:?}");
    }
}
