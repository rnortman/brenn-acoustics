//! What summed pair evidence ([`crate::pair_spectra::PairSums`]) says about
//! where sound is coming from, on a layout with a calibration: the phase
//! transform's steered response at any region ([`PairResponse`]), and scans
//! that report peaks at positions off any list, each with a spread from how
//! far shorter stretches' own positions scatter and how far they lie from
//! it and the count of them, what the layout's geometry resolves at it, the
//! lobe one source would make there and the separation under which two
//! would make one peak, and the extents of the peak as the map shows it:
//! on a line of microphones over the angle from the line
//! ([`LineScan`]), on any other layout over directions ([`DirectionScan`]),
//! and the one a layout calls for ([`Scan`]).
//!
//! `M` microphones; `B` frames per block; bins `0..=B`; the band is bins
//! `k_0..=k_1`, `K` of them; `omega_k = pi k / B` radians per frame. A kept
//! pair `p = (i, j)`, `i < j`, of the [`PairBand`]; `Q` of them, each with a
//! weight `w_p >= 0`.
//!
//! **The response** of a sum `C` at a region `x` of a layout.
//! [`Layout::arrivals`] gives each microphone's advance `alpha_m(x)` in
//! frames; a calibration gives each microphone's phase `phi_m(v)` at
//! `v = k / 2B` cycles per frame. A source at `x` puts the phase
//! `omega_k (alpha_i - alpha_j) + phi_i - phi_j` on pair `p`'s
//! cross-spectrum, so:
//!
//! ```text
//! U_p[k]  =  C_p[k] / |C_p[k]|  ·  exp(-i (phi_i(k/2B) - phi_j(k/2B)))       0 where C_p[k] = 0
//! K_s     =  bins k where some pair with w_p > 0 has C_p[k] != 0
//! v(x)    =  ( 1 / (K_s Σ_p w_p) )  Σ_k Σ_p  w_p Re( U_p[k] exp(-i omega_k (alpha_i(x) - alpha_j(x))) )
//! ```
//!
//! `v` lies in `[-1, 1]` and is 1 where every bin of every weighted pair
//! holds exactly the phase of a plane wave from `x`; with `K_s = 0` it is 0.
//! The calibration's gains are not read: a gain scales a pair's `C` in a bin
//! by a positive constant, which the division removes.
//!
//! **The scan on a line** ([`LineScan`]). With the microphones on one line,
//! `t_m` microphone `m`'s place along it in frames, a plane wave at angle
//! `theta` from the line, measured from the direction of microphone 0
//! towards the last, has `alpha_m = t_m cos theta`. The grid is `G` points
//! uniform in the cosine, `c_g = 1 - 2g / (G - 1)`, so `theta` ascends with
//! `g`, and the map is `v[g] = v(c_g)`, its mean `v̄`.
//!
//! - *A local maximum* is a `g` with `v[g] >= v[g-1]` (or `g = 0`) and
//!   `v[g] > v[g+1]` (or `g = G - 1`), and `v[g]` above `v̄`.
//! - *Its angle.* In the interior, the vertex of the parabola through
//!   `(c_{g-1}, v[g-1])`, `(c_g, v[g])`, `(c_{g+1}, v[g+1])`, held within
//!   `[c_{g+1}, c_{g-1}]`, and `c_g` where the parabola does not open
//!   downward; at either end, `c_g`. `theta = acos(c)`.
//! - *Its place* is the cone about the line at `theta`, apex at the layout's
//!   centre, both sides 0; the angle between two places is
//!   `|theta_a - theta_b|`.
//! - *A prior* is a [`Cone`] that [`Layout::arrivals`] accepts: on a line
//!   that is a cone about the line at any angle, or a direction (angle 0 or
//!   `pi`, apex among the microphones) about any axis. Its angle on the scan
//!   is `acos(cos(angle) (axis · line))`, and it covers every angle from the
//!   line at which its set holds a bearing: for a cone whose axis runs along
//!   the line, from that angle less its side toward the axis to that angle
//!   plus its side away from it; for one whose axis runs the other way the
//!   two sides change places; for a direction at angle 0, within its side
//!   away from the axis either way, and at angle `pi` within its side toward
//!   the axis. An [`AngleBox`] and a [`Mirrored`] are refused.
//!
//! **The scan of directions** ([`DirectionScan`]), on a layout whose
//! microphones are not on one line. A far source in the direction of the
//! unit vector `u` from the layout's centre `c` has
//! `alpha_m = s (x_m - c) · u`, `s` the frames per metre. Microphones in one
//! plane, with unit normal `n` ([`Layout::plane`]), hear `u` and its mirror
//! image `u - 2 (n · u) n` alike, so the grid covers the half sphere
//! `n · u >= 0`; in a volume it covers the sphere.
//!
//! - *The grid* is a spiral of `G` points. In an orthonormal frame
//!   `(e_1, e_2, e_3)`, on a plane `e_3 = n`, `e_1` the unit vector from
//!   microphone 0 towards microphone 1 and `e_2 = e_3 × e_1`, and in a
//!   volume the layout's own axes: `z_g = 1 - (2g + 1) / G` in a volume and
//!   `1 - (2g + 1) / 2G` on a plane, `phi_g = g pi (3 - sqrt 5)`,
//!   `u_g = sqrt(1 - z_g^2) (cos phi_g e_1 + sin phi_g e_2) + z_g e_3`. The
//!   mean spacing is `delta = sqrt(Omega / G)` radians, `Omega` `4 pi` in a
//!   volume and `2 pi` on a plane.
//! - *The angle between two directions* is `acos(a · b)`; on a plane every
//!   direction compared is folded into the half sphere, where that is the
//!   lesser of the angles to the other and to its mirror image.
//! - *A local maximum* is a `g` with `v[g]` above `v̄` and, for every other
//!   grid point `h` within `1.5 delta` of it, `v[g] > v[h]`, or
//!   `v[g] = v[h]` and `g < h`.
//! - *Its direction.* From `u = u_g` and a step `h = delta / 2`, sixteen
//!   rounds: with `t_1`, `t_2` an orthonormal pair across `u`, on a plane
//!   `t_1` toward the normal and `t_2` along the plane, `v` is read at the
//!   four directions `cos h · u ± sin h · t_1` and `cos h · u ± sin h · t_2`;
//!   where the highest of them is above `v(u)`, `u` becomes it, on a plane
//!   folded into the half sphere; otherwise `h` is halved. Each `v` here is
//!   the response at a region, not the grid's table. A direction and its
//!   mirror image read alike, so the fold changes no value read; it keeps a
//!   step from crossing the plane and back without closing in.
//! - *Its place*: in a volume the cone at angle 0 about `u` from the
//!   layout's centre, a direction with its error about it; on a plane that
//!   cone and its mirror image ([`Mirrored`], through the centre, normal
//!   `n`). Every place and prior is read as a direction where it is a cone
//!   at angle 0 or an [`AngleBox`], alone or mirrored: its axis.
//! - *A prior* is a [`Cone`] or an [`AngleBox`] whose apex is among the
//!   microphones, or on a plane a [`Mirrored`] of one in the layout's plane.
//!   It covers `u` where its set holds `u` ([`Cone::holds`],
//!   [`AngleBox::holds`]); on a plane it covers the place where it covers
//!   either `u` or its mirror image, since the place is both.
//! - *In or near the plane*, a planar layout reads a source's elevation far
//!   worse than its direction along the plane: the delays change with
//!   `cos` of the elevation, so the map is flat across the plane to the
//!   fourth power of the elevation, and a source in the plane whose pairs'
//!   delays read short by a share `e` is read `acos(1 - e)` out of it, 2°
//!   for `e` of 0.0006. On the tested square, twelve sources 30° apart in
//!   its plane, each a generated plane wave over the scanned band, 0.02 to
//!   0.25 cycles per frame, 4096 frames long, the signal the line's tests
//!   use, read at each of eight seeds: at most 0.018° along the plane; out
//!   of it, the largest of the twelve is 3.37° at seed 3 and runs from
//!   1.46° to 3.37° over the eight seeds. The same twelve with a band
//!   reaching past the scanned band at both ends, 0.01 to 0.3 cycles per
//!   frame, four times as long, at seed 3 alone: at most 0.014° along the
//!   plane and 1.31° out of it. At seed 3 the two differ in the signal
//!   alone, the layout, the setting and the scan being one. All of it is of generated plane waves with no noise, and
//!   none was measured on a recording: nothing measured says how near the
//!   plane a recording reads a source in it, and by the relation above a
//!   delay read short by more than those signals' share is read further
//!   out. A peak's spread has no term for that angle, since the groups' own
//!   places are folded to one side of the plane; its lobe has
//!   ("What the geometry resolves at a peak"). On the tested square read below 4 kHz the lobe of
//!   a peak up to about 69° out of the plane reaches the plane, so every
//!   peak those signals gave states an extent toward the plane that reaches
//!   it, and the sighting's angle box holds the plane on that side.
//!
//! **The peaks** of a scan, in falling order of `v[g]`, the lower `g` on a
//! tie: the first is the highest allowed maximum; each later one is taken
//! only where it is at least `apart` radians from every one taken. With
//! regions to look in, a maximum whose place is in none of them is passed
//! over; a maximum whose place is in a discounted region is passed over. A
//! passed-over maximum still stands in the map, so its slopes are not
//! maxima. Each peak carries its place, its value `v[g]` and its height
//! `(v[g] - v̄) / (v[g_1] - v̄)`, `g_1` the first peak's point; 1 for the
//! first. With `K_s = 0` there is no maximum.
//!
//! **Two sources in one sum.** A bin of a sum that holds two sources has a
//! phase between theirs, weighed by their power in it, so each peak of the
//! map is read toward the other, the quieter further, and it stands lower.
//! Sources in separate bins lean on each other as far as their lobes are
//! wide, which on a short pair or in the low band can leave one maximum of
//! two sources. On the tested line, the outer pair alone, with sources at
//! 45° and 120°: in the halves of the band 0.02 to 0.13 and 0.14 to 0.25
//! cycles per frame, 52.2° and 120.7°; the same with every pair at one
//! weight, one maximum at 116.6°; each over the whole band at one level,
//! their sums added, 48.5° and 117.1°; the 120° source at 0.6 of the
//! other's power, 47.1°, and 115.4° at height 0.25. On the tested square,
//! every pair at one weight, each source over the whole band and the sums
//! added: two at right angles along its sides are read 30.1° and 28.9° off,
//! out of the plane toward the normal (`n · u` 0.48 and 0.47); with the
//! second at 0.6 of the first's power the louder is read 17.5° off and the
//! quieter is no maximum, the one other maximum standing 176° from the
//! louder, where nothing sounds, at height 0.07; opposite sources on an axis
//! of the square's symmetry are read at their places, 0.02° off, because
//! the pull cancels there. All of it is of generated signals and was
//! measured on no recording. The separation under which two sources of
//! equal power are one maximum is the merge reach's ("The merge reach").
//! A spread from `scatters` is no less than the
//! distance from a peak to its voters' middle, which is how a reading says
//! it. A caller who holds the two sources' evidence in separate sums, or
//! sorts groups by `belonging` and sums each peak's own, reads each alone.
//!
//! **A peak's spread** ([`LineScan::scatters`], [`DirectionScan::scatters`],
//! a [`Scatter`] per peak), the width the room's scatter gives it, one
//! angle, with the count of own places it is of, its `looks`, is read from
//! the own places of the groups whose sum the scan read, each
//! group's own place being the first peak of its own sum under no prior. A
//! group whose own place is in a discounted region, or with regions to look
//! in in none of them, is left out. Every other belongs to the peak nearest
//! its own place, the first of them on a tie; `belonging`
//! ([`LineScan::belonging`], [`DirectionScan::belonging`]) hands that rule
//! out, for a caller that sums each peak's own groups. A peak's spread
//! is the larger of two angles, held at most `pi`: the [`dispersion`] (on a
//! line) or [`direction_dispersion`] of the own places that belong to it,
//! and the angle between the peak's place and those places' middle, which
//! is their median on a line and the dispersion's middle direction
//! otherwise. Each own place is read from one group alone, so where the
//! summed evidence is read away from where its groups read, as with two
//! sources in one sum, the width carries that distance. It is `pi` where
//! fewer than two own places belong to the peak: it says the whole range,
//! not none. `looks` is how many own places belong to the peak, 0 or 1
//! where the spread is `pi` for want of them. The spread is of single
//! groups' places, not the error of the place their sum reads, so it does
//! not fall as groups are added; the groups of one sum share a room's
//! reflections, and `looks` counts them and claims nothing of their
//! independence.
//!
//! **The dispersion** of angles `a_1..a_r` is
//! `min(1.4826 · median_i |a_i - median(a)|, pi)`, the median of an even
//! count the mean of its two middle values; for directions
//! ([`direction_dispersion`]) the same about their middle, the direction
//! with the least sum of angles to the others, the lowest on a tie. For
//! estimates spread as a normal distribution that is one standard
//! deviation; it is a spread, not a bound and not a standard error.
//!
//! **What the geometry resolves at a peak** ([`LineScan::resolutions`],
//! [`DirectionScan::resolutions`], a [`Resolution`] per peak, each figure
//! [`Extents`] in the shape of the peak's sighting) is what the layout,
//! pairs, weights and the bins the sums last loaded hold leave unresolved
//! about the peak by their geometry, apart from any recording. With
//! `n_p[k]` 1 where pair `p` holds a value in bin `k` and 0 otherwise, and
//! `d_p` pair `p`'s difference of delays in frames between a place and the
//! peak, the model is
//!
//! ```text
//! m(d)  =  ( 1 / (K_s Σ_p w_p) )  Σ_p w_p  Σ_k  n_p[k] cos(omega_k d_p)
//! ```
//!
//! the map one plane wave from the peak's place would make had it filled
//! exactly those bins. [`LineScan::model`] and [`DirectionScan::model`]
//! hand it out in the array's own coordinate. `m(0)` is what `v` reads at
//! the source of such a wave, 1 where every weighted pair holds every used
//! bin. The bins are those of the reading, so a reading whose bins lean low
//! states wider figures than one over the whole band. Both figures are a
//! model of the layout and the band, fitted to no recording; a
//! calibration's phases are removed from the evidence before the scan and
//! do not enter them, and no prior does.
//!
//! **The lobe** ([`Resolution::lobe`]) is how far from the peak such a
//! wave's response would still stand at half its value there. A place is
//! in the lobe where `m(d) >= m(0) / 2` at every step of the way from the
//! peak to it. The level is half the model's own value at the peak, which
//! the pairs, weights and bins alone set. Only the main lobe is held: a
//! further lobe at half height is another maximum of the map, which the
//! scan reports as a peak or the priors pass over. A search steps outward
//! from the peak and closes the first fall below the level by sixteen
//! bisections.
//!
//! - *On a line* every pair's difference of delays is its length along the
//!   line, `a_p` frames, times a difference of cosines `Δ`, so the lobe is
//!   one number for the sums: `Δ_h`, the least `Δ` above 0 at which
//!   `m(a_p Δ) < m(0) / 2`, searched in steps of the grid's spacing
//!   `2 / (G - 1)`, 2 where it never falls. A peak at `θ` has the lobe
//!   `θ_lo = acos(min(1, cos θ + Δ_h))` to
//!   `θ_hi = acos(max(-1, cos θ - Δ_h))`, stated as its two sides,
//!   [`Extents::Sides`] with `toward_axis = θ - θ_lo` and
//!   `from_axis = θ_hi - θ`, the axis being the line's from microphone 0
//!   towards the last. The lobe is not symmetric in angle: away from
//!   broadside the side toward the nearer end is the wider, and a peak at
//!   `θ` has the lobe of one at `pi - θ` with its two sides changed over.
//!   Where the lobe reaches the line's end, `θ_lo` is 0 and the side toward
//!   it is the peak's own angle, so the lobe is not monotone in the angle.
//! - *Of directions* the lobe is searched along four great circles from the
//!   peak's direction `u`, `cos a · u + sin a · t` for `t` each of `±t_1`,
//!   `±t_2`, the pair the peak's refinement takes, `t_2 = u × t_1`, in steps
//!   of the grid's mean spacing `delta`, `pi` where it never falls. Four rays
//!   sample the lobe's outline and do not trace it.
//!   - *On a plane* `t_1` is toward the normal and `t_2` along the plane;
//!     `-t_1` runs toward the plane and ends at it, at the peak's angle out of
//!     the plane, and `+t_1` runs over the normal and ends at the plane on the
//!     far side. The lobe is an [`Extents::Rectangle`], each extent its own
//!     ray's and none the larger of two: `ahead` along `+t_1`, away from the
//!     plane; `behind` along `-t_1`, toward it; `to_side` along `+t_2`; and
//!     `from_side` along `-t_2`. The sighting is the angle box about `u` with
//!     `up = t_1`, whose side is `t_2`, so each ray is the extent of its own
//!     name. Where every step to the plane and the plane itself are in the
//!     lobe, `behind` is the peak's angle out of the plane and `1e-5` rad
//!     more, so that the box holds every bearing in the plane as far along it
//!     as the box reaches, whatever the `f32` rounding of its vectors; the
//!     bearings the margin adds under the plane are mirror images of the
//!     box's own, and the mirror image holds the rest. The reach is a threshold on a level of a
//!     model that is nearly flat along the last of the way to the plane, so
//!     `behind` steps where a peak's lobe first falls short of the plane and
//!     keeps falling above it. The two sides along the plane differ: a step
//!     of `a` along `±t_2` moves the bearing by
//!     `(cos a - 1) u ± sin a · t_2`, the first term the same for both, so
//!     a pair whose baseline has a part along `u` meets different delays on
//!     the two sides. They are equal for a peak on the normal and for one in
//!     a plane, through `u` and the normal, in which the layout and the
//!     weighted pairs are their own mirror image. Where `to_side` or
//!     `from_side` is above `pi / 2` the lobe is the whole sphere, `ahead`
//!     and `behind` `pi` and both sides `pi / 2`, since a side of an angle
//!     box reaches no further. A peak on the normal has no direction toward
//!     the plane: `t_1` is then the pair `across` falls back to, and the
//!     box's orientation means nothing there.
//!   - *In a volume* the lobe is [`Extents::Sides`], both sides the largest
//!     of the four, the cap a cone at angle 0 states. The pair the rays run
//!     along is picked by the frame's coordinate axes, the part across `u`
//!     of the axis `u` is least along, and not by the array, so it jumps from
//!     one direction to the next and the four extents cannot be stated about
//!     it.
//! - *A sighting's region*, as [`crate::speech_direction`] builds it, is the
//!   lobe widened by the spread, [`Extents::widened`]: each extent the larger
//!   of itself and the
//!   spread, held to its range, and on a plane the whole sphere where the
//!   spread is above `pi / 2`.
//! - With `K_s = 0` a line's lobe is `(θ, pi - θ)`, the whole range; a
//!   plane's the whole sphere; a volume's both sides `pi`.
//!
//! **A peak as observed** ([`LineScan::observed`],
//! [`DirectionScan::observed`], [`Extents`] per peak in the lobe's shape and
//! about the same axes) is how far the reading's own map stands at half the
//! peak's value, where the lobe is how far one plane wave's would by the
//! model. It is measured, on one reading's map, and is no bound, no error
//! and no model.
//!
//! - *On a line*, off the map the scan holds: from the grid point nearest
//!   the peak's place the map is walked outward each way to the first grid
//!   point whose value is below half the peak's `value`, and the crossing is
//!   placed between that point and the one inside it by a straight line.
//!   Each crossing's cosine is a side about the peak's angle by the rule the
//!   lobe's sides are stated by. A side on which the map does not fall below
//!   half before the line's end reaches the end, as a clipped lobe does.
//! - *Of directions*, the lobe's search along its four rays, with the same
//!   step, bisections, limits and margin past the plane, of the response
//!   toward each direction in place of the model: on a plane the
//!   [`Extents::Rectangle`] of the four, the whole sphere where a side passes
//!   a quarter turn; in a volume both sides the largest of the four.
//! - Where the peak's value is not above 0 there is no half height to cut
//!   at, and the extents are the whole range: on a line each side to its
//!   end, on a plane the whole sphere, in a volume `pi` all round.
//!
//! The walk stops at the first fall below half, so it runs over a
//! neighbouring peak where the map between the two does not fall that far:
//! two reported peaks not apart at half height each state extents reaching
//! across the other. A peak wider than its lobe is a sign of a source far
//! from an ideal point or of more than one source in it, by degrees and at
//! no threshold; a peak no wider is no sign of one source, since two sources
//! under the merge separation make one maximum as narrow as the lobe ("Under
//! the merge separation" below).
//!
//! **The merge reach** ([`Resolution::merge`]) is how far to each side of
//! the peak the two of a pair of equal sources lie at the widest separation
//! that still makes one maximum at the peak. It is a model: two sources of
//! equal power, each bin of the sum holding one of them, half the bins
//! each, falling alike across the band. The map is then two copies of the
//! lobe added, and two copies of a lobe symmetric about its peak show a dip
//! between them exactly when each lies further from their middle than the
//! lobe's first inflection. `m` is even in each pair's delay, so the lobe is
//! symmetric wherever its coordinate is flat: in the cosine on a line, in
//! the projection onto the plane on a planar layout. Along a coordinate in
//! which pair `p`'s difference of delays is `a_p` frames per unit,
//!
//! ```text
//! k(x)  =  Σ_p w_p a_p²  Σ_k  n_p[k] omega_k² cos(omega_k a_p x)          m''(x)  =  -k(x) / (K_s Σ_p w_p)
//! ```
//!
//! and the reach `x_m` is the least `x` above 0 at which `k(x) < 0`,
//! searched as the lobe is at level 0, the coordinate's whole span where
//! `k` never falls, as with `K_s = 0`. Two equal sources nearer than
//! `2 x_m` in that coordinate make one maximum at their middle; further
//! apart, two. The figure at a peak is of the pair whose one maximum is
//! there, the two lying either side of it; no source is the peak's own.
//! Both of the pair must lie in the coordinate's range, so the reach is
//! held on both sides by the nearer end of the range: a source with nothing
//! opposite it to pair with does not merge to the peak. The lobe's own
//! clipping is one-sided, a level of one source's peak reaching as far as
//! it reaches on each side.
//!
//! - *On a line*, in the cosine, `a_p` pair `p`'s length along the line,
//!   searched in the grid's spacing to 2. A peak at `θ`, `c = cos θ`, has
//!   `x' = min(x_m, 1 - |c|)` and [`Extents::Sides`] with
//!   `toward_axis = θ - acos(c + x')` and `from_axis = acos(c - x') - θ`.
//!   At broadside both are `asin(x_m)`; away from it the side toward the
//!   nearer end is the wider, as the lobe's is. Where `x_m > 1 - |c|`, no
//!   two sources about that peak are ever two maxima: the side toward the
//!   nearer end is the peak's whole angle from it, and the other side is
//!   what the mirror source at that end allows. A peak at either end states
//!   both sides 0.
//! - *On a plane*, a peak in direction `u` at angle `ε` out of the plane,
//!   `ĉ = cos ε`, `t_1` and `t_2` as the lobe's, and `r = n × t_2`, the unit
//!   vector in the plane along which `u`'s projection lies. Two pairs are
//!   searched, in the grid's mean spacing `delta` to 2: *across*, with
//!   `a_p` the baseline along `r`, `x_1' = min(x_1, 1 - ĉ)`, its members at
//!   `ĉ ± x_1'` on the diameter through the peak's projection; *along*,
//!   with `a_p` the baseline along `t_2`, `x_2' = min(x_2, sin ε)`, its
//!   members at `ĉ r ± x_2' t_2 + z n`, `z = sqrt(sin² ε - x_2'²)`. The
//!   reach is the [`Extents::Rectangle`] of the angle box about `u` with
//!   `up = t_1` that holds the four: `ahead = acos(ĉ - x_1') - ε`; `behind`
//!   the larger of `ε - acos(ĉ + x_1')` and the along pair's drop toward
//!   the plane, `atan2(ĉ (sin ε - z), ĉ² + z sin ε)`;
//!   `to_side = from_side = asin(x_2')`. The two sides are equal: a pair is
//!   symmetric in the projection. Each extent on which a bearing in the
//!   plane lies reaches `1e-5` rad further, as the lobe's `behind` does, so
//!   that the box holds its bearings in the plane whatever the `f32`
//!   rounding of its axis, `up` and extents: `behind` where either pair is
//!   clipped, the sides where the along pair is. A peak in the plane states
//!   a box of that margin's extent alone, which holds the peak and nothing
//!   further, and that is the geometry: two sources in the plane merge to a
//!   maximum out of it, at the angle whose cosine is the middle of their
//!   projections, which is the pull out of the plane "Two sources in one
//!   sum" records. A peak on the normal has the box's orientation of the
//!   lobe's, which means nothing there. The outline between the two axes is
//!   not traced.
//! - *In a volume* the coordinate is the change of bearing on the sphere,
//!   which is not flat, so the middle of two bearings is not the middle of
//!   two copies of the lobe; no merge reach is stated, and `merge` is
//!   `None`.
//!
//! **What the figures are on the tested settings.** Each table is
//! computed by a test, every bin of the band held unless it says
//! otherwise. On the tested line, the outer pair alone, `x_h` and `x_m` in
//! the cosine, then at a peak at 90°, 60° and 30° from the line each
//! figure's `toward_axis / from_axis`, the merge separation their sum:
//!
//! | | lobe, each side | merge reach, each side | merge separation |
//! |---|---|---|---|
//! | in the cosine | 0.2484 | 0.2856 | 0.5713 |
//! | at 90° | 14.4° / 14.4° | 16.6° / 16.6° | 33.2° |
//! | at 60° | 18.5° / 15.4° | 21.8° / 17.6° | 39.4° |
//! | at 30° | 30.0° / 21.9° | 30.0° / 12.9° | 42.9° |
//!
//! At 30° both figures reach the line's end toward the axis; the merge
//! separation there is the widest pair about the peak there is. The same,
//! the outer pair alone, its sums holding the lower 55 bins of the band
//! alone:
//!
//! | | lobe, each side | merge reach, each side | merge separation |
//! |---|---|---|---|
//! | in the cosine | 0.4722 | 0.5681 | 1.1361 |
//! | at 90° | 28.2° / 28.2° | 34.6° / 34.6° | 69.2° |
//! | at 60° | 46.5° / 28.4° | 60.0° / 30.0° | 90.0° |
//! | at 30° | 30.0° / 36.8° | 30.0° / 12.9° | 42.9° |
//!
//! The same, every pair at one weight:
//!
//! | | lobe, each side | merge reach, each side | merge separation |
//! |---|---|---|---|
//! | in the cosine | 0.4412 | 0.3751 | 0.7502 |
//! | at 90° | 26.2° / 26.2° | 22.0° / 22.0° | 44.1° |
//! | at 60° | 40.3° / 26.6° | 31.1° / 22.8° | 53.9° |
//! | at 30° | 30.0° / 34.9° | 30.0° / 12.9° | 42.9° |
//!
//! The merge reach is wider than the lobe on the outer pair alone and
//! narrower with every pair at one weight. On the tested square, every pair at one weight,
//! the reach in the projection onto the plane, across and along, by the
//! azimuth of the peak; a quarter turn takes the square to itself and the
//! one axis to the other:
//!
//! | azimuth | 0° | 20° | 45° |
//! |---|---|---|---|
//! | merge reach in the projection, across / along | 0.566 / 0.566 | 0.559 / 0.559 | 0.543 / 0.543 |
//!
//! and both figures in degrees at peaks at azimuth 20°:
//!
//! | peak at azimuth 20° | lobe: ahead, behind, to the side, from it | merge reach: ahead, behind, each side |
//! |---|---|---|
//! | on the normal | 39.6° / 39.6° / 39.6° / 39.6° | 34.5° / 34.5° / 34.5° |
//! | 30° out of the plane | 47.3° / 30.0° / 37.7° / 39.0° | 12.9° / 30.0° / 30.0° |
//! | in the plane | 69.3° / 0.0° / 37.2° / 38.5° | 0.0° / 0.0° / 0.0° |
//!
//! **What the merge reach claims.** It is a model and no bound: the
//! separation at which two maxima appear, on the model's own case, and
//! near it on others. On the tested line, the outer pair alone, the least
//! separation at which two sources either side of a middle at broadside or
//! at 60° showed two maxima, over generated signals through the block
//! transform and sums built directly with each bin one source's, both
//! sources' at equal power or both sources' at powers drawn bin by bin,
//! lay between 0.95 and 1.06 of `2 x_m`; with every pair at one weight
//! between 0.99 and 1.20, the high end where both sources hold every bin
//! at unequal power. Those were read once, a few seeds a case, and no test
//! holds them; the tests hold one maximum at 0.9 of the stated separation
//! and two at 1.1, on sums built with each bin one source's and with both
//! in every bin at equal power, both weightings, on two generated sources
//! at one level about broadside and 60°, the outer pair alone, and on the
//! tested square's two pairs at a peak 75° out of its plane. Of unequal
//! sources the quieter needs more than `2 x_m` to stand as a maximum of
//! its own, and the louder's peak is read toward it meanwhile ("Two
//! sources in one sum").
//!
//! Under the merge separation the one maximum is not always the lobe. On
//! the tested line, the outer pair alone, two sources either side of
//! broadside, at separations in the cosine under the least at which two
//! maxima were seen (0.15 to 0.50, 8.6° to 29.0° about broadside): the one
//! maximum's value over `m(0)` and its half width at half its own value,
//! read off the map, over `x_h`, as a test computes them, the generated
//! sources at seeds 5 and 6:
//!
//! | | 0.15 | 0.25 | 0.35 | 0.45 | 0.50 |
//! |---|---|---|---|---|---|
//! | both in every bin at equal power, built directly | 1.000, 1.000 | 1.000, 1.000 | 1.000, 1.000 | 0.916, 1.084 | 0.697, 1.461 |
//! | two generated sources at one level, their sums added | 1.000, 1.000 | 0.999, 1.000 | 0.996, 1.002 | 0.903, 1.093 | 0.713, 1.412 |
//! | even bins one source's and odd the other's | 0.947, 1.021 | 0.857, 1.066 | 0.730, 1.158 | 0.578, 1.375 | 0.495, 1.603 |
//!
//! A sum that holds both sources at exactly equal power in every bin
//! carries in each bin the mean of their two phases, so it reads as one
//! source at their middle, as high and as narrow as the lobe, until the
//! two sources' phases on the longest weighted pair differ by a half turn
//! in the band's top bin, 0.433 in the cosine on the tested line. Two
//! generated sources at one level, whose power in a bin is equal only
//! roughly, read within half a percent of that up to 0.35 and lower and
//! wider past it. Sources in separate bins read lower and wider at every
//! separation, the value falling faster than the width grows. So a peak
//! as narrow as the lobe is no bound on how far its sources lie from it,
//! and a width a few percent over the lobe's does not place a source
//! within a few degrees of the peak. All of it is of generated signals and
//! sums built directly, on one layout and one band, and none was measured
//! on a recording: in the recordings read, the nearest two sources that
//! sound together are 66° apart, twice the separation in question.
//!
//! **Beside `doa`.** [`crate::doa::Direction`] is a sealed stage with this
//! line scan inside it: frames in, its own transform, every pair of an
//! evenly spaced line at one weight, a grid uniform in the cosine and the
//! same parabola about the peak. Where both neighbours lie below the grid
//! point the two rules agree; on a tie with a neighbour `doa` keeps the grid
//! point. `doa`'s grid is [`LineScan`]'s at `G = 2 ceil(4 L) + 1` for a line
//! `L` frames long. [`LineScan`] is that search over a caller's sums, pairs,
//! weights, band and calibration, on any line, evenly spaced or not.
//!
//! A scan is of directions: a source is taken as far, and a peak is a cone
//! about a line or a direction. [`PairResponse::at`] gives the response at
//! any region
//! [`Layout::arrivals`] places, a ball at a distance included, and nothing
//! here searches over places at a distance.
// TODO(place-scan-for-wide-layouts): search a grid of places, with a peak's
// refinement and a width in metres, reported as a `region::Ball`.
//!
//! **Clocks.** No frame, index or span passes through these types: a sum is
//! a value and not a place in a stream. A layout's scale and a calibration's
//! frequencies are of the microphones' clock at its nominal rate, as
//! [`Layout`] and [`Calibration`] state; the band's bins are of the block
//! length of the stream the sums were made from. Nothing reads a rate.
//!
//! **State.** None of these types keeps anything from call to call but its
//! calibration and working space, the map of the last scan included, so none
//! saves and restores: a caller that keeps a calibration saves it. None is a
//! stage: each is a rule over a value its caller hands it.
//!
//! **Cost.** [`PairResponse::new`] and [`PairResponse::set_calibration`]:
//! `2 Q K` calibration interpolations and `Q K` sine and cosine pairs.
//! [`PairResponse::load`]: `Q K` magnitudes and complex multiplies.
//! [`PairResponse::at`]: `Q K` complex multiply-adds and `2 Q` sine and
//! cosine pairs. A map, on a line or of directions: `G Q K` complex
//! multiply-adds and no sine, from a table of two phasors per grid point and
//! pair made in `new`. `peaks` moves a maximum off the grid only as it
//! visits it, in falling order until `out` is full, a maximum the priors or
//! `apart` pass over included; of directions each costs at most 65
//! responses at a region, `Q K` multiply-adds and `2 Q` sines each.
//! `scatters` and `belonging`: per own place, an angle to each place; of
//! directions, `r^2` more arccosines per peak for its `r` own places.
//! `observed`: on a line, a walk of the map and two arccosines a peak; of
//! directions per peak four rays of the response at a region, each its
//! extent over `delta` plus 16 evaluations.
//! `resolutions`: one evaluation of `m` or of `k` is `Q K` multiply-adds
//! and `2 Q` sines; on a line about
//! `Δ_h (G - 1) / 2 + 16` evaluations of `m` and `x_m (G - 1) / 2 + 16` of
//! `k` once a call and four arccosines a peak, and of directions per peak
//! four rays of `m`, each its extent over `delta` plus 16 evaluations, and
//! on a plane two searches of `k`, each its reach over `delta` plus 16.
//! [`DirectionScan::new`] costs `G^2` dot products for the neighbours.
//! Memory: `24 Q K` bytes for the response's working space and phases,
//! `16 G Q` for a scan's table, `20 G` for a line's map and working space,
//! and for directions `68 G` for the map, grid and working space and 8 bytes
//! per neighbour, about `7 G` of them. Everything is allocated in `new`; no
//! call allocates. No thread, no runtime.

use crate::array::{Arrival, ArrivalError, Layout};
use crate::calibration::{Calibration, Mismatch};
use crate::delay::unit_phasor;
use crate::pair_spectra::{PairBand, PairSums};
use crate::region::{AngleBox, Cone, Extents, Mirrored, Region, RegionError, Resolution, Side};
use crate::spectrum::Complex;
use crate::vec3::{between, cross, dot, mirror, narrow, norm, sub, unit, widen};
use std::f64::consts::PI;
use std::fmt;

/// The fewest grid points of a [`LineScan`].
pub const MIN_LINE_POINTS: usize = 3;

/// The most grid points of a [`LineScan`].
pub const MAX_LINE_POINTS: usize = 4097;

/// The fewest grid points of a [`DirectionScan`].
pub const MIN_DIRECTION_POINTS: usize = 16;

/// The most grid points of a [`DirectionScan`].
pub const MAX_DIRECTION_POINTS: usize = 16384;

/// The rounds of a [`DirectionScan`] peak's refinement.
const REFINE_ROUNDS: usize = 16;

/// The median absolute deviation's factor to one standard deviation of a
/// normal distribution.
const MAD_TO_SIGMA: f32 = 1.4826;

/// Which list of priors a refused region was in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priors {
    /// The regions to look in.
    Look,
    /// The discounted regions.
    Discounted,
}

/// Why a response or a scan refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseError {
    /// A layout of `got` microphones where the band is of `expected`.
    Mics { expected: usize, got: usize },
    /// The layout does not fit the band's block: twice its reach is above a
    /// quarter of the block, the bound every stage on blocks' spectra holds.
    LayoutTooWide,
    /// A calibration of `got` microphones where there are `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the one held is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// `got` weights where the band keeps `expected` pairs.
    Weights { expected: usize, got: usize },
    /// Weight `index` is negative or not finite.
    Weight { index: usize },
    /// The weights sum to zero.
    NoWeight,
    /// A count of grid points out of the scan's range.
    Points { points: usize },
    /// The microphones are not on one line.
    NotALine,
    /// The microphones are on one line.
    OnALine,
    /// A shape or an extent the region refused.
    Region(RegionError),
    /// Sums of another band.
    OtherBand,
    /// The layout refused the region.
    Arrival(ArrivalError),
    /// Region `index` of the list `list` is not a prior the scan can place.
    Prior { list: Priors, index: usize },
    /// The separation of peaks is not finite and at least 0.
    Apart,
    /// The region is not a place the scan can read an angle of.
    Place,
    /// Peak `index`'s place is not one the scan can read an angle of.
    Peak { index: usize },
    /// Own place `index` is not one the scan can read an angle of.
    Own { index: usize },
    /// A slice of `got` values where `expected` are needed.
    Count { expected: usize, got: usize },
}

impl fmt::Display for ResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ResponseError as E;
        match self {
            E::Mics { expected, got } => write!(
                f,
                "a layout of {got} microphones where the band is of {expected}"
            ),
            E::LayoutTooWide => write!(f, "the layout is too wide for the block"),
            E::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            E::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the one held is at {expected}"
            ),
            E::Weights { expected, got } => {
                write!(f, "{got} weights where there are {expected} pairs")
            }
            E::Weight { index } => write!(f, "weight {index} is negative or not finite"),
            E::NoWeight => write!(f, "the weights sum to zero"),
            E::Points { points } => write!(f, "{points} grid points is out of range"),
            E::NotALine => write!(f, "the microphones are not on one line"),
            E::OnALine => write!(f, "the microphones are on one line"),
            E::Region(error) => error.fmt(f),
            E::OtherBand => write!(f, "sums of another band"),
            E::Arrival(error) => error.fmt(f),
            E::Prior { list, index } => {
                let list = match list {
                    Priors::Look => "region to look in",
                    Priors::Discounted => "discounted region",
                };
                write!(f, "{list} {index} is not a prior the scan can place")
            }
            E::Apart => write!(f, "the separation of peaks is not finite and at least 0"),
            E::Place => write!(f, "the region is not a place the scan reads"),
            E::Peak { index } => write!(f, "peak {index}'s place is not one the scan reads"),
            E::Own { index } => write!(f, "own place {index} is not one the scan reads"),
            E::Count { expected, got } => {
                write!(f, "{got} values where {expected} are needed")
            }
        }
    }
}

impl std::error::Error for ResponseError {}

impl From<Mismatch> for ResponseError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => ResponseError::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => {
                ResponseError::CalibrationPoints { expected, got }
            }
        }
    }
}

/// The phase transform's steered response of summed pair evidence at any
/// region of a layout, under a calibration and per-pair weights, as the
/// [module documentation](self) states.
///
/// [`PairResponse::load`] reads a sum into working space; [`PairResponse::at`]
/// reads the response of the sum last loaded at a region.
///
/// **Clocks.** No frame, index or span passes: the sums are a value. The
/// layout's scale and the calibration's frequencies are of the microphones'
/// clock at its nominal rate; the band's bins are of its block.
#[derive(Clone, Debug)]
pub struct PairResponse {
    layout: Layout,
    band: PairBand,
    calibration: Calibration,
    weights: Vec<f32>,
    /// `Σ_p w_p`, in `f64`.
    weight: f64,
    /// `exp(-i (phi_i - phi_j))` per pair and bin, laid out as the sums.
    turns: Vec<Complex>,
    /// `U` of the sums last loaded, laid out as the sums.
    units: Vec<Complex>,
    /// `K_s` of the sums last loaded.
    used: usize,
    /// `1 / (K_s Σ_p w_p)`, or 0 where `K_s = 0`.
    scale: f64,
    /// Working space: one region's arrivals.
    arrivals: Vec<Arrival>,
}

impl PairResponse {
    /// The response on `layout` of sums of `band`, the microphones as
    /// `calibration` states them, pair `p` weighted `weights[p]`. Nothing is
    /// loaded: [`PairResponse::at`] reads 0 until a sum is.
    ///
    /// Refuses, in this order, a layout of other microphones than the band's
    /// ([`ResponseError::Mics`]), a layout that does not fit the band's block
    /// ([`ResponseError::LayoutTooWide`]), a calibration of other
    /// microphones ([`ResponseError::CalibrationMics`]), weights of other
    /// than one per kept pair ([`ResponseError::Weights`]), a weight that is
    /// negative or not finite ([`ResponseError::Weight`]), and weights that
    /// sum to zero ([`ResponseError::NoWeight`]).
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        band: &PairBand,
        weights: &[f32],
    ) -> Result<PairResponse, ResponseError> {
        if layout.mics() != band.mics() {
            return Err(ResponseError::Mics {
                expected: band.mics(),
                got: layout.mics(),
            });
        }
        if !layout.fits_block(band.block()) {
            return Err(ResponseError::LayoutTooWide);
        }
        calibration.of_mics(band.mics())?;
        if weights.len() != band.pairs().len() {
            return Err(ResponseError::Weights {
                expected: band.pairs().len(),
                got: weights.len(),
            });
        }
        if let Some(index) = weights.iter().position(|&w| !(w.is_finite() && w >= 0.0)) {
            return Err(ResponseError::Weight { index });
        }
        let weight: f64 = weights.iter().map(|&w| f64::from(w)).sum();
        if weight == 0.0 {
            return Err(ResponseError::NoWeight);
        }
        let mut response = PairResponse {
            layout: layout.clone(),
            band: band.clone(),
            calibration: calibration.clone(),
            weights: weights.to_vec(),
            weight,
            turns: vec![Complex::ZERO; band.len()],
            units: vec![Complex::ZERO; band.len()],
            used: 0,
            scale: 0.0,
            arrivals: vec![
                Arrival {
                    advance: 0.0,
                    gain: 1.0,
                };
                layout.mics()
            ],
        };
        response.turn();
        Ok(response)
    }

    /// Writes `exp(-i (phi_i - phi_j))` per pair and bin from the
    /// calibration held.
    fn turn(&mut self) {
        let band = &self.band;
        let bins = band.bins();
        let block = band.block();
        for (p, &(i, j)) in band.pairs().iter().enumerate() {
            for b in 0..bins {
                let v = (band.first_bin() + b) as f64 / (2 * block) as f64;
                let phase = |m: usize| {
                    self.calibration
                        .at(m, v)
                        .expect("a microphone and a bin the band checked")
                        .phase
                };
                let turn = phase(j) - phase(i);
                self.turns[p * bins + b] = Complex::new(turn.cos() as f32, turn.sin() as f32);
            }
        }
    }

    /// Reads `sums` into working space, `U` as the
    /// [module documentation](self) states, and returns `K_s`, the bins at
    /// which some pair of weight above zero holds a value that is not zero.
    /// Refuses sums of another band ([`ResponseError::OtherBand`]), changing
    /// nothing.
    pub fn load(&mut self, sums: &PairSums) -> Result<usize, ResponseError> {
        if sums.band() != &self.band {
            return Err(ResponseError::OtherBand);
        }
        let bins = self.band.bins();
        let values = sums.values();
        let mut used = 0;
        for b in 0..bins {
            let mut any = false;
            for (p, &w) in self.weights.iter().enumerate() {
                let at = p * bins + b;
                self.units[at] = match unit_phasor(values[at]) {
                    Some(u) => {
                        any |= w > 0.0;
                        u.mul(self.turns[at])
                    }
                    None => Complex::ZERO,
                };
            }
            used += usize::from(any);
        }
        self.used = used;
        self.scale = if used == 0 {
            0.0
        } else {
            1.0 / (used as f64 * self.weight)
        };
        Ok(used)
    }

    /// `K_s` of the sums last loaded; 0 where none has been.
    pub fn used(&self) -> usize {
        self.used
    }

    /// The response `v` at `region`'s centre for the sums last loaded, 0
    /// where `K_s = 0`: any region [`Layout::arrivals`] places, a ball at a
    /// distance included. Worked in `f64`, each pair's phasor stepped from
    /// bin to bin. Refuses a region the layout refuses
    /// ([`ResponseError::Arrival`]).
    pub fn at(&mut self, region: &Region) -> Result<f32, ResponseError> {
        self.layout
            .arrivals(region, &mut self.arrivals)
            .map_err(ResponseError::Arrival)?;
        Ok(self.response_of(&self.arrivals))
    }

    /// `v` at the advances of `arrivals`.
    fn response_of(&self, arrivals: &[Arrival]) -> f32 {
        let v = self.steered(
            |i, j| (arrivals[i].advance - arrivals[j].advance, 1.0),
            |u, turn, _| f64::from(u.re) * turn.0 - f64::from(u.im) * turn.1,
        );
        v as f32
    }

    /// The steered sum that `v`, the model `m` and its curvature `k` each
    /// are, by their own `term`:
    /// `scale Σ_p w_p f_p Σ_k term(u_p[k], (cos, sin)(-omega_k d_p), omega_k)`
    /// over the kept pairs of nonzero weight, `(d_p, f_p)` being
    /// `pair(i, j)`, `d_p` in frames, and `u_p[k]` pair `p`'s unit in bin `k`
    /// of the sums last loaded. 0 where `K_s = 0`. Worked in `f64`, each
    /// pair's phasor stepped from bin to bin.
    fn steered(
        &self,
        pair: impl Fn(usize, usize) -> (f64, f64),
        term: impl Fn(&Complex, (f64, f64), f64) -> f64,
    ) -> f64 {
        if self.used == 0 {
            return 0.0;
        }
        let bins = self.band.bins();
        let omega = PI / self.band.block() as f64;
        let first = self.band.first_bin() as f64;
        let mut total = 0.0;
        for (p, &(i, j)) in self.band.pairs().iter().enumerate() {
            let w = self.weights[p];
            if w == 0.0 {
                continue;
            }
            let (d, factor) = pair(i, j);
            let (s, c) = (-omega * first * d).sin_cos();
            let (step_s, step_c) = (-omega * d).sin_cos();
            let mut turn = (c, s);
            let mut sum = 0.0;
            for (b, u) in self.units[p * bins..(p + 1) * bins].iter().enumerate() {
                sum += term(u, turn, omega * (first + b as f64));
                turn = (
                    turn.0 * step_c - turn.1 * step_s,
                    turn.0 * step_s + turn.1 * step_c,
                );
            }
            total += f64::from(w) * factor * sum;
        }
        total * self.scale
    }

    /// The layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The band.
    pub fn band(&self) -> &PairBand {
        &self.band
    }

    /// The calibration held.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Replaces the calibration with `calibration`'s values. It is read at
    /// the next [`PairResponse::load`]: the sums already loaded stay as they
    /// were read. Refuses, changing nothing, a calibration of other
    /// microphones ([`ResponseError::CalibrationMics`]) or at other grid
    /// points ([`ResponseError::CalibrationPoints`]) than the one held.
    /// Allocates nothing.
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), ResponseError> {
        self.calibration.replace(calibration)?;
        self.turn();
        Ok(())
    }

    /// The weights, one per kept pair.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// The model `m` of the sums last loaded at the differences of delays
    /// `difference(i, j)` in frames, pair `(i, j)`'s between a place and a
    /// peak: `( 1 / (K_s Σ_p w_p) ) Σ_p w_p Σ_k n_p[k] cos(omega_k d_p)`,
    /// `n_p[k]` 1 where pair `p`'s unit in bin `k` is not zero. 0 where
    /// `K_s = 0`. It is the steered sum `v` is, each unit read as `n_p[k]`.
    fn model(&self, difference: impl Fn(usize, usize) -> f64) -> f64 {
        self.steered(
            |i, j| (difference(i, j), 1.0),
            |u, turn, _| held_bin(u) * turn.0,
        )
    }

    /// `k(x)` of the sums last loaded, `-m''(x)` along a coordinate:
    /// `scale Σ_p w_p a_p^2 Σ_k n_p[k] omega_k^2 cos(omega_k a_p x)` over the
    /// kept pairs of nonzero weight, `a_p` being `per_unit(i, j)`, pair
    /// `(i, j)`'s difference of delays in frames per unit of the coordinate.
    /// 0 where `K_s = 0`. It is the steered sum `m` is, each pair weighted by
    /// `a_p^2` and each bin by `omega_k^2`.
    fn bend(&self, per_unit: impl Fn(usize, usize) -> f64, x: f64) -> f64 {
        self.steered(
            |i, j| {
                let a = per_unit(i, j);
                (a * x, a * a)
            },
            |u, turn, omega_k| held_bin(u) * turn.0 * omega_k * omega_k,
        )
    }

    /// The merge reach `x_m` along a coordinate of the sums last loaded: the
    /// least `x` above 0 at which [`PairResponse::bend`] falls below 0,
    /// searched by [`lobe_edge`] in steps of `step` to 2; 2 where it never
    /// does, `per_unit` as `bend` reads it.
    fn merge_reach(&self, per_unit: impl Fn(usize, usize) -> f64, step: f64) -> f64 {
        lobe_edge(|x| self.bend(&per_unit, x), 0.0, step, 2.0).0
    }
}

/// `n_p[k]` of a unit `u`: 1 where it is not zero, else 0.
fn held_bin(u: &Complex) -> f64 {
    if *u == Complex::ZERO { 0.0 } else { 1.0 }
}

/// A peak's scatter from the groups' own places, as the
/// [module documentation](self) states: `spread`, the larger of the
/// dispersion of the own places that belong to the peak and the angle from
/// the peak to their middle, held at most `pi`, and `pi` where fewer than
/// two belong; `looks`, how many own places belong to the peak. The spread
/// is of single groups' places, not the error of the place their sum reads.
/// A sighting states it as a [`Deviation::Scatter`](crate::region::Deviation::Scatter),
/// whose documentation says what such a figure claims.
///
/// **Clocks.** No frame, index or span passes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scatter {
    /// The spread, in radians.
    pub spread: f32,
    /// The count of own places that belong to the peak.
    pub looks: u32,
}

/// The rounds of bisection that close a lobe's or a merge reach's search.
const EDGE_ROUNDS: usize = 16;

/// The lobe of a planar peak that reaches more than a quarter turn
/// along the plane, or of any planar peak with no bins: the whole sphere.
const WHOLE_SPHERE: Extents = Extents::Rectangle {
    ahead: std::f32::consts::PI,
    behind: std::f32::consts::PI,
    to_side: std::f32::consts::FRAC_PI_2,
    from_side: std::f32::consts::FRAC_PI_2,
};

/// How far past the plane, in radians, a planar lobe's `behind` reaches
/// where the lobe reaches the plane, and a planar merge box's every extent
/// on which a bearing in the plane lies: well above the `f32` rounding of
/// an angle box's axis, `up` and extents, so that the box holds every
/// bearing in the plane it is built to hold. The bearings `behind` adds lie
/// under the plane, and their mirror images over it are the box's own.
const PLANE_MARGIN: f64 = 1e-5;

/// The apex, axis and angle of the bearing `region` states, read from its
/// place ([`Region::place`]): a cone's, or a mirrored cone's side's; `None`
/// for any other place.
fn bearing(region: &Region) -> Option<([f32; 3], [f32; 3], f32)> {
    let cone = match region.place() {
        Region::Cone(cone) => cone,
        Region::Mirrored(m) => match m.side() {
            Side::Cone(cone) => cone,
            _ => return None,
        },
        _ => return None,
    };
    Some((cone.apex(), cone.axis(), cone.angle()))
}

/// A peak of a scan: its place, a region of no extent; the map's value
/// `v[g]` at its grid point; and its height over the map's mean, as a share
/// of the first peak's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    /// Where the peak is, of no extent.
    pub place: Region,
    /// The map's value at the peak's grid point.
    pub value: f32,
    /// `(v[g] - v̄) / (v[g_1] - v̄)`; 1 for the first peak.
    pub height: f32,
}

/// The scan of a line of microphones, evenly spaced or not, as the
/// [module documentation](self) states: the map of a sum over `G` angles
/// uniform in their cosine, its peaks under priors, and each peak's width
/// from the own places of the groups summed.
///
/// **Clocks.** As [`PairResponse`]'s: no frame, index or span passes.
#[derive(Clone, Debug)]
pub struct LineScan {
    response: PairResponse,
    /// The line, a unit vector from microphone 0 towards the last.
    line: [f32; 3],
    /// Each microphone's place along the line in frames, from any origin.
    along: Vec<f64>,
    /// Per grid point and pair, the phasor at the band's first bin and the
    /// phasor from one bin to the next, at `2 (g Q + p)` and one after.
    table: Vec<Complex>,
    map: Vec<f32>,
    mean: f32,
    /// Working space: each local maximum's angle, by grid point, written
    /// as [`take_peaks`] visits it.
    angles: Vec<f32>,
    /// Working space: the local maxima, then as [`take_peaks`] leaves them.
    order: Vec<usize>,
}

impl Maxima for LineScan {
    fn value(&self, g: usize) -> f32 {
        self.map[g]
    }

    fn admit(&mut self, g: usize, look: &[Region], discounted: &[Region]) -> bool {
        let angle = self.refined(g).acos() as f32;
        self.angles[g] = angle;
        allowed(self.line, angle, look, discounted)
    }

    fn between_maxima(&self, a: usize, b: usize) -> f32 {
        (self.angles[a] - self.angles[b]).abs()
    }

    fn place_of_maximum(&self, g: usize) -> Region {
        self.cone(self.angles[g], 0.0)
            .expect("an angle from acos")
            .into()
    }
}

impl LineScan {
    /// The scan of `points` angles on `layout`, a line, as
    /// [`PairResponse::new`] makes its response. Refuses what
    /// [`PairResponse::new`] refuses, then `points` that is not odd within
    /// `3..=4097` ([`ResponseError::Points`]), then a layout whose
    /// microphones are not on one line ([`ResponseError::NotALine`]).
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        band: &PairBand,
        weights: &[f32],
        points: usize,
    ) -> Result<LineScan, ResponseError> {
        let response = PairResponse::new(layout, calibration, band, weights)?;
        if !((MIN_LINE_POINTS..=MAX_LINE_POINTS).contains(&points) && points % 2 == 1) {
            return Err(ResponseError::Points { points });
        }
        let line = layout.line().ok_or(ResponseError::NotALine)?;
        // Each microphone's place along the line, in frames, from any origin:
        // only differences are read.
        let scale = f64::from(layout.frames_per_metre());
        let along: Vec<f64> = layout
            .positions()
            .iter()
            .map(|&x| scale * dot(widen(x), widen(line)))
            .collect();
        let mut table = Vec::with_capacity(2 * points * band.pairs().len());
        for g in 0..points {
            let c = cosine(g, points);
            push_phasors(&mut table, band, |i, j| (along[i] - along[j]) * c);
        }
        Ok(LineScan {
            response,
            line,
            along,
            table,
            map: vec![0.0; points],
            mean: 0.0,
            angles: vec![0.0; points],
            order: Vec::with_capacity(points),
        })
    }

    /// Loads `sums` and writes the map, in `f32`; returns `K_s`. Refuses sums
    /// of another band ([`ResponseError::OtherBand`]), changing nothing.
    pub fn scan(&mut self, sums: &PairSums) -> Result<usize, ResponseError> {
        let used = self.response.load(sums)?;
        self.mean = fill_map(&self.response, &self.table, &mut self.map);
        Ok(used)
    }

    /// The map of the last scan, `v[g]` per grid point; zeros before any.
    pub fn map(&self) -> &[f32] {
        &self.map
    }

    /// The mean of the map of the last scan, `v̄`.
    pub fn mean(&self) -> f32 {
        self.mean
    }

    /// The count of grid points, `G`.
    pub fn points(&self) -> usize {
        self.map.len()
    }

    /// Grid point `g`'s cosine, `1 - 2g / (G - 1)`.
    ///
    /// # Panics
    ///
    /// Where `g` is not below [`LineScan::points`].
    pub fn cosine(&self, g: usize) -> f32 {
        assert!(g < self.points(), "grid point {g} of {}", self.points());
        cosine(g, self.points()) as f32
    }

    /// Writes into `out` the peaks of the last scan, at most `out.len()`,
    /// under the priors `look` and `discounted`, each later peak at least
    /// `apart` radians from every earlier one, by the rule of the
    /// [module documentation](self); returns how many. With `K_s = 0` there
    /// are none.
    ///
    /// Refuses, writing nothing, `apart` not finite and at least 0
    /// ([`ResponseError::Apart`]) and a prior that is not a [`Cone`] the
    /// layout accepts ([`ResponseError::Prior`], naming its list and
    /// index, the regions to look in first).
    pub fn peaks(
        &mut self,
        look: &[Region],
        discounted: &[Region],
        apart: f32,
        out: &mut [Peak],
    ) -> Result<usize, ResponseError> {
        if !(apart.is_finite() && apart >= 0.0) {
            return Err(ResponseError::Apart);
        }
        self.check_priors(look, discounted)?;
        if self.response.used == 0 {
            return Ok(0);
        }
        let points = self.points();
        self.order.clear();
        for g in 0..points {
            let v = self.map[g];
            let rises = g == 0 || v >= self.map[g - 1];
            let falls = g + 1 == points || v > self.map[g + 1];
            if rises && falls && v > self.mean {
                self.order.push(g);
            }
        }
        let mut order = std::mem::take(&mut self.order);
        let mean = self.mean;
        let taken = take_peaks(self, &mut order, mean, look, discounted, apart, out);
        self.order = order;
        Ok(taken)
    }

    /// The cosine of grid point `g`'s maximum, moved off the grid by the
    /// parabola through its neighbours.
    fn refined(&self, g: usize) -> f64 {
        let points = self.points();
        let c = cosine(g, points);
        if g == 0 || g + 1 == points {
            return c;
        }
        let (below, here, above) = (
            f64::from(self.map[g - 1]),
            f64::from(self.map[g]),
            f64::from(self.map[g + 1]),
        );
        let curve = below - 2.0 * here + above;
        if curve >= 0.0 {
            return c;
        }
        let offset = 0.5 * (below - above) / curve;
        let step = 2.0 / (points - 1) as f64;
        (c - offset * step).clamp(cosine(g + 1, points), cosine(g - 1, points))
    }

    /// Refuses the priors `look` and `discounted` as [`LineScan::peaks`],
    /// [`LineScan::scatters`] and [`LineScan::belonging`] refuse them: a prior
    /// that is not a cone the layout accepts ([`ResponseError::Prior`],
    /// naming its list and index). Changes nothing a later call reads.
    pub fn check_priors(
        &mut self,
        look: &[Region],
        discounted: &[Region],
    ) -> Result<(), ResponseError> {
        refuse_priors(look, discounted, |region| self.placed(region).is_some())
    }

    /// `region`'s angle on the scan, where it is a cone the layout accepts.
    fn placed(&mut self, region: &Region) -> Option<f32> {
        let Region::Cone(cone) = region else {
            return None;
        };
        self.response
            .layout
            .arrivals(region, &mut self.response.arrivals)
            .ok()?;
        Some(on_line(cone, self.line))
    }

    /// The angle from the line of `region`, a [`Cone`] the layout accepts,
    /// by the rule priors are read by: `acos(cos(angle) (axis · line))`.
    /// Refuses any other region ([`ResponseError::Place`]).
    pub fn angle(&mut self, region: &Region) -> Result<f32, ResponseError> {
        self.placed(region).ok_or(ResponseError::Place)
    }

    /// The cone about the line at `angle` with `half_width`, both radians,
    /// its apex at the layout's centre and its axis from microphone 0
    /// towards the last. Refuses what [`Cone::new`] refuses.
    pub fn cone(&self, angle: f32, half_width: f32) -> Result<Cone, RegionError> {
        Cone::new(self.response.layout.centre(), self.line, angle, half_width)
    }

    /// Writes into `out` each of `peaks`' [`Scatter`] from the groups' own
    /// places `own`, under the priors `look` and `discounted`, by the rule
    /// of the [module documentation](self): each own place belongs to a peak
    /// as [`LineScan::belonging`] says; each peak's `looks` is how many
    /// belong to it, and its `spread` the larger of the [`dispersion`] of
    /// their angles and the angle from the peak to their median, held at
    /// most `pi`; `pi` where fewer than two belong to it. `work` holds at
    /// least `own.len()` values and is overwritten.
    ///
    /// Refuses, writing nothing: `out` of other than `peaks.len()` values
    /// and `work` of fewer than `own.len()` ([`ResponseError::Count`]); a
    /// prior the scan cannot place ([`ResponseError::Prior`]); a peak's or
    /// an own place that is not a cone the layout accepts
    /// ([`ResponseError::Peak`], [`ResponseError::Own`]).
    pub fn scatters(
        &mut self,
        peaks: &[Peak],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        work: &mut [f32],
        out: &mut [Scatter],
    ) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        counted_at_least(own.len(), work.len())?;
        self.check_places(peaks.iter().map(|p| &p.place), own, look, discounted)?;
        let line = self.line;
        for (q, scatter) in out.iter_mut().enumerate() {
            let mut count = 0;
            for region in own {
                let angle = cone_angle(region, line);
                let belongs =
                    self.belongs_to(angle, peaks.len(), |r| &peaks[r].place, look, discounted);
                if belongs == Some(q) {
                    work[count] = angle;
                    count += 1;
                }
            }
            let spread = if count < 2 {
                std::f32::consts::PI
            } else {
                let members = &mut work[..count];
                members.sort_unstable_by(f32::total_cmp);
                let middle = median(members);
                let pull = (cone_angle(&peaks[q].place, line) - middle).abs();
                dispersion(members).max(pull).min(std::f32::consts::PI)
            };
            *scatter = Scatter {
                spread,
                looks: looks(count),
            };
        }
        Ok(())
    }

    /// Writes into `out`, for each of the groups' own places `own`, the
    /// index in `places` of the place it belongs to, under the priors `look`
    /// and `discounted`, by the rule of the [module documentation](self): an
    /// own place the priors pass over belongs to none, and every other to
    /// the place whose angle is nearest its own, the first on a tie; none
    /// where `places` is empty. `places` are read by their centres, whatever
    /// their extents, so a reading's sightings are handed as they are.
    ///
    /// Refuses, writing nothing: `out` of other than `own.len()` values
    /// ([`ResponseError::Count`]); a prior the scan cannot place
    /// ([`ResponseError::Prior`]); a place or an own place that is not a
    /// cone the layout accepts ([`ResponseError::Peak`],
    /// [`ResponseError::Own`]).
    pub fn belonging(
        &mut self,
        places: &[Region],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        out: &mut [Option<usize>],
    ) -> Result<(), ResponseError> {
        counted(own.len(), out.len())?;
        self.check_places(places.iter(), own, look, discounted)?;
        for (slot, region) in out.iter_mut().zip(own) {
            let angle = cone_angle(region, self.line);
            *slot = self.belongs_to(angle, places.len(), |r| &places[r], look, discounted);
        }
        Ok(())
    }

    /// Which of `count` places, `place(r)` each, regions already checked,
    /// the own place at `angle` belongs to under the priors.
    fn belongs_to<'a>(
        &self,
        angle: f32,
        count: usize,
        place: impl Fn(usize) -> &'a Region,
        look: &[Region],
        discounted: &[Region],
    ) -> Option<usize> {
        if !allowed(self.line, angle, look, discounted) {
            return None;
        }
        nearest(count, |r| (cone_angle(place(r), self.line) - angle).abs())
    }

    /// Refuses a prior the scan cannot place, then a place and then an own
    /// place that is not a cone the layout accepts.
    fn check_places<'a>(
        &mut self,
        places: impl Iterator<Item = &'a Region>,
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
    ) -> Result<(), ResponseError> {
        self.check_priors(look, discounted)?;
        refuse_places(places, own, |region| self.placed(region).is_some())
    }

    /// `peak`'s place with `extents`: the cone about the line at its angle,
    /// its apex at the layout's centre and its axis from microphone 0
    /// towards the last, with those sides. Refuses a place that is not a
    /// cone the layout accepts ([`ResponseError::Place`]), extents that are
    /// not [`Extents::Sides`]
    /// (`ResponseError::Region(RegionError::ExtentsOfAnotherShape)`) and a
    /// side not within `[0, pi]` ([`ResponseError::Region`]).
    pub fn sighted(&mut self, peak: &Peak, extents: Extents) -> Result<Region, ResponseError> {
        let angle = self.angle(&peak.place)?;
        let Extents::Sides {
            toward_axis,
            from_axis,
        } = extents
        else {
            return Err(ResponseError::Region(RegionError::ExtentsOfAnotherShape));
        };
        Cone::sided(
            self.response.layout.centre(),
            self.line,
            angle,
            toward_axis,
            from_axis,
        )
        .map(Region::from)
        .map_err(ResponseError::Region)
    }

    /// The model `m` of the sums last scanned at a difference of cosines
    /// `x`, as the [module documentation](self) states: the map one plane
    /// wave filling exactly the bins those sums hold would make, read `x`
    /// in the cosine from its source. Even in `x`; `model(0.0)` is `m(0)`;
    /// 0 where `K_s = 0`.
    ///
    /// **Clocks.** No frame, index or span passes.
    pub fn model(&self, x: f64) -> f64 {
        let along = &self.along;
        self.response.model(|i, j| (along[i] - along[j]) * x)
    }

    /// Writes into `out` each of `peaks`' [`Resolution`] for the sums last
    /// scanned, by the line's rules of the [module documentation](self).
    /// The lobe: its reach in the cosine, `Δ_h`, found once for the call,
    /// and per peak at angle `θ` its two sides, `toward_axis = θ - θ_lo` and
    /// `from_axis = θ_hi - θ`, about the scan's line from microphone 0
    /// towards the last; `toward_axis = θ`, `from_axis = pi - θ`, the whole
    /// range, where `K_s = 0`. The merge reach: the least `x_m` above 0 at
    /// which `m''` turns positive, found once for the call, 2 where it never
    /// does, and per peak, with `x' = min(x_m, 1 - |cos θ|)`,
    /// `toward_axis = θ - acos(cos θ + x')` and
    /// `from_axis = acos(cos θ - x') - θ`. Reads no prior.
    ///
    /// Refuses, writing nothing: `out` of other than `peaks.len()` values
    /// ([`ResponseError::Count`]); a peak's place that is not a cone the
    /// layout accepts ([`ResponseError::Peak`]).
    pub fn resolutions(
        &mut self,
        peaks: &[Peak],
        out: &mut [Resolution],
    ) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        refuse_places(peaks.iter().map(|p| &p.place), &[], |region| {
            self.placed(region).is_some()
        })?;
        let step = 2.0 / (self.points() - 1) as f64;
        let along = &self.along;
        let merge = self.response.merge_reach(|i, j| along[i] - along[j], step);
        let lobe = (self.response.used != 0).then(|| {
            let half = 0.5 * self.model(0.0);
            lobe_edge(|x| self.model(x), half, step, 2.0).0
        });
        for (resolution, peak) in out.iter_mut().zip(peaks) {
            let theta = f64::from(cone_angle(&peak.place, self.line));
            let c = theta.cos();
            let paired = merge.min(1.0 - c.abs()).max(0.0);
            *resolution = Resolution {
                lobe: match lobe {
                    Some(reach) => line_sides(theta, c + reach, c - reach),
                    None => whole_line(theta),
                },
                merge: Some(line_sides(theta, c + paired, c - paired)),
            };
        }
        Ok(())
    }

    /// Writes into `out` the extents of each of `peaks` as the map of the
    /// last scan shows it, cut at half the peak's `value`, by the line's
    /// rule of the [module documentation](self) ("A peak as observed"): from
    /// the grid point nearest the peak's place, outward each way to the
    /// first grid point whose value is below half, the crossing placed
    /// between it and the one inside it by a straight line; each crossing's
    /// cosine `c_lo` above and `c_hi` below the peak's at angle `θ` gives the
    /// sides `toward_axis = θ - acos(c_lo)` and `from_axis = acos(c_hi) - θ`,
    /// as a lobe's are given. A side on which the map does not fall below
    /// half before the line's end reaches the end. Where the peak's value
    /// is not above 0, the whole range, `toward_axis = θ` and
    /// `from_axis = pi - θ`. Reads no prior and no model.
    ///
    /// Refuses, writing nothing: `out` of other than `peaks.len()` values
    /// ([`ResponseError::Count`]); a peak's place that is not a cone the
    /// layout accepts ([`ResponseError::Peak`]).
    pub fn observed(&mut self, peaks: &[Peak], out: &mut [Extents]) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        refuse_places(peaks.iter().map(|p| &p.place), &[], |region| {
            self.placed(region).is_some()
        })?;
        let points = self.points();
        for (extents, peak) in out.iter_mut().zip(peaks) {
            let theta = f64::from(cone_angle(&peak.place, self.line));
            if peak.value.is_nan() || peak.value <= 0.0 {
                *extents = whole_line(theta);
                continue;
            }
            let half = 0.5 * f64::from(peak.value);
            let start = ((1.0 - theta.cos()) * 0.5 * (points - 1) as f64)
                .round()
                .clamp(0.0, (points - 1) as f64) as usize;
            // Toward the axis is toward grid point 0, whose cosine is 1.
            let lo = self.crossing(start, half, |g| g.checked_sub(1));
            let hi = self.crossing(start, half, |g| (g + 1 < points).then_some(g + 1));
            *extents = line_sides(theta, lo, hi);
        }
        Ok(())
    }

    /// The cosine at which the map, walked from grid point `start` by
    /// `next`, first falls below `half`, placed between the grid point below
    /// it and the one inside it by a straight line; the cosine of the line's
    /// end where it never falls.
    fn crossing(&self, start: usize, half: f64, next: impl Fn(usize) -> Option<usize>) -> f64 {
        let points = self.points();
        let mut inside = start;
        while let Some(outside) = next(inside) {
            let below = f64::from(self.map[outside]);
            if below < half {
                let above = f64::from(self.map[inside]);
                let share = ((above - half) / (above - below)).clamp(0.0, 1.0);
                let (c_in, c_out) = (cosine(inside, points), cosine(outside, points));
                return c_in + share * (c_out - c_in);
            }
            inside = outside;
        }
        cosine(inside, points)
    }

    /// The response the scan reads its map from.
    pub fn response(&self) -> &PairResponse {
        &self.response
    }

    /// The response, to read [`PairResponse::at`] for the sums last scanned.
    pub fn response_mut(&mut self) -> &mut PairResponse {
        &mut self.response
    }

    /// The calibration held.
    pub fn calibration(&self) -> &Calibration {
        self.response.calibration()
    }

    /// Replaces the calibration, as [`PairResponse::set_calibration`] does;
    /// it is read at the next [`LineScan::scan`].
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), ResponseError> {
        self.response.set_calibration(calibration)
    }
}

/// Grid point `g`'s cosine of `points`.
fn cosine(g: usize, points: usize) -> f64 {
    1.0 - 2.0 * g as f64 / (points - 1) as f64
}

/// The sides about a line's angle `theta` of a stretch from the cosine `lo`
/// above `theta`'s to `hi` below it: `toward_axis = theta - acos(lo)` and
/// `from_axis = acos(hi) - theta`, each cosine held within `[-1, 1]` and
/// each side within `[0, pi]`.
fn line_sides(theta: f64, lo: f64, hi: f64) -> Extents {
    Extents::Sides {
        toward_axis: (theta - lo.min(1.0).acos()).clamp(0.0, PI) as f32,
        from_axis: (hi.max(-1.0).acos() - theta).clamp(0.0, PI) as f32,
    }
}

/// The whole line about the angle `theta`: `toward_axis = theta` and
/// `from_axis = pi - theta`.
fn whole_line(theta: f64) -> Extents {
    Extents::Sides {
        toward_axis: theta as f32,
        from_axis: (PI - theta).clamp(0.0, PI) as f32,
    }
}

/// The whole range of directions: the whole sphere on a plane, whose
/// unit `normal` is given, and `pi` on both sides in a volume.
fn whole_direction(normal: Option<[f64; 3]>) -> Extents {
    match normal {
        Some(_) => WHOLE_SPHERE,
        None => Extents::Sides {
            toward_axis: std::f32::consts::PI,
            from_axis: std::f32::consts::PI,
        },
    }
}

fn looks(count: usize) -> u32 {
    u32::try_from(count).expect("fewer own places than u32 holds")
}

/// Searches outward from 0 for the least `x` in `(0, limit]` at which
/// `model(x)` falls below `level`, in steps of `step` above 0, the last step
/// held at `limit`, and closes it by [`EDGE_ROUNDS`] bisections; returns
/// that `x`, the bracket's outer end, and `false`. Returns `limit` and
/// `true` where every step to `limit`, `limit` included, is at `level` or
/// above; `0` and `true` where `limit` is 0.
fn lobe_edge(mut model: impl FnMut(f64) -> f64, level: f64, step: f64, limit: f64) -> (f64, bool) {
    let mut inside = 0.0;
    while inside < limit {
        let next = (inside + step).min(limit);
        if model(next) < level {
            let mut outside = next;
            for _ in 0..EDGE_ROUNDS {
                let middle = 0.5 * (inside + outside);
                if model(middle) < level {
                    outside = middle;
                } else {
                    inside = middle;
                }
            }
            return (outside, false);
        }
        inside = next;
    }
    (limit, true)
}

/// Pushes onto `table`, per kept pair of `band`, the phasor at the band's
/// first bin and the phasor from one bin to the next, for pair `(i, j)`'s
/// difference of advances `difference(i, j)` in frames.
fn push_phasors(
    table: &mut Vec<Complex>,
    band: &PairBand,
    difference: impl Fn(usize, usize) -> f64,
) {
    let omega = PI / band.block() as f64;
    let first = band.first_bin() as f64;
    for &(i, j) in band.pairs() {
        let d = difference(i, j);
        let start = -omega * first * d;
        let step = -omega * d;
        table.push(Complex::new(start.cos() as f32, start.sin() as f32));
        table.push(Complex::new(step.cos() as f32, step.sin() as f32));
    }
}

/// Writes `response`'s map of the sums last loaded into `map`, in `f32`,
/// from `table`, two phasors per grid point and pair as [`push_phasors`]
/// lays them; returns the map's mean.
fn fill_map(response: &PairResponse, table: &[Complex], map: &mut [f32]) -> f32 {
    let bins = response.band.bins();
    let pairs = response.weights.len();
    let scale = response.scale as f32;
    for (g, slot) in map.iter_mut().enumerate() {
        if response.used == 0 {
            *slot = 0.0;
            continue;
        }
        let mut total = 0.0f32;
        for (p, &w) in response.weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let at = 2 * (g * pairs + p);
            let (mut turn, step) = (table[at], table[at + 1]);
            let mut sum = 0.0f32;
            for u in &response.units[p * bins..(p + 1) * bins] {
                sum += u.re * turn.re - u.im * turn.im;
                turn = turn.mul(step);
            }
            total += w * sum;
        }
        *slot = total * scale;
    }
    map.iter().sum::<f32>() / map.len() as f32
}

/// The angle from `line` of a region already checked to be a cone.
fn cone_angle(region: &Region, line: [f32; 3]) -> f32 {
    match region {
        Region::Cone(cone) => on_line(cone, line),
        _ => unreachable!("every place was checked to be a cone"),
    }
}

/// A scan's grid maxima, as the peak rule reads them.
trait Maxima {
    /// The map's value at grid point `g`.
    fn value(&self, g: usize) -> f32;
    /// Moves grid point `g`'s maximum off the grid and says whether its
    /// place is allowed under the priors, every one of them already checked.
    fn admit(&mut self, g: usize, look: &[Region], discounted: &[Region]) -> bool;
    /// The distance between the places of two maxima admitted.
    fn between_maxima(&self, a: usize, b: usize) -> f32;
    /// The place of a maximum admitted.
    fn place_of_maximum(&self, g: usize) -> Region;
}

/// Takes peaks from `order`, the grid points of `scan`'s maxima, by the
/// rule of the [module documentation](self), and writes them into `out`, at
/// most `out.len()`; returns how many. The maxima are visited in falling
/// order of their values, the lower grid point first on a tie, until `out`
/// is full; each is moved off the grid as it is visited, and passed over
/// where the priors do not allow it or it is less than `apart` from one
/// already taken. A peak's height is `(v - mean) / (v_1 - mean)` with `v_1`
/// the first's value, the first's 1. Leaves the grid points taken first in
/// `order`, in the order taken.
fn take_peaks(
    scan: &mut impl Maxima,
    order: &mut [usize],
    mean: f32,
    look: &[Region],
    discounted: &[Region],
    apart: f32,
    out: &mut [Peak],
) -> usize {
    order.sort_unstable_by(|&a, &b| scan.value(b).total_cmp(&scan.value(a)).then(a.cmp(&b)));
    let mut taken = 0;
    for i in 0..order.len() {
        if taken == out.len() {
            break;
        }
        let g = order[i];
        if !scan.admit(g, look, discounted)
            || order[..taken]
                .iter()
                .any(|&h| scan.between_maxima(h, g) < apart)
        {
            continue;
        }
        order.swap(taken, i);
        let value = scan.value(g);
        let height = if taken == 0 {
            1.0
        } else {
            (value - mean) / (scan.value(order[0]) - mean)
        };
        out[taken] = Peak {
            place: scan.place_of_maximum(g),
            value,
            height,
        };
        taken += 1;
    }
    taken
}

/// Refuses the first prior of `look`, then of `discounted`, that `accepts`
/// does not accept ([`ResponseError::Prior`]).
fn refuse_priors(
    look: &[Region],
    discounted: &[Region],
    mut accepts: impl FnMut(&Region) -> bool,
) -> Result<(), ResponseError> {
    for (list, regions) in [(Priors::Look, look), (Priors::Discounted, discounted)] {
        if let Some(index) = regions.iter().position(|region| !accepts(region)) {
            return Err(ResponseError::Prior { list, index });
        }
    }
    Ok(())
}

/// Refuses the first of `places` ([`ResponseError::Peak`]), then of `own`
/// ([`ResponseError::Own`]), that `accepts` does not accept.
fn refuse_places<'a>(
    mut places: impl Iterator<Item = &'a Region>,
    own: &[Region],
    mut accepts: impl FnMut(&Region) -> bool,
) -> Result<(), ResponseError> {
    if let Some(index) = places.position(|place| !accepts(place)) {
        return Err(ResponseError::Peak { index });
    }
    if let Some(index) = own.iter().position(|region| !accepts(region)) {
        return Err(ResponseError::Own { index });
    }
    Ok(())
}

/// The index below `count` whose `distance` is least, the first on a tie;
/// `None` where `count` is 0.
fn nearest(count: usize, distance: impl Fn(usize) -> f32) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for r in 0..count {
        let d = distance(r);
        if !matches!(best, Some((_, e)) if e <= d) {
            best = Some((r, d));
        }
    }
    best.map(|(r, _)| r)
}

/// Refuses `got` values where exactly `expected` are needed.
fn counted(expected: usize, got: usize) -> Result<(), ResponseError> {
    if got == expected {
        Ok(())
    } else {
        Err(ResponseError::Count { expected, got })
    }
}

/// Refuses `got` values where at least `expected` are needed.
fn counted_at_least(expected: usize, got: usize) -> Result<(), ResponseError> {
    if got >= expected {
        Ok(())
    } else {
        Err(ResponseError::Count { expected, got })
    }
}

/// The scan of directions, on a layout whose microphones are not on one
/// line, as the [module documentation](self) states: the map of a sum over
/// a spiral of `G` directions, on the half sphere a plane's normal points
/// into or the whole sphere in a volume, its peaks refined off the grid
/// under priors, and each peak's scatter from the own places of the groups
/// summed.
///
/// **Clocks.** As [`PairResponse`]'s: no frame, index or span passes.
#[derive(Clone, Debug)]
pub struct DirectionScan {
    response: PairResponse,
    /// The plane's unit normal, where the microphones lie in one.
    normal: Option<[f64; 3]>,
    /// The grid's directions, unit vectors.
    directions: Vec<[f64; 3]>,
    /// The grid's mean spacing, `delta`, in radians.
    spacing: f64,
    /// Each microphone's place from the layout's centre, in frames.
    offsets: Vec<[f64; 3]>,
    /// Per grid point, the grid points within `1.5 delta` of it, at
    /// `neighbours[starts[g]..starts[g + 1]]`.
    neighbours: Vec<usize>,
    starts: Vec<usize>,
    /// Per grid point and pair, two phasors, as [`push_phasors`] lays them.
    table: Vec<Complex>,
    map: Vec<f32>,
    mean: f32,
    /// Working space: each local maximum's refined direction, by grid
    /// point, written as [`take_peaks`] visits it.
    refined: Vec<[f64; 3]>,
    /// Working space: the local maxima, then as [`take_peaks`] leaves them.
    order: Vec<usize>,
}

impl Maxima for DirectionScan {
    fn value(&self, g: usize) -> f32 {
        self.map[g]
    }

    fn admit(&mut self, g: usize, look: &[Region], discounted: &[Region]) -> bool {
        let u = self.refine(g);
        self.refined[g] = u;
        self.allowed(u, look, discounted)
    }

    fn between_maxima(&self, a: usize, b: usize) -> f32 {
        between(self.refined[a], self.refined[b]) as f32
    }

    fn place_of_maximum(&self, g: usize) -> Region {
        self.place(self.refined[g].map(|c| c as f32), 0.0)
            .expect("a unit direction")
    }
}

impl DirectionScan {
    /// The scan of `points` directions on `layout`, whose microphones are
    /// not on one line, as [`PairResponse::new`] makes its response.
    /// Refuses what [`PairResponse::new`] refuses, then `points` not within
    /// `16..=16384` ([`ResponseError::Points`]), then a layout whose
    /// microphones are on one line ([`ResponseError::OnALine`]): every
    /// direction on a cone about the line reads alike there, and no maximum
    /// stands alone. Makes the grid, its neighbours and the table, `G^2`
    /// angles and `G Q` sine and cosine pairs.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        band: &PairBand,
        weights: &[f32],
        points: usize,
    ) -> Result<DirectionScan, ResponseError> {
        let response = PairResponse::new(layout, calibration, band, weights)?;
        if !(MIN_DIRECTION_POINTS..=MAX_DIRECTION_POINTS).contains(&points) {
            return Err(ResponseError::Points { points });
        }
        if layout.line().is_some() {
            return Err(ResponseError::OnALine);
        }
        let normal = layout.plane().map(widen);
        let (e1, e2, e3) = match normal {
            Some(n) => {
                let positions = layout.positions();
                let along = sub(widen(positions[1]), widen(positions[0]));
                let e1 = unit(sub(along, n.map(|c| c * dot(along, n))));
                (e1, cross(n, e1), n)
            }
            None => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        };
        let (cover, solid) = match normal {
            Some(_) => (2.0 * points as f64, 2.0 * PI),
            None => (points as f64, 4.0 * PI),
        };
        let golden = PI * (3.0 - 5.0f64.sqrt());
        let directions: Vec<[f64; 3]> = (0..points)
            .map(|g| {
                let z = 1.0 - (2 * g + 1) as f64 / cover;
                let r = (1.0 - z * z).sqrt();
                let (s, c) = (g as f64 * golden).sin_cos();
                [0, 1, 2].map(|k| r * (c * e1[k] + s * e2[k]) + z * e3[k])
            })
            .collect();
        let spacing = (solid / points as f64).sqrt();
        let near = (1.5 * spacing).cos();
        let mut neighbours = Vec::new();
        let mut starts = Vec::with_capacity(points + 1);
        for (g, &u) in directions.iter().enumerate() {
            starts.push(neighbours.len());
            neighbours.extend(
                directions
                    .iter()
                    .enumerate()
                    .filter(|&(h, &w)| h != g && dot(u, w) >= near)
                    .map(|(h, _)| h),
            );
        }
        starts.push(neighbours.len());
        let scale = f64::from(layout.frames_per_metre());
        let offsets: Vec<[f64; 3]> = layout
            .positions()
            .iter()
            .map(|&x| sub(widen(x), widen(layout.centre())).map(|c| c * scale))
            .collect();
        let mut table = Vec::with_capacity(2 * points * band.pairs().len());
        for &u in &directions {
            push_phasors(&mut table, band, |i, j| {
                dot(offsets[i], u) - dot(offsets[j], u)
            });
        }
        Ok(DirectionScan {
            response,
            normal,
            directions,
            spacing,
            offsets,
            neighbours,
            starts,
            table,
            map: vec![0.0; points],
            mean: 0.0,
            refined: vec![[0.0; 3]; points],
            order: Vec::with_capacity(points),
        })
    }

    /// Loads `sums` and writes the map, in `f32`; returns `K_s`. Refuses sums
    /// of another band ([`ResponseError::OtherBand`]), changing nothing.
    pub fn scan(&mut self, sums: &PairSums) -> Result<usize, ResponseError> {
        let used = self.response.load(sums)?;
        self.mean = fill_map(&self.response, &self.table, &mut self.map);
        Ok(used)
    }

    /// The map of the last scan, `v[g]` per grid point; zeros before any.
    pub fn map(&self) -> &[f32] {
        &self.map
    }

    /// The mean of the map of the last scan, `v̄`.
    pub fn mean(&self) -> f32 {
        self.mean
    }

    /// The count of grid points, `G`.
    pub fn points(&self) -> usize {
        self.map.len()
    }

    /// The grid's mean spacing, `delta = sqrt(Omega / G)`, in radians.
    pub fn spacing(&self) -> f32 {
        self.spacing as f32
    }

    /// Grid point `g`'s direction, a unit vector from the layout's centre.
    ///
    /// # Panics
    ///
    /// Where `g` is not below [`DirectionScan::points`].
    pub fn direction(&self, g: usize) -> [f32; 3] {
        assert!(g < self.points(), "grid point {g} of {}", self.points());
        self.directions[g].map(|c| c as f32)
    }

    /// The unit normal of the plane the microphones lie in, or `None` in a
    /// volume.
    pub fn normal(&self) -> Option<[f32; 3]> {
        self.normal.map(|n| n.map(|c| c as f32))
    }

    /// Writes into `out` the peaks of the last scan, at most `out.len()`,
    /// under the priors `look` and `discounted`, each later peak at least
    /// `apart` radians from every earlier one, by the rule of the
    /// [module documentation](self); returns how many. With `K_s = 0` there
    /// are none. Each peak is refined off the grid, reading the response at
    /// up to 65 directions.
    ///
    /// Refuses, writing nothing, `apart` not finite and at least 0
    /// ([`ResponseError::Apart`]) and a prior that is neither a [`Cone`]
    /// with its apex among the microphones nor, on a plane, a [`Mirrored`]
    /// of one in the layout's plane ([`ResponseError::Prior`], naming its
    /// list and index, the regions to look in first).
    pub fn peaks(
        &mut self,
        look: &[Region],
        discounted: &[Region],
        apart: f32,
        out: &mut [Peak],
    ) -> Result<usize, ResponseError> {
        if !(apart.is_finite() && apart >= 0.0) {
            return Err(ResponseError::Apart);
        }
        self.check_priors(look, discounted)?;
        if self.response.used == 0 {
            return Ok(0);
        }
        self.order.clear();
        for g in 0..self.points() {
            let v = self.map[g];
            let neighbours = &self.neighbours[self.starts[g]..self.starts[g + 1]];
            let stands = v > self.mean
                && neighbours
                    .iter()
                    .all(|&h| v > self.map[h] || (v == self.map[h] && g < h));
            if stands {
                self.order.push(g);
            }
        }
        let mut order = std::mem::take(&mut self.order);
        let mean = self.mean;
        let taken = take_peaks(self, &mut order, mean, look, discounted, apart, out);
        self.order = order;
        Ok(taken)
    }

    /// Grid point `g`'s maximum moved off the grid: sixteen rounds of
    /// reading the response a step either way along two directions across
    /// the one held, moving to the highest where it is above, and halving
    /// the step where none is; on a plane, folded into the half sphere.
    fn refine(&mut self, g: usize) -> [f64; 3] {
        let mut u = self.directions[g];
        let mut here = self.response_toward(u);
        let mut step = 0.5 * self.spacing;
        for _ in 0..REFINE_ROUNDS {
            let (t1, t2) = across(u, self.normal);
            let (s, c) = step.sin_cos();
            let mut best = None;
            for t in [t1, t2.map(|x| -x), t1.map(|x| -x), t2] {
                let w = unit([0, 1, 2].map(|k| c * u[k] + s * t[k]));
                let v = self.response_toward(w);
                if v > best.map_or(here, |(_, b)| b) {
                    best = Some((w, v));
                }
            }
            match best {
                // Folded at each move: the map reads a direction and its
                // mirror image alike, and a step left across the plane
                // would bounce between the two sides without closing in.
                Some((w, v)) => (u, here) = (self.folded(w), v),
                None => step *= 0.5,
            }
        }
        u
    }

    /// The response toward the unit vector `u` from the layout's centre.
    fn response_toward(&mut self, u: [f64; 3]) -> f32 {
        let region: Region =
            Cone::new(self.response.layout.centre(), u.map(|c| c as f32), 0.0, 0.0)
                .expect("a unit direction")
                .into();
        self.response
            .at(&region)
            .expect("a direction from the centre is one place on any layout")
    }

    /// `u`, or on a plane its mirror image where it points out of the half
    /// sphere the normal points into.
    fn folded(&self, u: [f64; 3]) -> [f64; 3] {
        match self.normal {
            Some(n) if dot(u, n) < 0.0 => mirror(u, n),
            _ => u,
        }
    }

    /// Whether a place in direction `u`, folded, is allowed under the
    /// priors, every one of them already checked.
    fn allowed(&self, u: [f64; 3], look: &[Region], discounted: &[Region]) -> bool {
        let covers = |region: &Region| {
            let side = match region {
                Region::Cone(cone) => Side::Cone(*cone),
                Region::AngleBox(b) => Side::AngleBox(*b),
                Region::Mirrored(m) => m.side(),
                _ => unreachable!("every prior was checked"),
            };
            let within = |w: [f64; 3]| match side {
                Side::Cone(cone) => cone.holds(w),
                Side::AngleBox(b) => b.holds(w),
                Side::Ball(_) => unreachable!("every prior was checked"),
            };
            within(u) || self.normal.is_some_and(|n| within(mirror(u, n)))
        };
        !discounted.iter().any(covers) && (look.is_empty() || look.iter().any(covers))
    }

    /// Refuses the priors `look` and `discounted` as
    /// [`DirectionScan::peaks`], [`DirectionScan::scatters`] and
    /// [`DirectionScan::belonging`] refuse them: a prior that is neither a
    /// cone or an angle box with its apex among the microphones nor a
    /// mirrored one of those in the layout's plane ([`ResponseError::Prior`],
    /// naming its list and index). Changes nothing a later call reads.
    pub fn check_priors(
        &mut self,
        look: &[Region],
        discounted: &[Region],
    ) -> Result<(), ResponseError> {
        refuse_priors(look, discounted, |region| self.accepts_prior(region))
    }

    /// Whether `region` is a cone or an angle box with its apex among the
    /// microphones or a mirrored one of those in the layout's plane, read at
    /// angle 0 by [`Layout::arrivals`].
    fn accepts_prior(&mut self, region: &Region) -> bool {
        let probe: Option<Region> = bearing(region).and_then(|(apex, axis, _)| {
            let direction = Cone::new(apex, axis, 0.0, 0.0);
            match region {
                Region::Mirrored(m) => direction
                    .and_then(|c| Mirrored::new(c.into(), m.through(), m.normal()))
                    .ok()
                    .map(Region::from),
                _ => direction.ok().map(Region::from),
            }
        });
        probe.is_some_and(|probe| {
            self.response
                .layout
                .arrivals(&probe, &mut self.response.arrivals)
                .is_ok()
        })
    }

    /// The direction of `region`, folded, where it is a place this scan
    /// reports: a [`Cone`] at angle 0 or an [`AngleBox`] with its apex among
    /// the microphones or, on a plane, a [`Mirrored`] of one in the layout's
    /// plane. An angle box is read as the cone at angle 0 about its axis.
    fn read(&mut self, region: &Region) -> Option<[f64; 3]> {
        let (_, axis, angle) = bearing(region)?;
        if angle != 0.0 || !self.accepts_prior(region) {
            return None;
        }
        Some(self.folded(widen(axis)))
    }

    /// The direction of `region`, a place this scan reports: a [`Cone`] at
    /// angle 0 or an [`AngleBox`] with its apex among the microphones or,
    /// on a plane, a [`Mirrored`] of one in the layout's plane; on a plane,
    /// folded into the half sphere the normal points into. Refuses any other
    /// region ([`ResponseError::Place`]).
    pub fn direction_of(&mut self, region: &Region) -> Result<[f32; 3], ResponseError> {
        self.read(region)
            .map(|u| u.map(|c| c as f32))
            .ok_or(ResponseError::Place)
    }

    /// The place in `direction`, any vector that is not zero, at
    /// `half_width` radians: in a volume the cone at angle 0 about it from
    /// the layout's centre; on a plane that cone and its mirror image
    /// through the centre. Refuses what [`Cone::new`] refuses.
    pub fn place(&self, direction: [f32; 3], half_width: f32) -> Result<Region, RegionError> {
        let centre = self.response.layout.centre();
        let cone = Cone::new(centre, direction, 0.0, half_width)?;
        match self.normal() {
            Some(n) => Mirrored::new(cone.into(), centre, n).map(Region::from),
            None => Ok(cone.into()),
        }
    }

    /// `peak`'s place with `extents`, from the layout's centre about the
    /// peak's direction `u`. On a plane: the [`AngleBox`] with `up` the
    /// first of the pair [`DirectionScan::resolutions`] searched along, toward
    /// the plane's normal across `u`, and its mirror image through the
    /// centre. In a volume: the cone at angle 0 with those sides. Refuses a
    /// place this scan does not report ([`ResponseError::Place`]), extents
    /// of the other shape, [`Extents::Sides`] on a plane or
    /// [`Extents::Rectangle`] in a volume
    /// (`ResponseError::Region(RegionError::ExtentsOfAnotherShape)`), and
    /// what [`AngleBox::new`] or [`Cone::sided`] refuses
    /// ([`ResponseError::Region`]).
    pub fn sighted(&mut self, peak: &Peak, extents: Extents) -> Result<Region, ResponseError> {
        let u = self.direction_of(&peak.place)?;
        let centre = self.response.layout.centre();
        let region = match (self.normal, extents) {
            (
                Some(n),
                Extents::Rectangle {
                    ahead,
                    behind,
                    to_side,
                    from_side,
                },
            ) => {
                let (up, _) = across(widen(u), Some(n));
                AngleBox::new(centre, u, narrow(up), ahead, behind, to_side, from_side)
                    .and_then(|b| Mirrored::new(b.into(), centre, narrow(n)))
                    .map(Region::from)
            }
            (
                None,
                Extents::Sides {
                    toward_axis,
                    from_axis,
                },
            ) => Cone::sided(centre, u, 0.0, toward_axis, from_axis).map(Region::from),
            _ => Err(RegionError::ExtentsOfAnotherShape),
        };
        region.map_err(ResponseError::Region)
    }

    /// Refuses a prior the scan cannot place, then a place and then an own
    /// place that is not one this scan reports.
    fn check_places<'a>(
        &mut self,
        places: impl Iterator<Item = &'a Region>,
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
    ) -> Result<(), ResponseError> {
        self.check_priors(look, discounted)?;
        refuse_places(places, own, |region| self.read(region).is_some())
    }

    /// Writes into `out`, for each of the groups' own places `own`, the
    /// index in `places` of the place it belongs to, by the rule of
    /// [`LineScan::belonging`] with the angle between two directions. Every
    /// own place and place is read by [`DirectionScan::direction_of`].
    /// Refuses as [`LineScan::belonging`] does, a place or an own place
    /// being one this scan does not report.
    pub fn belonging(
        &mut self,
        places: &[Region],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        out: &mut [Option<usize>],
    ) -> Result<(), ResponseError> {
        counted(own.len(), out.len())?;
        self.check_places(places.iter(), own, look, discounted)?;
        for (slot, region) in out.iter_mut().zip(own) {
            let u = self.direction_unchecked(region);
            *slot = self.belongs_to(u, places.len(), |r| &places[r], look, discounted);
        }
        Ok(())
    }

    /// Which of `count` places, `place(r)` each, regions already checked,
    /// the own place in direction `u` belongs to under the priors.
    fn belongs_to<'a>(
        &self,
        u: [f64; 3],
        count: usize,
        place: impl Fn(usize) -> &'a Region,
        look: &[Region],
        discounted: &[Region],
    ) -> Option<usize> {
        if !self.allowed(u, look, discounted) {
            return None;
        }
        nearest(count, |r| {
            between(self.direction_unchecked(place(r)), u) as f32
        })
    }

    /// The folded direction of a region already checked to be a place this
    /// scan reports.
    fn direction_unchecked(&self, region: &Region) -> [f64; 3] {
        let (_, axis, _) = bearing(region).expect("every place was checked");
        self.folded(widen(axis))
    }

    /// Writes into `out` each of `peaks`' [`Scatter`] from the groups' own
    /// places `own`, by the rule of [`LineScan::scatters`] with directions:
    /// `looks`, how many own places belong to the peak, and `spread`, the
    /// larger of the [`direction_dispersion`] of those places and the angle
    /// from the peak to their middle, held at most `pi`; `pi` where fewer
    /// than two belong to it. `work` holds at least `own.len()` values and
    /// is overwritten. Refuses as [`LineScan::scatters`] does, a peak's or
    /// an own place being one this scan does not report. Costs `r^2`
    /// arccosines per peak for `r` own places.
    pub fn scatters(
        &mut self,
        peaks: &[Peak],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        work: &mut [f32],
        out: &mut [Scatter],
    ) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        counted_at_least(own.len(), work.len())?;
        self.check_places(peaks.iter().map(|p| &p.place), own, look, discounted)?;
        for (q, scatter) in out.iter_mut().enumerate() {
            for (slot, region) in work.iter_mut().zip(own) {
                let u = self.direction_unchecked(region);
                let belongs =
                    self.belongs_to(u, peaks.len(), |r| &peaks[r].place, look, discounted);
                *slot = if belongs == Some(q) {
                    0.0
                } else {
                    f32::INFINITY
                };
            }
            let direction = |i: usize| self.direction_unchecked(&own[i]);
            *scatter = match spread(direction, &mut work[..own.len()]) {
                Some((half, middle, count)) if count >= 2 => {
                    let peak = self.direction_unchecked(&peaks[q].place);
                    let pull = between(peak, middle) as f32;
                    Scatter {
                        spread: half.max(pull).min(std::f32::consts::PI),
                        looks: looks(count),
                    }
                }
                found => Scatter {
                    spread: std::f32::consts::PI,
                    looks: found.map_or(0, |(_, _, count)| looks(count)),
                },
            };
        }
        Ok(())
    }

    /// The model `m` of the sums last scanned at a change of bearing
    /// `moved = u' - u` in the layout's frame, as the
    /// [module documentation](self) states: the map one plane wave filling
    /// exactly the bins those sums hold would make, read at `u'` where its
    /// source is at `u`. On a plane only the part of `moved` in the plane is
    /// read, every pair's baseline lying in it. `model([0.0; 3])` is `m(0)`;
    /// 0 where `K_s = 0`.
    ///
    /// **Clocks.** No frame, index or span passes.
    pub fn model(&self, moved: [f64; 3]) -> f64 {
        self.response
            .model(|i, j| dot(sub(self.offsets[i], self.offsets[j]), moved))
    }

    /// Writes into `out` each of `peaks`' [`Resolution`] for the sums last
    /// scanned, by the directions' rules of the
    /// [module documentation](self). The lobe: its extent along four great
    /// circles from the peak's direction, `±t_1` and `±t_2` as the peak's
    /// refinement takes them. On a plane an [`Extents::Rectangle`], each
    /// extent its own ray's: `ahead` along `+t_1`, `behind` along `-t_1`,
    /// `to_side` along `+t_2` and `from_side` along `-t_2`; the whole sphere
    /// where `to_side` or `from_side` is above `pi / 2`. In a volume
    /// [`Extents::Sides`], both the largest of the four. The whole sphere on
    /// a plane and both sides `pi` in a volume where `K_s = 0`. The merge
    /// reach: on a plane the [`Extents::Rectangle`] about the same axes that
    /// holds the widest pair across, along the plane's line through the
    /// peak's projection, and the widest pair along, along `t_2`, each
    /// searched in the projection onto the plane and held within its disc;
    /// `None` in a volume. Reads no prior. Refuses as
    /// [`LineScan::resolutions`] does, a peak's place being one this scan
    /// does not report.
    pub fn resolutions(
        &mut self,
        peaks: &[Peak],
        out: &mut [Resolution],
    ) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        refuse_places(peaks.iter().map(|p| &p.place), &[], |region| {
            self.read(region).is_some()
        })?;
        let half = 0.5 * self.model([0.0; 3]);
        for (resolution, peak) in out.iter_mut().zip(peaks) {
            let u = self.direction_unchecked(&peak.place);
            let lobe = if self.response.used == 0 {
                whole_direction(self.normal)
            } else {
                self.lobe_toward(u, half)
            };
            *resolution = Resolution {
                lobe,
                merge: self.normal.map(|n| self.merge_toward(u, n)),
            };
        }
        Ok(())
    }

    /// The merge reach of a peak in direction `u`, folded, on the plane of
    /// unit normal `n`: the angle box about `u` with `up = t_1` that holds
    /// the four bearings of the widest pairs across and along. Each extent
    /// on which a bearing in the plane lies reaches [`PLANE_MARGIN`] past
    /// it.
    fn merge_toward(&self, u: [f64; 3], n: [f64; 3]) -> Extents {
        let (_, t2) = across(u, Some(n));
        let r = cross(n, t2);
        let reach = |axis: [f64; 3]| {
            self.response.merge_reach(
                |i, j| dot(sub(self.offsets[i], self.offsets[j]), axis),
                self.spacing,
            )
        };
        let rise = dot(n, u).clamp(0.0, 1.0);
        let epsilon = rise.asin();
        let c = (1.0 - rise * rise).max(0.0).sqrt();
        let (x1, x2) = (reach(r), reach(t2));
        // A clipped pair has a member in the plane: across at `ĉ + x_1' = 1`
        // on `behind`, along at both corners of `behind` and the sides.
        let (across_clipped, along_clipped) = (x1 >= 1.0 - c, x2 >= rise);
        let x1 = x1.min(1.0 - c).max(0.0);
        let x2 = x2.min(rise).max(0.0);
        let z = (rise * rise - x2 * x2).max(0.0).sqrt();
        let drop = (c * (rise - z)).atan2(c * c + z * rise);
        let ahead = if rise == 0.0 {
            // The peak, the across pair's member on `ahead`, is in the plane.
            PLANE_MARGIN
        } else {
            ((c - x1).max(-1.0).acos() - epsilon).clamp(0.0, PI)
        };
        let behind = if across_clipped || along_clipped {
            epsilon + PLANE_MARGIN
        } else {
            (epsilon - (c + x1).min(1.0).acos())
                .max(drop)
                .clamp(0.0, PI)
        };
        let side = x2.min(1.0).asin() + if along_clipped { PLANE_MARGIN } else { 0.0 };
        let side = side.min(std::f64::consts::FRAC_PI_2) as f32;
        Extents::Rectangle {
            ahead: ahead as f32,
            behind: behind as f32,
            to_side: side,
            from_side: side,
        }
    }

    /// The lobe of a peak in direction `u`, folded, cut at the model's
    /// value `level`, by [`ray_extents`].
    fn lobe_toward(&self, u: [f64; 3], level: f64) -> Extents {
        ray_extents(u, self.normal, self.spacing, level, |w| {
            let moved = [0, 1, 2].map(|k| w[k] - u[k]);
            self.response
                .model(|i, j| dot(sub(self.offsets[i], self.offsets[j]), moved))
        })
    }

    /// Writes into `out` the extents of each of `peaks` as the response to
    /// the sums last scanned shows it, cut at half the peak's `value`, by
    /// the directions' rule of the [module documentation](self) ("A peak as
    /// observed"): the search [`DirectionScan::resolutions`] makes of the
    /// lobe, along the same four rays with the same step, bisections,
    /// limits and margin, of the response toward each direction in place of
    /// the model. On a plane an [`Extents::Rectangle`], the whole sphere
    /// where `to_side` or `from_side` is above `pi / 2`; in a volume
    /// [`Extents::Sides`], both the largest of the four. Where the peak's
    /// value is not above 0, the whole sphere on a plane and both sides `pi`
    /// in a volume. Reads no prior and no model.
    ///
    /// Refuses as [`LineScan::observed`] does, a peak's place being one
    /// this scan does not report.
    pub fn observed(&mut self, peaks: &[Peak], out: &mut [Extents]) -> Result<(), ResponseError> {
        counted(peaks.len(), out.len())?;
        refuse_places(peaks.iter().map(|p| &p.place), &[], |region| {
            self.read(region).is_some()
        })?;
        let (normal, spacing) = (self.normal, self.spacing);
        for (extents, peak) in out.iter_mut().zip(peaks) {
            let u = self.direction_unchecked(&peak.place);
            *extents = if peak.value.is_nan() || peak.value <= 0.0 {
                whole_direction(normal)
            } else {
                let half = 0.5 * f64::from(peak.value);
                ray_extents(u, normal, spacing, half, |w| {
                    f64::from(self.response_toward(w))
                })
            };
        }
        Ok(())
    }

    /// The response the scan reads its map from.
    pub fn response(&self) -> &PairResponse {
        &self.response
    }

    /// The response, to read [`PairResponse::at`] for the sums last scanned.
    pub fn response_mut(&mut self) -> &mut PairResponse {
        &mut self.response
    }

    /// The calibration held.
    pub fn calibration(&self) -> &Calibration {
        self.response.calibration()
    }

    /// Replaces the calibration, as [`PairResponse::set_calibration`] does;
    /// it is read at the next [`DirectionScan::scan`].
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), ResponseError> {
        self.response.set_calibration(calibration)
    }
}

/// An orthonormal pair across the unit vector `u`: where `normal` is given
/// and `u` is off it, the first toward the normal and the second along the
/// plane, so that a step along either changes elevation or azimuth alone;
/// otherwise across the axis `u` is least along.
fn across(u: [f64; 3], normal: Option<[f64; 3]>) -> ([f64; 3], [f64; 3]) {
    let toward = |e: [f64; 3]| sub(e, u.map(|c| c * dot(e, u)));
    let rise = normal.map(toward).filter(|t| norm(*t) > 1e-6);
    let t1 = match rise {
        Some(t) => unit(t),
        None => crate::vec3::across(u),
    };
    (t1, cross(u, t1))
}

/// The extents about the unit direction `u`, folded, of where `value`, read
/// at a unit direction, stays at `level` or above, searched by [`lobe_edge`]
/// in steps of `spacing` along the four great circles
/// `cos a · u + sin a · t`, `t` each of `±t_1` and `±t_2` of [`across`]. On
/// the plane of unit normal `normal`: an [`Extents::Rectangle`], `ahead`
/// along `+t_1` to `pi` less the angle of `u` out of the plane, `behind`
/// along `-t_1` to the plane and [`PLANE_MARGIN`] past it where it reaches
/// it, `to_side` along `+t_2` and `from_side` along `-t_2` to `pi`; the
/// whole sphere where either side is above `pi / 2`. In a volume
/// [`Extents::Sides`], both the largest of the four, each searched to `pi`.
fn ray_extents(
    u: [f64; 3],
    normal: Option<[f64; 3]>,
    spacing: f64,
    level: f64,
    mut value: impl FnMut([f64; 3]) -> f64,
) -> Extents {
    let (t1, t2) = across(u, normal);
    let mut ray = |t: [f64; 3], limit: f64| {
        lobe_edge(
            |a| {
                let (s, c) = a.sin_cos();
                value([0, 1, 2].map(|k| c * u[k] + s * t[k]))
            },
            level,
            spacing,
            limit,
        )
    };
    let back = |t: [f64; 3]| t.map(|c| -c);
    let (right, left) = (ray(t2, PI).0, ray(back(t2), PI).0);
    match normal {
        Some(n) => {
            let rise = dot(n, u).clamp(0.0, 1.0).asin();
            let (down, reaches) = ray(back(t1), rise);
            let down = if reaches { rise + PLANE_MARGIN } else { down };
            let (up, _) = ray(t1, PI - rise);
            if right.max(left) > std::f64::consts::FRAC_PI_2 {
                return WHOLE_SPHERE;
            }
            Extents::Rectangle {
                ahead: up as f32,
                behind: down as f32,
                to_side: right as f32,
                from_side: left as f32,
            }
        }
        None => {
            // TODO(volume-sighting-one-extent-for-four-rays): state the
            // extents about their own axes at the peak, in place of the
            // largest of four rays about axes the frame picks, and a merge
            // reach about those axes.
            let w = right.max(left).max(ray(back(t1), PI).0).max(ray(t1, PI).0) as f32;
            Extents::Sides {
                toward_axis: w,
                from_axis: w,
            }
        }
    }
}

/// The one of the two scans a layout calls for: a [`LineScan`] where the
/// microphones lie on one line ([`Layout::line`]) and a [`DirectionScan`]
/// otherwise. Each call is handed on to the one held.
///
/// **Clocks.** As [`PairResponse`]'s: no frame, index or span passes.
#[derive(Clone, Debug)]
pub struct Scan {
    held: Held,
}

#[derive(Clone, Debug)]
enum Held {
    Line(LineScan),
    Directions(DirectionScan),
}

macro_rules! hand_on {
    ($self:ident, $scan:ident => $call:expr) => {
        match &$self.held {
            Held::Line($scan) => $call,
            Held::Directions($scan) => $call,
        }
    };
    (mut $self:ident, $scan:ident => $call:expr) => {
        match &mut $self.held {
            Held::Line($scan) => $call,
            Held::Directions($scan) => $call,
        }
    };
}

impl Scan {
    /// A [`LineScan`] of `points` angles where `layout`'s microphones lie on
    /// one line, and a [`DirectionScan`] of `points` directions otherwise,
    /// each as its `new` makes it. Refuses what that one refuses.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        band: &PairBand,
        weights: &[f32],
        points: usize,
    ) -> Result<Scan, ResponseError> {
        let held = if layout.line().is_some() {
            Held::Line(LineScan::new(layout, calibration, band, weights, points)?)
        } else {
            Held::Directions(DirectionScan::new(
                layout,
                calibration,
                band,
                weights,
                points,
            )?)
        };
        Ok(Scan { held })
    }

    /// The line's scan, where the layout is a line.
    pub fn line(&self) -> Option<&LineScan> {
        match &self.held {
            Held::Line(scan) => Some(scan),
            Held::Directions(_) => None,
        }
    }

    /// The directions' scan, where the layout is not a line.
    pub fn directions(&self) -> Option<&DirectionScan> {
        match &self.held {
            Held::Directions(scan) => Some(scan),
            Held::Line(_) => None,
        }
    }

    /// As [`LineScan::scan`] and [`DirectionScan::scan`].
    pub fn scan(&mut self, sums: &PairSums) -> Result<usize, ResponseError> {
        hand_on!(mut self, scan => scan.scan(sums))
    }

    /// The map of the last scan.
    pub fn map(&self) -> &[f32] {
        hand_on!(self, scan => scan.map())
    }

    /// The count of grid points.
    pub fn points(&self) -> usize {
        hand_on!(self, scan => scan.points())
    }

    /// The mean of the map of the last scan.
    pub fn mean(&self) -> f32 {
        hand_on!(self, scan => scan.mean())
    }

    /// As [`LineScan::check_priors`] and [`DirectionScan::check_priors`].
    pub fn check_priors(
        &mut self,
        look: &[Region],
        discounted: &[Region],
    ) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.check_priors(look, discounted))
    }

    /// As [`LineScan::peaks`] and [`DirectionScan::peaks`].
    pub fn peaks(
        &mut self,
        look: &[Region],
        discounted: &[Region],
        apart: f32,
        out: &mut [Peak],
    ) -> Result<usize, ResponseError> {
        hand_on!(mut self, scan => scan.peaks(look, discounted, apart, out))
    }

    /// As [`LineScan::scatters`] and [`DirectionScan::scatters`].
    pub fn scatters(
        &mut self,
        peaks: &[Peak],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        work: &mut [f32],
        out: &mut [Scatter],
    ) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.scatters(peaks, own, look, discounted, work, out))
    }

    /// As [`LineScan::belonging`] and [`DirectionScan::belonging`].
    pub fn belonging(
        &mut self,
        places: &[Region],
        own: &[Region],
        look: &[Region],
        discounted: &[Region],
        out: &mut [Option<usize>],
    ) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.belonging(places, own, look, discounted, out))
    }

    /// As [`LineScan::resolutions`] and [`DirectionScan::resolutions`].
    pub fn resolutions(
        &mut self,
        peaks: &[Peak],
        out: &mut [Resolution],
    ) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.resolutions(peaks, out))
    }

    /// As [`LineScan::observed`] and [`DirectionScan::observed`].
    pub fn observed(&mut self, peaks: &[Peak], out: &mut [Extents]) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.observed(peaks, out))
    }

    /// As [`LineScan::sighted`] and [`DirectionScan::sighted`]: `peak`'s
    /// place with `extents`.
    pub fn sighted(&mut self, peak: &Peak, extents: Extents) -> Result<Region, ResponseError> {
        hand_on!(mut self, scan => scan.sighted(peak, extents))
    }

    /// The response the scan reads its map from.
    pub fn response(&self) -> &PairResponse {
        hand_on!(self, scan => scan.response())
    }

    /// The response, to read [`PairResponse::at`] for the sums last scanned.
    pub fn response_mut(&mut self) -> &mut PairResponse {
        hand_on!(mut self, scan => scan.response_mut())
    }

    /// The calibration held.
    pub fn calibration(&self) -> &Calibration {
        hand_on!(self, scan => scan.calibration())
    }

    /// Replaces the calibration, read at the next [`Scan::scan`].
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), ResponseError> {
        hand_on!(mut self, scan => scan.set_calibration(calibration))
    }

    /// Whether `region` is a place this scan reports, as
    /// [`Scan::scatters`] and [`Scan::belonging`] take an own place. Changes
    /// nothing a later call reads.
    pub(crate) fn reports(&mut self, region: &Region) -> bool {
        match &mut self.held {
            Held::Line(scan) => scan.placed(region).is_some(),
            Held::Directions(scan) => scan.read(region).is_some(),
        }
    }
}

/// The angle from `line`, a unit vector, of `cone`'s centre:
/// `acos(cos(angle) (axis · line))`.
fn on_line(cone: &Cone, line: [f32; 3]) -> f32 {
    let along = dot(widen(cone.axis()), widen(line));
    (f64::from(cone.angle()).cos() * along)
        .clamp(-1.0, 1.0)
        .acos() as f32
}

/// The least and the greatest angle from `line`, a unit vector, of the
/// bearings `cone`'s set holds, in radians. The set holds the bearings at
/// every `α` from the axis from `max(0, angle - toward_axis)` to
/// `min(pi, angle + from_axis)`, and with `φ` the axis's angle from `line`
/// a bearing at `α` from the axis lies from `|φ - α|` to
/// `min(φ + α, 2 pi - φ - α)` from `line`. A cone about the line with its
/// axis along `line` spans from its angle less `toward_axis` to its angle
/// plus `from_axis`, one with its axis the other way the same with its two
/// sides changed over, and a direction, a cone at angle 0 or `pi` about any
/// axis, its side that does not run past the axis either way. `φ` is
/// `atan2(|axis × line|, axis · line)`, which keeps an axis along `line` or
/// against it, to `f32` rounding, within that rounding of 0 or `pi`.
fn span_on_line(cone: &Cone, line: [f32; 3]) -> (f64, f64) {
    let (axis, line) = (widen(cone.axis()), widen(line));
    let phi = norm(cross(axis, line)).atan2(dot(axis, line));
    let angle = f64::from(cone.angle());
    let near = (angle - f64::from(cone.toward_axis())).max(0.0);
    let far = (angle + f64::from(cone.from_axis())).min(PI);
    let least = if phi < near {
        near - phi
    } else if phi > far {
        phi - far
    } else {
        0.0
    };
    let peak = PI - phi;
    let greatest = if peak < near {
        2.0 * PI - phi - near
    } else if peak > far {
        phi + far
    } else {
        PI
    };
    (least, greatest)
}

/// Whether a place at `angle` from `line` is allowed under the priors,
/// every one of them a cone already checked. A cone prior covers the angles
/// from `line` its set holds, from the least to the greatest of
/// [`span_on_line`].
fn allowed(line: [f32; 3], angle: f32, look: &[Region], discounted: &[Region]) -> bool {
    let angle = f64::from(angle);
    let covers = |region: &Region| match region {
        Region::Cone(cone) => {
            let (least, greatest) = span_on_line(cone, line);
            least <= angle && angle <= greatest
        }
        _ => false,
    };
    !discounted.iter().any(covers) && (look.is_empty() || look.iter().any(covers))
}

/// The median of `sorted`, ascending and not empty; of an even count the
/// mean of its two middle values.
fn median(sorted: &[f32]) -> f32 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// The half width of angles `a_1..a_r` in radians, as a spread:
/// `min(1.4826 · median_i |a_i - median(a)|, pi)`, the median of an even
/// count the mean of its two middle values. `pi` for no angle. Sorts the
/// slice and leaves the absolute deviations in it. Allocates nothing.
pub fn dispersion(angles: &mut [f32]) -> f32 {
    if angles.is_empty() {
        return std::f32::consts::PI;
    }
    angles.sort_unstable_by(f32::total_cmp);
    let middle = median(angles);
    for a in angles.iter_mut() {
        *a = (*a - middle).abs();
    }
    angles.sort_unstable_by(f32::total_cmp);
    (MAD_TO_SIGMA * median(angles)).min(std::f32::consts::PI)
}

/// The half width of directions `d_1..d_r`, unit vectors, in radians, as a
/// spread: `min(1.4826 · median_i angle(d_i, d_middle), pi)`, the middle
/// being the `d_j` with the least sum of angles to the others, the lowest
/// `j` on a tie. The angle between two directions is `acos(a · b)`, in
/// `f64`; directions folded onto one side of a plane read the lesser of the
/// angles to each other and to each other's mirror image by it. `pi` for no
/// direction. `work` holds at least `r` values and is overwritten. Costs
/// `r^2` arccosines and allocates nothing.
///
/// # Panics
///
/// Where `work` is shorter than `directions`.
pub fn direction_dispersion(directions: &[[f32; 3]], work: &mut [f32]) -> f32 {
    if directions.is_empty() {
        return std::f32::consts::PI;
    }
    assert!(
        work.len() >= directions.len(),
        "{} values of work for {} directions",
        work.len(),
        directions.len()
    );
    let work = &mut work[..directions.len()];
    work.fill(0.0);
    spread(|i| widen(directions[i]), work)
        .map(|(half, _, _)| half)
        .expect("at least one direction")
}

/// The spread of the directions `direction(i)` for the `i` whose `work[i]`
/// is finite, the others' being infinite: `min(1.4826 · median angle to the
/// middle, pi)`, the middle being the member with the least sum of angles
/// to the other members, the lowest `i` on a tie. Returns the spread, the
/// middle and the count of members, or `None` where there is none. Leaves
/// in `work` the members' angles to the middle, ascending, then the
/// others'. Costs `r^2` arccosines for `r` members.
fn spread(
    direction: impl Fn(usize) -> [f64; 3],
    work: &mut [f32],
) -> Option<(f32, [f64; 3], usize)> {
    let members = || (0..work.len()).filter(|&i| work[i].is_finite());
    let mut middle = None;
    let mut least = f64::INFINITY;
    for j in members() {
        let d = direction(j);
        let total: f64 = members().map(|e| between(d, direction(e))).sum();
        if total < least {
            least = total;
            middle = Some(d);
        }
    }
    let middle = middle?;
    let mut count = 0;
    for (i, slot) in work.iter_mut().enumerate() {
        if slot.is_finite() {
            *slot = between(direction(i), middle) as f32;
            count += 1;
        }
    }
    work.sort_unstable_by(f32::total_cmp);
    let half = (MAD_TO_SIGMA * median(&work[..count])).min(std::f32::consts::PI);
    Some((half, middle, count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::Ball;
    use crate::spectrum::{BlockTransform, BlockTransformConfig, Spectra};
    use crate::test_signals::{
        DEGREE, SCALE, STREAM, at, delayed, erred, gain_and_delay, identity, in_frames, moving,
        shaped, source, sum, test_array, views, with_noise,
    };
    use brenn_stage::{Planar, Span};

    const BLOCK: usize = 256;
    const FULL: (f64, f64) = (0.02, 0.25);
    /// A source band beyond the scanned band at both ends, so that no
    /// scanned bin lies at an edge of the source's spectrum and takes its
    /// window's leakage from one side alone. On a plane, a source in the
    /// plane whose pairs' delays read short by a share `e` is read
    /// `acos(1 - e)` out of it: 2° for `e` of 0.0006. On [`FULL`] the same
    /// sources are read further out of the plane, which
    /// `the_square_reads_in_plane_sources_on_the_lines_signal` holds.
    const BEYOND: (f64, f64) = (0.01, 0.3);
    const LOWER: (f64, f64) = (0.02, 0.13);
    const UPPER: (f64, f64) = (0.14, 0.25);
    const POINTS: usize = 401;
    /// The pairs of four microphones in [`PairBand::all`]'s order; the outer
    /// pair, `(0, 3)`, is the third.
    const OUTER: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    const ONES: [f32; 6] = [1.0; 6];

    fn layout() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    fn band() -> PairBand {
        PairBand::all(4, BLOCK, 10, 128).unwrap()
    }

    fn scan_of(weights: &[f32], calibration: &Calibration) -> LineScan {
        LineScan::new(&layout(), calibration, &band(), weights, POINTS).unwrap()
    }

    fn blank() -> Peak {
        Peak {
            place: at(90.0),
            value: 0.0,
            height: 0.0,
        }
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

    /// The sum of `blocks` over `band`, every bin marked and no noise, each
    /// block's spectra first multiplied by `error`'s response.
    fn summed(band: &PairBand, blocks: &[(Span, Vec<Complex>)], error: &Calibration) -> PairSums {
        let marks = vec![true; BLOCK + 1];
        let mut sums = PairSums::new(band);
        for (span, values) in blocks {
            let mut values = values.clone();
            erred(&mut values, BLOCK, error);
            let spectra = Spectra::new(STREAM, *span, 4, &values).unwrap();
            sums.add_block(spectra, &marks, None).unwrap();
        }
        sums
    }

    fn sums_of(mics: &[Vec<f32>]) -> PairSums {
        summed(&band(), &blocks(mics), &identity(4))
    }

    fn add(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
        a.iter().zip(b).map(|(a, b)| sum(a, b)).collect()
    }

    fn degrees(region: &Region) -> f32 {
        match region {
            Region::Cone(cone) => cone.angle() / DEGREE,
            other => panic!("not a cone: {other:?}"),
        }
    }

    fn peaks(scan: &mut LineScan, look: &[Region], discounted: &[Region], apart: f32) -> Vec<Peak> {
        let mut out = [blank(); 8];
        let n = scan
            .peaks(look, discounted, apart * DEGREE, &mut out)
            .unwrap();
        out[..n].to_vec()
    }

    fn first(scan: &mut LineScan) -> f32 {
        degrees(&peaks(scan, &[], &[], 15.0)[0].place)
    }

    /// A cone of `half` degrees about the direction at `degrees` from the
    /// line, turned `turn` degrees about it, as a direction from the centre.
    fn direction(degrees: f32, turn: f32, half: f32) -> Region {
        let (a, t) = (f64::from(degrees * DEGREE), f64::from(turn * DEGREE));
        let axis = [a.cos(), a.sin() * t.cos(), a.sin() * t.sin()].map(|c| c as f32);
        Cone::new([0.0; 3], axis, 0.0, half * DEGREE)
            .unwrap()
            .into()
    }

    fn about_line(degrees: f32, half: f32) -> Region {
        test_array()
            .cone(degrees * DEGREE, half * DEGREE)
            .unwrap()
            .into()
    }

    #[test]
    fn one_plane_wave_reads_one_at_its_source_and_peaks_there() {
        for degrees in [20.0, 66.0, 98.3, 138.9, 170.0] {
            let mics = source(&layout(), &at(degrees), FULL, 4096, 0.1, 3);
            let mut scan = scan_of(&ONES, &identity(4));
            assert_eq!(scan.scan(&sums_of(&mics)).unwrap(), 119);
            let v = scan.response_mut().at(&at(degrees)).unwrap();
            assert!(v > 0.99, "{degrees}: {v}");
            let found = first(&mut scan);
            let within = if (30.0..=150.0).contains(&degrees) {
                0.5
            } else {
                3.0
            };
            assert!((found - degrees).abs() <= within, "{degrees}: {found}");
        }
    }

    #[test]
    fn the_map_is_the_response_at_every_grid_point() {
        let mics = with_noise(&source(&layout(), &at(66.0), FULL, 4096, 0.1, 3), 0.05, 9);
        let mut scan = scan_of(&[1.0, 0.5, 2.0, 0.0, 1.5, 0.7], &identity(4));
        scan.scan(&sums_of(&mics)).unwrap();
        let mean = scan.map().iter().sum::<f32>() / POINTS as f32;
        assert_eq!(scan.mean(), mean);
        for g in 0..POINTS {
            let angle = f64::from(scan.cosine(g)).clamp(-1.0, 1.0).acos() as f32;
            let place: Region = scan.cone(angle, 0.0).unwrap().into();
            let v = scan.response_mut().at(&place).unwrap();
            assert!(
                (scan.map()[g] - v).abs() < 1e-4,
                "{g}: {} {v}",
                scan.map()[g]
            );
        }
        assert_eq!(scan.cosine(0), 1.0);
        assert_eq!(scan.cosine(200), 0.0);
        assert_eq!(scan.cosine(400), -1.0);
    }

    #[test]
    fn a_pair_of_weight_zero_changes_no_map_and_both_weightings_find_the_source() {
        let mics = with_noise(&source(&layout(), &at(66.0), FULL, 4096, 0.1, 3), 0.01, 9);
        let all = blocks(&mics);
        let mut outer = scan_of(&OUTER, &identity(4));
        outer.scan(&summed(&band(), &all, &identity(4))).unwrap();
        let alone = PairBand::new(4, BLOCK, 10, 128, &[(0, 3)]).unwrap();
        let mut only = LineScan::new(&layout(), &identity(4), &alone, &[1.0], POINTS).unwrap();
        only.scan(&summed(&alone, &all, &identity(4))).unwrap();
        for (a, b) in outer.map().iter().zip(only.map()) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        assert!((first(&mut outer) - 66.0).abs() < 0.5);

        let lengths = layout();
        let squared: Vec<f32> = band()
            .pairs()
            .iter()
            .map(|&(i, j)| lengths.travel(i, j).powi(2) as f32)
            .collect();
        let mut by_length = scan_of(&squared, &identity(4));
        by_length
            .scan(&summed(&band(), &all, &identity(4)))
            .unwrap();
        assert!((first(&mut by_length) - 66.0).abs() < 0.5);
    }

    #[test]
    fn no_evidence_reads_nothing() {
        let mut scan = scan_of(&ONES, &identity(4));
        assert_eq!(scan.response_mut().at(&at(50.0)).unwrap(), 0.0);
        assert_eq!(scan.scan(&PairSums::new(&band())).unwrap(), 0);
        assert!(scan.map().iter().all(|&v| v == 0.0));
        assert!(peaks(&mut scan, &[], &[], 15.0).is_empty());
        // Evidence on a pair of weight zero alone is no evidence.
        let mut sums = PairSums::new(&band());
        let mut values = vec![Complex::ZERO; band().len()];
        values[3 * 119 + 5] = Complex::new(1.0, 0.0);
        sums.set(&values, 1).unwrap();
        let mut weighted = scan_of(&[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], &identity(4));
        assert_eq!(weighted.scan(&sums).unwrap(), 0);
        assert_eq!(scan.scan(&sums).unwrap(), 1);
    }

    /// The blocks of a source at 90° on the line under a little noise.
    fn at_broadside() -> Vec<(Span, Vec<Complex>)> {
        blocks(&with_noise(
            &source(&layout(), &at(90.0), FULL, 1 << 14, 0.1, 121),
            0.001,
            122,
        ))
    }

    /// The scan of `blocks` erred by `error` with `stated` held.
    fn scanned(
        stated: &Calibration,
        blocks: &[(Span, Vec<Complex>)],
        error: &Calibration,
    ) -> LineScan {
        let mut scan = scan_of(&ONES, stated);
        scan.scan(&summed(&band(), blocks, error)).unwrap();
        scan
    }

    fn close_maps(a: &LineScan, b: &LineScan, within: f32) -> bool {
        a.map()
            .iter()
            .zip(b.map())
            .all(|(x, y)| (x - y).abs() <= within)
    }

    #[test]
    fn a_stated_delay_is_undone_and_one_not_stated_reads_elsewhere() {
        let blocks = at_broadside();
        // Delays that make the source, uncalibrated, arrive as one at 150°.
        let error = gain_and_delay(&[1.0; 4], &moving(&layout(), &at(90.0), &at(150.0)));
        let mut baseline = scanned(&identity(4), &blocks, &identity(4));
        assert!((first(&mut baseline) - 90.0).abs() < 0.5);
        let mut stated = scanned(&error, &blocks, &error);
        assert!(close_maps(&stated, &baseline, 1e-3));
        assert!((first(&mut stated) - 90.0).abs() < 0.5);
        let mut unstated = scanned(&identity(4), &blocks, &error);
        let found = peaks(&mut unstated, &[], &[], 15.0);
        assert!((degrees(&found[0].place) - 150.0).abs() < 2.0, "{found:?}");
        assert!(
            found
                .iter()
                .all(|p| (degrees(&p.place) - 90.0).abs() > 15.0),
            "{found:?}"
        );
    }

    #[test]
    fn a_stated_gain_changes_no_map() {
        let blocks = at_broadside();
        let louder = gain_and_delay(&[1.0, 0.5, 2.0, 0.8], &[0.0; 4]);
        let baseline = scanned(&identity(4), &blocks, &identity(4));
        let stated = scanned(&louder, &blocks, &louder);
        assert_eq!(stated.map(), scanned(&identity(4), &blocks, &louder).map());
        assert!(close_maps(&stated, &baseline, 1e-5));
    }

    #[test]
    fn a_shaped_error_stated_between_grid_points_is_undone() {
        let blocks = at_broadside();
        // The shaped error at 24 points, read between them at every bin, on
        // top of the delays that move the source to 150°.
        let error = delayed(&shaped(4, 24), &moving(&layout(), &at(90.0), &at(150.0)));
        let baseline = scanned(&identity(4), &blocks, &identity(4));
        let mut stated = scanned(&error, &blocks, &error);
        assert!(close_maps(&stated, &baseline, 1e-3));
        assert!((first(&mut stated) - 90.0).abs() < 0.5);
        let mut unstated = scanned(&identity(4), &blocks, &error);
        let found = peaks(&mut unstated, &[], &[], 15.0);
        assert!(
            !found.is_empty()
                && found
                    .iter()
                    .all(|p| (degrees(&p.place) - 90.0).abs() > 15.0),
            "{found:?}"
        );
    }

    #[test]
    fn a_new_calibration_is_read_at_the_next_scan() {
        let blocks = at_broadside();
        let error = gain_and_delay(&[1.0; 4], &moving(&layout(), &at(90.0), &at(150.0)));
        let sums = summed(&band(), &blocks, &error);
        let mut scan = scan_of(&ONES, &identity(4));
        scan.scan(&sums).unwrap();
        let before = scan.map().to_vec();
        scan.set_calibration(&error).unwrap();
        assert_eq!(scan.calibration(), &error);
        assert_eq!(scan.map(), before);
        scan.scan(&sums).unwrap();
        assert_eq!(scan.map(), scanned(&error, &blocks, &error).map());
        assert!((first(&mut scan) - 90.0).abs() < 0.5);
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        use ResponseError as E;
        assert_eq!(
            LineScan::new(&layout(), &identity(3), &band(), &ONES, POINTS).err(),
            Some(E::CalibrationMics {
                expected: 4,
                got: 3
            })
        );
        let blocks = at_broadside();
        let sums = summed(&band(), &blocks, &identity(4));
        let mut scan = scan_of(&ONES, &identity(4));
        let clone = scan.clone();
        assert_eq!(
            scan.set_calibration(&identity(3)),
            Err(E::CalibrationMics {
                expected: 4,
                got: 3
            })
        );
        assert_eq!(
            scan.set_calibration(&Calibration::identity(4, 3).unwrap()),
            Err(E::CalibrationPoints {
                expected: 2,
                got: 3
            })
        );
        assert_eq!(scan.calibration(), clone.calibration());
        let mut clone = clone;
        scan.scan(&sums).unwrap();
        clone.scan(&sums).unwrap();
        assert_eq!(scan.map(), clone.map());
    }

    /// A cone prior with two sides covers on each as far as that side and
    /// no further: on the line with its axis along it and the other way,
    /// and a direction off it, at angle 0 or a hair off it within its
    /// `from_axis` either side and at angle pi within its `toward_axis`.
    #[test]
    fn a_two_sided_prior_on_the_line_covers_each_side_as_far_as_it() {
        let x = [1.0, 0.0, 0.0];
        let along = Region::from(
            Cone::sided([0.0; 3], x, 60.0 * DEGREE, 5.0 * DEGREE, 15.0 * DEGREE).unwrap(),
        );
        let backwards = Region::from(
            Cone::sided(
                [0.0; 3],
                [-1.0, 0.0, 0.0],
                120.0 * DEGREE,
                5.0 * DEGREE,
                15.0 * DEGREE,
            )
            .unwrap(),
        );
        let off = Region::from(
            Cone::sided(
                [0.0; 3],
                [66f32.to_radians().cos(), 0.6, 0.3],
                0.0,
                10.0 * DEGREE,
                3.0 * DEGREE,
            )
            .unwrap(),
        );
        let off_at = on_line(
            &Cone::new([0.0; 3], [66f32.to_radians().cos(), 0.6, 0.3], 0.0, 0.0).unwrap(),
            x,
        ) / DEGREE;
        // The same direction stated at angle pi about the opposite axis
        // reaches by its side toward the axis, and one a hair off angle 0
        // by its side away from it.
        let oblique = [66f32.to_radians().cos(), 0.6, 0.3];
        let antipode = Region::from(
            Cone::sided(
                [0.0; 3],
                oblique.map(|c| -c),
                std::f32::consts::PI,
                3.0 * DEGREE,
                10.0 * DEGREE,
            )
            .unwrap(),
        );
        let nearly = Region::from(
            Cone::sided([0.0; 3], oblique, 1e-6, 10.0 * DEGREE, 3.0 * DEGREE).unwrap(),
        );
        for (prior, lo, hi) in [
            (along, 55.0, 75.0),
            (backwards, 45.0, 65.0),
            (off, off_at - 3.0, off_at + 3.0),
            (antipode, off_at - 3.0, off_at + 3.0),
            (nearly, off_at - 3.0, off_at + 3.0),
        ] {
            let at = |degrees: f32| allowed(x, degrees * DEGREE, &[prior], &[]);
            assert!(at(lo + 0.01) && at(hi - 0.01), "{prior:?}");
            assert!(!at(lo - 0.01) && !at(hi + 0.01), "{prior:?}");
            let passed = |degrees: f32| allowed(x, degrees * DEGREE, &[], &[prior]);
            assert!(!passed(lo + 0.01) && passed(hi + 0.01), "{prior:?}");
        }
    }

    /// On oblique lines, each a unit vector rounded to `f32` as a layout
    /// gives one, a cone prior about the line with its axis along it or the
    /// other way covers each side as far as it and no further, and its span
    /// from the line is its stated span to within the rounding of the axis.
    #[test]
    fn a_two_sided_prior_on_an_oblique_line_covers_each_side_as_far_as_it() {
        let lines = [
            [0.6, 0.8, 0.0],
            [1.0, 2.0, 3.0],
            [-3.0, 1.0, 2.0],
            [2.0, -5.0, 1.0],
            [0.3, 0.4, -0.9],
            [-0.7, -0.1, 0.2],
        ];
        for line in lines.map(|v| narrow(unit(v))) {
            let along =
                Cone::sided([0.0; 3], line, 60.0 * DEGREE, 5.0 * DEGREE, 15.0 * DEGREE).unwrap();
            let backwards = Cone::sided(
                [0.0; 3],
                line.map(|c| -c),
                120.0 * DEGREE,
                5.0 * DEGREE,
                15.0 * DEGREE,
            )
            .unwrap();
            for (cone, lo, hi) in [(along, 55.0, 75.0), (backwards, 45.0, 65.0)] {
                let (least, greatest) = span_on_line(&cone, line);
                let exact = f64::from(DEGREE);
                assert!((least - lo * exact).abs() < 1e-6, "{line:?} {least}");
                assert!((greatest - hi * exact).abs() < 1e-6, "{line:?} {greatest}");
                let prior = Region::from(cone);
                let at = |degrees: f32| allowed(line, degrees * DEGREE, &[prior], &[]);
                assert!(at(lo as f32 + 0.01) && at(hi as f32 - 0.01), "{line:?}");
                assert!(!at(lo as f32 - 0.01) && !at(hi as f32 + 0.01), "{line:?}");
                let passed = |degrees: f32| allowed(line, degrees * DEGREE, &[], &[prior]);
                assert!(
                    !passed(lo as f32 + 0.01) && passed(hi as f32 + 0.01),
                    "{line:?}"
                );
            }
        }
    }

    /// On the square, a cone prior with two sides covers as far as each, a
    /// direction within its `from_axis`, and an angle box prior, alone or
    /// mirrored, by its set, a place or its mirror image.
    #[test]
    fn two_sided_and_angle_box_priors_on_the_square_cover_by_their_sets() {
        let mut scan = directions_of(&square());
        let z = [0.0, 0.0, 1.0];
        let cone = Region::from(
            Cone::sided([0.0; 3], z, 50.0 * DEGREE, 5.0 * DEGREE, 10.0 * DEGREE).unwrap(),
        );
        let direction = Region::from(
            Cone::sided(
                [0.0; 3],
                toward(20.0, 30.0),
                0.0,
                10.0 * DEGREE,
                4.0 * DEGREE,
            )
            .unwrap(),
        );
        let b = AngleBox::new(
            [0.0; 3],
            toward(20.0, 30.0),
            z,
            10.0 * DEGREE,
            2.0 * DEGREE,
            6.0 * DEGREE,
            3.0 * DEGREE,
        )
        .unwrap();
        let mirrored = Region::from(Mirrored::new(b.into(), [0.0; 3], z).unwrap());
        assert!(
            scan.check_priors(&[cone, direction, b.into(), mirrored], &[])
                .is_ok()
        );
        let covers =
            |scan: &DirectionScan, prior: Region, d: [f64; 3]| scan.allowed(d, &[prior], &[]);
        // Elevations 30° to 45°, the cone's polar angles 60° to 45°.
        for (elevation, inside) in [(30.1, true), (29.9, false), (44.9, true), (45.1, false)] {
            let d = widen(toward(70.0, elevation));
            assert_eq!(covers(&scan, cone, d), inside, "{elevation}");
            assert_eq!(
                covers(&scan, cone, mirror(d, widen(z))),
                inside,
                "{elevation} mirrored"
            );
        }
        let u = widen(toward(20.0, 30.0));
        let (t, _) = across(u, Some(widen(z)));
        let s = cross(u, t);
        let at = |along: f64, aside: f64| -> [f64; 3] {
            let (along, aside) = (along.to_radians(), aside.to_radians());
            std::array::from_fn(|k| {
                aside.cos() * (along.cos() * u[k] + along.sin() * t[k]) + aside.sin() * s[k]
            })
        };
        for (d, inside) in [
            (at(3.9, 0.0), true),
            (at(4.1, 0.0), false),
            (at(0.0, -4.1), false),
        ] {
            assert_eq!(covers(&scan, direction, d), inside, "{d:?}");
        }
        for prior in [Region::from(b), mirrored] {
            for (along, aside, inside) in [
                (9.9, 0.0, true),
                (10.1, 0.0, false),
                (-1.9, 0.0, true),
                (-2.1, 0.0, false),
                (0.0, 5.9, true),
                (0.0, 6.1, false),
                (0.0, -2.9, true),
                (0.0, -3.1, false),
            ] {
                let d = at(along, aside);
                assert_eq!(covers(&scan, prior, d), inside, "{along} {aside}");
                assert_eq!(
                    covers(&scan, prior, mirror(d, widen(z))),
                    inside,
                    "{along} {aside} mirrored"
                );
            }
        }
    }

    #[test]
    fn priors_on_the_line_pass_over_and_confine_the_peaks() {
        let mics = with_noise(&source(&layout(), &at(66.0), FULL, 4096, 0.1, 3), 0.01, 9);
        let mut scan = scan_of(&ONES, &identity(4));
        scan.scan(&sums_of(&mics)).unwrap();
        assert!((first(&mut scan) - 66.0).abs() < 0.5);

        // A discounted cone over the source gives the next peak or none.
        let over = about_line(66.0, 5.0);
        let rest = peaks(&mut scan, &[], &[over], 15.0);
        assert!(
            rest.iter().all(|p| (degrees(&p.place) - 66.0).abs() > 5.0),
            "{rest:?}"
        );
        // A region to look in away from every maximum gives none.
        assert!(peaks(&mut scan, &[about_line(150.0, 5.0)], &[], 15.0).is_empty());
        // One over the source gives the source alone.
        let within = peaks(&mut scan, &[about_line(60.0, 10.0)], &[], 15.0);
        assert_eq!(within.len(), 1);
        assert!((degrees(&within[0].place) - 66.0).abs() < 0.5);

        // A direction off the line is read at its angle from the line,
        // whatever its turn about it, and covers that angle.
        let off = direction(66.0, 40.0, 3.0);
        assert!((scan.angle(&off).unwrap() / DEGREE - 66.0).abs() < 1e-3);
        let looked = peaks(&mut scan, &[off], &[], 15.0);
        assert_eq!(looked.len(), 1);
        assert!(
            peaks(&mut scan, &[], &[off], 15.0)
                .iter()
                .all(|p| (degrees(&p.place) - 66.0).abs() > 3.0)
        );
        // A cone about the line pointing the other way reads from the line.
        let backwards: Region = Cone::new([0.0; 3], [-1.0, 0.0, 0.0], 30.0 * DEGREE, 0.0)
            .unwrap()
            .into();
        assert!((scan.angle(&backwards).unwrap() / DEGREE - 150.0).abs() < 1e-3);

        // A ball, and a cone whose apex is away from the microphones, are
        // refused, naming their list and index.
        let ball: Region = Ball::new([1.0, 1.0, 0.0], 0.1).unwrap().into();
        let away: Region = Cone::new([0.0, 0.5, 0.0], [1.0, 0.0, 0.0], 0.0, 0.1)
            .unwrap()
            .into();
        let mut out = [blank(); 2];
        assert_eq!(
            scan.peaks(&[ball], &[], 0.0, &mut out),
            Err(ResponseError::Prior {
                list: Priors::Look,
                index: 0
            })
        );
        assert_eq!(
            scan.peaks(&[over], &[over, away], 0.0, &mut out),
            Err(ResponseError::Prior {
                list: Priors::Discounted,
                index: 1
            })
        );
        assert_eq!(
            scan.check_priors(&[ball], &[]),
            Err(ResponseError::Prior {
                list: Priors::Look,
                index: 0
            })
        );
        assert_eq!(
            scan.check_priors(&[over], &[over, away]),
            Err(ResponseError::Prior {
                list: Priors::Discounted,
                index: 1
            })
        );
        assert_eq!(scan.check_priors(&[over], &[off]), Ok(()));
        assert_eq!(scan.angle(&ball), Err(ResponseError::Place));
        for apart in [-0.1, f32::NAN, f32::INFINITY] {
            assert_eq!(
                scan.peaks(&[], &[], apart, &mut out),
                Err(ResponseError::Apart)
            );
        }
        assert_eq!(out, [blank(); 2]);
    }

    #[test]
    fn two_plane_waves_in_halves_of_the_band_are_two_peaks() {
        // The outer pair alone. Each bin holds one source, so the map is the
        // two sources' maps weighed by their bins, and each lobe leans on the
        // other: the lower half's lobe is wide on a line 4.6 frames long.
        // Measured: 52.2° and 120.7°.
        let mics = add(
            &source(&layout(), &at(45.0), LOWER, 8192, 0.1, 5),
            &source(&layout(), &at(120.0), UPPER, 8192, 0.1, 6),
        );
        let mut scan = scan_of(&OUTER, &identity(4));
        scan.scan(&sums_of(&mics)).unwrap();
        let found = peaks(&mut scan, &[], &[], 15.0);
        assert!(found.len() >= 2, "{found:?}");
        let mut two: Vec<f32> = found[..2].iter().map(|p| degrees(&p.place)).collect();
        two.sort_by(f32::total_cmp);
        assert!(
            (two[0] - 45.0).abs() < 8.0 && (two[1] - 120.0).abs() < 3.0,
            "{found:?}"
        );
        assert_eq!(found[0].height, 1.0);
        assert!(found[1].height > 0.0 && found[1].height <= 1.0, "{found:?}");
        let mean = scan.mean();
        let want = (found[1].value - mean) / (found[0].value - mean);
        assert_eq!(found[1].height, want);
        for pair in found.windows(2) {
            assert!(pair[0].value >= pair[1].value);
        }
        // Every peak taken is 15° from every other; with no separation the
        // maxima are taken as they stand.
        for (a, p) in found.iter().enumerate() {
            for q in &found[a + 1..] {
                assert!((degrees(&p.place) - degrees(&q.place)).abs() >= 15.0);
            }
        }
        let every = peaks(&mut scan, &[], &[], 0.0);
        assert!(every.len() >= found.len(), "{every:?}");
        let wide = peaks(&mut scan, &[], &[], 90.0);
        assert_eq!(wide.len(), 1, "{wide:?}");
    }

    #[test]
    fn new_refuses_each_field_in_order() {
        use ResponseError as E;
        let calibration = identity(4);
        let line = layout();
        let three = PairBand::all(3, BLOCK, 10, 128).unwrap();
        let new = |layout: &Layout, band: &PairBand, weights: &[f32], points: usize| {
            LineScan::new(layout, &calibration, band, weights, points).err()
        };
        assert_eq!(
            new(&line, &three, &ONES[..3], 2),
            Some(E::Mics {
                expected: 3,
                got: 4
            })
        );
        let short = PairBand::all(4, 16, 1, 8).unwrap();
        assert_eq!(new(&line, &short, &ONES, 2), Some(E::LayoutTooWide));
        assert_eq!(
            new(&line, &band(), &ONES[..5], 2),
            Some(E::Weights {
                expected: 6,
                got: 5
            })
        );
        for bad in [-1.0, f32::NAN, f32::INFINITY] {
            let mut weights = ONES;
            weights[4] = bad;
            assert_eq!(
                new(&line, &band(), &weights, 2),
                Some(E::Weight { index: 4 })
            );
        }
        assert_eq!(new(&line, &band(), &[0.0; 6], 2), Some(E::NoWeight));
        for points in [0, 1, 2, 4, 400, 4099] {
            assert_eq!(
                new(&line, &band(), &ONES, points),
                Some(E::Points { points })
            );
        }
        for points in [3, 4097] {
            assert!(new(&line, &band(), &ONES, points).is_none());
        }
        let square = in_frames(&[
            [-1.2, -1.2, 0.0],
            [1.2, -1.2, 0.0],
            [1.2, 1.2, 0.0],
            [-1.2, 1.2, 0.0],
        ]);
        assert_eq!(new(&square, &band(), &ONES, 3), Some(E::NotALine));
        let uneven = in_frames(&[
            [-3.0, 0.0, 0.0],
            [-1.2, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [3.8, 0.0, 0.0],
        ]);
        assert!(new(&uneven, &band(), &ONES, 3).is_none());
    }

    #[test]
    fn an_uneven_line_finds_its_source() {
        let uneven = in_frames(&[
            [-3.0, 0.0, 0.0],
            [-1.2, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [3.8, 0.0, 0.0],
        ]);
        let place = about_line(112.0, 0.0);
        let mics = source(&uneven, &place, FULL, 4096, 0.1, 3);
        let mut scan = LineScan::new(&uneven, &identity(4), &band(), &ONES, POINTS).unwrap();
        scan.scan(&sums_of(&mics)).unwrap();
        assert!((first(&mut scan) - 112.0).abs() < 0.5);
    }

    #[test]
    fn sums_of_another_band_are_refused() {
        let mut scan = scan_of(&ONES, &identity(4));
        let other = PairBand::all(4, BLOCK, 10, 127).unwrap();
        assert_eq!(
            scan.scan(&PairSums::new(&other)),
            Err(ResponseError::OtherBand)
        );
        assert_eq!(
            scan.response_mut().at(&Region::from(
                Ball::new(layout().positions()[1], 0.0).unwrap()
            )),
            Err(ResponseError::Arrival(ArrivalError::PlaceAtMicrophone {
                mic: 1
            }))
        );
    }

    #[test]
    fn the_dispersion_reads_known_values() {
        let mut odd = [3.0, 1.0, 100.0, 2.0, 4.0];
        // Median 3, deviations 0, 1, 1, 2, 97, their median 1.
        assert_eq!(dispersion(&mut odd), MAD_TO_SIGMA);
        let mut even = [7.0, 1.0, 4.0, 2.0];
        // Median 3, deviations 1, 1, 2, 4, their median 1.5.
        assert_eq!(dispersion(&mut even), MAD_TO_SIGMA * 1.5);
        assert_eq!(dispersion(&mut [0.4, 0.4, 0.4, 0.9]), 0.0);
        assert_eq!(
            dispersion(&mut [0.0, 10.0, 0.0, 10.0]),
            std::f32::consts::PI
        );
        assert_eq!(dispersion(&mut [0.7]), 0.0);
        assert_eq!(dispersion(&mut []), std::f32::consts::PI);
    }

    #[test]
    fn the_direction_dispersion_reads_about_the_middle() {
        let tilt = |degrees: f32, turn: f32| {
            let (a, t) = (f64::from(degrees * DEGREE), f64::from(turn * DEGREE));
            [a.sin() * t.cos(), a.sin() * t.sin(), a.cos()].map(|c| c as f32)
        };
        // The middle is the one straight up: angles 0, 2, 2, 2, 2.
        let spread = [
            tilt(2.0, 0.0),
            tilt(2.0, 90.0),
            tilt(0.0, 0.0),
            tilt(2.0, 180.0),
            tilt(2.0, 270.0),
        ];
        let mut work = [0.0; 6];
        let half = direction_dispersion(&spread, &mut work);
        assert!(
            (half / DEGREE - 1.4826 * 2.0).abs() < 1e-3,
            "{}",
            half / DEGREE
        );
        // A pair: the first is the middle, angles 0 and 10, median 5.
        let pair = [tilt(0.0, 0.0), tilt(10.0, 30.0)];
        let half = direction_dispersion(&pair, &mut work);
        assert!(
            (half / DEGREE - 1.4826 * 5.0).abs() < 1e-3,
            "{}",
            half / DEGREE
        );
        assert_eq!(direction_dispersion(&[tilt(5.0, 5.0)], &mut work), 0.0);
        assert_eq!(direction_dispersion(&[], &mut work), std::f32::consts::PI);
        // Of one direction and two opposite it, the middle is the second:
        // angles pi, 0, 0, median 0.
        let opposite = [tilt(0.0, 0.0), tilt(180.0, 0.0), tilt(180.0, 0.0)];
        assert_eq!(direction_dispersion(&opposite, &mut work), 0.0);
    }

    /// A scatter no call writes, to tell an untouched slot.
    const NO_SCATTER: Scatter = Scatter {
        spread: 9.0,
        looks: 9,
    };

    #[test]
    fn scatters_are_each_peaks_own_places_dispersion_and_count() {
        let mut scan = scan_of(&ONES, &identity(4));
        let peak = |degrees: f32| Peak {
            place: about_line(degrees, 0.0),
            value: 0.5,
            height: 1.0,
        };
        let peaks = [peak(45.0), peak(120.0), peak(170.0)];
        let own: Vec<Region> = [44.0, 45.0, 47.0, 43.0, 119.0, 123.0, 121.0, 165.0, 90.0]
            .iter()
            .map(|&d| about_line(d, 0.0))
            .collect();
        let mut work = [0.0; 9];
        let mut out = [NO_SCATTER; 3];
        scan.scatters(&peaks, &own, &[], &[], &mut work, &mut out)
            .unwrap();
        // 45° holds 43, 44, 45 and 47; 90 is 30° from 120 and 45° from 45,
        // so it belongs to 120.
        let by_hand = |angles: &[f32]| {
            let mut a: Vec<f32> = angles.iter().map(|&d| d * DEGREE).collect();
            dispersion(&mut a)
        };
        assert!((out[0].spread - by_hand(&[44.0, 45.0, 47.0, 43.0])).abs() < 1e-6);
        assert!((out[1].spread - by_hand(&[119.0, 123.0, 121.0, 90.0])).abs() < 1e-6);
        // 170° has one own place: the whole range.
        assert_eq!(out[2].spread, std::f32::consts::PI);
        assert_eq!(out.map(|s| s.looks), [4, 4, 1]);

        // A discounted place is left out, and not counted; regions to look
        // in leave out the places in none of them.
        let discounted = [about_line(90.0, 5.0)];
        scan.scatters(&peaks, &own, &[], &discounted, &mut work, &mut out)
            .unwrap();
        assert!((out[1].spread - by_hand(&[119.0, 123.0, 121.0])).abs() < 1e-6);
        assert_eq!(out.map(|s| s.looks), [4, 3, 1]);
        let look = [about_line(45.0, 3.0), about_line(120.0, 2.0)];
        scan.scatters(&peaks, &own, &look, &[], &mut work, &mut out)
            .unwrap();
        assert!((out[0].spread - by_hand(&[44.0, 45.0, 47.0, 43.0])).abs() < 1e-6);
        assert!((out[1].spread - by_hand(&[119.0, 121.0])).abs() < 1e-6);
        assert_eq!(out.map(|s| s.looks), [4, 2, 0]);
        assert_eq!(out[2].spread, std::f32::consts::PI);

        // A tie goes to the first peak.
        let tied = [peak(45.0), peak(45.0)];
        let either: Vec<Region> = [44.0, 46.0].iter().map(|&d| about_line(d, 0.0)).collect();
        let mut two = [NO_SCATTER; 2];
        scan.scatters(&tied, &either, &[], &[], &mut work, &mut two)
            .unwrap();
        assert!((two[0].spread - by_hand(&[44.0, 46.0])).abs() < 1e-6);
        assert_eq!(
            two[1],
            Scatter {
                spread: std::f32::consts::PI,
                looks: 0
            }
        );
        assert_eq!(two[0].looks, 2);

        // Refusals write nothing.
        use ResponseError as E;
        let mut kept = [NO_SCATTER; 3];
        assert_eq!(
            scan.scatters(&peaks, &own, &[], &[], &mut work, &mut kept[..2]),
            Err(E::Count {
                expected: 3,
                got: 2
            })
        );
        assert_eq!(
            scan.scatters(&peaks, &own, &[], &[], &mut work[..8], &mut kept),
            Err(E::Count {
                expected: 9,
                got: 8
            })
        );
        let ball: Region = Ball::new([1.0, 0.0, 0.0], 0.0).unwrap().into();
        let mut odd = own.clone();
        odd[2] = ball;
        assert_eq!(
            scan.scatters(&peaks, &odd, &[], &[], &mut work, &mut kept),
            Err(E::Own { index: 2 })
        );
        let mut odd_peaks = peaks;
        odd_peaks[1].place = ball;
        assert_eq!(
            scan.scatters(&odd_peaks, &own, &[], &[], &mut work, &mut kept),
            Err(E::Peak { index: 1 })
        );
        assert_eq!(
            scan.scatters(&peaks, &own, &[], &[ball], &mut work, &mut kept),
            Err(E::Prior {
                list: Priors::Discounted,
                index: 0
            })
        );
        assert_eq!(kept, [NO_SCATTER; 3]);
    }

    /// The two sources' sums, each source's blocks summed alone over the
    /// whole band and the two sums added: `(region, power, seed)` each.
    fn two_summed(
        layout: &Layout,
        band: &PairBand,
        a: (Region, f64, u64),
        b: (Region, f64, u64),
    ) -> PairSums {
        let one = |(region, power, seed): (Region, f64, u64)| {
            let mics = source(layout, &region, FULL, 8192, power, seed);
            summed(band, &blocks(&mics), &identity(4))
        };
        let mut sums = one(a);
        sums.add(&one(b)).unwrap();
        sums
    }

    #[test]
    fn with_every_pair_at_one_weight_two_halves_of_the_band_are_one_maximum() {
        let mics = add(
            &source(&layout(), &at(45.0), LOWER, 8192, 0.1, 5),
            &source(&layout(), &at(120.0), UPPER, 8192, 0.1, 6),
        );
        let mut scan = scan_of(&ONES, &identity(4));
        scan.scan(&sums_of(&mics)).unwrap();
        let found = peaks(&mut scan, &[], &[], 15.0);
        // Measured: one maximum, 116.6°.
        assert!((degrees(&found[0].place) - 120.0).abs() < 5.0, "{found:?}");
        assert!(
            found
                .iter()
                .all(|p| (degrees(&p.place) - 45.0).abs() >= 10.0),
            "{found:?}"
        );
    }

    #[test]
    fn two_sources_over_the_whole_band_are_each_read_toward_the_other() {
        let line = layout();
        let mut scan = scan_of(&OUTER, &identity(4));
        // At one level. Measured: 48.5° and 117.1°.
        scan.scan(&two_summed(
            &line,
            &band(),
            (at(45.0), 0.1, 5),
            (at(120.0), 0.1, 6),
        ))
        .unwrap();
        let found = peaks(&mut scan, &[], &[], 15.0);
        assert!(found.len() >= 2, "{found:?}");
        let mut two: Vec<f32> = found[..2].iter().map(|p| degrees(&p.place)).collect();
        two.sort_by(f32::total_cmp);
        assert!(
            (44.5..=51.0).contains(&two[0]) && (114.0..=120.5).contains(&two[1]),
            "{found:?}"
        );

        // The 120° source at 0.6 of the other's power: the quieter is read
        // further toward the louder, and stands lower. Measured: 47.1°, and
        // 115.4° at height 0.25.
        scan.scan(&two_summed(
            &line,
            &band(),
            (at(45.0), 0.1, 5),
            (at(120.0), 0.06, 6),
        ))
        .unwrap();
        let found = peaks(&mut scan, &[], &[], 15.0);
        assert!(found.len() >= 2, "{found:?}");
        let (louder, quieter) = (degrees(&found[0].place), degrees(&found[1].place));
        assert!((louder - 45.0).abs() < 4.0, "{found:?}");
        assert!(
            quieter < 120.0 && 120.0 - quieter < 8.0 && 120.0 - quieter > (louder - 45.0).abs(),
            "{found:?}"
        );
        assert!(found[1].height < 0.6, "{found:?}");
    }

    #[test]
    fn a_peak_whose_own_places_agree_off_it_reads_their_distance() {
        let mut scan = scan_of(&ONES, &identity(4));
        let peak = Peak {
            place: about_line(45.0, 0.0),
            value: 0.5,
            height: 1.0,
        };
        let own: Vec<Region> = [50.0, 50.2, 49.8, 50.1]
            .iter()
            .map(|&d| about_line(d, 0.0))
            .collect();
        let mut work = [0.0; 4];
        let mut out = [NO_SCATTER; 1];
        scan.scatters(&[peak], &own, &[], &[], &mut work, &mut out)
            .unwrap();
        // The median is 50.05°; the dispersion, 0.22°, is the lesser.
        let angles: Vec<f32> = own.iter().map(|r| scan.angle(r).unwrap()).collect();
        let mut sorted = angles.clone();
        sorted.sort_by(f32::total_cmp);
        let middle = median(&sorted);
        let pull = (scan.angle(&peak.place).unwrap() - middle).abs();
        assert_eq!(out[0].spread, pull);
        assert!(
            (out[0].spread / DEGREE - 5.05).abs() < 1e-2,
            "{}",
            out[0].spread / DEGREE
        );
        assert_eq!(out[0].looks, 4);
    }

    #[test]
    fn belonging_names_each_own_places_peak_on_the_line() {
        let mut scan = scan_of(&ONES, &identity(4));
        // Places are read by their centres, whatever their half widths.
        let places = [
            about_line(45.0, 7.0),
            about_line(120.0, 2.0),
            about_line(45.0, 1.0),
        ];
        let own: Vec<Region> = [44.0, 118.0, 90.0, 80.0, 160.0]
            .iter()
            .map(|&d| about_line(d, 0.0))
            .collect();
        let mut out = [Some(9); 5];
        scan.belonging(&places, &own, &[], &[], &mut out).unwrap();
        // 45° is first of the two at 45°.
        assert_eq!(out, [Some(0), Some(1), Some(1), Some(0), Some(1)]);
        let discounted = [about_line(90.0, 5.0)];
        scan.belonging(&places, &own, &[], &discounted, &mut out)
            .unwrap();
        assert_eq!(out, [Some(0), Some(1), None, Some(0), Some(1)]);
        let look = [about_line(40.0, 10.0), about_line(160.0, 1.0)];
        scan.belonging(&places, &own, &look, &[], &mut out).unwrap();
        assert_eq!(out, [Some(0), None, None, None, Some(1)]);
        scan.belonging(&[], &own, &[], &[], &mut out).unwrap();
        assert_eq!(out, [None; 5]);

        // The scatters read the same rule: the 120° peak holds 118°, 90° and
        // 160°, 45° holds 44° and 80°.
        let peaks = places.map(|place| Peak {
            place,
            value: 0.5,
            height: 1.0,
        });
        let mut work = [0.0; 5];
        let mut scatters = [NO_SCATTER; 3];
        scan.scatters(&peaks, &own, &[], &[], &mut work, &mut scatters)
            .unwrap();
        assert_eq!(scatters[2].spread, std::f32::consts::PI);
        assert!(
            scatters[0].spread < std::f32::consts::PI && scatters[1].spread < std::f32::consts::PI
        );
        assert_eq!(scatters.map(|s| s.looks), [2, 3, 0]);

        // Refusals write nothing.
        use ResponseError as E;
        let mut kept = [Some(7); 5];
        let ball: Region = Ball::new([1.0, 0.0, 0.0], 0.0).unwrap().into();
        assert_eq!(
            scan.belonging(&places, &own, &[], &[], &mut kept[..4]),
            Err(E::Count {
                expected: 5,
                got: 4
            })
        );
        assert_eq!(
            scan.belonging(&places, &own, &[ball], &[], &mut kept),
            Err(E::Prior {
                list: Priors::Look,
                index: 0
            })
        );
        assert_eq!(
            scan.belonging(&[places[0], ball], &own, &[], &[], &mut kept),
            Err(E::Peak { index: 1 })
        );
        let mut odd = own.clone();
        odd[3] = ball;
        assert_eq!(
            scan.belonging(&places, &odd, &[], &[], &mut kept),
            Err(E::Own { index: 3 })
        );
        assert_eq!(kept, [Some(7); 5]);
    }

    /// Four microphones on a square 50 mm on a side in the plane `z = 0`,
    /// microphone 0 to 1 along `x`.
    fn square() -> Layout {
        let h = 0.025;
        Layout::new(
            &[[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]],
            SCALE,
        )
        .unwrap()
    }

    /// Four microphones on the corners of a tetrahedron 50 mm on an edge.
    fn tetrahedron() -> Layout {
        let s = 0.05 / (2.0 * 2.0f32.sqrt());
        Layout::new(&[[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], SCALE).unwrap()
    }

    const SQUARE_POINTS: usize = 800;

    fn directions_of(layout: &Layout) -> DirectionScan {
        DirectionScan::new(layout, &identity(4), &band(), &ONES, SQUARE_POINTS).unwrap()
    }

    /// The unit vector at `azimuth` degrees from `x` towards `y` and
    /// `elevation` degrees above the plane `z = 0`.
    fn toward(azimuth: f32, elevation: f32) -> [f32; 3] {
        let (a, e) = (f64::from(azimuth * DEGREE), f64::from(elevation * DEGREE));
        [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()].map(|c| c as f32)
    }

    /// The direction `u` from the origin, half width `half` degrees.
    fn pointing(u: [f32; 3], half: f32) -> Region {
        Cone::new([0.0; 3], u, 0.0, half * DEGREE).unwrap().into()
    }

    /// The angle in degrees between two unit vectors.
    fn apart_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
        (between(widen(a), widen(b)) as f32) / DEGREE
    }

    fn direction_peaks(
        scan: &mut DirectionScan,
        look: &[Region],
        discounted: &[Region],
    ) -> Vec<Peak> {
        let mut out = [blank(); 8];
        let n = scan
            .peaks(look, discounted, 15.0 * DEGREE, &mut out)
            .unwrap();
        out[..n].to_vec()
    }

    fn found(scan: &mut DirectionScan, peak: &Peak) -> [f32; 3] {
        scan.direction_of(&peak.place).unwrap()
    }

    /// `u` folded above the plane `z = 0`.
    fn above(u: [f32; 3]) -> [f32; 3] {
        [u[0], u[1], u[2].abs()]
    }

    /// For a source `u` in the plane `z = 0` and the direction `got` read
    /// for it, folded above the plane: the angle in degrees along the plane,
    /// between `u` and `got`'s part in the plane, and the angle out of it.
    fn in_plane_parts(u: [f32; 3], got: [f32; 3]) -> (f32, f32) {
        let along = between(widen(u), unit(widen([got[0], got[1], 0.0])));
        let out = f64::from(got[2]).clamp(-1.0, 1.0).asin();
        ((along as f32) / DEGREE, (out as f32) / DEGREE)
    }

    /// The first peak of one source `u` on the square, its signal at power
    /// 0.1 drawn from `seed`, which is a [`Mirrored`] about the square's
    /// normal, and the direction it reads, folded above the plane.
    fn first_on_the_square(
        scan: &mut DirectionScan,
        u: [f32; 3],
        signal: (f64, f64),
        frames: usize,
        seed: u64,
    ) -> [f32; 3] {
        let mics = source(&square(), &pointing(u, 0.0), signal, frames, 0.1, seed);
        assert_eq!(scan.scan(&sums_of(&mics)).unwrap(), 119);
        let first = direction_peaks(scan, &[], &[])[0];
        let Region::Mirrored(m) = first.place else {
            panic!("not a mirrored cone: {first:?}")
        };
        assert_eq!(m.normal(), [0.0, 0.0, 1.0]);
        let got = found(scan, &first);
        assert!(got[2] >= 0.0);
        got
    }

    /// The source band reaches past the scanned band at both ends,
    /// [`BEYOND`], the signal is `1 << 14` frames long, seed 3. A source in
    /// the plane is held along the plane and out of it apart: the layout
    /// reads the angle along the plane sharply and, near its plane, the
    /// angle out of it loosely, and that angle moves with the signal and its
    /// seed. Out of the plane, 5° is a guard against the estimator leaving
    /// the plane and no figure of accuracy. On the line's signal, [`FULL`]
    /// and 4096 frames, the same sources read further out of the plane,
    /// which `the_square_reads_in_plane_sources_on_the_lines_signal` holds.
    /// At seed 3 the two tests differ in the source's band and length and in
    /// nothing else, and the second reads seven seeds more. The sources out
    /// of the plane, where the layout reads elevation sharply, are held
    /// within 2°.
    #[test]
    fn the_square_reads_each_direction_as_itself_and_its_mirror_image() {
        let mut scan = directions_of(&square());
        assert_eq!(scan.normal(), Some([0.0, 0.0, 1.0]));
        for k in 0..12 {
            let u = toward(30.0 * k as f32, 0.0);
            let got = first_on_the_square(&mut scan, u, BEYOND, 1 << 14, 3);
            let (along, out) = in_plane_parts(u, got);
            assert!(along < 0.1, "{u:?}: {got:?}, {along}° along, {out}° out");
            assert!(out < 5.0, "{u:?}: {got:?}, {along}° along, {out}° out");
        }
        for u in [toward(20.0, 45.0), toward(0.0, 90.0), toward(200.0, -40.0)] {
            let got = first_on_the_square(&mut scan, u, BEYOND, 1 << 14, 3);
            assert!(apart_deg(got, above(u)) < 2.0, "{u:?}: {got:?}");
        }
    }

    /// The twelve sources in the plane of
    /// `the_square_reads_each_direction_as_itself_and_its_mirror_image`,
    /// read on the signal the line's tests read: [`FULL`], the scanned band,
    /// 4096 frames, power 0.1, at each of the seeds 1 to 8, the other test's
    /// seed 3 among them. Along the plane each is read as sharply as there.
    /// Out of the plane each is read further, by an angle that moves with
    /// the seed: the layout reads the angle out of its plane loosely near
    /// it, and 5° is a guard against the estimator leaving the plane and no
    /// figure of accuracy.
    #[test]
    fn the_square_reads_in_plane_sources_on_the_lines_signal() {
        let mut scan = directions_of(&square());
        for seed in 1..=8 {
            for k in 0..12 {
                let u = toward(30.0 * k as f32, 0.0);
                let got = first_on_the_square(&mut scan, u, FULL, 4096, seed);
                let (along, out) = in_plane_parts(u, got);
                let parts = format!("seed {seed}, {u:?}: {got:?}, {along}° along, {out}° out");
                assert!(along < 0.1, "{parts}");
                assert!(out < 5.0, "{parts}");
            }
        }
    }

    #[test]
    fn a_source_between_grid_points_is_read_nearer_than_every_grid_point() {
        let layout = square();
        let mut scan = directions_of(&layout);
        let u = toward(37.0, 23.0);
        let mics = source(&layout, &pointing(u, 0.0), FULL, 4096, 0.1, 3);
        scan.scan(&sums_of(&mics)).unwrap();
        let first = direction_peaks(&mut scan, &[], &[])[0];
        let got = apart_deg(found(&mut scan, &first), u);
        let grid = (0..scan.points())
            .map(|g| apart_deg(scan.direction(g), u))
            .fold(f32::INFINITY, f32::min);
        assert!(got < grid, "{got} {grid}");
    }

    #[test]
    fn the_directions_map_is_the_response_at_every_grid_direction() {
        let layout = square();
        let u = toward(70.0, 30.0);
        let mics = with_noise(
            &source(&layout, &pointing(u, 0.0), FULL, 4096, 0.1, 3),
            0.05,
            9,
        );
        let weights = [1.0, 0.5, 2.0, 0.0, 1.5, 0.7];
        let mut scan =
            DirectionScan::new(&layout, &identity(4), &band(), &weights, SQUARE_POINTS).unwrap();
        scan.scan(&sums_of(&mics)).unwrap();
        let mean = scan.map().iter().sum::<f32>() / SQUARE_POINTS as f32;
        assert_eq!(scan.mean(), mean);
        for g in 0..SQUARE_POINTS {
            let place = scan.place(scan.direction(g), 0.0).unwrap();
            let v = scan.response_mut().at(&place).unwrap();
            assert!(
                (scan.map()[g] - v).abs() < 1e-4,
                "{g}: {} {v}",
                scan.map()[g]
            );
        }
        // The grid is on the half sphere, its mean spacing 5.1°.
        assert!((0..SQUARE_POINTS).all(|g| scan.direction(g)[2] > 0.0));
        assert!((scan.spacing() / DEGREE - 5.07).abs() < 0.01);
    }

    #[test]
    fn the_tetrahedron_reads_a_direction_and_not_its_mirror_image_in_any_face() {
        let layout = tetrahedron();
        let mut scan = directions_of(&layout);
        assert_eq!(scan.normal(), None);
        let corners: Vec<[f32; 3]> = layout
            .positions()
            .iter()
            .map(|&x| unit(widen(x)).map(|c| c as f32))
            .collect();
        // Each face's normal is the direction of the corner opposite it;
        // three of them, each from either side.
        let sources: Vec<[f32; 3]> = corners[..3]
            .iter()
            .flat_map(|&c| [c, c.map(|x| -x)])
            .collect();
        for u in sources {
            let mics = source(&layout, &pointing(u, 0.0), FULL, 4096, 0.1, 3);
            scan.scan(&sums_of(&mics)).unwrap();
            let first = direction_peaks(&mut scan, &[], &[])[0];
            let Region::Cone(cone) = first.place else {
                panic!("not a cone: {first:?}")
            };
            assert_eq!(cone.angle(), 0.0);
            let got = cone.axis();
            assert!(apart_deg(got, u) < 3.0, "{u:?}: {got:?}");
            for &n in &corners {
                let image = mirror(widen(u), widen(n)).map(|c| c as f32);
                assert!(apart_deg(got, image) > 10.0, "{u:?}: {got:?}");
            }
        }
    }

    #[test]
    fn priors_on_the_square_pass_over_a_source_and_its_mirror_image() {
        let layout = square();
        let mut scan = directions_of(&layout);
        let u = toward(60.0, 45.0);
        let image = [u[0], u[1], -u[2]];
        let mics = with_noise(
            &source(&layout, &pointing(u, 0.0), FULL, 4096, 0.1, 3),
            0.01,
            9,
        );
        scan.scan(&sums_of(&mics)).unwrap();
        let first = direction_peaks(&mut scan, &[], &[])[0];
        assert!(apart_deg(found(&mut scan, &first), u) < 2.0);

        // A discounted cone over the source, one over its mirror image and a
        // mirrored one each give the next peak or none.
        let mirrored: Region = Mirrored::new(
            Cone::new([0.0; 3], image, 0.0, 5.0 * DEGREE)
                .unwrap()
                .into(),
            [0.0; 3],
            [0.0, 0.0, -1.0],
        )
        .unwrap()
        .into();
        for over in [pointing(u, 5.0), pointing(image, 5.0), mirrored] {
            let rest = direction_peaks(&mut scan, &[], &[over]);
            for p in &rest {
                assert!(apart_deg(found(&mut scan, p), u) > 5.0, "{rest:?}");
            }
            // Looked in, it gives the source alone.
            let within = direction_peaks(&mut scan, &[over], &[]);
            assert_eq!(within.len(), 1, "{within:?}");
            assert!(apart_deg(found(&mut scan, &within[0]), u) < 2.0);
        }
        // A region to look in away from every maximum gives none.
        let away = pointing(toward(240.0, 10.0), 3.0);
        assert!(direction_peaks(&mut scan, &[away], &[]).is_empty());

        // A cone whose apex is away from the microphones, a ball, a mirrored
        // ball and a mirrored cone in another plane are refused.
        use ResponseError as E;
        let off: Region = Cone::new([0.0, 0.5, 0.0], u, 0.0, 0.1).unwrap().into();
        let ball: Region = Ball::new([1.0, 1.0, 0.0], 0.1).unwrap().into();
        let mirrored_ball: Region = Mirrored::new(
            Ball::new([1.0, 1.0, 0.5], 0.1).unwrap().into(),
            [0.0; 3],
            [0.0, 0.0, 1.0],
        )
        .unwrap()
        .into();
        let tilted: Region = Mirrored::new(
            Cone::new([0.0; 3], u, 0.0, 0.1).unwrap().into(),
            [0.0; 3],
            [0.0, 1.0, 0.0],
        )
        .unwrap()
        .into();
        let mut out = [blank(); 2];
        for (index, bad) in [off, ball, mirrored_ball, tilted].into_iter().enumerate() {
            assert_eq!(
                scan.peaks(&[], &[pointing(u, 1.0), bad], 0.0, &mut out),
                Err(E::Prior {
                    list: Priors::Discounted,
                    index: 1
                }),
                "{index}"
            );
            assert_eq!(
                scan.peaks(&[bad], &[], 0.0, &mut out),
                Err(E::Prior {
                    list: Priors::Look,
                    index: 0
                })
            );
            assert_eq!(
                scan.check_priors(&[bad], &[]),
                Err(E::Prior {
                    list: Priors::Look,
                    index: 0
                })
            );
        }
        assert_eq!(scan.check_priors(&[pointing(u, 1.0)], &[]), Ok(()));
        assert_eq!(out, [blank(); 2]);
        assert_eq!(scan.direction_of(&ball), Err(E::Place));
        assert_eq!(scan.direction_of(&pointing(u, 0.0)).unwrap(), u);
        assert_eq!(scan.direction_of(&pointing(image, 0.0)).unwrap(), u);
    }

    #[test]
    fn the_directions_scan_refuses_its_fields_and_scan_takes_the_one_a_layout_needs() {
        use ResponseError as E;
        let new = |layout: &Layout, points: usize| {
            DirectionScan::new(layout, &identity(4), &band(), &ONES, points).err()
        };
        for points in [0, 15, 16385] {
            assert_eq!(new(&square(), points), Some(E::Points { points }));
        }
        for points in [16, 16384] {
            assert!(new(&square(), points).is_none());
        }
        assert_eq!(new(&layout(), 16), Some(E::OnALine));
        assert_eq!(new(&layout(), 15), Some(E::Points { points: 15 }));
        assert_eq!(
            DirectionScan::new(&square(), &identity(3), &band(), &ONES, 15).err(),
            Some(E::CalibrationMics {
                expected: 4,
                got: 3
            })
        );

        let uneven = in_frames(&[
            [-3.0, 0.0, 0.0],
            [-1.2, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [3.8, 0.0, 0.0],
        ]);
        let on_line = Scan::new(&uneven, &identity(4), &band(), &ONES, POINTS).unwrap();
        assert!(on_line.line().is_some() && on_line.directions().is_none());
        assert_eq!(on_line.points(), POINTS);
        let on_square = Scan::new(&square(), &identity(4), &band(), &ONES, SQUARE_POINTS).unwrap();
        assert!(on_square.directions().is_some() && on_square.line().is_none());
        assert_eq!(
            Scan::new(&uneven, &identity(4), &band(), &ONES, 400).err(),
            Some(E::Points { points: 400 })
        );
        assert_eq!(
            Scan::new(&square(), &identity(4), &band(), &ONES, 15).err(),
            Some(E::Points { points: 15 })
        );

        // A scan hands on to the one it holds, its sighting included.
        let mut scan = Scan::new(&square(), &identity(4), &band(), &ONES, SQUARE_POINTS).unwrap();
        let u = toward(10.0, 30.0);
        let mics = source(&square(), &pointing(u, 0.0), FULL, 4096, 0.1, 3);
        scan.scan(&sums_of(&mics)).unwrap();
        let mut out = [blank(); 2];
        let n = scan.peaks(&[], &[], 0.3, &mut out).unwrap();
        assert!(n >= 1);
        let rectangle = |ahead| Extents::Rectangle {
            ahead,
            behind: 0.1,
            to_side: 0.2,
            from_side: 0.3,
        };
        let Region::Mirrored(m) = scan.sighted(&out[0], rectangle(0.4)).unwrap() else {
            panic!("not mirrored")
        };
        let Side::AngleBox(b) = m.side() else {
            panic!("not an angle box")
        };
        assert_eq!(Region::from(b).extents(), rectangle(0.4));
        assert_eq!(m.normal(), [0.0, 0.0, 1.0]);
        // Its `up` is toward the plane's normal across its axis.
        let axis = widen(b.axis());
        let rise = unit(sub([0.0, 0.0, 1.0], axis.map(|c| c * axis[2])));
        assert!(norm(sub(widen(b.up()), rise)) < 1e-6, "{b:?}");
        assert_eq!(
            scan.sighted(&out[0], rectangle(4.0)),
            Err(E::Region(RegionError::WidthOutOfRange))
        );
        let sides = Extents::Sides {
            toward_axis: 0.1,
            from_axis: 0.3,
        };
        assert_eq!(
            scan.sighted(&out[0], sides),
            Err(E::Region(RegionError::ExtentsOfAnotherShape))
        );
        assert_eq!(scan.sighted(&blank(), rectangle(0.4)), Err(E::Place));
        let mut line = Scan::new(&layout(), &identity(4), &band(), &ONES, POINTS).unwrap();
        let peak = Peak {
            place: at(66.0),
            value: 0.0,
            height: 1.0,
        };
        assert_eq!(
            line.sighted(&peak, sides).unwrap(),
            Region::from(Cone::sided([0.0; 3], [1.0, 0.0, 0.0], 66.0 * DEGREE, 0.1, 0.3).unwrap())
        );
        assert_eq!(
            line.sighted(&peak, rectangle(0.4)),
            Err(E::Region(RegionError::ExtentsOfAnotherShape))
        );
    }

    #[test]
    fn a_scan_hands_scatters_and_belonging_to_the_one_it_holds() {
        // Every prior list differs from the other, so arguments handed on in
        // the wrong place read otherwise; the outputs start apart, so one
        // left unwritten shows.
        let mut held = scan_of(&ONES, &identity(4));
        let mut scan = Scan::new(&layout(), &identity(4), &band(), &ONES, POINTS).unwrap();
        let places = [
            about_line(45.0, 7.0),
            about_line(120.0, 2.0),
            about_line(45.0, 1.0),
        ];
        let peaks = places.map(|place| Peak {
            place,
            value: 0.5,
            height: 1.0,
        });
        let own: Vec<Region> = [44.0, 118.0, 90.0, 80.0, 160.0, 125.0]
            .iter()
            .map(|&d| about_line(d, 0.0))
            .collect();
        let look = [about_line(40.0, 10.0), about_line(120.0, 6.0)];
        let discounted = [about_line(90.0, 5.0), about_line(118.0, 1.0)];
        let (mut expected, mut got) = ([Some(8); 6], [Some(9); 6]);
        held.belonging(&places, &own, &look, &discounted, &mut expected)
            .unwrap();
        scan.belonging(&places, &own, &look, &discounted, &mut got)
            .unwrap();
        assert_eq!(got, expected);
        assert_eq!(expected, [Some(0), None, None, None, None, Some(1)]);
        let (mut work, mut expected, mut got) =
            ([0.0; 6], [unwritten_at(-2.0); 3], [unwritten_at(-1.0); 3]);
        held.scatters(&peaks, &own, &[], &discounted, &mut work, &mut expected)
            .unwrap();
        scan.scatters(&peaks, &own, &[], &discounted, &mut work, &mut got)
            .unwrap();
        assert_eq!(got, expected);
        assert!(
            expected[..2]
                .iter()
                .all(|w| w.spread < std::f32::consts::PI)
        );

        let layout = square();
        let mut held = directions_of(&layout);
        let mut scan = Scan::new(&layout, &identity(4), &band(), &ONES, SQUARE_POINTS).unwrap();
        let place = |u: [f32; 3]| held.place(u, 0.0).unwrap();
        let places = [place(toward(0.0, 0.0)), place(toward(90.0, 0.0))];
        let peaks = places.map(|place| Peak {
            place,
            value: 0.5,
            height: 1.0,
        });
        let own: Vec<Region> = [
            toward(10.0, 0.5),
            toward(10.5, 0.0),
            toward(80.0, 0.0),
            toward(95.0, 5.0),
            toward(50.0, 60.0),
        ]
        .map(place)
        .into();
        let look = [
            pointing(toward(10.0, 0.0), 2.0),
            pointing(toward(80.0, 0.0), 1.0),
        ];
        let discounted = [pointing(toward(50.0, 60.0), 5.0)];
        let (mut expected, mut got) = ([Some(8); 5], [Some(9); 5]);
        held.belonging(&places, &own, &look, &discounted, &mut expected)
            .unwrap();
        scan.belonging(&places, &own, &look, &discounted, &mut got)
            .unwrap();
        assert_eq!(got, expected);
        assert_eq!(expected, [Some(0), Some(0), Some(1), None, None]);
        let (mut work, mut expected, mut got) =
            ([0.0; 5], [unwritten_at(-2.0); 2], [unwritten_at(-1.0); 2]);
        held.scatters(&peaks, &own, &[], &discounted, &mut work, &mut expected)
            .unwrap();
        scan.scatters(&peaks, &own, &[], &discounted, &mut work, &mut got)
            .unwrap();
        assert_eq!(got, expected);
        assert!(expected.iter().all(|w| w.spread < std::f32::consts::PI));
    }

    /// A scatter no call writes, its spread `spread`.
    fn unwritten_at(spread: f32) -> Scatter {
        Scatter { spread, looks: 7 }
    }

    #[test]
    fn opposite_sources_on_the_square_are_both_shown() {
        // Opposite sources on an axis of the square's symmetry: the pull
        // each has on the other cancels there by that symmetry, so this
        // holds that the map shows both and nothing of the pull.
        let layout = square();
        let mut scan = directions_of(&layout);
        let (a, b) = (toward(0.0, 0.0), toward(180.0, 0.0));
        scan.scan(&two_summed(
            &layout,
            &band(),
            (pointing(a, 0.0), 0.1, 5),
            (pointing(b, 0.0), 0.1, 6),
        ))
        .unwrap();
        let found_peaks = direction_peaks(&mut scan, &[], &[]);
        assert!(found_peaks.len() >= 2, "{found_peaks:?}");
        let two: Vec<[f32; 3]> = found_peaks[..2]
            .iter()
            .map(|p| found(&mut scan, p))
            .collect();
        for p in &found_peaks[..2] {
            assert!(matches!(p.place, Region::Mirrored(_)));
        }
        // Measured: each 0.02° off.
        let near = |u: [f32; 3]| two.iter().any(|&d| apart_deg(d, u) < 5.0);
        assert!(near(a) && near(b), "{two:?}");
    }

    #[test]
    fn sources_along_two_sides_of_the_square_are_pulled_together_and_out_of_the_plane() {
        // These are the pull's figures on a square shorter than the
        // wavelength over most of the band, not an accuracy.
        let layout = square();
        let mut scan = directions_of(&layout);
        let (a, b) = (toward(0.0, 0.0), toward(90.0, 0.0));
        // At one level. Measured: 30.1° and 28.9° off, n · u 0.48 and 0.47.
        scan.scan(&two_summed(
            &layout,
            &band(),
            (pointing(a, 0.0), 0.1, 5),
            (pointing(b, 0.0), 0.1, 6),
        ))
        .unwrap();
        let found_peaks = direction_peaks(&mut scan, &[], &[]);
        assert!(found_peaks.len() >= 2, "{found_peaks:?}");
        // Fewer peaks asked for are the first of these: a maximum is moved
        // off the grid as it is visited, and the visits stop at the last.
        for count in 1..found_peaks.len() {
            let mut fewer = vec![blank(); count];
            let n = scan.peaks(&[], &[], 15.0 * DEGREE, &mut fewer).unwrap();
            assert_eq!(fewer[..n], found_peaks[..count]);
        }
        let two: Vec<[f32; 3]> = found_peaks[..2]
            .iter()
            .map(|p| found(&mut scan, p))
            .collect();
        let (near_a, near_b) = if apart_deg(two[0], a) < apart_deg(two[1], a) {
            (two[0], two[1])
        } else {
            (two[1], two[0])
        };
        for (got, want) in [(near_a, a), (near_b, b)] {
            let off = apart_deg(got, want);
            assert!((20.0..=34.0).contains(&off), "{two:?}");
            assert!(got[2] >= 0.25, "{two:?}");
        }

        // The `e_2` source at 0.6 of the other's power. Measured: the louder
        // 17.5° off; the one other maximum 176.1° from it, where nothing
        // sounds, 86.1° from the quieter, at height 0.07.
        scan.scan(&two_summed(
            &layout,
            &band(),
            (pointing(a, 0.0), 0.1, 5),
            (pointing(b, 0.0), 0.06, 6),
        ))
        .unwrap();
        let found_peaks = direction_peaks(&mut scan, &[], &[]);
        let first = found(&mut scan, &found_peaks[0]);
        assert!(apart_deg(first, a) < 22.0, "{first:?}");
        for p in &found_peaks {
            let got = found(&mut scan, p);
            assert!(apart_deg(got, b) >= 30.0, "{got:?}");
        }
    }

    #[test]
    fn scatters_and_belonging_on_the_square() {
        let layout = square();
        let mut scan = directions_of(&layout);
        let place = |u: [f32; 3], half: f32| scan.place(u, half * DEGREE).unwrap();
        let peaks = [
            Peak {
                place: place(toward(0.0, 0.0), 0.0),
                value: 0.5,
                height: 1.0,
            },
            Peak {
                place: place(toward(90.0, 0.0), 0.0),
                value: 0.4,
                height: 0.5,
            },
        ];
        // Own places that agree with one another at 10° from the first peak,
        // two by the second, one discounted, one below the plane.
        let own: Vec<Region> = vec![
            place(toward(10.0, 0.5), 0.0),
            place(toward(10.5, 0.0), 0.0),
            place(toward(9.5, 0.0), 0.0),
            place(toward(10.0, -0.5), 0.0),
            pointing(toward(80.0, -5.0), 0.0),
            place(toward(95.0, 5.0), 0.0),
            place(toward(50.0, 60.0), 0.0),
        ];
        let mut work = [0.0; 7];
        let mut out = [NO_SCATTER; 2];
        scan.scatters(&peaks, &own, &[], &[], &mut work, &mut out)
            .unwrap();
        // The first peak's own places' middle is 10° off it, more than their
        // spread.
        assert!(
            (out[0].spread / DEGREE - 10.0).abs() < 0.6,
            "{}",
            out[0].spread / DEGREE
        );
        assert_eq!(out.map(|s| s.looks), [4, 3]);
        let discounted = [pointing(toward(50.0, 60.0), 5.0)];
        scan.scatters(&peaks, &own, &[], &discounted, &mut work, &mut out)
            .unwrap();
        assert_eq!(out.map(|s| s.looks), [4, 2]);
        let mut belong = [None; 7];
        scan.belonging(&peaks.map(|p| p.place), &own, &[], &[], &mut belong)
            .unwrap();
        assert_eq!(
            belong,
            [
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(1),
                Some(1),
                Some(1)
            ]
        );
        let discounted = [pointing(toward(50.0, 60.0), 5.0)];
        scan.belonging(&peaks.map(|p| p.place), &own, &[], &discounted, &mut belong)
            .unwrap();
        assert_eq!(belong[6], None);
        let look = [pointing(toward(10.0, 0.0), 2.0)];
        scan.belonging(&peaks.map(|p| p.place), &own, &look, &[], &mut belong)
            .unwrap();
        assert_eq!(
            belong,
            [Some(0), Some(0), Some(0), Some(0), None, None, None]
        );
        // Under that look none of the second peak's own places is allowed:
        // the whole range.
        scan.scatters(&peaks, &own, &look, &[], &mut work, &mut out)
            .unwrap();
        assert_eq!(
            out[1],
            Scatter {
                spread: std::f32::consts::PI,
                looks: 0
            }
        );
        // One own place alone: one look, and the whole range.
        scan.scatters(&peaks, &own[5..6], &[], &[], &mut work, &mut out)
            .unwrap();
        assert_eq!(
            out[1],
            Scatter {
                spread: std::f32::consts::PI,
                looks: 1
            }
        );
        // A tie goes to the first.
        let tied = [peaks[0].place, peaks[0].place];
        scan.belonging(&tied, &own[..1], &[], &[], &mut belong[..1])
            .unwrap();
        assert_eq!(belong[0], Some(0));

        // Refusals write nothing.
        use ResponseError as E;
        let mut kept = [Some(7); 7];
        let ball: Region = Ball::new([1.0, 0.0, 0.0], 0.0).unwrap().into();
        let wide: Region = Cone::new([0.0; 3], [1.0, 0.0, 0.0], 0.3, 0.0)
            .unwrap()
            .into();
        assert_eq!(
            scan.belonging(&[ball], &own, &[], &[], &mut kept),
            Err(E::Peak { index: 0 })
        );
        let mut odd = own.clone();
        odd[5] = wide;
        assert_eq!(
            scan.belonging(&[peaks[0].place], &odd, &[], &[], &mut kept),
            Err(E::Own { index: 5 })
        );
        assert_eq!(
            scan.belonging(&[], &own, &[], &[ball], &mut kept),
            Err(E::Prior {
                list: Priors::Discounted,
                index: 0
            })
        );
        assert_eq!(
            scan.belonging(&[], &own, &[], &[], &mut kept[..6]),
            Err(E::Count {
                expected: 7,
                got: 6
            })
        );
        assert_eq!(kept, [Some(7); 7]);
        let mut scatters = [NO_SCATTER; 2];
        assert_eq!(
            scan.scatters(&peaks, &odd, &[], &[], &mut work, &mut scatters),
            Err(E::Own { index: 5 })
        );
        assert_eq!(
            scan.scatters(&peaks, &own, &[], &[], &mut work[..6], &mut scatters),
            Err(E::Count {
                expected: 7,
                got: 6
            })
        );
        assert_eq!(scatters, [NO_SCATTER; 2]);
    }

    /// Sums of `band` in which pair `p` holds a value in its bin `b`, counted
    /// from the band's first, where `holds(p, b)`, and nothing elsewhere.
    fn held(band: &PairBand, holds: impl Fn(usize, usize) -> bool) -> PairSums {
        let bins = band.bins();
        let values: Vec<Complex> = (0..band.len())
            .map(|at| {
                if holds(at / bins, at % bins) {
                    Complex::new(1.0, 0.0)
                } else {
                    Complex::ZERO
                }
            })
            .collect();
        let mut sums = PairSums::new(band);
        sums.set(&values, 1).unwrap();
        sums
    }

    /// The model `m` written out for [`band`], every pair holding every
    /// bin, pair `p` weighted `weights[p]` with the difference of delays
    /// `d(p)` frames.
    fn brute(weights: &[f32], d: impl Fn(usize) -> f64) -> f64 {
        let band = band();
        let first = band.first_bin();
        let mut total = 0.0;
        let mut weight = 0.0;
        for (p, &w) in weights.iter().enumerate() {
            let w = f64::from(w);
            weight += w;
            for k in first..first + band.bins() {
                total += w * (PI * k as f64 / BLOCK as f64 * d(p)).cos();
            }
        }
        total / (weight * band.bins() as f64)
    }

    /// The first `x` stepped by `step` from 0 at which `m(x)` is below
    /// one half, the last step held at `limit`; `None` where none is.
    fn brute_edge(m: impl Fn(f64) -> f64, step: f64, limit: f64) -> Option<f64> {
        let mut x = 0.0;
        while x < limit {
            x = (x + step).min(limit);
            if m(x) < 0.5 {
                return Some(x);
            }
        }
        None
    }

    /// A resolution no call writes, to show where one was.
    const UNWRITTEN: Resolution = Resolution {
        lobe: Extents::Metres(-1.0),
        merge: None,
    };

    /// The resolutions of the tested line, weighted `weights`, for `sums`,
    /// at peaks at `degrees` from the line.
    fn line_resolutions(weights: &[f32], sums: &PairSums, degrees: &[f32]) -> Vec<Resolution> {
        let mut scan = scan_of(weights, &identity(4));
        scan.scan(sums).unwrap();
        let peaks: Vec<Peak> = degrees
            .iter()
            .map(|&d| Peak {
                place: at(d),
                ..blank()
            })
            .collect();
        let mut out = vec![UNWRITTEN; peaks.len()];
        scan.resolutions(&peaks, &mut out).unwrap();
        out
    }

    /// The lobes of the tested line, as [`line_resolutions`] reads them.
    fn line_floors(weights: &[f32], sums: &PairSums, degrees: &[f32]) -> Vec<Extents> {
        line_resolutions(weights, sums, degrees)
            .iter()
            .map(|r| r.lobe)
            .collect()
    }

    /// A line's floor's two sides, toward the line's axis and away from it.
    fn sides(floor: &Extents) -> (f32, f32) {
        let Extents::Sides {
            toward_axis,
            from_axis,
        } = *floor
        else {
            panic!("{floor:?} has no two sides");
        };
        (toward_axis, from_axis)
    }

    /// A plane's floor's four extents: ahead, behind, to the side and from
    /// it.
    fn four(floor: &Extents) -> [f32; 4] {
        let Extents::Rectangle {
            ahead,
            behind,
            to_side,
            from_side,
        } = *floor
        else {
            panic!("{floor:?} is no rectangle");
        };
        [ahead, behind, to_side, from_side]
    }

    /// Of the tested line weighted `weights`, every pair holding every bin,
    /// the brute-force lobe at `degrees`: `(θ - θ_lo, θ_hi - θ)`, degrees.
    fn brute_line(weights: &[f32], degrees: f64) -> (f64, f64) {
        let layout = layout();
        let lengths: Vec<f64> = band()
            .pairs()
            .iter()
            .map(|&(i, j)| layout.travel(i, j))
            .collect();
        let reach = brute_edge(|x| brute(weights, |p| lengths[p] * x), 1e-5, 2.0).unwrap_or(2.0);
        let theta = degrees.to_radians();
        let lo = (theta.cos() + reach).min(1.0).acos();
        let hi = (theta.cos() - reach).max(-1.0).acos();
        ((theta - lo).to_degrees(), (hi - theta).to_degrees())
    }

    /// The wider of a line's floor's two sides, in degrees.
    fn wider_deg(floor: &Extents) -> f64 {
        let (toward, from) = sides(floor);
        f64::from(toward.max(from) / DEGREE)
    }

    #[test]
    fn the_model_reads_one_at_the_peak_where_every_weighted_pair_holds_every_bin() {
        let band = band();
        let mut scan = scan_of(&ONES, &identity(4));
        scan.scan(&held(&band, |_, _| true)).unwrap();
        assert!((scan.response().model(|_, _| 0.0) - 1.0).abs() < 1e-12);
        // Pair 0 holds nothing and pair 1 the lower bins alone; the others
        // hold every bin, so `K_s` is every bin.
        let lower = 59;
        let some = held(&band, |p, b| p > 1 || (p == 1 && b < lower));
        scan.scan(&some).unwrap();
        let share = (4.0 + lower as f64 / band.bins() as f64) / 6.0;
        assert!((scan.response().model(|_, _| 0.0) - share).abs() < 1e-12);
        let mut weighted = scan_of(&[3.0, 1.0, 1.0, 1.0, 1.0, 1.0], &identity(4));
        weighted.scan(&held(&band, |p, _| p != 0)).unwrap();
        assert!((weighted.response().model(|_, _| 0.0) - 5.0 / 8.0).abs() < 1e-12);
    }

    /// The outer pair alone, every bin of the band: the floor at broadside
    /// is the brute-force model's, `asin(Δ_h)`, its two sides equal, and a
    /// peak at `θ` has the floor of one at `pi - θ` with its two sides
    /// changed over.
    #[test]
    fn a_lines_floor_at_broadside_is_the_models_lobe_and_symmetric() {
        let sums = held(&band(), |_, _| true);
        let floors = line_floors(&OUTER, &sums, &[90.0, 20.0, 160.0, 50.0, 130.0, 0.0, 180.0]);
        let (lo, hi) = brute_line(&OUTER, 90.0);
        assert!((lo - hi).abs() < 1e-9);
        let (toward, from) = sides(&floors[0]);
        assert!((toward - from).abs() < 1e-5, "{floors:?}");
        let broadside = wider_deg(&floors[0]);
        assert!((broadside - hi).abs() < 0.01, "{broadside} {hi}");
        assert!((13.0..16.0).contains(&broadside), "{broadside}");
        for pair in floors[1..].chunks(2) {
            let ((a, b), (c, d)) = (sides(&pair[0]), sides(&pair[1]));
            assert!((a - d).abs() < 1e-5 && (b - c).abs() < 1e-5, "{pair:?}");
        }
    }

    /// The outer pair alone, every bin of the band: the floor's wider side
    /// at 30°, 150° and 0° is above the floor at 90°, and at 60°, where the
    /// lobe stops short of the end, at 35°, where it reaches the end and the
    /// side toward it is the angle from it, and at 10°, where the side
    /// toward broadside is the wider, each side is the brute-force model's,
    /// `θ - θ_lo` and `θ_hi - θ`.
    #[test]
    fn a_lines_floor_is_wider_toward_its_ends_than_at_broadside() {
        let sums = held(&band(), |_, _| true);
        let floors = line_floors(&OUTER, &sums, &[90.0, 30.0, 150.0, 0.0, 60.0, 35.0, 10.0]);
        for floor in &floors[1..4] {
            assert!(
                wider_deg(floor) > wider_deg(&floors[0]),
                "{floor:?} {:?}",
                floors[0]
            );
        }
        let check = |floor: &Extents, degrees: f64| {
            let (lo, hi) = brute_line(&OUTER, degrees);
            let (toward, from) = sides(floor);
            let (toward, from) = (f64::from(toward / DEGREE), f64::from(from / DEGREE));
            assert!(
                (toward - lo).abs() < 0.01 && (from - hi).abs() < 0.01,
                "{degrees}: {toward} {from} {lo} {hi}"
            );
            (lo, hi)
        };
        // At 60° the side toward the nearer end is the wider.
        let (lo, hi) = check(&floors[4], 60.0);
        assert!(lo < 60.0 - 1e-6 && lo > hi, "{lo} {hi}");
        let (lo, hi) = check(&floors[5], 35.0);
        assert!((lo - 35.0).abs() < 1e-9 && lo > hi, "{lo} {hi}");
        assert_eq!(sides(&floors[5]).0, 35.0 * DEGREE, "the peak's own angle");
        let (lo, hi) = check(&floors[6], 10.0);
        assert!((lo - 10.0).abs() < 1e-9 && hi > lo, "{lo} {hi}");
        check(&floors[3], 0.0);
    }

    #[test]
    fn sums_of_the_lower_half_of_the_band_give_a_wider_floor() {
        let all = held(&band(), |_, _| true);
        let lower = held(&band(), |_, b| b < 55);
        for weights in [OUTER, ONES] {
            let whole = line_floors(&weights, &all, &[90.0, 60.0]);
            let low = line_floors(&weights, &lower, &[90.0, 60.0]);
            assert!(
                wider_deg(&low[0]) > 1.5 * wider_deg(&whole[0]),
                "{whole:?} {low:?}"
            );
            assert!(
                wider_deg(&low[1]) > wider_deg(&whole[1]),
                "{whole:?} {low:?}"
            );
        }
    }

    /// Each kept pair's length along the tested line, in frames.
    fn lengths() -> Vec<f64> {
        let layout = layout();
        band()
            .pairs()
            .iter()
            .map(|&(i, j)| layout.travel(i, j))
            .collect()
    }

    /// `k` written out for [`band`], every pair holding every bin, pair `p`
    /// weighted `weights[p]` with `a(p)` frames per unit of the coordinate.
    fn brute_bend(weights: &[f32], a: impl Fn(usize) -> f64, x: f64) -> f64 {
        let band = band();
        let first = band.first_bin();
        let mut total = 0.0;
        for (p, &w) in weights.iter().enumerate() {
            for k in first..first + band.bins() {
                let omega = PI * k as f64 / BLOCK as f64;
                total += f64::from(w) * a(p) * a(p) * omega * omega * (omega * a(p) * x).cos();
            }
        }
        total
    }

    /// The first `x` stepped by `step` from 0 at which `bend(x)` is below
    /// 0, 2 where none is.
    fn brute_reach(bend: impl Fn(f64) -> f64, step: f64) -> f64 {
        let mut x = 0.0;
        while x < 2.0 {
            x = (x + step).min(2.0);
            if bend(x) < 0.0 {
                return x;
            }
        }
        2.0
    }

    /// The brute-force merge reach of the tested line weighted `weights`,
    /// every pair holding every bin, in the cosine.
    fn brute_line_reach(weights: &[f32]) -> f64 {
        let lengths = lengths();
        brute_reach(|x| brute_bend(weights, |p| lengths[p], x), 1e-5)
    }

    /// The two sides, in degrees, of the merge reach `x_m` at `degrees`.
    fn merge_sides(reach: f64, degrees: f64) -> (f64, f64) {
        let theta = degrees.to_radians();
        let c = theta.cos();
        let x = reach.min(1.0 - c.abs());
        (
            (theta - (c + x).min(1.0).acos()).to_degrees(),
            ((c - x).max(-1.0).acos() - theta).to_degrees(),
        )
    }

    fn sides_deg(extents: &Extents) -> (f64, f64) {
        let (toward, from) = sides(extents);
        (f64::from(toward / DEGREE), f64::from(from / DEGREE))
    }

    #[test]
    fn the_public_model_on_a_line_is_the_written_out_model() {
        let lengths = lengths();
        for weights in [OUTER, ONES] {
            let mut scan = scan_of(&weights, &identity(4));
            scan.scan(&held(&band(), |_, _| true)).unwrap();
            assert!((scan.model(0.0) - 1.0).abs() < 1e-12);
            for x in [0.0, 0.05, 0.2484, 0.3, 0.7, 1.3, 2.0] {
                let want = brute(&weights, |p| lengths[p] * x);
                assert!((scan.model(x) - want).abs() < 1e-9, "{x}");
                assert_eq!(scan.model(-x), scan.model(x));
            }
        }
    }

    #[test]
    fn the_public_model_of_directions_is_the_written_out_model_and_reads_the_plane_alone() {
        let layout = square();
        let mut scan = directions_of(&layout);
        scan.scan(&held(&band(), |_, _| true)).unwrap();
        let pairs = band().pairs().to_vec();
        let offsets = scan.offsets.clone();
        for moved in [[0.1, 0.0, 0.0], [0.3, -0.2, 0.0], [-0.5, 0.4, 0.0]] {
            let want = brute(&ONES, |p| {
                let (i, j) = pairs[p];
                dot(sub(offsets[i], offsets[j]), moved)
            });
            assert!((scan.model(moved) - want).abs() < 1e-9, "{moved:?}");
            let lifted = [moved[0], moved[1], 0.8];
            assert_eq!(scan.model(lifted), scan.model(moved));
        }
    }

    /// `bend` is `-m''`: against a central difference of the model, both
    /// weightings, on sums holding every bin, the lower 55 and alternate
    /// bins by pair, to 1e-5 of the size of `bend`.
    #[test]
    fn bend_is_the_models_curvature() {
        let fillings = [
            held(&band(), |_, _| true),
            held(&band(), |_, b| b < 55),
            held(&band(), |p, b| (p + b) % 2 == 0),
        ];
        for (weights, sums) in [OUTER, ONES]
            .into_iter()
            .flat_map(|w| fillings.iter().map(move |s| (w, s)))
        {
            let mut scan = scan_of(&weights, &identity(4));
            scan.scan(sums).unwrap();
            let along = scan.along.clone();
            let bend = |x: f64| scan.response.bend(|i, j| along[i] - along[j], x);
            let size = bend(0.0);
            let h = 1e-4;
            for x in [0.0, 0.1, 0.25, 0.2856, 0.4, 0.9] {
                let second =
                    (scan.model(x + h) - 2.0 * scan.model(x) + scan.model(x - h)) / (h * h);
                let want = -second;
                assert!(
                    (bend(x) - want).abs() < 1e-5 * size,
                    "{x}: {} {want}",
                    bend(x)
                );
            }
        }
    }

    /// The outer pair alone, every bin: at broadside both sides are
    /// `asin(x_m)`, `x_m` the brute-force first zero of `k`, between 16°
    /// and 17.5°; at 60° each side is the formula's of the brute-force
    /// reach, the side toward the nearer end the wider; a peak at `θ` has
    /// the sides of one at `pi - θ` changed over.
    #[test]
    fn a_lines_merge_reach_is_the_models_first_inflection() {
        for weights in [OUTER, ONES] {
            let reach = brute_line_reach(&weights);
            let got = line_resolutions(
                &weights,
                &held(&band(), |_, _| true),
                &[90.0, 60.0, 120.0, 45.0, 135.0],
            );
            let merges: Vec<Extents> = got.iter().map(|r| r.merge.unwrap()).collect();
            let (toward, from) = sides(&merges[0]);
            assert!((toward - from).abs() < 1e-6, "{merges:?}");
            assert!(
                (f64::from(toward).sin() - reach).abs() < 1e-4,
                "{toward} {reach}"
            );
            if weights == OUTER {
                assert!((0.2856 - reach).abs() < 1e-4, "{reach}");
                assert!((16.0..17.5).contains(&(toward / DEGREE)), "{toward}");
            }
            let (lo, hi) = merge_sides(reach, 60.0);
            let (toward, from) = sides_deg(&merges[1]);
            assert!(
                (toward - lo).abs() < 0.01 && (from - hi).abs() < 0.01,
                "{toward} {from} {lo} {hi}"
            );
            assert!(toward > from);
            for pair in merges[1..].chunks(2) {
                let ((a, b), (c, d)) = (sides(&pair[0]), sides(&pair[1]));
                assert!((a - d).abs() < 1e-5 && (b - c).abs() < 1e-5, "{pair:?}");
            }
        }
    }

    /// Where the reach passes the nearer end, the side toward it is the
    /// peak's angle and the other side is the mirror source's,
    /// `acos(2c - 1) - θ`; at either end both sides are 0.
    #[test]
    fn a_lines_merge_reach_is_held_on_both_sides_by_the_nearer_end() {
        let got = line_resolutions(
            &OUTER,
            &held(&band(), |_, _| true),
            &[30.0, 10.0, 0.0, 180.0, 170.0],
        );
        for (resolution, degrees) in got.iter().zip([30.0f64, 10.0]) {
            let merge = resolution.merge.unwrap();
            let theta = degrees.to_radians();
            let (toward, from) = sides_deg(&merge);
            assert_eq!(sides(&merge).0, degrees as f32 * DEGREE, "{merge:?}");
            let other = ((2.0 * theta.cos() - 1.0).acos() - theta).to_degrees();
            assert!((from - other).abs() < 0.01, "{toward} {from} {other}");
        }
        // The place of a peak at either end reads its angle within the
        // `f32` rounding of its cone.
        for resolution in &got[2..4] {
            let (toward, from) = sides(&resolution.merge.unwrap());
            assert!(toward < 1e-6 && from < 1e-6, "{toward} {from}");
        }
        let (toward, from) = sides(&got[4].merge.unwrap());
        assert!(toward < from && (from - 10.0 * DEGREE).abs() < 1e-5);
    }

    #[test]
    fn sums_of_the_lower_half_of_the_band_give_a_wider_merge_reach() {
        let all = held(&band(), |_, _| true);
        let lower = held(&band(), |_, b| b < 55);
        for weights in [OUTER, ONES] {
            let whole = line_resolutions(&weights, &all, &[90.0, 60.0]);
            let low = line_resolutions(&weights, &lower, &[90.0, 60.0]);
            for (w, l) in whole.iter().zip(&low) {
                let (w, l) = (sides(&w.merge.unwrap()), sides(&l.merge.unwrap()));
                assert!(l.0 > w.0 && l.1 > w.1, "{w:?} {l:?}");
            }
        }
    }

    /// With `K_s = 0` the lobe is the whole range and the merge reach is the
    /// widest pair about the peak: 90° either side at broadside, 60° and 30°
    /// at 60°, none at the end.
    #[test]
    fn with_no_bins_the_merge_reach_is_the_widest_pair_there_is() {
        let none = PairSums::new(&band());
        let got = line_resolutions(&OUTER, &none, &[90.0, 60.0, 0.0]);
        let want = [(90.0, 90.0), (60.0, 30.0), (0.0, 0.0)];
        for (resolution, (toward, from)) in got.iter().zip(want) {
            let (t, f) = sides_deg(&resolution.merge.unwrap());
            // At broadside the cosine of an `f32` right angle is not 0, and
            // the far end's mirror source lies a few hundredths of a degree
            // short of the axis.
            assert!(
                (t - toward).abs() < 0.05 && (f - from).abs() < 0.05,
                "{t} {f}"
            );
        }
        assert_eq!(
            got[1].lobe,
            Extents::Sides {
                toward_axis: 60.0 * DEGREE,
                from_axis: (PI - f64::from(60.0 * DEGREE)) as f32,
            }
        );
    }

    /// The tested line's sums of two sources at cosines `c ± half`, each
    /// value a unit phasor of one source or the sum of both, by `fill(p, b)`:
    /// 0 for the first alone, 1 for the second alone, 2 for both.
    fn two_built(c: f64, half: f64, fill: impl Fn(usize, usize) -> u8) -> PairSums {
        let place = |cosine: f64| at(cosine.acos() as f32 / DEGREE);
        built_of(&layout(), &place(c - half), &place(c + half), fill)
    }

    /// [`band`]'s sums on `layout` of two sources at the places `first` and
    /// `second`, filled as [`two_built`] fills them.
    fn built_of(
        layout: &Layout,
        first: &Region,
        second: &Region,
        fill: impl Fn(usize, usize) -> u8,
    ) -> PairSums {
        let band = band();
        let bins = band.bins();
        let arrivals = |place: &Region| {
            let mut out = vec![
                Arrival {
                    advance: 0.0,
                    gain: 1.0
                };
                4
            ];
            layout.arrivals(place, &mut out).unwrap();
            out
        };
        let (a, b) = (arrivals(first), arrivals(second));
        let values: Vec<Complex> = (0..band.len())
            .map(|index| {
                let (p, k) = (index / bins, index % bins);
                let (i, j) = band.pairs()[p];
                let omega = PI * (band.first_bin() + k) as f64 / BLOCK as f64;
                let phasor = |arr: &[Arrival]| {
                    let (s, c) = (omega * (arr[i].advance - arr[j].advance)).sin_cos();
                    (c, s)
                };
                let (one, two) = (phasor(&a), phasor(&b));
                let (re, im) = match fill(p, k) {
                    0 => one,
                    1 => two,
                    _ => (one.0 + two.0, one.1 + two.1),
                };
                Complex::new(re as f32, im as f32)
            })
            .collect();
        let mut sums = PairSums::new(&band);
        sums.set(&values, 1).unwrap();
        sums
    }

    /// The local maxima of the response of the sums last scanned, read in
    /// steps of 0.001 in the cosine from `lo` to `hi`.
    fn maxima_between(scan: &mut LineScan, lo: f64, hi: f64) -> usize {
        let steps = ((hi - lo) / 0.001).round() as usize;
        let v: Vec<f32> = (0..=steps)
            .map(|s| {
                let c = (lo + s as f64 * 0.001).clamp(-1.0, 1.0);
                scan.response_mut()
                    .at(&at(c.acos() as f32 / DEGREE))
                    .unwrap()
            })
            .collect();
        v.windows(3).filter(|w| w[1] > w[0] && w[1] >= w[2]).count()
    }

    /// The merge reach the tested line weighted `weights` states for
    /// `sums`, in the cosine: the sine of its side at broadside.
    fn stated_reach(weights: &[f32], sums: &PairSums) -> f64 {
        let got = line_resolutions(weights, sums, &[90.0]);
        f64::from(sides(&got[0].merge.unwrap()).0).sin()
    }

    /// Two sources either side of a middle at 0.9 of the stated separation
    /// make one maximum, and at 1.1 two: even bins one source's and odd the
    /// other's, and both in every bin at equal power, for the outer pair
    /// and for every pair.
    #[test]
    fn two_sources_in_built_sums_merge_under_the_stated_separation() {
        let reach_of = |w: &[f32]| stated_reach(w, &held(&band(), |_, _| true));
        for weights in [OUTER, ONES] {
            let reach = reach_of(&weights);
            let fills: [fn(usize, usize) -> u8; 2] = [|_, b| (b % 2) as u8, |_, _| 2];
            for fill in fills {
                for (share, want) in [(0.9, 1), (1.1, 2)] {
                    let half = share * reach;
                    let mut scan = scan_of(&weights, &identity(4));
                    scan.scan(&two_built(0.0, half, fill)).unwrap();
                    let got = maxima_between(&mut scan, -half - 0.1, half + 0.1);
                    assert_eq!(got, want, "{weights:?} {share}");
                }
            }
        }
    }

    /// Two generated sources over the whole band at one level, their sums
    /// added, either side of broadside and of 60°, outer pair: one maximum
    /// at 0.9 of the stated separation, two at 1.1.
    #[test]
    fn two_generated_sources_merge_under_the_stated_separation() {
        let line = layout();
        let reach = stated_reach(&OUTER, &held(&band(), |_, _| true));
        for c in [0.0f64, 0.5] {
            for (share, want) in [(0.9, 1), (1.1, 2)] {
                let half = share * reach;
                let place = |cosine: f64| at(cosine.acos() as f32 / DEGREE);
                let sums = two_summed(
                    &line,
                    &band(),
                    (place(c - half), 0.1, 5),
                    (place(c + half), 0.1, 6),
                );
                let mut scan = scan_of(&OUTER, &identity(4));
                scan.scan(&sums).unwrap();
                let got = maxima_between(&mut scan, c - half - 0.1, c + half + 0.1);
                assert_eq!(got, want, "{c} {share}");
            }
        }
    }

    /// The cosines at which `extents`, two sides about the line's angle of
    /// `peak`, end: toward the axis, then from it.
    fn ends(scan: &LineScan, peak: &Peak, extents: &Extents) -> (f64, f64) {
        let theta = f64::from(cone_angle(&peak.place, scan.line));
        let (toward, from) = sides(extents);
        (
            (theta - f64::from(toward)).cos(),
            (theta + f64::from(from)).cos(),
        )
    }

    /// The first peak of the tested line, outer pair, over `sums`, with its
    /// lobe and its extents as observed, and the scan.
    fn observed_first(sums: &PairSums) -> (LineScan, Peak, Extents, Extents) {
        let mut scan = scan_of(&OUTER, &identity(4));
        scan.scan(sums).unwrap();
        let peak = peaks(&mut scan, &[], &[], 15.0)[0];
        let (mut resolved, mut seen) = ([UNWRITTEN], [Extents::Metres(-1.0)]);
        scan.resolutions(&[peak], &mut resolved).unwrap();
        scan.observed(&[peak], &mut seen).unwrap();
        (scan, peak, resolved[0].lobe, seen[0])
    }

    /// One generated source at broadside and at 60°: the peak as observed
    /// ends, on each side, within one grid step in the cosine of where its
    /// lobe ends.
    #[test]
    fn a_point_sources_peak_is_the_lobe() {
        let step = 2.0 / (POINTS - 1) as f64;
        for degrees in [90.0f32, 60.0] {
            let mics = source(&layout(), &at(degrees), FULL, 8192, 0.1, 5);
            let (scan, peak, lobe, seen) = observed_first(&sums_of(&mics));
            let (lobe_lo, lobe_hi) = ends(&scan, &peak, &lobe);
            let (lo, hi) = ends(&scan, &peak, &seen);
            for (got, want) in [(lo, lobe_lo), (hi, lobe_hi)] {
                assert!(
                    (got - want).abs() <= step + 1e-5,
                    "{degrees}: {seen:?} {lobe:?}"
                );
            }
        }
    }

    /// Two generated sources at one level either side of broadside, at 0.9
    /// of the merge separation, make one peak, which as observed is wider
    /// than its lobe by more than a grid step on a side.
    #[test]
    fn two_sources_in_one_peak_are_observed_wider_than_the_lobe() {
        let step = 2.0 / (POINTS - 1) as f64;
        let half = 0.9 * stated_reach(&OUTER, &held(&band(), |_, _| true));
        let place = |cosine: f64| at(cosine.acos() as f32 / DEGREE);
        let sums = two_summed(
            &layout(),
            &band(),
            (place(-half), 0.1, 5),
            (place(half), 0.1, 6),
        );
        let (scan, peak, lobe, seen) = observed_first(&sums);
        let (lobe_lo, lobe_hi) = ends(&scan, &peak, &lobe);
        let (lo, hi) = ends(&scan, &peak, &seen);
        assert!(
            lo - lobe_lo > step || lobe_hi - hi > step,
            "{seen:?} {lobe:?}"
        );
    }

    /// A generated source 10° from the line's axis: its peak as observed
    /// does not fall to half before the line's end on that side, and states
    /// that side to the end, as its lobe does.
    #[test]
    fn a_peak_near_the_lines_end_is_observed_to_the_end() {
        let mics = source(&layout(), &at(10.0), FULL, 8192, 0.1, 5);
        let (_, peak, lobe, seen) = observed_first(&sums_of(&mics));
        let theta = cone_angle(&peak.place, layout().line().unwrap());
        assert_eq!(sides(&seen).0, theta, "{seen:?}");
        assert_eq!(sides(&lobe).0, theta, "{lobe:?}");
        assert!(sides(&seen).1 < PI as f32 - theta, "{seen:?}");
    }

    /// Two peaks the map does not part at half height, even bins one
    /// source's and odd the other's at 1.1 of the merge separation about
    /// broadside: each as observed reaches past the other's place.
    #[test]
    fn two_peaks_not_apart_at_half_height_each_reach_past_the_other() {
        let half = 1.1 * stated_reach(&OUTER, &held(&band(), |_, _| true));
        let mut scan = scan_of(&OUTER, &identity(4));
        scan.scan(&two_built(0.0, half, |_, b| (b % 2) as u8))
            .unwrap();
        let found = peaks(&mut scan, &[], &[], 5.0);
        assert!(found.len() >= 2, "{found:?}");
        let two = [found[0], found[1]];
        let mut seen = [Extents::Metres(-1.0); 2];
        scan.observed(&two, &mut seen).unwrap();
        let cosines = two.map(|p| f64::from(cone_angle(&p.place, scan.line)).cos());
        for (q, other) in [(0, 1), (1, 0)] {
            let (lo, hi) = ends(&scan, &two[q], &seen[q]);
            assert!(
                lo > cosines[other] || hi < cosines[other],
                "{q}: {seen:?} {cosines:?}"
            );
        }
    }

    /// A peak whose value is not above 0 is observed over the whole range:
    /// on a line each side to its end, on a plane the whole sphere, in a
    /// volume `pi` all round.
    #[test]
    fn a_peak_of_no_value_is_observed_over_the_whole_range() {
        let mics = source(&layout(), &at(60.0), FULL, 8192, 0.1, 5);
        let mut line = scan_of(&OUTER, &identity(4));
        line.scan(&sums_of(&mics)).unwrap();
        let peaks = [0.0, -0.5, f32::NAN].map(|value| Peak {
            place: at(60.0),
            value,
            height: 1.0,
        });
        let mut seen = [Extents::Metres(-1.0); 3];
        line.observed(&peaks, &mut seen).unwrap();
        let theta = cone_angle(&peaks[0].place, line.line);
        let whole = Extents::Sides {
            toward_axis: theta,
            from_axis: (PI - f64::from(theta)) as f32,
        };
        assert_eq!(seen, [whole; 3], "{theta}");

        let mut plane = directions_of(&square());
        let level = Peak {
            place: plane.place(toward(20.0, 10.0), 0.0).unwrap(),
            ..blank()
        };
        let mut one = [Extents::Metres(-1.0)];
        plane.observed(&[level], &mut one).unwrap();
        assert_eq!(one, [WHOLE_SPHERE]);
        let mut volume = directions_of(&tetrahedron());
        let pointed = Peak {
            place: volume.place(toward(20.0, 10.0), 0.0).unwrap(),
            ..blank()
        };
        volume.observed(&[pointed], &mut one).unwrap();
        let pi = std::f32::consts::PI;
        assert_eq!(
            one,
            [Extents::Sides {
                toward_axis: pi,
                from_axis: pi
            }]
        );
    }

    /// One generated source on the square and on the tetrahedron: the peak
    /// as observed is, on every extent, within the search's step of its
    /// lobe, a rectangle on the plane and equal sides in the volume.
    #[test]
    fn a_point_source_off_the_line_is_observed_as_its_lobe() {
        for layout in [square(), tetrahedron()] {
            let mut scan = directions_of(&layout);
            let u = toward(20.0, 30.0);
            let mics = source(&layout, &pointing(u, 0.0), FULL, 4096, 0.1, 3);
            scan.scan(&sums_of(&mics)).unwrap();
            let peak = direction_peaks(&mut scan, &[], &[])[0];
            let (mut resolved, mut seen) = ([UNWRITTEN], [Extents::Metres(-1.0)]);
            scan.resolutions(&[peak], &mut resolved).unwrap();
            scan.observed(&[peak], &mut seen).unwrap();
            let (lobe, seen) = (resolved[0].lobe, seen[0]);
            let figures = |e: &Extents| match *e {
                Extents::Rectangle { .. } => four(e).to_vec(),
                Extents::Sides { .. } => {
                    let (a, b) = sides(e);
                    assert_eq!(a, b, "{e:?}");
                    vec![a, b]
                }
                Extents::Metres(_) => panic!("{e:?}"),
            };
            let (got, want) = (figures(&seen), figures(&lobe));
            assert_eq!(got.len(), want.len(), "{seen:?} {lobe:?}");
            assert_eq!(
                matches!(seen, Extents::Rectangle { .. }),
                scan.normal.is_some()
            );
            for (got, want) in got.into_iter().zip(want) {
                assert!(
                    (f64::from(got) - f64::from(want)).abs() <= scan.spacing,
                    "{seen:?} {lobe:?}"
                );
            }
        }
    }

    #[test]
    fn observed_refuses_a_count_and_a_place_writing_nothing() {
        use ResponseError as E;
        let mark = Extents::Metres(9.0);
        let far = Peak {
            place: Ball::new([1.0, 2.0, 0.5], 0.0).unwrap().into(),
            ..blank()
        };
        let mut line = scan_of(&ONES, &identity(4));
        line.scan(&held(&band(), |_, _| true)).unwrap();
        let mut out = [mark; 2];
        assert_eq!(
            line.observed(&[blank()], &mut out),
            Err(E::Count {
                expected: 1,
                got: 2
            })
        );
        assert_eq!(
            line.observed(&[blank(), far], &mut out),
            Err(E::Peak { index: 1 })
        );
        assert_eq!(out, [mark; 2]);
        for layout in [square(), tetrahedron()] {
            let mut scan = directions_of(&layout);
            scan.scan(&held(&band(), |_, _| true)).unwrap();
            let pointed = Peak {
                place: scan.place(toward(20.0, 10.0), 0.0).unwrap(),
                ..blank()
            };
            assert_eq!(
                scan.observed(&[pointed], &mut out),
                Err(E::Count {
                    expected: 1,
                    got: 2
                })
            );
            assert_eq!(
                scan.observed(&[pointed, far], &mut out),
                Err(E::Peak { index: 1 })
            );
            assert_eq!(out, [mark; 2]);
        }
        let mut both = Scan::new(&layout(), &identity(4), &band(), &ONES, POINTS).unwrap();
        assert_eq!(
            both.observed(&[blank(), far], &mut out),
            Err(E::Peak { index: 1 })
        );
        assert_eq!(out, [mark; 2]);

        // A scan hands the call to the one it holds.
        both.scan(&held(&band(), |_, b| b % 3 == 0)).unwrap();
        line.scan(&held(&band(), |_, b| b % 3 == 0)).unwrap();
        let peak = peaks(&mut line, &[], &[], 15.0)[0];
        let mut expected = [mark];
        line.observed(&[peak], &mut expected).unwrap();
        let mut got = [Extents::Metres(8.0)];
        both.observed(&[peak], &mut got).unwrap();
        assert_eq!(got, expected);
        assert_ne!(got, [mark]);
    }

    /// This file, whose module documentation states figures the tests hold.
    const SOURCE: &str = include_str!("pair_response.rs");

    /// Asserts that the module documentation holds `rows`, documentation
    /// lines in order, as one block.
    fn documented(rows: &[String]) {
        let block = rows.join("\n");
        println!("{block}");
        assert!(
            SOURCE.contains(&block),
            "not in the documentation:\n{block}"
        );
    }

    /// The tested line, outer pair, scanned over `sums`: the count of local
    /// maxima between cosines `lo` and `hi`; the first peak's value over
    /// `m(0)`; and its half width at half that value, read off the map, each
    /// side's crossing found between two grid points by a straight line,
    /// over the lobe's reach `x_h`; and one grid step over `x_h`.
    fn one_maximum(sums: &PairSums, lo: f64, hi: f64) -> (usize, f64, f64, f64) {
        let mut scan = scan_of(&OUTER, &identity(4));
        scan.scan(sums).unwrap();
        let step = 2.0 / (POINTS - 1) as f64;
        let model = scan.model(0.0);
        let reach = lobe_edge(|x| scan.model(x), 0.5 * model, step, 2.0).0;
        let maxima = maxima_between(&mut scan, lo, hi);
        let peak = peaks(&mut scan, &[], &[], 15.0)[0];
        let value = f64::from(scan.response_mut().at(&peak.place).unwrap());
        let map: Vec<f64> = scan.map().iter().map(|&v| f64::from(v)).collect();
        let top = (0..POINTS)
            .max_by(|&a, &b| map[a].total_cmp(&map[b]))
            .unwrap();
        let half = 0.5 * value;
        let crossing = |inside: usize, outside: usize| {
            let share = (map[inside] - half) / (map[inside] - map[outside]);
            let (a, b) = (cosine(inside, POINTS), cosine(outside, POINTS));
            a + share * (b - a)
        };
        let up = (0..top).rev().find(|&g| map[g] < half).unwrap();
        let down = (top..POINTS).find(|&g| map[g] < half).unwrap();
        let width = 0.5 * (crossing(up + 1, up) - crossing(down - 1, down));
        (maxima, value / model, width / reach, step / reach)
    }

    /// The separations in the cosine of the module documentation's table of
    /// one maximum of two sources.
    const UNDER: [f64; 5] = [0.15, 0.25, 0.35, 0.45, 0.50];

    /// Two sources either side of broadside under the least separation at
    /// which two maxima were measured, the outer pair, every bin: each way of
    /// filling the bins reads one maximum between them. Both in every bin at
    /// equal power, built directly, reads as one source at the middle below
    /// the outer pair's top bin's wrap, `m(0)` and `x_h` within a grid step;
    /// even bins one's and odd the other's reads lower and wider than that
    /// at every separation. The figures are the documentation's.
    #[test]
    fn two_sources_under_the_merge_separation_are_one_maximum() {
        let line = layout();
        let place = |cosine: f64| at(cosine.acos() as f32 / DEGREE);
        let mut rows = vec![
            "//! | | 0.15 | 0.25 | 0.35 | 0.45 | 0.50 |".to_string(),
            "//! |---|---|---|---|---|---|".to_string(),
        ];
        let mut equal = Vec::new();
        for (name, way) in [
            ("both in every bin at equal power, built directly", 0),
            ("two generated sources at one level, their sums added", 1),
            ("even bins one source's and odd the other's", 2),
        ] {
            let mut row = format!("//! | {name} |");
            for (s, separation) in UNDER.into_iter().enumerate() {
                let half = 0.5 * separation;
                let sums = match way {
                    0 => two_built(0.0, half, |_, _| 2),
                    1 => two_summed(
                        &line,
                        &band(),
                        (place(-half), 0.1, 5),
                        (place(half), 0.1, 6),
                    ),
                    _ => two_built(0.0, half, |_, b| (b % 2) as u8),
                };
                let (maxima, value, width, step) = one_maximum(&sums, -half, half);
                let what = format!("{name} at {separation}: {maxima} {value} {width}");
                assert_eq!(maxima, 1, "{what}");
                match way {
                    0 => {
                        if separation < 0.4 {
                            assert!((value - 1.0).abs() < 1e-3, "{what}");
                            assert!((width - 1.0).abs() <= step, "{what}");
                        }
                        equal.push((value, width));
                    }
                    2 => {
                        let (v, w) = equal[s];
                        assert!(value < v && width > w, "{what}: {v} {w}");
                    }
                    _ => {}
                }
                row.push_str(&format!(" {value:.3}, {width:.3} |"));
            }
            rows.push(row);
        }
        documented(&rows);
    }

    /// The figures of the module documentation's tables of what the
    /// geometry resolves: on the tested line for three settings, and on the
    /// tested square.
    #[test]
    fn the_documented_resolutions_are_the_scans() {
        let all = held(&band(), |_, _| true);
        let lower = held(&band(), |_, b| b < 55);
        let deg = |x: f32| f64::from(x / DEGREE);
        for (weights, sums) in [(OUTER, &all), (OUTER, &lower), (ONES, &all)] {
            let mut scan = scan_of(&weights, &identity(4));
            scan.scan(sums).unwrap();
            let step = 2.0 / (POINTS - 1) as f64;
            let along = scan.along.clone();
            let lobe = lobe_edge(|x| scan.model(x), 0.5 * scan.model(0.0), step, 2.0).0;
            let reach = scan.response.merge_reach(|i, j| along[i] - along[j], step);
            let mut rows = vec![
                "//! | | lobe, each side | merge reach, each side | merge separation |".to_string(),
                "//! |---|---|---|---|".to_string(),
                format!(
                    "//! | in the cosine | {lobe:.4} | {reach:.4} | {:.4} |",
                    2.0 * reach
                ),
            ];
            let got = line_resolutions(&weights, sums, &[90.0, 60.0, 30.0]);
            for (resolution, degrees) in got.iter().zip([90, 60, 30]) {
                let (lt, lf) = sides(&resolution.lobe);
                let (mt, mf) = sides(&resolution.merge.unwrap());
                rows.push(format!(
                    "//! | at {degrees}° | {:.1}° / {:.1}° | {:.1}° / {:.1}° | {:.1}° |",
                    deg(lt),
                    deg(lf),
                    deg(mt),
                    deg(mf),
                    deg(mt) + deg(mf)
                ));
            }
            documented(&rows);
        }

        let square = square();
        let mut scan = directions_of(&square);
        scan.scan(&all).unwrap();
        let mut reaches = vec![
            "//! | azimuth | 0° | 20° | 45° |".to_string(),
            "//! |---|---|---|---|".to_string(),
        ];
        let mut row = "//! | merge reach in the projection, across / along |".to_string();
        for azimuth in [0.0f32, 20.0, 45.0] {
            let (r, t2, _, _) = plane_frame(widen(toward(azimuth, 30.0)));
            let reach = |axis: [f64; 3]| {
                scan.response.merge_reach(
                    |i, j| dot(sub(scan.offsets[i], scan.offsets[j]), axis),
                    scan.spacing,
                )
            };
            row.push_str(&format!(" {:.3} / {:.3} |", reach(r), reach(t2)));
        }
        reaches.push(row);
        documented(&reaches);
        let mut rows = vec![
            "//! | peak at azimuth 20° | lobe: ahead, behind, to the side, from it | merge reach: ahead, behind, each side |".to_string(),
            "//! |---|---|---|".to_string(),
        ];
        for (name, elevation) in [
            ("on the normal", 90.0f32),
            ("30° out of the plane", 30.0),
            ("in the plane", 0.0),
        ] {
            let (resolution, _) = resolution_of(&mut scan, &band(), toward(20.0, elevation));
            let [a, b, c, d] = four(&resolution.lobe).map(deg);
            let [ma, mb, mc, _] = four(&resolution.merge.unwrap()).map(deg);
            rows.push(format!(
                "//! | {name} | {a:.1}° / {b:.1}° / {c:.1}° / {d:.1}° | {ma:.1}° / {mb:.1}° / {mc:.1}° |"
            ));
        }
        documented(&rows);
    }

    /// The brute-force extent of `layout`'s lobe, every pair of [`band`] at
    /// one weight and holding every bin, from `u` along the great circle
    /// toward `t`, in degrees, stepped by 0.01° to `limit` degrees; `None`
    /// where it does not fall by then.
    fn brute_ray(layout: &Layout, u: [f64; 3], t: [f64; 3], limit: f64) -> Option<f64> {
        brute_ray_of(layout, band().pairs(), &ONES, u, t, limit)
    }

    /// As [`brute_ray`], over `pairs` weighted `weights`.
    fn brute_ray_of(
        layout: &Layout,
        pairs: &[(usize, usize)],
        weights: &[f32],
        u: [f64; 3],
        t: [f64; 3],
        limit: f64,
    ) -> Option<f64> {
        let offsets = offsets_of(layout);
        brute_edge(
            |a| {
                let (s, c) = a.to_radians().sin_cos();
                let moved = [0, 1, 2].map(|k| c * u[k] + s * t[k] - u[k]);
                brute(weights, |p| {
                    let (i, j) = pairs[p];
                    dot(sub(offsets[i], offsets[j]), moved)
                })
            },
            0.01,
            limit,
        )
    }

    /// Each of `layout`'s microphones' offset from its centre, in frames.
    fn offsets_of(layout: &Layout) -> Vec<[f64; 3]> {
        let centre = widen(layout.centre());
        let scale = f64::from(layout.frames_per_metre());
        layout
            .positions()
            .iter()
            .map(|&x| sub(widen(x), centre).map(|c| c * scale))
            .collect()
    }

    /// The floor of a peak of `scan` toward `u`, every pair holding every
    /// bin, and the direction the scan reads it in.
    fn floor_of(scan: &mut DirectionScan, band: &PairBand, u: [f32; 3]) -> (Extents, [f64; 3]) {
        let (resolution, u) = resolution_of(scan, band, u);
        (resolution.lobe, u)
    }

    /// The resolution of a peak of `scan` toward `u`, every pair holding
    /// every bin, and the direction the scan reads it in.
    fn resolution_of(
        scan: &mut DirectionScan,
        band: &PairBand,
        u: [f32; 3],
    ) -> (Resolution, [f64; 3]) {
        scan.scan(&held(band, |_, _| true)).unwrap();
        let peak = Peak {
            place: scan.place(u, 0.0).unwrap(),
            ..blank()
        };
        let mut out = [UNWRITTEN];
        scan.resolutions(&[peak], &mut out).unwrap();
        (out[0], widen(scan.direction_of(&peak.place).unwrap()))
    }

    /// The floor of a peak of the square or the tetrahedron toward `u`,
    /// every pair holding every bin, and the direction the scan reads it in.
    fn direction_floor(layout: &Layout, u: [f32; 3]) -> (Extents, [f64; 3]) {
        floor_of(&mut directions_of(layout), &band(), u)
    }

    fn close_deg(got: f32, want: f64) -> bool {
        (f64::from(got / DEGREE) - want).abs() < 0.02
    }

    /// On the square, against the brute-force model, each extent its own
    /// ray's: `ahead` along `+t_1`, `behind` along `-t_1`, `to_side` along
    /// `t_2 = u × t_1` and `from_side` opposite. A peak in the plane has
    /// `behind` the margin past the plane alone and `ahead` above both sides;
    /// a peak 30° out reaches the plane, `behind` 30° and the margin; a peak
    /// 80° out does not, `behind` under 80°.
    #[test]
    fn a_square_floor_is_the_models_lobe_along_the_plane_and_across_it() {
        let square = square();
        let back = |t: [f64; 3]| t.map(|c| -c);
        for elevation in [0.0f32, 30.0, 80.0] {
            let (floor, u) = direction_floor(&square, toward(20.0, elevation));
            let [ahead, behind, to_side, from_side] = four(&floor);
            let (a, e) = (20.0f64.to_radians(), f64::from(elevation).to_radians());
            let t1 = [-e.sin() * a.cos(), -e.sin() * a.sin(), e.cos()];
            let t2 = cross(u, t1);
            let [right, left] =
                [t2, back(t2)].map(|t| brute_ray(&square, u, t, 180.0).unwrap_or(180.0));
            let rise = f64::from(elevation);
            let down = brute_ray(&square, u, back(t1), rise);
            let up = brute_ray(&square, u, t1, 180.0 - rise).unwrap_or(180.0 - rise);
            let parts = format!("{elevation}: {floor:?}, {right} {left}, down {down:?}, up {up}");
            assert!(
                close_deg(to_side, right) && close_deg(from_side, left),
                "{parts}"
            );
            assert!(close_deg(ahead, up), "{parts}");
            match down {
                None => {
                    assert!(elevation < 70.0, "{parts}");
                    assert!(close_deg(behind, rise), "{parts}");
                }
                Some(down) => {
                    assert_eq!(elevation, 80.0, "{parts}");
                    assert!(close_deg(behind, down), "{parts}");
                    assert!(behind < 80.0 * DEGREE, "{parts}");
                }
            }
            if elevation == 0.0 {
                assert_eq!(behind, PLANE_MARGIN as f32, "{parts}");
                assert!(ahead > to_side.max(from_side), "{parts}");
            }
        }
    }

    /// On the square, `behind` is the peak's angle out of the plane and the
    /// margin up to the elevation at which the lobe first falls short of the plane, and
    /// under it above; the model is nearly flat along the last of the way to
    /// the plane, so `behind` steps there, by some degrees, and does not run
    /// on. A peak on one of the square's mirror planes states two equal
    /// sides, the larger of which at every peak is the lobe's wider extent
    /// along the plane.
    #[test]
    fn a_square_floor_reaches_the_plane_up_to_an_elevation_and_is_even_on_a_mirror_plane() {
        let square = square();
        let (mut reaching, mut short) = (0, 0);
        for step in 0..=100 {
            let elevation = 30.0 + 0.5 * step as f32;
            let (floor, _) = direction_floor(&square, toward(20.0, elevation));
            let behind = four(&floor)[1];
            let what = format!("{elevation}: {}", behind / DEGREE);
            if (behind - elevation * DEGREE).abs() < 1e-4 {
                assert_eq!(short, 0, "the lobe reaches the plane again: {what}");
                reaching += 1;
            } else {
                assert!(behind < elevation * DEGREE, "{what}");
                short += 1;
            }
        }
        assert!(
            reaching > 0 && short > 0,
            "the sweep crosses where the lobe first falls short of the plane"
        );
        for azimuth in [0.0, 45.0, 90.0] {
            for elevation in [0.0, 30.0] {
                let (floor, u) = direction_floor(&square, toward(azimuth, elevation));
                let [_, _, to_side, from_side] = four(&floor);
                assert!(
                    (to_side - from_side).abs() < 1e-4,
                    "{azimuth} {elevation}: {floor:?}"
                );
                let (_, t2) = across(u, Some([0.0, 0.0, 1.0]));
                let along =
                    [t2, t2.map(|c| -c)].map(|t| brute_ray(&square, u, t, 180.0).unwrap_or(180.0));
                assert!(close_deg(to_side.max(from_side), along[0].max(along[1])));
            }
        }
    }

    /// On three microphones at the corners of a triangle of three unequal
    /// sides, which no plane through a peak 30° out mirrors, the two
    /// extents along the plane are each their own ray's and differ.
    #[test]
    fn a_triangles_floor_states_its_two_sides_along_the_plane_apart() {
        let triangle = Layout::new(
            &[[0.03, 0.0, 0.0], [-0.02, 0.015, 0.0], [-0.005, -0.025, 0.0]],
            SCALE,
        )
        .unwrap();
        let band = PairBand::all(3, BLOCK, 10, 128).unwrap();
        let weights = [1.0; 3];
        let mut scan =
            DirectionScan::new(&triangle, &identity(3), &band, &weights, SQUARE_POINTS).unwrap();
        let mut differ = 0;
        for azimuth in [10.0, 70.0, 130.0, 200.0] {
            let (floor, u) = floor_of(&mut scan, &band, toward(azimuth, 30.0));
            let [_, _, to_side, from_side] = four(&floor);
            // The side, `u × t_1`.
            let (_, t2) = across(u, Some([0.0, 0.0, 1.0]));
            let side = |t: [f64; 3]| {
                brute_ray_of(&triangle, band.pairs(), &weights, u, t, 180.0).unwrap_or(180.0)
            };
            let (right, left) = (side(t2), side(t2.map(|c| -c)));
            let parts = format!("{azimuth}: {floor:?} {right} {left}");
            assert!(
                close_deg(to_side, right) && close_deg(from_side, left),
                "{parts}"
            );
            if (right - left).abs() > 0.5 {
                differ += 1;
                assert!((to_side - from_side).abs() > 0.4 * DEGREE, "{parts}");
            }
        }
        assert!(
            differ > 0,
            "some peak of the triangle has two unequal sides"
        );
    }

    /// A peak in the square's plane: a direction 60° out of the plane over
    /// it lies within its sighting's region under the floor alone, and not
    /// within either of its extents along the plane.
    #[test]
    fn a_place_above_a_peak_in_the_squares_plane_lies_within_its_region() {
        let mut scan = directions_of(&square());
        let (floor, u) = floor_of(&mut scan, &band(), toward(20.0, 0.0));
        let above = widen(toward(20.0, 60.0));
        let peak = Peak {
            place: scan.place(toward(20.0, 0.0), 0.0).unwrap(),
            ..blank()
        };
        let region = scan.sighted(&peak, floor).unwrap();
        assert!(mirrored_box_holds(&region, above), "{region:?}");
        let [_, _, to_side, from_side] = four(&floor);
        let apart = between(u, above) as f32;
        assert!(apart > to_side && apart > from_side, "{floor:?}");
    }

    /// Whether `region`, a mirrored angle box, holds the direction `d` from
    /// its apex: the side does, or its image does.
    fn mirrored_box_holds(region: &Region, d: [f64; 3]) -> bool {
        let Region::Mirrored(m) = region else {
            panic!("{region:?} is not mirrored");
        };
        let Side::AngleBox(b) = m.side() else {
            panic!("{region:?} is no angle box");
        };
        b.holds(d) || b.image(m.through(), m.normal()).holds(d)
    }

    /// On each side along the plane from the point under a peak 30° out of
    /// the square's plane, a place in the plane nine tenths of that side's
    /// extent along lies in the sighting's region, and one at eleven tenths
    /// does not; the point under the peak, exactly in the plane, lies in the
    /// region.
    #[test]
    fn a_planar_sightings_region_reaches_along_the_plane_as_far_as_each_side() {
        let mut scan = directions_of(&square());
        let (floor, u) = floor_of(&mut scan, &band(), toward(20.0, 30.0));
        let peak = Peak {
            place: scan.place(toward(20.0, 30.0), 0.0).unwrap(),
            ..blank()
        };
        let region = scan.sighted(&peak, floor).unwrap();
        let [_, _, to_side, from_side] = four(&floor);
        let (_, s) = across(u, Some([0.0, 0.0, 1.0]));
        // The side is a quarter turn from the azimuth of the peak; a step
        // along the plane toward it lowers or raises the azimuth.
        let sense = if s[1] * 20f64.to_radians().cos() - s[0] * 20f64.to_radians().sin() > 0.0 {
            1.0
        } else {
            -1.0
        };
        for (extent, toward_side) in [(to_side, sense), (from_side, -sense)] {
            for (share, inside) in [(0.0, true), (0.9, true), (1.1, false)] {
                let azimuth = 20.0 + toward_side * share * extent / DEGREE;
                let place = widen(toward(azimuth, 0.0));
                assert_eq!(
                    mirrored_box_holds(&region, place),
                    inside,
                    "{floor:?} {azimuth}"
                );
            }
        }
    }

    /// The square's plane's frame at a peak in direction `u`: `r`, the unit
    /// vector in the plane along which `u`'s projection lies, `t_2` along the
    /// plane, the angle `ε` out of the plane and `ĉ = cos ε`.
    fn plane_frame(u: [f64; 3]) -> ([f64; 3], [f64; 3], f64, f64) {
        let n = [0.0, 0.0, 1.0];
        let (_, t2) = across(u, Some(n));
        let rise = u[2].clamp(0.0, 1.0);
        (
            cross(n, t2),
            t2,
            rise.asin(),
            (1.0 - rise * rise).max(0.0).sqrt(),
        )
    }

    /// The square's brute-force merge reach in the projection onto its
    /// plane, every pair at one weight and holding every bin, along the unit
    /// vector `axis` in the plane.
    fn brute_square_reach(axis: [f64; 3]) -> f64 {
        let offsets = offsets_of(&square());
        let pairs = band().pairs().to_vec();
        let a = |p: usize| {
            let (i, j) = pairs[p];
            dot(sub(offsets[i], offsets[j]), axis)
        };
        brute_reach(|x| brute_bend(&ONES, a, x), 1e-5)
    }

    /// Of a peak `ε` out of the square's plane, `ĉ = cos ε`, with reaches
    /// `x_1` across and `x_2` along: the merge box written out, `ahead`,
    /// `behind`, `to_side` and `from_side` in degrees.
    fn merge_box(epsilon: f64, c: f64, x1: f64, x2: f64) -> [f64; 4] {
        let (x1, rise) = (x1.min(1.0 - c), epsilon.sin());
        let x2 = x2.min(rise);
        let z = (rise * rise - x2 * x2).max(0.0).sqrt();
        let drop = (c * (rise - z)).atan2(c * c + z * rise);
        let ahead = (c - x1).acos() - epsilon;
        let behind = (epsilon - (c + x1).min(1.0).acos()).max(drop);
        let side = x2.asin();
        [ahead, behind, side, side].map(f64::to_degrees)
    }

    /// The four bearings of the widest pairs at a peak in direction `u` on
    /// the square, reaches `x_1` across and `x_2` along held within the disc:
    /// the across pair's member toward the normal and its other member, and
    /// the along pair's two.
    fn merge_bearings(u: [f64; 3], x1: f64, x2: f64) -> [[f64; 3]; 4] {
        let (r, t2, epsilon, c) = plane_frame(u);
        let (x1, rise) = (x1.min(1.0 - c), epsilon.sin());
        let x2 = x2.min(rise);
        let z = (rise * rise - x2 * x2).max(0.0).sqrt();
        let lifted = |a: f64| [a.cos() * r[0], a.cos() * r[1], a.sin()];
        let along = |sign: f64| [0, 1, 2].map(|k| c * r[k] + sign * x2 * t2[k] + [0.0, 0.0, z][k]);
        [
            lifted((c - x1).acos()),
            lifted((c + x1).min(1.0).acos()),
            along(1.0),
            along(-1.0),
        ]
    }

    /// `d` moved toward `u` along the great circle through both by `by`
    /// radians, or `u` where `d` is no further from it.
    fn drawn_in(d: [f64; 3], u: [f64; 3], by: f64) -> [f64; 3] {
        let theta = between(d, u);
        if theta <= by {
            return u;
        }
        let (a, b) = ((theta - by).sin() / theta.sin(), by.sin() / theta.sin());
        [0, 1, 2].map(|k| a * d[k] + b * u[k])
    }

    /// On the square, every pair at one weight, for peaks on the normal, 30°
    /// out of the plane and in it, at azimuths 0°, 20° and 45°: the merge
    /// reach is an angle box with two equal sides, each extent the box
    /// written out of the brute-force reaches; in the plane every extent is
    /// the margin past the plane, and on the normal `ahead` is `behind`.
    #[test]
    fn a_square_merge_box_is_the_models_inflection_across_and_along_the_plane() {
        let square = square();
        for azimuth in [0.0f32, 20.0, 45.0] {
            for elevation in [90.0f32, 30.0, 0.0] {
                let (resolution, u) = resolution_of(
                    &mut directions_of(&square),
                    &band(),
                    toward(azimuth, elevation),
                );
                let merge = resolution.merge.unwrap();
                let got = four(&merge);
                let (r, t2, epsilon, c) = plane_frame(u);
                let (x1, x2) = (brute_square_reach(r), brute_square_reach(t2));
                let want = merge_box(epsilon, c, x1, x2);
                let parts = format!("{azimuth} {elevation}: {merge:?} {want:?} {x1} {x2}");
                assert_eq!(got[2], got[3], "{parts}");
                for (got, want) in got.iter().zip(want) {
                    assert!(close_deg(*got, want), "{parts}");
                }
                if elevation == 0.0 {
                    assert_eq!(got, [PLANE_MARGIN as f32; 4], "{parts}");
                }
                if elevation == 90.0 {
                    assert!((got[0] - got[1]).abs() < 1e-5, "{parts}");
                }
            }
        }
    }

    /// The region `sighted` makes of the square's merge reach holds the
    /// four bearings of the widest pairs, those in the plane as they are and
    /// the rest, whose reach the box takes from the scan's search and not
    /// the brute force's, drawn in by 1e-4 rad; and not the member toward
    /// the normal of the across pair pushed 1° further along `up`: on the
    /// normal, 30° out of the plane and in it. At 30° the across pair's
    /// member away from the normal and both of the along pair lie in the
    /// plane; in it every bearing is the peak.
    #[test]
    fn a_square_merge_box_holds_its_pairs_and_no_further_across() {
        for (elevation, want_in_plane) in [(90.0f32, 0), (30.0, 3), (0.0, 4)] {
            let mut scan = directions_of(&square());
            let (resolution, u) = resolution_of(&mut scan, &band(), toward(20.0, elevation));
            let peak = Peak {
                place: scan.place(toward(20.0, elevation), 0.0).unwrap(),
                ..blank()
            };
            let merge = resolution.merge.unwrap();
            let region = scan.sighted(&peak, merge).unwrap();
            let (r, t2, _, c) = plane_frame(u);
            let (x1, x2) = (brute_square_reach(r), brute_square_reach(t2));
            let mut in_plane = 0;
            for (k, bearing) in merge_bearings(u, x1, x2).into_iter().enumerate() {
                let bearing = if bearing[2].abs() < 1e-12 {
                    in_plane += 1;
                    bearing
                } else {
                    drawn_in(bearing, u, 1e-4)
                };
                let what = format!("{elevation}: bearing {k} {bearing:?}, {merge:?}");
                assert!(mirrored_box_holds(&region, bearing), "{what}");
            }
            assert_eq!(in_plane, want_in_plane, "{elevation}: {merge:?}");
            assert!(mirrored_box_holds(&region, u), "{elevation}: {merge:?}");
            let alpha = (c - x1.min(1.0 - c)).acos() + 1f64.to_radians();
            let past = [alpha.cos() * r[0], alpha.cos() * r[1], alpha.sin()];
            assert!(
                !mirrored_box_holds(&region, past),
                "{elevation}: {past:?}, {merge:?}"
            );
        }
    }

    /// For a peak 75° out of the square's plane, whose reaches the disc does
    /// not clip: sums with one source in each bin, even bins one's and odd
    /// the other's, at the two bearings of the across pair and then of the
    /// along pair at 0.9 of the stated reach read one maximum along the line
    /// between them, and at 1.1 two.
    #[test]
    fn a_square_pair_is_one_maximum_under_its_reach_and_two_past_it() {
        let square = square();
        let mut scan = directions_of(&square);
        let (resolution, u) = resolution_of(&mut scan, &band(), toward(20.0, 75.0));
        let [ahead, _, side, _] = four(&resolution.merge.unwrap());
        let (r, t2, epsilon, c) = plane_frame(u);
        let x1 = c - (f64::from(ahead) + epsilon).cos();
        let x2 = f64::from(side).sin();
        assert!(1.1 * x1 < 1.0 - c && 1.1 * x2 < epsilon.sin(), "{x1} {x2}");
        let lifted = |p: [f64; 3]| {
            let up = (1.0 - dot(p, p)).max(0.0).sqrt();
            narrow([p[0], p[1], up])
        };
        for (axis, reach) in [(r, x1), (t2, x2)] {
            let on = |t: f64| lifted([0, 1, 2].map(|k| c * r[k] + t * axis[k]));
            for (share, want) in [(0.9, 1), (1.1, 2)] {
                let x = share * reach;
                let sums = built_of(
                    &square,
                    &pointing(on(-x), 0.0),
                    &pointing(on(x), 0.0),
                    |_, b| (b % 2) as u8,
                );
                scan.scan(&sums).unwrap();
                let steps = ((2.0 * x + 0.1) / 0.001).round() as usize;
                let v: Vec<f32> = (0..=steps)
                    .map(|s| {
                        let t = -x - 0.05 + s as f64 * 0.001;
                        scan.response_mut().at(&pointing(on(t), 0.0)).unwrap()
                    })
                    .collect();
                let got = v.windows(3).filter(|w| w[1] > w[0] && w[1] >= w[2]).count();
                assert_eq!(got, want, "{axis:?} {share}");
            }
        }
    }

    /// On the tetrahedron, a volume, both sides are the largest of the four
    /// rays' extents, along `±t_1` and `±t_2` across the peak.
    #[test]
    fn a_volumes_floor_is_the_largest_of_its_four_rays() {
        let tetrahedron = tetrahedron();
        for u in [toward(37.0, 23.0), toward(200.0, -50.0)] {
            let (floor, u) = direction_floor(&tetrahedron, u);
            let (t1, t2) = across(u, None);
            let largest = [t1, t2, t1.map(|c| -c), t2.map(|c| -c)]
                .map(|t| brute_ray(&tetrahedron, u, t, 180.0).unwrap_or(180.0))
                .into_iter()
                .fold(0.0, f64::max);
            let (toward_axis, from_axis) = sides(&floor);
            assert_eq!(toward_axis, from_axis, "{floor:?}");
            assert!(close_deg(toward_axis, largest), "{floor:?} {largest}");
        }
        let mut scan = directions_of(&tetrahedron);
        scan.scan(&held(&band(), |_, _| true)).unwrap();
        let peak = Peak {
            place: scan.place(toward(37.0, 23.0), 0.0).unwrap(),
            ..blank()
        };
        let mut out = [UNWRITTEN];
        scan.resolutions(&[peak], &mut out).unwrap();
        assert_eq!(out[0].merge, None, "no merge reach in a volume");
    }

    /// `sighted` builds the stated shape: in a volume a cone at angle 0 with
    /// the floor's sides, refusing a rectangle.
    #[test]
    fn a_volume_is_sighted_as_a_cone_at_angle_0() {
        use ResponseError as E;
        let mut scan = directions_of(&tetrahedron());
        let (floor, u) = floor_of(&mut scan, &band(), toward(37.0, 23.0));
        let peak = Peak {
            place: scan.place(toward(37.0, 23.0), 0.0).unwrap(),
            ..blank()
        };
        let Region::Cone(cone) = scan.sighted(&peak, floor).unwrap() else {
            panic!("not a cone");
        };
        assert_eq!(cone.angle(), 0.0);
        assert_eq!(Region::from(cone).extents(), floor);
        assert!(between(widen(cone.axis()), u) < 1e-6);
        assert_eq!(
            scan.sighted(&peak, WHOLE_SPHERE),
            Err(E::Region(RegionError::ExtentsOfAnotherShape))
        );
    }

    /// Widening a line's or a plane's floor by a spread is never under the
    /// spread in its widest extent nor under the floor in any, and stays
    /// in range.
    #[test]
    fn a_widened_floor_takes_the_larger_and_stays_in_range() {
        let pi = std::f32::consts::PI;
        let half = std::f32::consts::FRAC_PI_2;
        for a in [0.0, 3.0, 14.4, 41.3, 90.0, 180.0] {
            for b in [0.0, 4.0, 30.0, 69.0, 90.0] {
                let floors = [
                    Extents::Sides {
                        toward_axis: a * DEGREE,
                        from_axis: b * DEGREE,
                    },
                    Extents::Rectangle {
                        ahead: a * DEGREE,
                        behind: b * DEGREE,
                        to_side: b * DEGREE,
                        from_side: (a * DEGREE).min(half),
                    },
                ];
                for floor in floors {
                    for s in 0..=180 {
                        let spread = (s as f32 * DEGREE).min(pi);
                        let wide = floor.widened(spread);
                        let ok = match (floor, wide) {
                            (
                                Extents::Sides {
                                    toward_axis: t,
                                    from_axis: f,
                                },
                                Extents::Sides {
                                    toward_axis: wt,
                                    from_axis: wf,
                                },
                            ) => wt >= t && wf >= f && wt.max(wf) >= spread && wt.max(wf) <= pi,
                            (Extents::Rectangle { .. }, Extents::Rectangle { .. }) => {
                                let (f, w) = (four(&floor), four(&wide));
                                (0..4).all(|k| w[k] >= f[k])
                                    && w.iter().copied().fold(0.0, f32::max) >= spread
                                    && w[0] <= pi
                                    && w[1] <= pi
                                    && w[2] <= half
                                    && w[3] <= half
                            }
                            _ => false,
                        };
                        assert!(ok, "{floor:?} {spread} {wide:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn resolutions_refuse_a_count_and_a_place_writing_nothing() {
        use ResponseError as E;
        let mut line = scan_of(&ONES, &identity(4));
        let mut resolved = [UNWRITTEN; 2];
        let ends = Peak {
            place: at(30.0),
            ..blank()
        };
        line.resolutions(&[blank(), ends], &mut resolved).unwrap();
        let out = resolved.map(|r| r.lobe);
        let whole_range = |peak: &Peak| {
            let theta = cone_angle(&peak.place, line.line);
            Extents::Sides {
                toward_axis: theta,
                from_axis: (PI - f64::from(theta)) as f32,
            }
        };
        assert_eq!(
            out,
            [whole_range(&blank()), whole_range(&ends)],
            "with K_s = 0 every floor is the whole range"
        );
        let mut plane = directions_of(&square());
        let mut whole = [UNWRITTEN];
        let level = Peak {
            place: plane.place(toward(20.0, 10.0), 0.0).unwrap(),
            ..blank()
        };
        plane.resolutions(&[level], &mut whole).unwrap();
        assert_eq!(
            whole.map(|r| r.lobe),
            [WHOLE_SPHERE],
            "with K_s = 0 a plane's is the whole sphere"
        );
        let u = widen(plane.direction_of(&level.place).unwrap());
        let (_, _, epsilon, c) = plane_frame(u);
        let merge = whole[0].merge.unwrap();
        let [ahead, behind, to_side, from_side] = four(&merge);
        let want = merge_box(epsilon, c, 2.0, 2.0);
        for (got, want) in [ahead, behind, to_side].into_iter().zip(want) {
            assert!(
                close_deg(got, want),
                "with K_s = 0 a plane's merge reach is the widest pairs': {merge:?} {want:?}"
            );
        }
        assert_eq!(to_side, from_side, "{merge:?}");
        assert_eq!(behind, (epsilon + PLANE_MARGIN) as f32, "{merge:?}");
        let mut volume = directions_of(&tetrahedron());
        let pointed = Peak {
            place: volume.place(toward(20.0, 10.0), 0.0).unwrap(),
            ..blank()
        };
        volume.resolutions(&[pointed], &mut whole).unwrap();
        let pi = std::f32::consts::PI;
        assert_eq!(
            whole,
            [Resolution {
                lobe: Extents::Sides {
                    toward_axis: pi,
                    from_axis: pi
                },
                merge: None,
            }]
        );

        line.scan(&held(&band(), |_, _| true)).unwrap();
        let mark = Resolution {
            lobe: Extents::Metres(9.0),
            merge: Some(Extents::Metres(9.0)),
        };
        let mut out = [mark; 2];
        assert_eq!(
            line.resolutions(&[blank()], &mut out),
            Err(E::Count {
                expected: 1,
                got: 2
            })
        );
        let far = Peak {
            place: Ball::new([1.0, 2.0, 0.5], 0.0).unwrap().into(),
            ..blank()
        };
        assert_eq!(
            line.resolutions(&[blank(), far], &mut out),
            Err(E::Peak { index: 1 })
        );
        assert_eq!(out, [mark; 2]);

        let mut square = directions_of(&square());
        square.scan(&held(&band(), |_, _| true)).unwrap();
        let off = Peak {
            place: Cone::new([0.0; 3], [1.0, 0.0, 0.0], 0.5, 0.0)
                .unwrap()
                .into(),
            ..blank()
        };
        let mut out = [mark];
        assert_eq!(
            square.resolutions(&[off], &mut out),
            Err(E::Peak { index: 0 })
        );
        assert_eq!(out, [mark]);
    }
}
