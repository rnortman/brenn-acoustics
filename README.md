# brenn-acoustics

Acoustics algorithms for brenn's microphone arrays: echo cancellation,
beamforming and direction of arrival, built from small primitives that can be
tested on signals generated in code.

## Charter

- **Free of I/O and of hardware dependencies.** Every function takes samples
  and returns results. Nothing in this repository reads or writes a file, a
  device or the network, binds to another language or parses a command line.
  Tuning for a CPU or accelerator architecture is allowed; firmware for a
  particular board is not.
- **A leaf.** It depends on no other brenn repository. brenn's device firmware
  and host code are expected to depend on it, and the experiments that judge
  the algorithms on recorded captures call it from their own repository.
- **Plain scalar `f32`** for now. Speed comes later, once there is something
  worth speeding up.

## Status

Three primitives that together cancel a loudspeaker's echo:

- `brenn_acoustics::delay::reference_delay`: where the echo of a
  loudspeaker's reference sits in a microphone, in whole frames, or a
  refusal when the signals carry no trustworthy delay.
- `brenn_acoustics::filter::HighPass`: a streaming fourth-order high-pass,
  the front end an echo canceller needs on real microphones.
- `brenn_acoustics::echo::Canceller`: a streaming, per-microphone adaptive
  echo canceller.

A second echo canceller, `brenn_acoustics::kalman_echo::KalmanCanceller`, is
a frequency-domain Kalman filter for several microphones against one
reference, assembled from two blocks that are public on their own:
`brenn_acoustics::reference_spectra::ReferenceSpectra`, the reference's
pre-processing, done once whatever the number of microphones, and a
`brenn_acoustics::kalman_mic::MicCanceller` per microphone, each adapting by
its own error, gain and variance. It needs no rule to slow it while a
near-end talker speaks, reports each block's power before and after
cancellation, and can start from a filter given to it. It is a stage on the
stage protocol below, and allocates nothing after construction. For every
block it also hands out what it already computed: the spectra of its
cancelled microphones, the per-bin power of its echo estimate and the
reference's spectra, so that a later stage can reuse them without a
transform of its own.

`brenn_acoustics::spectrum` is the vocabulary such spectra cross in: the
block transform's definition, a public `Complex`, and `Spectra`, one block of
a stream's spectra stamped with the stream and the block's span.
`brenn_acoustics::spectrum::BlockTransform` makes those spectra for a stream
the canceller did not transform: it cuts any number of channels into blocks of
a power-of-two length and hands each block's spectra, computed exactly as the
canceller computes its own, so a reader of spectra reads either alike. It is a
stage on the stage protocol and allocates nothing after construction.

`brenn_acoustics::vad::Vad` reads such spectra, one block at a time, and says
which bins of a band stand above the stream's stationary floor (the minimum of
their smoothed power over a window, raised by a bias) and whether enough of
them do for the block to hold speech. Behind the Kalman canceller it takes the
canceller's spectra and its echo power, so that the device's own playback is
not taken for a talker, and computes no transform of its own. It tells a
talker from a quiet room or a steady noise, not from music; a sound that holds
its bins with short gaps raises the floor under itself. It is a stage on the
stage protocol and allocates nothing after construction.

Where such sound is arriving from is found by three blocks, each public and
usable on its own, on any layout. `brenn_acoustics::pair_spectra` holds the
evidence: `PairSums`, the cross-spectrum per pair of microphones and bin over
the marked bins of the blocks it is handed, which adds across blocks, and
`NoiseCross`, the room's own cross-spectrum for a caller to subtract from it.
`brenn_acoustics::pair_response` says what summed evidence reads:
`PairResponse` is the phase transform's steered response at any region, and
`LineScan`, for microphones on one line, and `DirectionScan`, for any other
layout, search it and report peaks at positions on no list of candidates, with
a spread per peak from how far groups' own positions scatter and how far they
lie from the peak, and what the layout's geometry resolves at each peak, in
the shape of its sighting. The lobe is the main lobe of a model plane wave
from the peak over the bins the sum used, cut at half its value there: on a
line its two sides, on a plane its four extents, in a volume the largest of
the four rays it is searched along. The merge reach is how far to each side of
the peak two equal sources can lie and still make that one peak, a model
from the lobe's first inflection: on a line two sides, on a plane an angle
box, in a volume none. On the tested line at broadside the lobe is 28.8° wide
and two sources merge under 33.2°. The model lobe itself is a public function
of each scan (`LineScan::model`, `DirectionScan::model`). A line reports a cone about the line with two sides,
a planar layout an angle box about a direction and its mirror image, any other
layout a direction.
`brenn_acoustics::direction_tally::Tally` is the memory of one label's recent
groups of evidence and the rule that sums them for a reading over a span.

`brenn_acoustics::speech_direction::SpeechDirection` is a ready-made assembly
of those blocks. It reads each block's spectra and the detector's marks under
a label its caller gives per block, with a flag saying whether the block is
the room's noise, and on request reports per label the places the label's
recent evidence reads, as sightings whose region reaches on each side as far
as the larger of the lobe's extent there and the spread. Each sighting states
apart the spread with how many groups it is of, the lobe and the merge reach,
and the peak it observed. A label
may subtract the noise or not, so one state reports what sounds while a
detector hears speech and what sounds while it does not. It cannot tell a
talker from music, so it stamps a label's sightings with the kind its caller
configures; a second voice at once is carried weakly on a small line, and a
louder one, or a steady source as loud as the talker, can take the reading.
It is a stage on the stage protocol and allocates nothing after construction.

Beside them, `brenn_acoustics::delay::gcc_phat` is the delay between two
channels by generalised cross-correlation with the phase transform, to a
fraction of a frame.

`brenn_acoustics::array::Layout` says where the microphones of an array are,
for any layout: a line, evenly spaced or not, a square, a solid, or two arrays
whose positions were measured in one frame. Positions are in metres, in a
frame whose origin and axes the layout's builder chooses, and a layout is
handed its frames per metre, the one number that turns a distance into a time
on the microphones' clock; the crate holds no speed of sound. For a source's
region the layout gives how its sound reaches each microphone, ahead of the
layout's centre and at what level, reading the region's place and nothing of
its extents. `brenn_acoustics::region` is the vocabulary in which a source is said
to be somewhere with the whole of what its observer does not know about
where: five explicit primitives, each with its extents. A `Cone` is every
direction at an angle from an axis, from an apex, reaching a stated way toward
the axis and a stated way away from it, its two sides: a line of microphones'
reading about its line, a direction with an error about it, a camera's bearing
without depth. An `AngleBox` is every direction within a rectangle of angles
about an axis, oriented by a second direction `up`, with four extents, ahead
and behind toward and away from `up`, and to and from its side: microphones in
one plane, with `up` toward the plane's normal, or any observer whose error
differs along two axes across its bearing. A `Ball` is a place within a
radius. A `Ring` is a circle about a line, within a half width: a line of
microphones' reading of a near source. A `Mirrored` is a cone, an angle box or
a ball and its mirror image in a plane: microphones in one plane. `Extents`
says how far a region reaches apart from where it is, and a region's place is
the region at no extent. A `Sighting` adds whether the source is a talker, how
sure, who says so, and beside its region, each where its observer states it,
three claims of their own. A `Deviation` is how far the place may be off on the
evidence it rests on: a `Scatter`, measured from the producer's own estimates
of the place, with how many there were, or `Modelled`, one standard deviation
by the producer's model. A `Resolution` is what the observer's geometry cannot
tell apart there, the lobe one point source would make and the merge reach
under which two sources are one peak, in the region's own shape and models of
the observer, not statements about its sources. The observed peak is the
extents of the peak the observer saw, measured on one reading. A region is
where its producer says the source may be, by a rule that producer states, and
none is a bound. A region and a sighting save and restore by
the rules of `brenn_stage::saved`.
`brenn_acoustics::array::LineArray` is an interface for a line in the line's
own terms, its spacing a travel time and its angle from the line's axis, and
translates to a layout and, through `LineArray::cone`, to a cone about its
axis.

`brenn_acoustics::calibration::Calibration` says how each microphone of an
array differs from an ideal one at its position, in gain and in phase, by
frequency: a representation, handed in by its caller, which saves and
restores by the rules of `brenn_stage::saved`. Six stages read it wherever
they model how sound reaches the microphones, and each takes a new one while
it runs, keeping what it has learned: `speech_direction`, `noise`,
`sidelobe_noise`, `superdirective`, `mvdr` and `sidelobe`. `pair_response`'s
`PairResponse`, `LineScan` and `DirectionScan`, rules over a value and not
stages, read one too and take a new one the same way. They read how the
microphones differ from each other, and a gain common to them all changes
nothing (`pair_response` reads no gain at all). The older stages
for a line of microphones, `beam::FixedBeams`, `beam::SelectedBeam` and
`doa::Direction`, do not read one. Nothing in the crate estimates a
calibration.

`brenn_acoustics::superdirective::SuperdirectiveBeams` steers beams at
regions, on any layout. Each beam is a filter per microphone designed from a
model of a noise field arriving equally from every direction, which depends on
the layout alone: it learns nothing from the audio. A floor on the white noise
gain bounds how much it amplifies noise independent in each microphone. It
takes a region at any time, runs over any span of retained microphones, and
allocates nothing after construction.

`brenn_acoustics::noise::NoiseStatistics` learns, for each place its caller
listens at, the covariance of the microphones bin by bin over the sound that
did not come from that place: a bin that sounds more like another watched
place than like the target is learned while the talker speaks, a bin of its
band at the stream's floor is learned, and the rest only in blocks that are somebody
else's as a whole or that the caller says hold nothing of the target's
talker. Which places a layout can tell apart at a frequency is read from the
layout. `brenn_acoustics::mvdr::MvdrBeams` steers beams at locations, as the
superdirective beam does, each designed from such statistics in the bins
they have learned and from the superdirective beam's model elsewhere, with a
null towards each place its caller knows to hold a noise source; with
nothing learned and no known place it is the superdirective beam. Both work on any layout and
allocate nothing after construction. On every recording in a furnished room
read so far the learned beam came out within 1.3 dB of the superdirective
beam, and within 0.6 dB on the interfering source; its gain over the
superdirective beam is shown on generated signals only, where a source
reaches the microphones directly.

`brenn_acoustics::sidelobe_noise::SidelobeNoise` learns, for each place its
caller may come to listen at, the covariance of the microphones over a
window of two blocks stacked with the windows before it, from whole
stretches of a quarter of a second: each stretch is scored by how much of its
sound came from the place, and a gate accepts the quieter share of the
recent stretches, so that a place learns from the stretches in which its
talker paused. The caller may say, per place and block, that the gate
decides, that the block is to be learned, or that it is to be held out; an
accepted stretch waits a set time before it is learned, so that at a wake
the phrase can still be refused. `brenn_acoustics::sidelobe::SidelobeBeams`
steers beams at locations, each a superdirective beam less what taps over
the current and past windows predict of it from the sound that does not come
from the location, the taps solved from such statistics; with nothing
learned it is the superdirective beam on windows. Both work on any layout,
compute their windows from block spectra, and allocate nothing after
construction. On recordings in two furnished rooms, with the beam set from
the statistics at each command, five taps took an interfering voice, pink
noise or music 2 to 5.5 dB further down than the superdirective beam, and a
transcriber made 40 word errors in 1024 words where the superdirective beam
made 218, and 10 in 512 on a voice alone against 11; with no word from the
caller, 85 in 1536 against 229. Where the talker speaks without a break the gate
learns the talker, and the caller's word is the remedy.

For a line of microphones, `brenn_acoustics::beam::FixedBeams` steers
delay-and-sum beams whose angles can be set at any time,
`brenn_acoustics::doa::Direction` estimates the direction of the dominant
source at a fixed interval, `brenn_acoustics::beam::Selector` decides from
such readings which beam of a fixed set the source is on, and
`brenn_acoustics::beam::SelectedBeam` puts out one beam of a fixed set and
moves to another, with a fade, when it is told. The decision is a stage apart
from the beams, so the output can be moved by readings from anywhere.

Nothing yet follows a delay that changes, and nothing models a loudspeaker's
distortion.

`brenn_acoustics::level::mean_square` is a channel's mean square over a span
of a frame source, at the source's own scale: a stage without state, read
over any span the source holds, allocating nothing.

`brenn_acoustics::activity::Activity` says whether one channel of a stream
holds signal, block by block: each block's mean square and whether it is
above a floor its caller sets, as a message stamped with the stream and the
block's span. It joins no blocks into runs, and allocates nothing after
construction.

A second crate, `brenn_stage`, is the stage protocol: the vocabulary a stage
of an audio pipeline is written in (a span of frame indices, read and write
access to a stream's frames in pieces, messages stamped with the stream and
span they describe, and a stage's delay and look-back) and the conventions a
stage follows, so that thin glue can call any stage. It also carries what
every stage shares: a cursor that keeps a stage's place in its input, the
error for a span that does not continue, is not held or has no room, and an
adapter that hands a source or sink out in short pieces. Its `saved` module
states how a stage's state is saved to bytes and restored into a state built
from the same configuration, which then continues exactly as the saved one
would, and gives the helpers that write and read the bytes; the activity
stage, the Kalman canceller, the fixed beams and the detector implement it, as do the
cursor and the table of epochs. It has no dependency;
`brenn_acoustics` depends on it. The Kalman canceller, the beams, the
selection, the direction estimate and the activity stage are on it. The direction estimate
reports each reading stamped with the frames it describes, so a caller asks
for the direction of a span it chooses by running a fresh estimate over that
span; a beam over a past span is a fresh beam, steered to its angle, run over
that span of retained microphones. The echo canceller, the high-pass and the
delay estimates still take and return plain slices.

`brenn_stage` defines what time is in a pipeline: a clock, an epoch (one
start of a clock's count), a stream on a clock, and a break, where counts
went missing in unknown number; a frame's full address is its stream, its
clock's epoch and its index. It carries the identities of clocks and epochs,
a clock's nominal rate, the full address of a span, the envelope in which
glue carries a message under its full address once it leaves the pipeline
(`Addressed`, made by `Message::addressed`), the table in which
glue holds which clock each stream is on and asks whether streams it is
about to hand to one call share one (`StreamClocks`), and beside it the
identity of the epoch each clock is in (`ClockEpochs`). Every stage states what it assumes of
clocks; each assumes its inputs share one. No stage that crosses clocks
exists yet.

## Building

Bazel is the build. On linux x86_64 a fresh clone needs bazelisk (as
`bazel`), git and make:

```sh
make setup   # once per clone: wires the git hooks
make check   # the gate
```

On linux aarch64 the C toolchain has no pinned sysroot, so building the gate
tools also needs the host's libc headers and libraries.

`make help` lists every target. The two crates also have Cargo manifests, in
one Cargo workspace rooted at `Cargo.toml`, for Cargo consumers; a test in
the default check holds them to the Bazel build.

## Licence

Apache-2.0; see `LICENSE` and `NOTICE`.
