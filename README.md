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
reference. It needs no rule to slow it while a near-end talker speaks,
reports each block's power before and after cancellation, and can start from
a filter given to it. Its gain is taken from the first microphone, which has
to hear the echo about as loudly as the others. It is a stage on the stage
protocol below, and allocates nothing after construction.

Beside them, `brenn_acoustics::delay::gcc_phat` is the delay between two
channels by generalised cross-correlation with the phase transform, to a
fraction of a frame.

For a line of microphones, `brenn_acoustics::array::LineArray` holds the
geometry and the conventions, `brenn_acoustics::beam::FixedBeams` steers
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
stage, the Kalman canceller and the fixed beams implement it, as do the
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

`make help` lists every target. The two crates also have Cargo manifests, in
one Cargo workspace rooted at `Cargo.toml`, for Cargo consumers; a test in
the default check holds them to the Bazel build.

## Licence

Apache-2.0; see `LICENSE` and `NOTICE`.
