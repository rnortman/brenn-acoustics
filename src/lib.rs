//! Acoustics algorithms for microphone arrays, free of I/O and of any
//! hardware dependency.
//!
//! Every function here takes samples and returns results: nothing reads or
//! writes a file, a device or the network. Samples are plain scalar `f32`.
//!
//! **Clocks.** A frame is one count of a stream's sample clock, in the sense
//! of `brenn_stage`'s documentation. Every delay, lag and filter length in
//! the crate is in frames of the clock of the stream it is applied to. A
//! position in space is in metres: a microphone's in [`array::Layout`], a
//! source's in [`region`]. The one number that joins the two is a layout's
//! frames per metre, which whoever builds the layout hands it;
//! [`array::LineArray`] states its spacing as a travel time, in frames. The
//! crate reads no rate and holds no speed of sound: each figure in hertz,
//! seconds or metres per second in its documentation is at a nominal 16 kHz
//! and 343 m/s. The stages on the protocol state their clock assumptions
//! in their own documentation. The slice modules, [`echo`], [`filter`] and
//! [`delay`], take signals with no key and no index: two slices handed to one
//! call are taken as one clock, one epoch, index for index.
//!
//! - [`array`]: where the microphones of an array are, for any layout
//!   ([`array::Layout`]), and how a source's sound reaches each of them
//!   ([`array::Layout::arrivals`]); and a line of evenly spaced microphones
//!   in its own terms ([`array::LineArray`]), which translates into those.
//! - [`calibration`]: how each microphone of an array differs from the
//!   others, a gain and a phase per frequency per microphone
//!   ([`calibration::Calibration`]), saved by the rules of
//!   `brenn_stage::saved`. It is a representation; nothing in the crate
//!   estimates one.
//! - [`region`]: the one vocabulary in which a source is said to be
//!   somewhere: where a source is with the whole of what its observer does
//!   not know about where, as explicit primitives each with its extents
//!   ([`region::Region`], [`region::Extents`]), and a source said to be within one, with its
//!   kind, how sure and from whom, and each as its own claim how far its
//!   place may be off ([`region::Deviation`]), what its observer's geometry
//!   resolves there ([`region::Resolution`]) and the peak it observed
//!   ([`region::Sighting`]); both saved by the
//!   rules of `brenn_stage::saved`.
//! - [`vec3`]: the three-vector arithmetic the crate works regions and
//!   layouts in, in `f64`, for a reader that works regions outside it.
//! - [`superdirective`]: superdirective beams towards locations, for any
//!   layout, each a filter per microphone designed from a model of the noise
//!   field that depends on the layout alone
//!   ([`superdirective::SuperdirectiveBeams`]), a stage on the stage
//!   protocol.
//! - [`noise`]: what the noise looks like across a layout's microphones, bin
//!   by bin, for each place its caller listens at, learned from block spectra
//!   while holding out the sound that came from that place
//!   ([`noise::NoiseStatistics`]), a stage on the stage protocol.
//! - [`mvdr`]: beams towards locations that suppress the noise their caller
//!   has learned, for any layout, designed from [`noise`]'s statistics and
//!   from the superdirective beam's model where nothing has been learned
//!   ([`mvdr::MvdrBeams`]), a stage on the stage protocol.
//! - [`sidelobe_noise`]: what the noise looks like across a layout's
//!   microphones and the windows before, for each place its caller may come
//!   to listen at, learned from the stretches of sound in which that place
//!   was quietest and as its caller's word allows
//!   ([`sidelobe_noise::SidelobeNoise`]), a stage on the stage protocol.
//! - [`sidelobe`]: beams towards locations, for any layout, that cancel
//!   through taps over the current and past windows what of the noise does
//!   not come from the location, designed from [`sidelobe_noise`]'s
//!   statistics ([`sidelobe::SidelobeBeams`]), a stage on the stage protocol.
//! - [`activity`]: whether one channel of a stream holds signal, block by
//!   block: each block's mean square and whether it is above a floor
//!   ([`activity::Activity`]), a stage on the stage protocol.
//! - [`delay`]: the delay between two channels, to a fraction of a frame
//!   ([`delay::gcc_phat`]), and where the echo of a reference sits in a
//!   microphone, in whole frames ([`delay::reference_delay`]).
//! - [`echo`]: a per-microphone echo canceller, fed in blocks
//!   ([`echo::Canceller`]).
//! - [`reference_spectra`]: the loudspeaker reference's pre-processing for
//!   an echo canceller, done once whatever the number of microphones: each
//!   block's transform, the history of them and their per-bin powers, and
//!   whether the block is quiet enough that a canceller holds
//!   ([`reference_spectra::ReferenceSpectra`]), a stage on the stage
//!   protocol; and the views it hands, which a caller can also build from
//!   spectra it holds ([`reference_spectra::ReferenceBlock`]).
//! - [`kalman_mic`]: the echo canceller for one microphone, a frequency-domain
//!   adaptive Kalman filter whose weights, variance and error power are its
//!   own, taking the reference's spectra from a
//!   [`reference_spectra::ReferenceBlock`] and reading and writing one
//!   channel ([`kalman_mic::MicCanceller`]), a stage on the stage protocol
//!   with its working space passed beside it ([`kalman_mic::Workspace`]).
//! - [`kalman_echo`]: a ready-made assembly of [`reference_spectra`] and a
//!   [`kalman_mic`] canceller per microphone, an echo canceller for several
//!   microphones against one reference that reports each block
//!   ([`kalman_echo::KalmanCanceller`]). It is a stage on the stage protocol,
//!   the `brenn_stage` crate: it reads and writes frames through
//!   `brenn_stage::FrameSource` and `brenn_stage::FrameSink`, reports
//!   through messages, and hands each block's spectra, echo power and the
//!   reference's spectra ([`kalman_echo::CancelledBlock`]).
//! - [`filter`]: a high-pass to put ahead of either ([`filter::HighPass`]).
//! - [`level`]: a channel's mean square over a span of a frame source
//!   ([`level::mean_square`]), a stage without state on the stage protocol;
//!   and one channel's level in a band of bins of one block's spectra
//!   ([`level::band_level`]).
//! - [`spectrum`]: the block transform, and the spectra of one block of a
//!   stream as stages hand them to each other ([`spectrum::Spectra`]); and
//!   the block transform as a stage on the stage protocol, for a stream the
//!   canceller did not transform ([`spectrum::BlockTransform`]).
//! - [`vad`]: whether a stream holds sound standing above its stationary
//!   floor in a band, block by block, and which bins do, from each block's
//!   spectra ([`vad::Vad`]), a stage on the stage protocol. Behind
//!   [`kalman_echo`] it reads the canceller's spectra and echo power.
//! - [`pair_spectra`]: the evidence of where sound is coming from, a
//!   cross-spectrum per pair of microphones and bin summed over blocks
//!   ([`pair_spectra::PairSums`]), and the room's own cross-spectrum, an
//!   average for a caller to subtract from it
//!   ([`pair_spectra::NoiseCross`]).
//! - [`pair_response`]: what summed pair evidence says about where, on a
//!   layout with a calibration: the phase transform's steered response at
//!   any region ([`pair_response::PairResponse`]), and scans reporting
//!   peaks off any list, each with a spread and the count of looks it is
//!   of, what the geometry resolves there, in the shape of its sighting:
//!   the lobe one source would make and, on a line or a plane, the merge
//!   reach under which two sources are one peak, with the model lobe
//!   handed out, and the peak's own extents as the map shows it; on a line
//!   of microphones
//!   ([`pair_response::LineScan`]), on any other layout over directions
//!   ([`pair_response::DirectionScan`]) and as the layout calls for
//!   ([`pair_response::Scan`]).
//! - [`direction_tally`]: the memory of one label's recent groups of pair
//!   evidence and the rule that sums its voters for a reading over a span
//!   ([`direction_tally::Tally`]).
//! - [`speech_direction`]: where sound standing above a stream's floor is
//!   arriving from, on any layout and on no list, over the last groups of
//!   blocks under each of its caller's labels, from each block's spectra and
//!   [`vad`]'s marks, reported as sightings whose region is the layout's
//!   lobe, on each side, widened by the scatter it measured, and which state
//!   apart the scatter with its count of looks, the lobe and the merge
//!   reach, and the peak observed ([`speech_direction::SpeechDirection`]),
//!   a stage on the stage protocol
//!   and a ready-made assembly of [`pair_spectra`], [`pair_response`] and
//!   [`direction_tally`].
//!
// TODO(stages-not-on-protocol-echo-filter-delay): move these onto the
// stage protocol and remove the sentence below.
//! [`echo`], [`filter`] and [`delay`] take and return plain slices.
//!
//! [`delay`], [`echo`] and [`filter`] compose as follows; [`kalman_echo`]
//! composes as its own documentation says. High-pass the reference and each
//! microphone, one [`filter::HighPass`] each. Find the delay once, with
//! [`delay::reference_delay`] over a span in which the reference sounds.
//! Pass its `frames`, or 0 when it is negative, as the `echo_delay` of one
//! [`echo::Canceller`] per microphone; an echo leading its reference by no
//! more than the canceller's `lead` is covered by the lead taps. Lay each
//! output over its microphone by [`echo::Canceller::output_lag`].
//!
//! For a line of microphones, in the terms of [`array::LineArray`]:
//!
//! - [`beam`]: three stages on the stage protocol. Delay-and-sum beams whose
//!   angles can be set at any time ([`beam::FixedBeams`]); a decision, from
//!   direction readings, of which beam of a fixed set the dominant source is
//!   on ([`beam::Selector`]); and one channel on one beam of a fixed set,
//!   moved with a fade when it is told ([`beam::SelectedBeam`]).
//! - [`doa`]: the direction of the dominant source, read at a fixed
//!   interval and reported as messages stamped with the frames each reading
//!   describes ([`doa::Direction`]), a stage on the stage protocol.

pub mod activity;
pub mod array;
pub mod beam;
mod beam_design;
mod buffer;
pub mod calibration;
mod complex64;
pub mod delay;
pub mod direction_tally;
pub mod doa;
pub mod echo;
mod fft;
pub mod filter;
mod filter_bank;
pub mod kalman_echo;
pub mod kalman_mic;
pub mod level;
mod likeness;
pub mod mvdr;
pub mod noise;
pub mod pair_response;
pub mod pair_spectra;
pub mod reference_spectra;
pub mod region;
pub mod sidelobe;
pub mod sidelobe_noise;
pub mod spectrum;
pub mod speech_direction;
mod stage_io;
pub mod superdirective;
#[cfg(test)]
mod test_signals;
pub mod vad;
pub mod vec3;
mod windows;
