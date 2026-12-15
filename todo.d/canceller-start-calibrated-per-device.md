`kalman_mic::MicCanceller` starts a filter of zeros with its variance at
`START_FACTOR` (0.3) of the microphone's level against the reference,
measured over its first blocks not held, and at no more than
`START_CEILING` (1). Both constants are fixed in the source. The factor
was chosen on recordings of one device, a four-microphone pod whose
microphones recorded the playback 17 to 22 dB under the reference, where
the ceiling never binds; it stands for that hardware. Another device may
want another factor, or a start that is not measured at all: on a
device whose microphones record the playback more than about three
times as loud, in energy, as the reference, every path starts at the
ceiling and its pace depends on its level again. A caller can state a
start today only through `set_filter`, which takes one variance for
every microphone. The work: let a caller state the start per device,
from a figure a device calibration carries (each microphone's level
against its reference, or the factor), with today's measured start at
0.3 as what a caller that states none gets. Done when the start is a
setting a caller states per microphone, a test holds that a stated
start is the one used and that a canceller given none starts as today,
and the documentation says where a device's figure comes from.
