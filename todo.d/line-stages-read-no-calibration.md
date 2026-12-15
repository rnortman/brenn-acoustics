`beam::FixedBeams`, `beam::SelectedBeam` and `doa::Direction` model the
microphones of a line from an `array::LineArray` alone and read no
`calibration::Calibration`: a caller that states how its microphones differ
in gain and phase is heard by the six stages that read one
(`speech_direction`, `noise`, `sidelobe_noise`, `superdirective`, `mvdr`,
`sidelobe`) and not by these three. The two beams' filters are made by one function, `beam`'s
`steer`, as windowed-sinc fractional delays, which can state a delay per
microphone and nothing else; reading a calibration there means a filter
design that can state a gain and a phase per frequency in place of those
delays. `doa::Direction` divides each pair's cross-spectrum by its magnitude
and turns it back by the delay a direction implies, so reading a calibration
there means taking each microphone's stated phase out of those terms.
`doa::Direction`'s search is the one `pair_response::LineScan` makes over a
caller's sums with a calibration, so rebuilding `doa::Direction` on that
block gives it one. Each
would hold its calibration beside its `LineArray` and take a new one while
it runs, as the six do. It was left out when the calibration was added
because for the beams it is a second filter design, written for the
simplest beam in the crate. Done when each of the three takes a calibration
and a test of each shows a stated gain and phase error undone, as the six
stages' tests show it, or when a stage that will not be given one is
removed from the crate.
