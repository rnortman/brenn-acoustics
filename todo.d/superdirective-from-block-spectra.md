`superdirective::SuperdirectiveBeams` applies each beam as a filter per
microphone, `beams * mics * (2 * lag + 1)` multiply-adds per frame.
`mvdr::MvdrBeams` applies its filters the same way, at the same cost, and
its filters change as its statistics are refreshed. The same
filters can be applied a block at a time from the block spectra
`kalman_echo` already hands (`CancelledBlock::residual`, the transform of
`[B zeros ; block]`): per beam and block, one product per microphone and
bin and one inverse transform, with the filter's tail added into the next
block. That writes the same frames to rounding wherever a filter is no
longer than `B + 1` taps, at about a tenth of the arithmetic per beam at
the tested setting. Add that way of running the beams, for a caller that
runs several continuously beside the canceller. To settle with it: the
interface of a state that holds a tail per beam.
