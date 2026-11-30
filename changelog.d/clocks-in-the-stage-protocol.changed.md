- Every public item of both crates that handles frames or time now
  documents its clock assumptions: what its indices count, which inputs must
  share a clock and epoch, and what its discontinuity operation is for. The
  Kalman echo canceller states that its reference and microphones must be on
  one clock.
- `delay::ReferenceDelay::frames` no longer claims a live device cannot
  produce a negative delay.
