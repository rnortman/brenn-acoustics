- Breaking: `KalmanCanceller::process` (the Kalman echo canceller) takes one
  more argument, `blocks`, a function it calls once per completed block with
  a `CancelledBlock`: the spectra of the cancelled microphones and the
  per-bin power of its echo estimate. A caller with no use for them passes
  `&mut |_| {}`. Audio output, observations and saved state are unchanged.
