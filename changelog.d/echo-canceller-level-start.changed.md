- Breaking: the echo canceller now starts each microphone from a variance
  scaled to how loud that microphone hears the loudspeaker, so a louder path
  no longer converges more slowly than a quiet one. Before, every filter of
  zeros started at a fixed variance of `1e-2`. Now a `kalman_mic::MicCanceller`
  of zeros, and so each microphone of a `kalman_echo::KalmanCanceller`,
  measures its microphone's level against the reference over its first
  `max(32, 2 * partitions)` blocks whose reference is not held, starting at
  0.3 of that level (at most 1) and rescaling as the measurement is revised.
  `MicCanceller::start` reports whether the start is being measured, was
  measured (and at what variance), or was stated; `MicCanceller::set` and
  `KalmanCanceller::set_mic` take the start and refuse an inconsistent one,
  as restoring refuses such bytes; `set_filter` states it. Saved bytes are
  now marked `kmc2` and `kal3`; bytes saved by earlier builds are refused.
  On hand-measured recordings of one four-microphone pod, convergence was
  as good as or slightly faster than with the fixed start.
