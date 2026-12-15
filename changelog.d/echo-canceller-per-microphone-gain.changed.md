- Breaking: `kalman_echo::KalmanCanceller` is now the assembly of one
  `reference_spectra::ReferenceSpectra` and a `kalman_mic::MicCanceller` per
  microphone, and each microphone adapts by its own error, gain and variance
  where all took microphone 0's. What it writes for a microphone is, to the
  bit, what a canceller of that microphone alone writes; microphone 0's
  output, and a canceller of one microphone, are unchanged. Saved bytes are
  marked `kal3`, and bytes saved by earlier builds are refused. By a count on
  paper, four microphones at sixteen partitions cost about 20 % more
  multiplies a block than before, and the state about 297 kB in place of
  226 kB.
