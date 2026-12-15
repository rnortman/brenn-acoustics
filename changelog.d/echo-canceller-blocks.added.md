- `reference_spectra::ReferenceSpectra`: the loudspeaker reference's
  pre-processing for an echo canceller as a stage of its own, done once
  whatever the number of microphones. For each block of 256 frames it hands
  the transform of that block and the one before, the spectra of the blocks
  before it and each spectrum's per-bin powers, and whether the block is too
  quiet for a canceller to adapt on. The views it hands,
  `ReferenceBlock` and `ReferenceTail`, can also be built by a caller from
  spectra it holds, and `bin_powers` computes the powers exactly as the
  stage does. Its state can be saved, restored, set to chosen contents and
  read; it allocates nothing after construction.
- `kalman_mic::MicCanceller`: the Kalman echo canceller for one microphone
  as a stage of its own. It takes each block's reference spectra as a
  `ReferenceBlock`, from `ReferenceSpectra` or built by its caller, reads
  one channel of a source and writes one channel of a sink, and adapts by
  its own error, gain and variance, so what it writes depends on no other
  microphone. Several cancellers share one `Workspace`, passed beside them.
  It reports each block's observation and hands its residual spectrum and
  echo power; its filter can be read and set as a prior, and its state
  saved, restored, set to chosen contents and read. It allocates nothing
  after construction.
- `kalman_echo::CancelledBlock::reference`: each block's view now hands the
  reference's spectra, their powers, the hold and the mean square, at no
  transform of its own. `KalmanCanceller::reference` and
  `KalmanCanceller::mic` read the canceller's parts, and
  `KalmanCanceller::set_reference` and `KalmanCanceller::set_mic` set them to
  chosen contents, refusing with the new `KalmanError::Reference` and
  `KalmanError::Mic`.
