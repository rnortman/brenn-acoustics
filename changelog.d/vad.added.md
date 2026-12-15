- `vad`: a voice activity detector, `Vad`, on the stage protocol. Block by
  block, it reads a stream's spectra and reports, as a `Reading` message,
  which frequency bins of a band stand above the stream's steady background
  and whether the block holds speech. Behind the Kalman echo canceller it
  reuses the canceller's spectra and echo estimate, so the device's own
  playback is not taken for a talker and no extra transform is computed. It
  tells a talker from a quiet room or steady noise, not from music. It
  allocates nothing after construction and its state can be saved and
  restored.
