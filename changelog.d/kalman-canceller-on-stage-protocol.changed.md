- Breaking: the Kalman echo canceller (`kalman_echo::KalmanCanceller`) now
  runs on the new stage protocol. Its output is aligned with its input: it no
  longer lags by a block or starts with a block of zeros, and output values
  are otherwise unchanged. Callers now pass audio as `FrameSource`s and
  `FrameSink`s with the `Span` of frames to process, and spans must follow on
  from one another; `lost` declares a gap and flushes waiting output. The
  per-block observer callback is replaced by one message per microphone, and
  `Observation` is now plain data (`mic`, `held`, `mic_power`,
  `output_power`). `timing()` replaces `output_lag()`. New errors
  `ReferenceChannels`, `NotContinuous`, `NotHeld` and `NoRoom`;
  `LengthMismatch` is removed. Processing is tested never to allocate.
