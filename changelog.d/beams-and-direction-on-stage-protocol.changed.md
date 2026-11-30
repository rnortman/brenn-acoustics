- Breaking: the direction estimate and the beams now run on the stage
  protocol (`brenn_stage`), as the Kalman echo canceller already does: they
  read and write frames through `FrameSource` and `FrameSink`, report
  through stamped messages, declare their delay through `timing`, handle
  gaps through `lost`, and allocate nothing per call.
  - `doa::Direction` emits each reading as a `Message<Reading>` stamped with
    the microphone stream and the `window` frames it describes;
    `Reading::frame` is removed in favour of that span. A fresh estimate run
    over one window gives the same reading, to the bit.
  - `beam::FixedBeams::process` returns the span it wrote. Output frame `n`
    is now aligned with microphone frame `n` (written `lag` frames later),
    so the first `lag` frames, which described time before the stream
    began, are no longer produced. `output_lag` is replaced by `timing`.
  - `beam::SelectedBeam` is split: the decision moves to `beam::Selector`,
    and `SelectedBeam` is now only the output channel, moved by `select`
    with a fade. Glue runs `Direction`, feeds readings to the selector and
    selections to the output; `SelectedBeam`'s documentation gives the call
    order that reproduces the old fades. `SelectionConfig` is removed.
- Breaking: error types follow. `BeamError::LengthMismatch` and
  `BeamError::Direction` are removed, and `Span`, `BeamOutOfRange`,
  `FadeRunning`, `ReadingOutOfOrder` and `ReadingAngleOutOfRange` added. A
  fade longer than `hold * hop` is no longer refused at construction; a move
  during a running fade is refused instead, and `FadeOutOfRange` now refuses
  only a fade of 0. The selector refuses a reading whose angle is not finite
  or outside `[0, pi]`. `DirectionError::LengthMismatch` is replaced by
  `DirectionError::Span`.
- Breaking: `KalmanError::NotContinuous`, `NotHeld` and `NoRoom` are merged
  into `KalmanError::Span(SpanError)`, carrying the same values; spans in
  its messages are now written `[start, end)`.
