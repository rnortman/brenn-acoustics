- A stage's state can now be saved to bytes and restored later, so a run can
  be stopped and resumed, or replayed from the middle. The restored state
  must be built from the same configuration, and from then on it behaves
  exactly as the saved one would have, to the bit. The activity stage
  (`Activity`), the Kalman echo canceller (`KalmanCanceller`) and the fixed
  beams (`FixedBeams`) support it, as do the protocol's `Cursor` and
  `ClockEpochs`. For the canceller this is an exact resume, which reading
  out its filter and setting it again is not. Supporting it is optional for
  a stage. The new `brenn_stage::saved` module states the rules and provides
  `Put` and `Take`, the helpers that write and read the bytes. A restore
  refuses bytes from another type, layout or configuration and leaves the
  state unchanged when it does. Neither saving into a vector with enough
  room nor restoring allocates memory.
