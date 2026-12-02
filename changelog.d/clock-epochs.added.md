- `brenn_stage::ClockEpochs`, a fixed-size table recording which epoch (one
  unbroken run of counting) each clock is currently in. Pipeline glue keeps
  it beside its `StreamClocks` table, so a frame's full address — stream,
  epoch and index — can be put together without allocating.
  `ClockEpochs::began` records a clock's new epoch and returns the one it
  replaced, if any; `ClockEpochs::of` looks one up.
