- Signal activity: `activity::Activity` tells, block by block, whether one
  channel of a stream holds signal. For each block of a fixed length it
  reports the block's mean square (its average power) and whether that is
  above a floor the caller sets, stamped with the stream and the frames the
  block covers. It is a stage on the stage protocol: where the stream breaks,
  it reports the block cut short and starts counting blocks afresh. It
  rejects bad settings and bad input rather than guessing, and allocates
  nothing after construction.
