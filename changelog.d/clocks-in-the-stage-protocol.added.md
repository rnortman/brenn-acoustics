- The stage protocol (`brenn_stage`) now defines time in a pipeline. A
  *clock* is something that counts (a device's sample clock, say); an
  *epoch* is one start of its count; a *break* is a point where an unknown
  number of counts went missing. A frame is fully addressed by its stream,
  its clock's epoch and its index. The conventions now require every stream
  handed to one stage call to be on one clock in one epoch, with no break
  inside the span; they also describe a future kind of stage that crosses
  between clocks (none exists yet).
- New types for the glue code that wires stages together: `ClockId`,
  `EpochId` (64 random bits minted where counting starts), `ClockSpec` (a
  clock and its nominal rate), `Address` (stream, epoch and span) and
  `StreamClocks`, a fixed-size table of which clock each stream is on. No
  stage takes them and no existing signature changed.
