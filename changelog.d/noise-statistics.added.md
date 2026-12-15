- Noise statistics, `noise::NoiseStatistics`: learns, for each place you
  want to listen at, what the noise looks like across the microphones,
  frequency by frequency, from the sound that did not come from that place,
  for a beam that suppresses noise to be designed from. It works on any
  microphone layout. You give it the places to listen at, a list of places
  sound may come from, the per-frequency marks of the speech detector
  (`vad`) and, per place, whether the talker there may be speaking; it
  holds out the sound that seems to come from the listening place, so that
  it learns as little of the talker as it can, and learns a television or
  other source that never pauses while the talker speaks. Its statistics
  can also be built from figures held elsewhere. It rejects bad settings
  and input, and allocates no memory after it is set up.
