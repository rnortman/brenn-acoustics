- Noise statistics for the sidelobe canceller,
  `sidelobe_noise::SidelobeNoise`: learns, for each place you may listen at,
  what the noise looks like across the microphones and over recent windows,
  from the block spectra the echo canceller or `spectrum::BlockTransform`
  already produces. It learns a quarter of a second at a time and, by
  default, keeps the quieter stretches, so a place learns mostly from its
  talker's pauses; per place you can instead force a block to be learned or
  held out, and `refuse_waiting` drops a just-accepted stretch such as a
  wake phrase. It reports each stretch's score and decision, lends its
  statistics as `Stacked` (also constructible from outside figures), and
  allocates nothing after setup. Where a talker speaks without pause the
  default gate learns the talker; telling it which blocks to hold out is
  the remedy.
