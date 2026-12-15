- MVDR (minimum variance distortionless response) beams, `mvdr::MvdrBeams`: beams towards locations that suppress the
  noise you have learned, for any microphone layout, a stage on the stage
  protocol. Each beam passes its location at gain 1 and is designed from
  noise statistics (`noise::NoiseStatistics`, or figures built elsewhere)
  in every frequency they have learned, and from the superdirective beam's
  model elsewhere; with nothing learned and no known place it is the
  superdirective beam. You
  can name places known to hold noise sources, a television's or a
  refrigerator's, and the beam puts a null towards each in the frequencies
  not yet learned. Its white noise gain is held at or above a floor you
  set, which bounds what statistics that learned the talker can do to the
  talker. A beam is designed again whenever you hand it fresh statistics,
  without allocating. It rejects bad settings and input.
