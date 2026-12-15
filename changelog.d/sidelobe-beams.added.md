- Sidelobe cancellers, `sidelobe::SidelobeBeams`: beams towards chosen
  locations that subtract the noise not coming from the location. Each beam
  starts from the superdirective beam (optionally with nulls towards known
  noise sources) and removes what a short filter over the current and past
  windows predicts of the interference; the location itself passes at gain
  1. On recordings in furnished rooms it took an interfering voice, noise or
  music 2 to 5.5 dB further down than the superdirective beam, and cut a
  transcriber's word errors with an interferer from 218 to 40 in 1024
  words. Works on any microphone layout, is a stage on the stage protocol,
  re-designs its filters from fresh `sidelobe_noise` statistics (or figures
  built elsewhere) without allocating, and falls back to the superdirective
  beam until it has learned anything. Its lag is two blocks less a frame.
