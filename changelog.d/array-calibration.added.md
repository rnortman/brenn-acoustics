- Array calibration: a new `calibration` module whose `Calibration` type
  says how each microphone of an array differs from the others, as a gain and
  a phase across frequency. Six stages now take it into account wherever they
  model how sound reaches the microphones: `speech_direction`, `noise`,
  `sidelobe_noise`, `superdirective`, `mvdr` and `sidelobe`. A calibration is
  supplied by the caller; nothing in the crate measures or estimates one yet.
  Only differences between microphones matter: a gain shared by all of them
  changes nothing.
- Each of those six stages can be handed a new calibration while it runs
  (`set_calibration`), without allocating and without losing what it has
  learned, and reports the one it holds (`calibration`). A calibration is
  saved and restored like any other stage state.
- `SidelobeNoise::forget_scores` clears the recent scores it keeps per target
  while keeping what it has learned, for a caller whose new calibration makes
  the old scores stale.
- The older line-array stages, `beam::FixedBeams`, `beam::SelectedBeam` and
  `doa::Direction`, do not read a calibration yet.
