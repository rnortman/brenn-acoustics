- `beam::Selector`: the rule that decides which fixed beam the dominant
  source is on (hold for a number of readings in a row, then move), now a
  stage of its own. It takes direction readings from any source and reports
  each move as a message naming the beam moved to and the beam left.
- `beam::FixedBeams::set_angle` re-steers a beam on a running state without
  allocating, and `FixedBeams::angles` reads the current angles. Together
  with `lost` and retained microphone frames, this gives a beam at any angle
  over a past stretch of audio.
- The stage protocol crate, `brenn_stage`, now carries the checks every
  stage shares, so stages no longer hand-roll them: `Cursor` (a stage's
  place in its input, and the check that a span continues), `check_held`,
  `check_room` and their common error `SpanError`; `Pieces`, a source or
  sink handed out in short pieces as a ring buffer would; `write_with`;
  `Span::from_len`; and `Span` displays as `[start, end)`.
