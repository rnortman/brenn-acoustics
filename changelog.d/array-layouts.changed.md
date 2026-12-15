- `array` now describes any layout of microphones. The line's angle, what a
  line cannot tell and the plane-wave assumption are the conventions of
  `array::LineArray`'s interface and no longer of every multi-microphone
  algorithm in the crate; `beam` and `doa` take their angles in the line's
  terms.
- `array::ArrayError` gains the variants `ScaleOutOfRange`,
  `PositionNotFinite`, `Coincident`, `TooFarApart`, `AngleOutOfRange` and
  `WidthOutOfRange`; a
  dependant that matches it exhaustively needs arms for them.
- The crate's statement of units: delays, lags and filter lengths are in
  frames, positions in space are in metres, and a layout is handed the frames
  per metre that joins the two.
