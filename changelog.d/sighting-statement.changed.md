- Breaking: a sighting (`region::Sighting`, one report of where a source
  was heard) no longer folds its uncertainty into a single width.
  `region::Width` is removed. Each sighting now states three separate
  claims, and each one is optional:
  - `deviation()`: how far the stated place may be off, either measured
    from the producer's own estimates (`Deviation::Scatter { spread,
    looks }`) or one standard deviation under the producer's error model
    (`Deviation::Modelled { sd }`);
  - `resolution()`: what the array's geometry cannot tell apart at that
    place (`region::Resolution`: the lobe a single point source would
    make, and the merge reach within which two sources show as one peak);
  - `observed()`: the extents of the peak the producer actually saw.
  `Sighting::new` takes `(region, deviation, resolution, observed, kind,
  confidence, observer)`.
- Breaking: saved sightings use the new mark `sgt4`. Sightings saved by
  earlier versions (`sgt3` or earlier) are refused.
- Breaking: `Resolution` moves from `pair_response` to `region`.
- Breaking: `speech_direction::Source::merge` is removed; read the merge
  reach from the sighting's resolution instead.
- Breaking: the direction scans' `widths` (on `LineScan`, `DirectionScan`
  and `Scan`) is renamed `scatters`. It takes the same arguments and
  writes, per peak, the same spread as before together with `looks`, the
  number of single-group estimates that fell in the peak.
