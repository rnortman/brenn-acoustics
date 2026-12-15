- Direction scans can now report each peak's observed shape: `observed`
  on `LineScan`, `DirectionScan` and `Scan` measures a peak's extents at
  half its height, in the same shape as the lobe an ideal point source
  would make there, so the two can be compared. A peak wider than that
  lobe suggests a spread-out source or more than one source; a peak no
  wider does not prove a single source. It is a measurement, not a bound.
- `speech_direction` sightings carry these new claims: the observed peak
  beside the ideal lobe, and how many groups their scatter was measured
  over. The scatter is of single groups' estimates, so it does not shrink
  as more groups are added.
