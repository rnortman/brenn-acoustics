- A speech direction sighting is no longer narrower than the array can
  resolve. `speech_direction` now states each sighting's region from a
  floor reasoned from the array's geometry, widened on each side by the
  observed spread where the room is worse than the model. On the tested
  line array, with every bin of the band in use, the floor is 14.4° either
  side at broadside and wider toward the line's ends. On a planar layout
  the region reaches the array's plane wherever the peak's lobe does, so a
  source in the plane lies within its sighting.
- `pair_response` scans report that floor for each peak, the `lobe` of
  the `region::Resolution` that `resolutions` writes on `LineScan`,
  `DirectionScan` and `Scan`, as `region::Extents`: the main lobe of a
  model plane wave from the peak, cut at half its value, given the
  layout, its pairs and weights and the bins used. `sighted` builds a
  peak's sighting region from extents.
- A sighting states that floor as the `lobe` of its `region::Resolution`,
  `Extents` of the region's own shape, beside the spread, one number.
  `Sighting::new` refuses a lobe of another shape or with figures not
  finite or below zero, and a spread above the region's widest extent.
