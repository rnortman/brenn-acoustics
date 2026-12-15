- Every peak a line or planar direction scan reports now says how close
  two equally loud talkers can be and still show up as that one peak (its
  merge reach, `region::Resolution::merge`), worked out from the array's layout
  and the frequencies the reading used. It is a model, not yet checked
  against a recording. On the tested line array at broadside, two sources
  merge under 33.2° apart, against a one-source lobe 28.8° wide. Arrays
  laid out in three dimensions state none yet.
- A `speech_direction` sighting carries the same figure as its
  resolution's `merge` (`None` for a three-dimensional array).
- The scans expose the peak a single ideal source would make,
  `LineScan::model` and `DirectionScan::model`, so callers can compare
  what they observe against it.
