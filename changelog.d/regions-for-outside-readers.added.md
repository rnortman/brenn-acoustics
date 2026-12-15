- A sighting's deviation may be `region::Deviation::Modelled`, for a
  direction sighting whose producer has its own error model (a tracking
  filter, say): one standard deviation of the position error under that
  model. It is saved as deviation byte 2.
- The `region` documentation now says that any reader combining sightings
  must document how it reads a sighting's claims together. The region
  types do not prescribe that rule, and no region is a hard bound.
- `vec3` is now public. It holds the crate's `f64` three-vector arithmetic,
  for code outside the crate that works with regions and layouts. It gains
  `narrow` (`f64` to `f32`), `add` and `across` (a unit vector at right
  angles to a given one).
