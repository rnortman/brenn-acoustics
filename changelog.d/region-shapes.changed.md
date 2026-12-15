- Breaking: saved regions and sightings from earlier versions can no
  longer be read. A region is now saved under the mark `rgn2` and a
  sighting under `sgt4`, and anything saved under an earlier mark is
  refused.
- A direction sighting now states the shape the array can actually
  resolve at that reading, not one symmetric width. On a line array a
  sighting states the lobe's two sides about its angle, which differ
  between broadside and end-on. On a planar array it states a rectangle
  of angles: how far the lobe reaches toward the plane, away from it, and
  along it to either side. Before, the one width had to cover the widest
  of these, about 69° along the plane where the lobe was about 38° on a
  50 mm square read below 4 kHz. Where the lobe reaches the plane, the
  region reaches `1e-5` rad past it, so a source in the plane lies within
  its sighting. A sighting off any plane (a volume layout) still states
  one width all round, the largest it finds.
- In the `region` module, `Cone` holds two sides, toward its axis and
  away from it (`Cone::sided`; `Cone::new` still draws equal sides), and a
  new primitive, `AngleBox`, holds the rectangle of angles about a
  direction with four extents. `Cone::holds` and `AngleBox::holds` say
  whether a bearing lies in the region; `AngleBox::image` mirrors a box
  and `AngleBox::with_extents` gives it other extents. `Region::extents`,
  returning a `region::Extents`, replaces `Region::half_width`, and
  `Region::place` gives the region with no extent. `Layout::arrivals`
  reads a region's place alone.
