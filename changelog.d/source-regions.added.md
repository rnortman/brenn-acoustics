- `region`: one vocabulary in which a source is said to be somewhere with
  the whole of what its observer does not know about where. A `Region` is
  one of five explicit primitives, each with its extents: a `Cone` (an apex,
  an axis, an angle from it and its two sides, toward the axis and away
  from it), an `AngleBox` (an apex, an axis, a direction `up` across it and
  four extents in angle, toward and away from `up` and to either side), a
  `Ball` (a centre and a radius in metres), a `Ring` (a circle about a line,
  with a half width in metres) and a `Mirrored` cone, angle box or ball (it
  or its mirror image in a plane). A region names no frame. A `Sighting`
  adds whether the source is a talker, how sure the observer is, which
  observer says so and, as a `region::Deviation`, how far the place may be
  off: none where its giver drew the region, claiming nothing of an error,
  or a `Scatter` its producer measured from its own estimates of the
  place. Every
  type is plain and `Copy`, and a region and a sighting save and restore by
  the rules of `brenn_stage::saved`.
