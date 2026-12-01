- Signal level: `level::mean_square` gives one channel's mean square (its
  average power) over a span of frames, at the source's own scale. It is a
  stateless stage on the stage protocol, so it can measure any stretch of
  audio its source still holds. It rejects an unknown channel, an empty span,
  a span no longer held and non-finite samples, and allocates nothing.
