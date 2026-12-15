- `array::Layout`: the microphones of an array anywhere, each position in
  metres in a frame of the caller's choosing, with the frames per metre that
  joins distance to the microphones' clock handed in by the caller.
  `Layout::arrivals` says, for a source's region, how many frames before
  the layout's centre each microphone hears it and at what level: a plane
  wave for a cone, spherical spreading for a ball's centre or a ring's
  circle. It reads the region's centre and never its width. A region whose
  shape is not a symmetry of the layout, or a cone whose apex is away from
  the microphones, is refused rather than guessed at.
- `array::LineArray::layout` and `array::LineArray::cone` translate a line
  of evenly spaced microphones and its angle into a layout and a cone about
  its axis.
