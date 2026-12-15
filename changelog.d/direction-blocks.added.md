- Direction finding as building blocks, each public and usable on its
  own, on any microphone layout:
  - `pair_spectra`: `PairSums`, the evidence of where sound is coming
    from, a cross-spectrum per pair of microphones and frequency bin
    that adds across blocks, and `NoiseCross`, an average of the
    room's own cross-spectrum for a caller to subtract from it.
  - `pair_response`: what summed evidence says about where.
    `PairResponse` gives the phase transform's steered response at any
    region. `LineScan`, for microphones on one line, and
    `DirectionScan`, for any other layout, search it and report peaks
    at positions that come off no list of candidates, and a width per
    peak from how far shorter stretches' own positions scatter and how
    far they lie from the peak, and say which peak each stretch's own
    position belongs to. A line reports a cone about the line, a planar
    layout a direction and its mirror image, any other layout a
    direction. Both take a calibration, and regions to look in or to
    pass over, which a caller can check before it changes anything.
  - `direction_tally`: `Tally`, the memory of recent groups of
    evidence and the rule that sums them for a reading over a span. It
    holds no label; a caller keeps one per label.
- `speech_direction::SpeechDirection`: a ready-made assembly of those
  blocks, a stage that says where sound that stands above the room's
  steady background noise is coming from. Its caller says per block
  which label the block is read under and whether it is noise, so one
  state reports what sounds while a detector hears speech and what
  sounds while it does not. A label reads only the bins its caller
  marks. A speech detector marks few bins of a steady source, so a
  caller that wants a steady source's place marks every bin of that
  label's blocks. Each sighting's region is the position the
  evidence reads, with a width the stage measured, and states that
  width as a `region::Deviation::Scatter`. It cannot tell a talker from music, so it
  stamps a label's sightings with the kind its caller configures (see
  `region::Kind::Unclassified`); a second voice at once is carried
  weakly on a small line of microphones, and a louder one can take the
  reading. A steady source as loud as the talker or louder can take it
  too: read under a speech detector's marks, the background subtraction
  lessens its pull and does not remove it. It takes a calibration,
  which can be replaced while it runs, rejects bad settings and input
  rather than guessing, and allocates nothing after construction. Its
  state saves and restores, as do `PairSums`, `NoiseCross` and `Tally`
  on their own.
- `array::Layout::line` and `Layout::plane` say whether a layout's
  microphones lie on one line or in one plane, and `Layout::travel`,
  the frames sound takes between two microphones, is public.
