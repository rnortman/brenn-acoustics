- `superdirective::SuperdirectiveBeams`: superdirective beams towards
  locations, for any `array::Layout`, a stage on the stage protocol. Each
  beam is a filter per microphone designed against a model of sound arriving
  equally from every direction, with its white noise gain held at or above a
  floor the caller sets; it passes its location at gain 1 and learns nothing
  from the audio. A location can be set again at any time without
  allocating.
