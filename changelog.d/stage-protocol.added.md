- A second crate, `brenn_stage` (Bazel `//brenn_stage`, Cargo `brenn-stage`):
  the stage protocol, a small shared vocabulary for writing a pipeline stage
  (an echo canceller, a beam, a detector) so that any pipeline code can call
  any stage. It names runs of frames (`Span`), gives read and write access to
  audio wherever it is held (`FrameSource`, `FrameSink`, and `Planar` /
  `PlanarMut` over plain slices), carries a stage's reports as `Message`s
  stamped with the frames they describe, and states a stage's delay
  (`Timing`). Its documentation sets out the conventions a stage follows. It
  has no dependencies. The Cargo manifest is now a workspace of both crates.
