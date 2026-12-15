- `spectrum::BlockTransform`: the block transform as a stage on the stage
  protocol. It cuts a stream of any number of channels into blocks of a
  power-of-two length and hands each block's spectra, stamped with the stream
  and the frames the block covers, computed exactly as the echo canceller
  computes the spectra it hands. A reader of spectra, such as `vad::Vad`,
  can now run on a stream the canceller did not transform without bringing
  its own transform. Where the stream breaks, a partial block is dropped and
  blocks start afresh. It rejects bad settings and bad input rather than
  guessing, and allocates nothing after construction.
