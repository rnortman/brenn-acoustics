- Band level: `level::band_level` gives one channel's level in a band of bins
  of one block's spectra, the mean of `|X[k]|² / B` over the band, which reads
  a white noise's variance. It rejects an unknown channel, a band out of order
  or beyond the block's bins and non-finite values, and allocates nothing.
