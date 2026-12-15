- Breaking: the constructors of `NoiseStatistics`, `SidelobeNoise`,
  `SuperdirectiveBeams`, `MvdrBeams` and `SidelobeBeams` now
  take a `Calibration` after the layout. To keep today's behaviour, pass
  `Calibration::identity(layout.mics(), 2)`. Their error types gain two cases,
  `CalibrationMics` and `CalibrationPoints`, for a calibration that does not
  match the array.
