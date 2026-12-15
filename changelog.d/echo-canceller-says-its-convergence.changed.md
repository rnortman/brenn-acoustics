- Breaking for a caller that builds the type: `kalman_mic::MicObservation`
  and `kalman_echo::Observation` state `starting`, whether the canceller was
  measuring its start, and three figures of its own convergence on every
  block: `unlearned_power`, the power it expects in the block's output from
  echo its filter has not learned, on the scale of `output_power`;
  `weight_energy`, its estimate of the path's energy; and `weight_variance`,
  its estimate of the error of those weights. The three are zero on a block
  that says `starting`.
