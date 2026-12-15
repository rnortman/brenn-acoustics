- `kalman_echo::KalmanCanceller`: a microphone 0 of zeros while the reference
  plays no longer drives every other microphone's output up by orders of
  magnitude. Each microphone's step is bounded by its own error, so a silent
  microphone leaves the others as they would be without it.
