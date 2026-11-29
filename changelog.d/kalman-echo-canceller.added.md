- A second echo canceller, `kalman_echo::KalmanCanceller`, for several
  microphones at once against one loudspeaker reference. It adapts as it
  runs (a frequency-domain Kalman filter), slows down on its own when
  someone talks over the playback, and stops adapting while nothing plays.
  Caution: the first microphone given steers adaptation for all of them and
  must hear the echo about as loudly as the rest; if it is silent, the other
  outputs are not usable. Output lags the microphones by 256 frames. Each
  256-frame block reports, per microphone, the power before and after
  cancellation and whether adaptation held. It accepts blocks of any size
  with the same result however the signal is cut, can start from a supplied
  filter with a stated trust, exposes its filter for reading, and accepts
  `lost` to signal dropped samples. Bad settings, blocks and filters are
  refused without changing its state.
