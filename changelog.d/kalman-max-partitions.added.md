- `kalman_echo::MAX_PARTITIONS` is now public: the most partitions (blocks of
  echo path) a `KalmanCanceller` accepts, so a caller can check a configured
  echo-path length against the limit before building a canceller.
