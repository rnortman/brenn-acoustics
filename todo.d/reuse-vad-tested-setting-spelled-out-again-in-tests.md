`vad`'s unit tests spell out its tested setting in their own `tested()`,
beside `test_signals::tested_vad_config`, which the tests of the stages that
read `vad`'s marks use. Make `vad`'s tests use `tested_vad_config` (with
their block constant checked against its 256) and delete `tested()`, so the
setting is written once in the crate's unit tests and moving it moves every
test that runs at it.
