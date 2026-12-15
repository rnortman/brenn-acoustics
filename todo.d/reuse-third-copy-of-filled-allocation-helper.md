`vad.rs` keeps a private `filled` and `echo.rs` a private `zeros`, each the
body of the crate's shared `buffer::filled` (`zeros(len)` is
`filled(len, 0.0)`). Delete both and call `buffer::filled`, so the stages'
fallible allocation in `new` is written once. No behaviour changes: the
bodies are the same, and each caller keeps the error it reports on a
refusal.
