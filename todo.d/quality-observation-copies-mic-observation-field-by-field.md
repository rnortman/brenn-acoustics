`kalman_echo::Observation` restates every field of
`kalman_mic::MicObservation` and adds `mic`, and the assembly copies one
into the other field by field. The copy destructures `MicObservation`
whole, so a field added to it fails to compile there until it is carried
over; but each field the canceller's observation gains is declared in two
types, mapped once, and written into every literal a test or a dependant
builds of either. The alternative is one body carried once: `Observation`
holding `mic` and a `MicObservation`, or the assembly emitting
`MicObservation` with the microphone stated beside it. Either changes how
every reader of the assembly's observations reaches its fields, a breaking
change to a public type whose flat shape was chosen on purpose, so the
shape is a design decision for whoever next adds to the observation. Done
when the observation's fields are declared once and the assembly's
observation reaches every dependant with them, or when it is decided that
the flat type stays and this entry and its comment are removed.
