A reading of `speech_direction::SpeechDirection` takes every peak from
one sum of its voting groups' evidence, with the phase transform applied
to the sum. Where two sources sound in one reading, each peak is read
toward the other: a bin that holds both has a phase between theirs. On
the tested line that is a few degrees across a change of talker; on the
tested square, shorter than the wavelength over most of the band, it is
tens of degrees, and the quieter of two unequal sources may not be
placed at all. Priority is low: talkers mostly take turns, so on a line
array the pull is a few degrees for about one reading at a change of
talker, and it matters mainly on square layouts. The module
documentation gives the figures. A sighting's
width is no less than the distance from its place to where its own
groups read, so the pull across a change of talker shows in the width;
the place is still off. Make a peak's place be read again from the sum
of the groups that belong to it alone. A caller can do so today:
`pair_response`'s `belonging` names each group's peak and
`direction_tally::Tally::groups` hands out each group's evidence. To
settle with it, on recordings: what it does to a lone talker's reading
when a second peak takes some of its groups out of the sum, whether a
group's own place is good enough to sort groups by, and what it costs
per reading. It was left open because the summed form is the one whose
figures on recorded rooms are known, and a rule that leaves groups out
of a peak's sum is another estimator. It does nothing for two sources
that sound inside one group. Done when a reading across a change of
talker places each talker as a reading inside its turn does, held by a
test on a line and on a square, and the figures on recorded rooms were
read with that rule.
