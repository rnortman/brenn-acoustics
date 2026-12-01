- `brenn_stage::Addressed`: a message's body under its full address (stream,
  epoch and span), the form a message takes when glue writes it to a record
  or a wire. `Message::addressed` makes one from a stage's message and the
  epoch glue holds for its stream's clock. No stage takes or emits it, and no
  stage signature changed.
