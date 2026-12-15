- `mvdr::MvdrBeams::set_beam` refuses statistics with a power (an entry of
  a bin's diagonal) below zero in any bin it uses, as
  `MvdrError::Statistics`. It refused only a bin whose mean power was below
  zero, and accepted one power below zero where the others outweighed it.
