- The speech direction finder's recommended setting now asks for a direction
  reading every 4 groups of frames (128 ms, about 8 readings a second)
  instead of every 16, still reading over the last 31 groups; tested on
  recorded rooms, the faster cadence loses no precision. Only the
  documentation changes: how often to read stays the caller's choice. A new
  section, "How soon a reading comes", gives the wait for a reading, the age
  of the newest reading and the delay from speech onset to a reading at both
  cadences.
