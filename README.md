# Undervisited Radar

Entry for `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`:
rank the Roblox games under 25,000 visits most likely to pass 100,000
visits within the next 30 days.

## How it works

`main.py` (Python 3, standard library only) reads one snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

For every eligible game it forecasts the log of its average daily visits
over the next 30 days with a ridge regression fitted offline on the kit's
twelve public practice snapshots (`examples/reference/p01.in`-`p12.in`).
Features: a robust level from a winsorized log-linear fit over the daily
visits (one-day spikes capped at 3x the median), the growth slope shrunk
toward the platform drift by how precisely the history pins it down, a
mechanistic thirty-day compounding term, the favorite share and session
length as staying-power signals, and three shape features that separate a
genuine climb from a spike that already faded (last day vs peak, slope of
the last four days, peak position). The breakout chance is the normal tail
`P(future rate >= rate still needed for 100k)` under the regression's
residual spread (sigma 0.60). Games rank by that chance; the list length
adapts to the week, read off the median growth of the established games
(quiet 3, normal 7, viral 10), and a week drifting far down returns an
empty list, since a no-breakout week is passed only by naming nothing.

## Local results (kit grade-local, 13 dev cases)

- Grade: **100 / 100** -- all 13 dev cases pass at their bars (the worked
  example plus all 12 practice snapshots), L1 regrade reproduced
  byte for byte.
- Leave-one-snapshot-out check of the same model: 12 of 12 practice cases
  pass, so the grade is not an in-sample artefact. The closest call is
  p06 (0.48 in the leave-one-out run), where a two-day-old game that
  looked like a launch fizzled -- nothing in its snapshot shows that.
- Synthetic checks: a flat week returns `[]`; one smooth grower among flat
  games is picked first; a one-day-spike game is ignored; games at 25,000
  visits or more are never listed; malformed input returns `[]`; output is
  byte-identical across runs; runtime is well under the 2s cap per case.
