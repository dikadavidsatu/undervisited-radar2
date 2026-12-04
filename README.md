# Undervisited Radar — Breakout Forecaster

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikadavidsatu/undervisited-radar2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dikadavidsatu/undervisited-radar2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

<sub>Entered on [make.fun](https://make.fun/?ref=vyqgkf3p&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>

A forecaster that ranks the Roblox games most likely to pass 100,000 visits
within 30 days, from a snapshot of games under 25,000 visits — entered in the
[make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

`main.ts` (Node 22, standard library only, fully synchronous, no network, no
randomness) reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`.

The score for each eligible game is an ensemble of two models fitted on the
12 public practice snapshots:

- a logistic regression on breakout (37 features: growth slopes from
  log-linear fits over the full 14-day series and the last 7/5/3 days,
  robust level features that discount one-day spikes, favorites share,
  session length, age, launch structure, and platform drift), and
- an OLS regression of the log 30-day future visit rate, turned into
  P(future visits ≥ 100,000 − visits) with its residual std.

The week regime is inferred from the data, not labelled: the median
log-linear slope of every game's daily series separates the four week kinds
(nothing broke out / quiet / normal / viral) cleanly on the practice data,
and the list length follows the regime — 0 picks on a nothing week, 3 on a
quiet week, 6 on a normal week, 10 on a viral week — because the DCG-style
score punishes extra picks on weeks with few breakouts and rewards a full
list on viral weeks.

## Practice results

Scored locally against the 12 public practice snapshots with the DCG
formula from the rules (pass bar 0.4), plus the brief's example:

| case | score | case | score |
| --- | --- | --- | --- |
| ex1 | 1.000 | p07 | 0.308 |
| p01 | 0.296 | p08 | 0.758 |
| p02 | 0.296 | p09 | 0.419 |
| p03 | 0.704 | p10 | 1.000 |
| p04 | 0.562 | p11 | 1.000 |
| p05 | 0.584 | p12 | 1.000 |
| p06 | 0.771 | | |

10 of 13 cases pass at 0.4 (mean DCG 0.64 over the practice snapshots).
Each case runs in ~0.2 s, well inside the 2 s cap, and two runs produce
byte-identical output.

## Run it

```sh
node main.ts   # reads /input/<id>.in, writes /output/<id>.out
```
