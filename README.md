# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nvtuananhh/makefun-vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nvtuananhh/makefun-vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies a vibration series as `no_change`, `step` or `rise`, and estimates
the onset time of the change.

- **Method:** inactive floor from the largest ratio gap below the median
  (spread/interleave guard, so a pre-change baseline is never mistaken for
  the floor); rules A/B on all active readings; isolated-glitch removal;
  binned medians; spike scan on raw readings and bins; global step
  (flat/flat) vs rise (two-segment linear) model comparison; rise onset =
  intersection of the pre-line and post-quadratic; step onset =
  two-constant changepoint with walk-back for finite ramps; confirmed-change
  validation against the refined onset, else rule C.
- **Local verification:** 8/8 dev cases pass (labels + onset within 4 days);
  determinism 3× identical output hash; worst single test (n=30,452)
  0.24 s, under the 0.6 s gate (cap 1.2 s/test).

## How it runs

`main.py` (Python 3.13, standard library only: `json`, `math`, `os`, `sys`)
reads one UTF-8 JSON line `{"timestamps": [...], "values": [...]}` per `.in`
file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one UTF-8 JSON
line `{"label": ..., "onset_time": ...}` per matching `.out` file in
`MAKEFUN_OUTPUT_DIR`. No network, no time, no randomness.
