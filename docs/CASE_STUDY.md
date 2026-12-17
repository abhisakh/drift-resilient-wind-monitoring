# Case study: catching slow turbine degradation below the alarm limit

A one-page summary for readers who want the problem, the approach and the evidence without the full technical report. Every number here is quoted from the generated sections of the [README](../README.md), which are rebuilt from `results/*.json` and checked by the test suite; if a number here and the README ever disagree, the README is right.

## Problem

A wind turbine's control system raises an alarm when a signal crosses a fixed setting, for example 80 °C held for an hour on ENGIE's gearbox bearing. A part that degrades slowly runs hot *for its conditions* long before it crosses that setting, so the fault goes unnoticed until it is large, and a small repair becomes a long unplanned shutdown. When the alarm does fire, "over the setting" does not say whether the cause is load, weather or wear.

A learned normal-behaviour model can see the early heat, but turbines drift by several kelvin between years: a model trained once and left to age mistakes that drift for faults.

## Approach

1. **Learn the healthy turbine.** Per temperature sensor, a lookup table of the healthy reading by power band and outside-temperature band, trained on at least a month of healthy data. Interpretable, and about as accurate as LightGBM in this project's comparison.
2. **Retrain monthly, check daily.** Each month's model is frozen; a day more than 2 K above the healthy prediction on average is a hot day, and so is any day the fixed limit fires, so nothing the limit catches is lost.
3. **Never learn a fault.** Flagged days are never used for training, the model waits for a new healthy month after maintenance, and sibling turbines in the same wind give a second opinion. After a confirmed fault, each month is judged with the turbine's own healthy model from the same month a year earlier.
4. **Explain the alarm.** Each alarm is split into typical temperature + load + weather + excess heat.

## Evidence

| Question | Result | Data |
|---|---|---|
| Does it see what the limit misses? | R80711, 15 August 2017 to 12 January 2018: model 63 days, limit 42 (+50 %); 21 days below the limit, at 72.6 °C on average but 2.9 K hotter than a healthy bearing in the same conditions | ENGIE SCADA |
| Does it stay quiet on healthy turbines? | 0.07 false call-outs per turbine-year over 8.8 turbine-years on the three healthy siblings | ENGIE SCADA |
| Is monthly retraining necessary? | Reference frozen in 2014: 26.37 % of readings alarmed; refreshed on the last 30 days: 0.57 % (46.5× fewer) | ENGIE SCADA |
| Does the frozen-after-fault rule work? | R80711's hot days from September to January rose from 43 to 57 (+33 %) with last year's same-month model; the three healthy turbines judged the same way had 0 false hot days in 271 | ENGIE SCADA |
| Are the alarms explained correctly? | 34 of 41 temperature alarms were real excess heat and 5 were load; on ENGIE's 80 °C limit, 26 of 27. Without the weather term the model's error grows by 16-51 % | EDP alarm log and failure logbook, ENGIE |
| Does it warn early? | Real heat confirmed 54 days before "Generator replaced" on T06 (then 113.2 h of standstill in wind, normally 7.7 h) and 51 days before a transformer repair on T07 (91.8 h, normally 11.2 h) | EDP failure logbook |

## Limits, stated plainly

- It watches heat. On CARE's offshore farms, where most labelled faults are pitch, electrical or mechanical, it caught 2 of 6 (Farm B) and 2 of 27 (Farm C) on their own component.
- ENGIE's data has no fault label; the abnormal period on R80711 is defined in this project from the sibling turbines.
- It is a research project on public data, not a system deployed at an operator.

## Engineering

- One script per result in `scripts/pipeline/`, run in order by `make pipeline`; reusable logic in `src/windmill/`.
- Datasets pinned and checksum-verified; results committed as JSON.
- CI on Python 3.11 and 3.12 runs the test suite (500+ tests), regenerates the README from the results and fails if anything drifted; the CARE score is cross-checked against the benchmark authors' implementation.
- A Streamlit dashboard ([live](https://drift-resilient-wind-monitoring.streamlit.app)) shows the R80711 case, any month and sensor, the performance figures and the method.

Full detail: [docs/RESULTS.md](RESULTS.md) (technical report) and [docs/PROGRESS.md](PROGRESS.md) (research log, including what did not work).
