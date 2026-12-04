# dafeda full runs: summary of 10 runs

Config `copilot-full.yaml` (Copilot CLI `auto`, 6 evaluations, 10 LLM calls). Truth: vertical band, centre 0.65, width 0.1.

| # | Run | Outcome | Selected (orient. centre/width) | Truth recovered | Evaluations (of 6) | Stop |
|---|---|---|---|---|---|---|
| 1 | 20261126-105833 | adequate | v 0.65/0.1 | yes | 4 | LLM, gate passed |
| 2 | 20261130-124002 | adequate | v 0.65/0.1 | yes | 6 | budget used up |
| 3 | 20261130-130310 | uncertain | h 0.5/0.2 | no | 2 | **LLM gave up, budget left** |
| 4 | 20261130-154427 | adequate | v 0.65/0.1 | yes | 4 | LLM, gate passed |
| 5 | 20261130-154549 | inadequate | v 0.625/0.15 | no | 6 | budget used up |
| 6 | 20261130-154805 | adequate | v 0.65/0.1 | yes | 6 | budget used up |
| 7 | 20261130-155020 | adequate | v 0.65/0.1 | yes | 4 | LLM, gate passed |
| 8 | 20261130-155141 | adequate | v 0.65/0.1 | yes | 4 | LLM, gate passed |
| 9 | 20261130-155335 | inadequate | v 0.625/0.15 | no | 6 | budget used up |
| 10 | 20261130-155553 | uncertain | v 0.6/0.2 | no | 6 | budget used up |

Evaluations include the homogeneous baseline.

- **Success rate:** 6 of 10 runs found the exact truth. The other 4 never passed the gate.
- **Budget matters:** runs 2 and 6 passed only on the last allowed evaluation. Runs 5, 9, 10 ran out of budget close to the truth (0.625/0.15 or 0.6/0.2).
- **Early give-up:** run 3 stopped after one horizontal band with 4 evaluations unused, instead of trying a vertical band.
- **Horizontal bands never help:** no well lies inside them, so ES-MDA sets the band ratio to about 1 (no band). The first guess was horizontal in 4 of 10 runs.
- **Same hypothesis, same score:** the simulator is deterministic, so variation between runs comes only from the LLM's proposals.
- **To check:** in 4 runs the LLM jumped from 0.5/0.2 straight to the exact truth 0.65/0.1. Plausible from the public residuals, but may also be a preference for round numbers.
