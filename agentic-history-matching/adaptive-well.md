# Agentic history matching: locating faults

This experiment adapts ideas from [Murphy's (2026) Model Discovery Agent (MDA)](#relationship-to-murphy-2026) to a history-matching problem: locating faults in a heterogeneous reservoir. Different fault layouts can match the pressure at the initial well. To help distinguish these layouts, the controller chooses the second well's location **without using the LLM**.

The LLM proposes **fault placements**, while **ES-MDA** jointly fits the **background permeability** and fault contrasts. Residuals guide revisions, validation scores rank models, and protected final observations test the frozen model's pressure forecasts under predefined changes in injection and production rates.

The experiment:

1. Draws a hidden unfaulted permeability map, adds the faults, and generates noisy pressure observations.
2. Fits a background-only model as the no-fault baseline.
3. Lets the agent propose one fault or a pair, then fits each candidate with ES-MDA.
4. Chooses a passive monitoring well, gathers new readings, and lets the agent revise its fault proposals.
5. Freezes the second selection, compares background and fault recovery across rounds, and grades its forecasts against protected observations.

**Operator-only:** this README describes the hidden truth. Do not give it to the hypothesis-proposing agent, called the *proposer* in the code.

Run this experiment with [`run_adaptive_well.py`](run_adaptive_well.py). See the [quick start](README.md#quick-start) for setup and run commands.

## Adaptive well placement

The first LLM search sees only the **32 hourly west-well pressure readings**. The controller uses those same readings to estimate probabilities for every allowed fault layout, independently of the LLM's proposals. For the most plausible layouts, it forecasts pressure for hours 33–40 at the west well and at 16 candidate sites on a fixed 4 × 4 grid.

Before collecting new readings, the controller picks the site expected to best distinguish layouts with similar west-well predictions. The monitor only measures pressure; the west well keeps its [operating schedule](#well-and-controls).

The score is the expected information gain (Lindley, 1956) about the fault layout $G$ from eight readings at the candidate site $Y_s$, given the first 32 readings $D$ and the next eight west-well readings $Y_w$. By the mutual-information chain rule (Cover and Thomas, 2006, Theorem 2.5.2),

$$
I(G;Y_s\mid D,Y_w)=I(G;Y_w,Y_s\mid D)-I(G;Y_w\mid D).
$$

The prior assigns equal mass to zero, one, and two faults, and equal mass within each count. The controller estimates each layout's evidence by a Laplace approximation (MacKay, 1992, Eq. (2.6)), using Gauss–Newton curvature at the joint fit and the same priors on background and contrasts as ES-MDA. It retains layouts covering at least 99.99% of the approximate posterior probability and linearizes their forecasts to propagate joint parameter uncertainty and measurement noise. [`adaptive_well/well_design.py`](adaptive_well/well_design.py) uses the resulting Gaussian mixture in the Monte Carlo estimator described by [Murphy (2026), Eq. (62)](https://arxiv.org/html/2608.09696v5#A1.E62).

The controller uses the readings from both wells during hours **33–40** to update the approximate layout ranking, then gives the LLM the new readings and a shortlist for its second search. Each round has its own hypothesis and LLM request budget.

The terminal shows progress, elapsed time, and an estimated time remaining for layout fitting, forecasting retained layouts, and scoring sites. `search/well_design.json` records the design runtime, the site ranking in bits, and layout probabilities before and after acquisition. `search/west_only/` records the first search. One adaptive run tests whether two wells suffice for this synthetic case.

## Background permeability and hidden faults

![Schematic of the 100 m × 100 m reservoir, showing a vertical fault zone spanning x = 60–70 m, a horizontal fault zone spanning y = 50–60 m, and one well with a colocated pressure gauge in the southwest compartment.](assets/reservoir.svg)

The circle marks the well; the diamond at its center marks the pressure gauge. The gauge measures idealized reservoir pressure.

- **Background permeability:** Draw the hidden field $Z$ on the 20 × 20 grid from a unit-variance Matérn 3/2 Gaussian prior (Rasmussen and Williams, 2006, Eq. (4.17)) with a 20 m length scale (seed 11). Each cell's permeability before applying fault multipliers is $100\,\mathrm{mD}\,\exp(0.35 Z)$. The controller uses the same full spatial prior and fits one background log-permeability per cell for each layout.
- **Vertical fault:** A 10 m wide zone centered at x = 65 m and spanning the full y-direction. Its permeability is 5% of the local background permeability. “Vertical” refers to the 2D map, not depth.
- **Horizontal fault:** A 10 m wide zone centered at y = 55 m and spanning the full x-direction. Its permeability is 10% of the local background permeability. At the intersection the lower multiplier applies, so the four crossing cells use 5% of the local background permeability.

## Which measurements can the agent see?

The agent sees the installed well locations, the injection/production schedule, and the background permeability prior. The true background and faulted maps, generating seed, fault layout and contrasts, and final observations are stored under `protected/` for the final grader. `evidence/host_prior.npz` contains `log_covariance_root`, the lower Cholesky factor of the background log-permeability prior covariance.

| Measurements | Purpose | What the agent receives |
| --- | --- | --- |
| **First-round conditioning**, hours 1–32 | Fit the initial candidates using 32 west-well readings. | Raw observations, times/locations, predictions, and residuals. |
| **Second-round conditioning**, hours 33–40 | Add 16 readings from both wells to the original 32 and refit each proposed layout. | The new readings and updated predictions and residuals. |
| **Validation**, hours 41–48 | Rank second-round hypotheses using 16 readings excluded from parameter fitting. | Aggregate validation scores. |
| **Protected final**, hours 49–64 | Grade the frozen second-round forecasts using 32 further readings. | Nothing during search. |

## How the experiment works

The LLM proposes layouts in the **outer loop**. The controller fits parameters and scores forecasts for each fixed layout in the **inner loop**.

A **hypothesis** is a proposed model structure. Each **candidate** pairs one structure with a parameter ensemble for numerical evaluation.

| Term | Meaning here |
| --- | --- |
| **Model structure**, `m` | No fault, one fault, or a vertical–horizontal pair at specified centers. All faults are two cells (10 m) wide. |
| **Model parameters**, `θ` | 400 background log-permeabilities (one per grid cell), plus one **contrast** per fault: the ratio of faulted to unfaulted permeability along that fault. |

The code calls the layout types **families**: `no_fault`, `vertical_fault`, `horizontal_fault`, and `fault_pair`.

For example, a contrast of **0.02** reduces a faulted cell from **100 mD** to **2 mD**.

### Search and candidate evaluation

```text
Each round — run_agent_search(search, model):
  Evaluate the predeclared no-fault baseline using SearchController.evaluate(...)
  Give the proposer public evidence and the completed baseline result

  While search is open and model requests remain:
    Supply current status/budgets; retain earlier evidence/results in history
    LLM chooses one action with a rationale:
      evaluate_hypothesis(structure):
        SearchController.evaluate(structure) → completed feedback → next turn
      finish_search(adequate | inadequate | uncertain):
        Rank by conditioning RMSE in the first round and validation CRPS in the second
        Reject an adequate claim unless the top-ranked candidate has conditioning RMSE
          <= 2 × measurement-noise std and, in the second round, passes the same test on validation
        If rejected, allow correction; otherwise freeze the outcome
          and selected structure/fitted ensemble

  If the model-request limit is reached before an accepted finish:
    Freeze as uncertain using the round's ranking rule

Candidate evaluation — SearchController.evaluate(structure), called above:
  Validate proposal; return existing result for an equivalent structure
  Otherwise check the remaining budget
  Sample an ensemble of background log-permeability fields and any fault contrasts
  Inner loop — repeat 4 times, keeping placements fixed:
    Build each member's background permeability map, apply any fault contrasts, and simulate conditioning history
    Update the joint ensemble with ES-MDA using conditioning observations only
  Forecast full history with the fitted ensemble
  Keep fitted parameters, simulated responses, and noise-added predictions in memory
  Return conditioning RMSE/residuals, validation scores when available,
         parameter summaries, and the adequacy-check result
```

An exported run includes fitted ensembles from both rounds. Each `posterior.npz` stores the 400 cell log-permeabilities relative to the prior median first, followed by any fault logits. To get a background map from one ensemble column, reshape its first 400 values into a 20 × 20 grid in `[y, x]` order, exponentiate, and multiply by 100 mD. `search/selection.json` records the validation ranking and selection, `search/run.json` records settings and budgets, and `search/proposer/messages.jsonl` records the proposer transcript. `protected/evaluation/` reports log background permeability RMSE, exact fault recovery, and held-out pressure scores separately.

Numerical failures abort the experiment; only completed evaluations are recorded.

### What instructs the agent?

The LLM's instructions are `SYSTEM_PROMPT` in [`adaptive_well/proposer.py`](adaptive_well/proposer.py).

The prompt asks the agent to explain **pressure mismatches**—ensemble-mean simulated pressure minus measured pressure, divided by the measurement-noise standard deviation—using conditioning observations and known well controls. Validation scores also guide proposals.

The agent has two tools:

- `evaluate_hypothesis` fits and scores a layout: a single `fault` with `orientation` and `center_fraction`, or a `fault_pair` with one center per orientation.
- `finish_search` freezes the outcome, which can be `uncertain` if evidence or budget is insufficient.

Example fault-pair proposal:

```json
{
  "hypothesis": {
    "kind": "fault_pair",
    "vertical_center_fraction": 0.60,
    "horizontal_center_fraction": 0.50
  },
  "reason": "Test whether two faults explain the pressure buildup and shut-in mismatches."
}
```

Centers are fractions of the domain along x for a vertical fault or y for a horizontal fault. On this grid each center must lie between 0.10 and 0.90. The controller snaps each to the nearest 5 m grid line; equivalent proposals reuse the same result. The default budget allows three proposals after the baseline. The protected grader checks exact recovery separately for each fault.

Priors, likelihood, observation error, solver, cutoffs, and scoring remain controller-owned and fixed. Diagonal faults and multiple faults of the same orientation are unsupported.

## What the simulator calculates

The simulator uses [FiPy](https://pages.nist.gov/fipy/) (Guyer et al., 2009) to assemble a cell-centered finite-volume discretization of the pressure-diffusion equation:

$$
S\frac{\partial p}{\partial t}
=\nabla\cdot\left(\frac{k(x;m,\theta)}{\mu}\nabla p\right)+q(x,t)
$$

| Term | Meaning |
| --- | --- |
| $p(x,t)$ | Fluid pressure (Pa) at spatial position $x$ (2D, in m) and time $t$ (s). |
| $k(x;m,\theta)$ | Permeability field (m²), determined by layout $m$ and parameters $\theta$. |
| $m$ | Fault layout. |
| $\theta$ | Background coefficients and fault contrasts. |
| $S$ | Storage coefficient: fluid volume stored per bulk volume per unit pressure increase; fixed at `1e-9` Pa⁻¹. |
| $\mu$ | Fluid dynamic viscosity; fixed at `1e-3` Pa·s. |
| $q(x,t)$ | Injection/production rate per bulk volume (s⁻¹); positive injects, negative produces. |
| $\partial p/\partial t$ | Pressure-change rate (Pa/s). |
| $\nabla p$ | Spatial pressure gradient (Pa/m). |
| $\nabla\cdot$ | Divergence, measuring a vector field's net outward flux per unit volume. |

The equation combines fluid conservation with **Darcy's law**, $\mathbf{u}=-(k/\mu)\nabla p$, where $\mathbf{u}$ is volumetric flow per bulk cross-sectional area (m/s), directed from high to low pressure (Lie, 2019, §4.2).

Initial pressure is fixed and exterior boundaries are no-flow. This simplified model omits gravity and multiphase flow.

### Well and controls

The west well and its pressure gauge are at `(x, y) = (0.20, 0.25)` in fractions of the domain length.

Rates below are multipliers of **`Q = 1e-4` m³/s**. Positive rates inject; negative rates produce. During shut-in the rate is zero. In the closed reservoir, net injection or production changes the stored fluid volume and average pressure.

| Time (hours) | Steps | West rate / Q | Use |
| --- | --- | --- | --- |
| 0–8 | 1–8 | +1.0 | Conditioning |
| 8–32 | 9–32 | 0 | Conditioning |
| 32–40 | 33–40 | -0.6 | Second-round conditioning |
| 40–48 | 41–48 | 0 | Validation |
| 48–56 | 49–56 | +0.4 | Protected final |
| 56–64 | 57–64 | 0 | Protected final |

## How parameter fitting works

The controller fits background and faults jointly with ES-MDA (Emerick and Reynolds, 2013) using [`iterative-ensemble-smoother`](https://github.com/equinor/iterative_ensemble_smoother):

| Parameter | Prior | Interpretation |
| --- | --- | --- |
| Cell log-permeabilities relative to the median | Jointly Gaussian with zero mean and Matérn 3/2 covariance | One value per cell, with marginal standard deviation 0.35 and a 20 m correlation length. |
| Fault contrast, `r` | `logit(r) ~ Normal(logit(0.02), 1.3)` | Faulted-to-unfaulted permeability ratio between zero and one, with prior median **0.02**. |

ES-MDA updates the cell log-permeabilities directly. The simulator exponentiates each value and multiplies by 100 mD to obtain positive background permeability. Each faulted cell uses its local background permeability multiplied by `r`; at an intersection the smaller `r` applies. The background field and fault logits are independent in the prior and updated together from pressure. The no-fault baseline fits just the background.

## Relationship to Murphy (2026)

Murphy's MDA learns **mechanistic world models**: scientifically meaningful models that explain observations and predict responses to interventions. This experiment keeps the pressure-diffusion equation fixed and searches only the permeability representation. It adapts the separation between LLM structure proposals and numerical parameter fitting described in [Section 3](https://arxiv.org/html/2608.09696v5#S3) and [Appendix A.3](https://arxiv.org/html/2608.09696v5#A1.SS3). MDA names Murphy's discovery agent; ES-MDA is the ensemble-smoothing algorithm used here.

- **Bounded hypothesis-space expansion:** in Murphy's [**M-open** setting](https://arxiv.org/html/2608.09696v5#A1.SS8.SSS0.Px1), the current hypothesis class can be insufficient and is expanded through new proposals. Here the evaluated candidate pool grows from the no-fault baseline to proposed placements within a fixed grammar that includes the true fault layout.
- **Validation ranking:** the second search ranks candidates by validation **CRPS** (continuous ranked probability score), evaluated on the empirical predictive ensemble (Gneiting and Raftery, 2007, Eq. (21)). The adaptive design uses separate approximate Bayesian layout weights.
- **Adaptive experiment design:** the monitor score uses Murphy's [model-discrimination objective, Eq. (51)](https://arxiv.org/html/2608.09696v5#A1.E51) to quantify the information a passive gauge adds beyond the west well. Murphy's MDA uses the [weighted-disagreement surrogate, Eq. (59)](https://arxiv.org/html/2608.09696v5#A1.E59), to select experiments. Well controls here are prescribed.
- **Independent final assessment:** validation scores guide proposals and therefore participate in search. Only protected final observations remain independent of search and assess the frozen selection without refitting.

## References

See also the [shared references](README.md#references) for Murphy's MDA, ES-MDA, CRPS, and the pressure simulator.

- Lindley, D. V. (1956). [On a measure of the information provided by an experiment](https://doi.org/10.1214/aoms/1177728069). *Annals of Mathematical Statistics*, 27(4), 986–1005.
- Cover, T. M., and Thomas, J. A. (2006). [*Elements of Information Theory*](https://doi.org/10.1002/047174882X), 2nd ed., §2.5. Wiley.
- MacKay, D. J. C. (1992). [Bayesian interpolation](https://doi.org/10.1162/neco.1992.4.3.415). *Neural Computation*, 4(3), 415–447. Equation (2.6) gives the Laplace evidence approximation.
- Rasmussen, C. E., and Williams, C. K. I. (2006). [*Gaussian Processes for Machine Learning*](https://gaussianprocess.org/gpml/chapters/). MIT Press. Equation (4.17) gives the Matérn 3/2 covariance.
