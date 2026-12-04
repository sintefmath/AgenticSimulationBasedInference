# Adaptive Well Placement for Agentic History Matching: A Mathematical White Paper

This white paper gives a self-contained mathematical description of the adaptive history-matching experiment implemented in [`run_adaptive_well.py`](run_adaptive_well.py) and its supporting modules under `adaptive_well/` and `numerical/`.

Bold lowercase letters denote column vectors ($\mathbf{y}, \boldsymbol{\theta}$). Bold uppercase letters denote matrices ($\mathbf{J}, \mathbf{H}, \boldsymbol{\Sigma}$) or random pressure vectors ($\mathbf{Y}$). Hats denote estimates ($\hat{\mathbf{u}}_m, \hat{F}$), bars denote ensemble means ($\bar{f}_i, \bar{\mathbf{z}}$), and stars denote hidden ground truth ($m^\star, \mathbf{k}^\star$) or optimal decisions ($s^\star$).

---

## Executive Overview

In reservoir engineering, history matching uses historical well observations to infer subsurface geology and forecast future pressure behavior. In this synthetic benchmark, we infer a reservoir's **fault layout** and **spatially varying permeability** from noisy hourly pressure readings under a prescribed injection/production schedule, then grade the frozen model on strictly held-out future readings.

We represent the unknown geology in two parts:

1. **Discrete fault layout** $m$. A candidate layout has **no faults, one fault, or two faults** (one vertical and one horizontal), specifying where thin low-permeability barriers lie on the grid ($324$ allowed layouts in total).
2. **Continuous parameters** $\boldsymbol{\theta}$. Given a layout, we fit one background log-permeability per grid cell (400 cells) plus one permeability-reduction parameter per fault (**400, 401, or 402 continuous parameters**).

**The core challenge: structural non-identifiability.** Pressure readings from a single active well often leave competing fault geometries indistinguishable—different fault placements can match the same single-well pressure curve once background permeability is adjusted. Meanwhile, running full nonlinear ensemble assimilation across all $324$ candidate layouts is prohibitively expensive ($250$ forward PDE solves per candidate).

**Our solution: EIG experimental design + LLM agentic model discovery.** Adapting the outer-loop / inner-loop architecture of Murphy's (2026) *Model Discovery Agent* (MDA), `run_adaptive_well.py` pairs **information-theoretic adaptive well placement** with a **controller-governed LLM proposer** in a two-round closed loop:

1. **Round 1 (West-only agentic search):** Using 32 hourly readings from a single active well, an LLM proposer searches over discrete fault layouts $m$ in an outer loop (reasoning from structured signed residuals across injection and shut-in regimes), while a fixed numerical inner loop fits each candidate's continuous parameters $\boldsymbol{\theta}$ by **ES-MDA** within a strict evaluation budget.
2. **Adaptive Experimental Design via Expected Information Gain (Controller-owned):** Independently of what the LLM tested in Round 1, the controller computes a **Laplace approximation** to the posterior probability of all $324$ allowed layouts, builds a linearized **Gaussian mixture predictive distribution** over future two-well pressures, and chooses a passive monitoring well site $s^\star$ from $16$ candidate locations by maximizing **conditional mutual information** (expected information gain) about the fault layout.
3. **Acquisition and Round 2 (Two-well agentic verification and revision):** The passive monitor records pressures at hours 33–40 alongside the west well. The controller updates the approximate layout probabilities by Bayes' rule and passes the new two-well readings, the chosen site and its expected information gain, Round 1 summaries, and a top-5 shortlist back to the LLM. The proposer tests, verifies, or revises these hypotheses under full nonlinear ES-MDA, ranked by out-of-sample **Continuous Ranked Probability Score (CRPS)** on a validation window (hours 41–48).
4. **Protected Final Grading:** Once Round 2 freezes its winning layout and parameter ensemble, structural recovery, permeability accuracy, and forecasts are graded once against completely held-out final observations (hours 49–64) and hidden ground truth.

### Notation Summary

| Symbol | Meaning | Value / Dimension |
| :--- | :--- | :--- |
| $\Omega$ | Two-dimensional square reservoir domain $[0, L]^2$ | $L = 100\text{ m}$, thickness $H = 10\text{ m}$ |
| $n, d_b$ | Grid side length and number of cells | $n = 20$, $d_b = n^2 = 400$ |
| $p(\mathbf{x}, t)$ | Fluid pressure at position $\mathbf{x}$ and time $t$ | Initial $p_0 = 2 \times 10^7\text{ Pa}$ ($200\text{ bar}$) |
| $k_c(m, \boldsymbol{\theta})$ | Permeability in cell $c \in \{1, \dots, 400\}$ | Positive scalar ($\text{m}^2$) |
| $\mathcal{M}, m, K_m$ | Discrete fault-layout space, one layout, and its fault count | $324$ layouts, $K_m \in \{0, 1, 2\}$ |
| $\boldsymbol{\theta} = (\mathbf{z}^\top, \boldsymbol{\eta}^\top)^\top$ | Continuous parameters: cell background log-ratios and fault logits | $\boldsymbol{\theta} \in \mathbb{R}^{d_m}$, $d_m = 400 + K_m$ |
| $\mathbf{u}$ | Whitened parameters with standard normal prior $\mathcal{N}(\mathbf{0}, \mathbf{I}_{d_m})$ | $\mathbf{u} \in \mathbb{R}^{d_m}$ |
| $\mathbf{f}(m, \boldsymbol{\theta})$ | Clean forward-simulator gauge pressure responses | Vector in $\text{Pa}$ |
| $\mathbf{y}_{g,a:b}, \mathbf{Y}_{g,a:b}$ | Observed and random pressure vectors at gauge $g$ ($w$ for the west well, $s$ for a monitor at site $s$), from hour $a$ through hour $b$ inclusive | $b-a+1$ hourly readings in $\text{Pa}$ |
| $\sigma_y$ | Measurement-noise standard deviation | $1000\text{ Pa}$ ($0.01\text{ bar}$) |
| $N_e, N_a$ | ES-MDA ensemble size and number of assimilation iterations | $N_e = 50$, $N_a = 4$ ($\alpha_a = 4$) |
| $\mathcal{S}, s^\star$ | Candidate passive monitor sites and optimal chosen site | $16$ sites on a $4 \times 4$ grid |
| $B$ | Monte Carlo sample size for expected information gain | $B = 4096$ |

---

## 1. Domain, Operating Schedule, and Data Split

The reservoir is a closed, square two-dimensional slab $\Omega = [0, L] \times [0, L]$ of side length $L = 100\text{ m}$ and thickness $H = 10\text{ m}$, partitioned into $20 \times 20$ uniform cells of width $\Delta x = \Delta y = 5\text{ m}$ and area $A = 25\text{ m}^2$. Cell centers sit at $\mathbf{x}_{ij} = ((j + \tfrac{1}{2})\Delta x,\, (i + \tfrac{1}{2})\Delta y)$ for $i, j \in \{0, \dots, 19\}$.

An active **west well** with a colocated pressure gauge sits at fractional coordinates $(0.20, 0.25)$, or $(20\text{ m}, 25\text{ m})$.

At hour 32, a **passive monitoring well** (zero pumping rate) is installed at a site $s$ chosen from a fixed $4 \times 4$ grid. Along each axis, the grid positions are 12.5, 37.5, 62.5, and 87.5 m. Let $\mathcal{S}$ be the set of all 16 sites formed by pairing each $x$ position with each $y$ position.

Pressure is measured at the end of each hour through hour 64. An operating interval from hour $a$ to hour $b$ supplies readings at hours $a+1$ through $b$, inclusive.

Each pressure reading is modeled as the simulated pressure plus independent Gaussian measurement noise with a standard deviation of 1,000 Pa at every gauge and time (`adaptive_well/pressure_case.py`, `adaptive_well/experiment.py`):

$$
y_i = f_i(m, \boldsymbol{\theta}) + \varepsilon_i, \qquad \varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_y^2), \qquad \sigma_y = 1000\text{ Pa}.
$$

The west well follows a prescribed piecewise-constant volumetric rate schedule $Q(t)$, expressed in multiples of $Q_0 = 10^{-4}\text{ m}^3/\text{s}$ (positive injects, negative produces). The schedule divides observations into four strictly separated statistical roles:

| Operating interval (elapsed hours) | West Rate $Q(t)/Q_0$ | Active Gauges | Readings | Experimental Role |
| :--- | :---: | :--- | :---: | :--- |
| 0–8 | $+1.0$ | West | 8 | Round 1 & 2 conditioning ($\mathbf{y}_{w,1:8}$) |
| 8–32 | $0$ (shut-in) | West | 24 | Round 1 & 2 conditioning ($\mathbf{y}_{w,9:32}$) |
| 32–40 | $-0.6$ | West + Monitor $s^\star$ | 16 | Acquisition ($\mathbf{y}_{w,33:40}, \mathbf{y}_{s^\star,33:40}$); added to Round 2 conditioning ($\mathbf{y}_{\text{cond},2}$) |
| 40–48 | $0$ (shut-in) | West + Monitor $s^\star$ | 16 | Round 2 validation ($\mathbf{y}_{\text{val}}$); aggregate scores only |
| 48–56 | $+0.4$ | West + Monitor $s^\star$ | 16 | Protected final test ($\mathbf{y}_{\text{test}}$); hidden until freeze |
| 56–64 | $0$ (shut-in) | West + Monitor $s^\star$ | 16 | Protected final test ($\mathbf{y}_{\text{test}}$); hidden until freeze |

Round 1 uses the first 32 west-well readings $\mathbf{y}_{w,1:32} \in \mathbb{R}^{32}$ for conditioning and has no validation data. Round 2 keeps those observations and adds eight readings from each well during hours 33–40:

$$
\mathbf{y}_{\text{cond},2} = \left(\mathbf{y}_{w,1:32}^\top,\, \mathbf{y}_{w,33:40}^\top,\, \mathbf{y}_{s^\star,33:40}^\top\right)^\top \in \mathbb{R}^{48}.
$$

The Round 2 validation vector is $\mathbf{y}_{\text{val}} \in \mathbb{R}^{16}$, and the protected test vector is $\mathbf{y}_{\text{test}} \in \mathbb{R}^{32}$.

**Physical context for the schedule.** In reservoir simulation, it is common to hold a well's target rate constant between scheduled changes. Field well tests use rate changes and shut-ins to see how pressure responds. In an *interference test*, engineers change the rate at one well and measure the pressure response at another. In Kuwait's Greater Burgan field, all six surrounding wells responded to a pressure pulse from a central injector, including the well suspected of being isolated by a fault (Gazi et al., 2013). We use the same principle to distinguish between possible fault layouts. The rates, durations, and switches between injection and production in the 64-hour schedule are specific to this synthetic experiment.

---

## 2. Forward Physical Model

### Single-Phase Pressure Diffusion
Fluid pressure $p(\mathbf{x}, t)$ obeys the single-phase Darcy diffusion equation (Lie, 2019):

$$
S \frac{\partial p}{\partial t} = \nabla \cdot \left(\frac{k(\mathbf{x}; m, \boldsymbol{\theta})}{\mu}\,\nabla p\right) + q(\mathbf{x}, t), \qquad \mathbf{x} \in \Omega, \quad t > 0,
$$

subject to uniform initial pressure $p(\mathbf{x}, 0) = p_0 = 2 \times 10^7\text{ Pa}$ and zero-flux (Neumann) exterior boundaries $\nabla p \cdot \mathbf{n} = 0$ on $\partial\Omega$.

Here $S = 10^{-9}\text{ Pa}^{-1}$ is the **storage coefficient**: it tells us how much fluid must be added to one cubic meter of reservoir (rock and pores together) to raise its pressure by one pascal, assuming no fluid escapes. It accounts for compression of the fluid and changes in the rock’s pore volume.

The dynamic viscosity is $\mu = 10^{-3}\text{ Pa}\cdot\text{s}$, $k(\mathbf{x}; m, \boldsymbol{\theta}) > 0$ is permeability ($\text{m}^2$), and $q(\mathbf{x}, t)$ is the volumetric injection or production rate per unit bulk volume ($\text{s}^{-1}$).

### Numerical Solution and Exact Sensitivities
The forward simulator (`numerical/pressure.py`) discretizes this PDE on the $20 \times 20$ uniform grid with **FiPy** (Guyer, Wheeler, & Warren, 2009), using a cell-centered finite-volume backward-Euler scheme at one-hour steps ($\Delta t = 1\text{ h}$).

Because permeability and $\Delta t$ are fixed within a realization, the sparse linear system assembled by FiPy is LU-factored once per realization, reused across all hourly time steps, and checked for discrete volume conservation at every step (tolerance $10^{-8}\text{ m}^3$).

From that same sparse LU factorization, the solver also returns exact gauge-pressure sensitivities with respect to cell log-permeabilities, $\partial \mathbf{f} / \partial \log \mathbf{k}$, via the discrete adjoint of the time-invariant linear operator. Having exact sensitivities makes the 324-layout Laplace approximation in Section 5 fast without resorting to finite differences over more than $400$ continuous parameters.

---

## 3. Hierarchical Geological Model

### Discrete Structural Space $\mathcal{M}$ and Prior
A fault is a two-cell-wide ($10\text{ m}$) low-permeability zone spanning the entire reservoir either vertically (constant $x$) or horizontally (constant $y$). Its center fraction lies in $[0.10, 0.90]$, snaps to an interior grid line $c \in \{2, 3, \dots, 18\}$ (leaving at least one unfaulted cell on either side), and affects the two adjacent grid rows or columns indexed $\{c-1, c\}$ (`adaptive_well/geology.py`, `adaptive_well/hypotheses.py`).

The hypothesis grammar $\mathcal{M}$ comprises three families totaling **324 discrete layouts**:

- **No fault** ($K_m = 0$): $1$ layout.
- **Single fault** ($K_m = 1$): $17$ vertical plus $17$ horizontal = $34$ layouts.
- **Fault pair** ($K_m = 2$, one vertical and one horizontal): $17 \times 17 = 289$ layouts.

For the adaptive well design (Section 5), the prior over discrete layouts gives equal mass to zero, one, or two faults, and splits probability uniformly within each count (`adaptive_well/well_design.py`):

$$
\Pr(M = m) = \begin{cases}
\dfrac{1}{3}, & K_m = 0 \quad (1\text{ layout}), \\[8pt]
\dfrac{1}{102}, & K_m = 1 \quad (34\text{ layouts}), \\[8pt]
\dfrac{1}{867}, & K_m = 2 \quad (289\text{ layouts}).
\end{cases}
$$

### Continuous Parameters $\boldsymbol{\theta}$ and Priors
Given a fixed layout $m$ with $K_m \in \{0, 1, 2\}$ faults, the continuous parameter vector is $\boldsymbol{\theta} = (\mathbf{z}^\top, \boldsymbol{\eta}^\top)^\top \in \mathbb{R}^{400 + K_m}$, composed of two independent blocks:

**1. Background log-permeability** ($\mathbf{z} \in \mathbb{R}^{400}$). Each cell's unfaulted permeability is $k_{\text{bg}, c}(\mathbf{z}) = k_0 \exp(z_c)$, where $k_0 = 100\text{ mD} \approx 9.869 \times 10^{-14}\text{ m}^2$ is the prior median. The log-ratios follow a zero-mean Gaussian process prior evaluated at the cell centers with isotropic Matérn-$3/2$ covariance (Rasmussen & Williams, 2006, Eq. 4.17):

$$
\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_z), \qquad (\boldsymbol{\Sigma}_z)_{ij} = \sigma_z^2 \left(1 + \frac{\sqrt{3}\,\|\mathbf{x}_i - \mathbf{x}_j\|_2}{\ell}\right) \exp\left(-\frac{\sqrt{3}\,\|\mathbf{x}_i - \mathbf{x}_j\|_2}{\ell}\right),
$$

with marginal standard deviation $\sigma_z = 0.35$ and correlation length $\ell = 20\text{ m}$. Let $\mathbf{L}_z$ denote the lower Cholesky factor satisfying $\boldsymbol{\Sigma}_z = \mathbf{L}_z \mathbf{L}_z^\top$.

**2. Fault contrasts on the logit scale** ($\boldsymbol{\eta} \in \mathbb{R}^{K_m}$). Each fault $q \in \{1, \dots, K_m\}$ occupies a two-cell-wide strip of grid cells $\mathcal{S}_q \subset \{1, \dots, 400\}$ (when $K_m = 0$, there are no faults and $\boldsymbol{\eta}$ is empty). Inside that strip, the fault reduces the rock's background permeability by multiplying it by a fraction $r_q$ strictly between $0$ and $1$, called the fault's **contrast**—for example, $r_q = 0.02$ cuts permeability to $2\%$ of the unfaulted background (a $50\times$ barrier), whereas $r_q = 0.5$ cuts it in half. Because a fault must always have positive permeability and act as a barrier rather than a conduit, $r_q$ cannot drop to $0$ (or below) and cannot reach or exceed $1$.

Our fitting methods (ES-MDA in Section 4 and the Laplace approximation in Section 5) model parameters with normal (bell-curve) distributions and apply additive updates that can move a value anywhere on $(-\infty, \infty)$. Updating $r_q$ directly could therefore push it outside $(0, 1)$ to a physically invalid value. Instead, we store and update an unrestricted real number $\eta_q \in (-\infty, \infty)$—called a **fault logit**—and map it smoothly into $(0, 1)$ using the **logistic** (inverse-logit) function (`adaptive_well/candidate.py`):

$$
r_q = \operatorname{logit}^{-1}(\eta_q) = \frac{1}{1 + e^{-\eta_q}}, \qquad \text{equivalently} \qquad \eta_q = \operatorname{logit}(r_q) = \ln\!\left(\frac{r_q}{1 - r_q}\right).
$$

No matter what real value $\eta_q$ takes during an update, $r_q$ stays strictly between $0$ and $1$: large negative values of $\eta_q$ give $r_q$ near $0$ (a strong seal), $\eta_q = 0$ gives $r_q = 0.5$, and large positive values give $r_q$ near $1$ (almost no barrier).

Before seeing pressure readings, each fault's $\eta_q$ gets its own independent draw from the same normal prior distribution, also independent of the background permeability $\mathbf{z}$:

$$
\eta_q \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu_\eta, \sigma_\eta^2), \qquad \mu_\eta = \operatorname{logit}(0.02) = \ln\!\left(\frac{0.02}{0.98}\right) \approx -3.892, \qquad \sigma_\eta = 1.3.
$$

Because the logistic function is strictly increasing, the center of the bell curve ($\mu_\eta \approx -3.892$) maps directly to the **prior median** $r_q = 0.02$ (half of prior draws are stronger than a $50\times$ barrier and half are weaker). The spread $\sigma_\eta = 1.3$ allows a wide range of barrier strengths: the central $90\%$ of prior draws lie between roughly $r_q \approx 0.0024$ and $r_q \approx 0.15$ ($0.24\%$ to $15\%$ of the surrounding background permeability).

**3. Composite permeability map.** Let $\mathcal{L}_m(c) = \{q \in \{1, \dots, K_m\} : c \in \mathcal{S}_q\}$ be the faults covering cell $c$. At the four-cell crossing of a fault pair, the **lower** permeability multiplier applies:

$$
k_c(m, \boldsymbol{\theta}) = \begin{cases}
k_0 \exp(z_c), & \mathcal{L}_m(c) = \emptyset, \\[6pt]
k_0 \exp(z_c) \cdot \min_{q \in \mathcal{L}_m(c)} r_q, & \mathcal{L}_m(c) \neq \emptyset.
\end{cases}
$$

Since $\frac{d}{d\eta_q} \log r_q = 1 - r_q$, the chain rule gives the exact contrast sensitivity directly from the cell log-permeability Jacobian:

$$
\frac{\partial \mathbf{f}}{\partial \eta_q} = (1 - r_q) \sum_{c \in \mathcal{S}_q^{\text{active}}} \frac{\partial \mathbf{f}}{\partial \log k_c},
$$

summed over all cells $c \in \mathcal{S}_q$ where fault $q$ achieves the active minimum multiplier.

### Synthetic Ground Truth (Protected Benchmark)
To benchmark structural and parameter recovery without leaking truth to the proposer, `prepare_case` draws $\mathbf{z}^\star \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_z)$ (seed 11) and places a `fault_pair` layout $m^\star$ consisting of a vertical fault centered at $x = 65\text{ m}$ ($x \in [60, 70]\text{ m}$, contrast $r_v^\star = 0.05$) and a horizontal fault centered at $y = 55\text{ m}$ ($y \in [50, 60]\text{ m}$, contrast $r_h^\star = 0.10$). In the four intersection cells, $\min(0.05, 0.10) = 0.05$ governs.

---

## 4. Inner-Loop Parameter Inference: ES-MDA

For each fixed candidate layout $m$, the controller conditions the continuous parameters $\boldsymbol{\theta} \in \mathbb{R}^{400 + K_m}$ on the available conditioning vector $\mathbf{y} \in \mathbb{R}^{N_c}$ ($N_c = 32$ in Round 1; $N_c = 48$ in Round 2) using the **Ensemble Smoother with Multiple Data Assimilation** (ES-MDA; Emerick & Reynolds, 2013), implemented with `iterative-ensemble-smoother` (`adaptive_well/candidate.py`).

The inner-loop configuration is held fixed across all candidates and rounds:

- **Initialization:** Draw $N_e = 50$ realizations from the joint prior in Section 3 (background log-permeabilities $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_z)$ and independent fault logits $\eta_q \sim \mathcal{N}(\mu_\eta, \sigma_\eta^2)$).
- **Assimilation schedule:** Perform $N_a = 4$ equal-inflation updates ($\alpha_1 = \alpha_2 = \alpha_3 = \alpha_4 = 4$, observation variance $\sigma_y^2 \mathbf{I}_{N_c}$), retaining all singular values (`truncation = 1.0`) with no spatial localization.
- **Full-history forecasting and predictive noise:** Simulate each posterior member $\boldsymbol{\theta}_j$ ($j = 1, \dots, N_e$) across the full 64-hour schedule to obtain clean responses $f_i(m, \boldsymbol{\theta}_j)$, then add independent measurement noise so the predictive ensemble has properly calibrated spread for out-of-sample scoring:

$$
\hat{y}_{i,j} = f_i(m, \boldsymbol{\theta}_j) + \epsilon_{i,j}, \qquad \epsilon_{i,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_y^2).
$$

Each candidate evaluation therefore requires $(N_a + 1) N_e = 5 \times 50 = 250$ forward FiPy simulations, and ES-MDA produces posterior parameter samples rather than marginal model evidence $p(\mathbf{y} \mid m)$. This creates two complementary roles in the experiment: a fast, deterministic **Laplace–EIG controller** (Section 5) compares all $324$ layouts to place the next well, while a budgeted **LLM outer loop** (Section 6) selects which layouts merit full nonlinear ES-MDA fitting and out-of-sample verification.

---

## 5. Information-Theoretic Adaptive Well Placement

After Round 1, only the $N_1 = 32$ west-well readings $\mathbf{y}_{w,1:32}$ are available. Because different fault placements can yield very similar single-well pressure curves once the $400$-cell background permeability adjusts, single-well data leaves substantial posterior uncertainty over the discrete fault layout $M \in \mathcal{M}$.

To choose where to place the passive monitoring well $s^\star \in \mathcal{S}$, the controller solves a **Bayesian experimental design** problem over **all $324$ allowed layouts**, completely independently of the few proposals the LLM tested in Round 1 (`adaptive_well/well_design.py`). Decoupling well design from Round 1's 3-proposal search ensures the monitor placement reflects the full structural posterior rather than any blind spots in the initial search. Because ES-MDA does not return marginal likelihoods $p(\mathbf{y}_{w,1:32} \mid m)$ and is too expensive to run on $324$ models, the controller evaluates all layouts via a deterministic **Laplace–Gaussian approximation** using the exact same priors as Section 3.

### 5.1 Whitened MAP Estimation and Laplace Model Evidence
For each layout $m \in \mathcal{M}$, introduce whitened parameters $\mathbf{u} = (\mathbf{u}_b^\top, \mathbf{u}_f^\top)^\top \in \mathbb{R}^{d_m}$ with standard normal prior $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_m})$:

$$
\boldsymbol{\theta}(\mathbf{u}) = \begin{pmatrix} \mathbf{L}_z \mathbf{u}_b \\ \mu_\eta \mathbf{1}_{K_m} + \sigma_\eta \mathbf{u}_f \end{pmatrix}.
$$

Let $\mathbf{f}_{w,1:32}(m, \boldsymbol{\theta})$ be the clean simulated pressures at the west well for hours 1–32. The Gaussian likelihood is

$$
p(\mathbf{y}_{w,1:32} \mid \mathbf{u}, m) = (2\pi\sigma_y^2)^{-N_1/2} \exp\!\left(-\frac{1}{2\sigma_y^2}\|\mathbf{f}_{w,1:32}(m, \boldsymbol{\theta}(\mathbf{u})) - \mathbf{y}_{w,1:32}\|_2^2\right).
$$

The negative log-joint density (up to normalizing constants) is the regularized nonlinear least-squares objective:

$$
E_m(\mathbf{u}) = \frac{1}{2\sigma_y^2}\left\|\mathbf{f}_{w,1:32}(m, \boldsymbol{\theta}(\mathbf{u})) - \mathbf{y}_{w,1:32}\right\|_2^2 + \frac{1}{2}\|\mathbf{u}\|_2^2.
$$

Trust-region nonlinear least squares (`scipy.optimize.least_squares` with `tr_solver="lsmr"`, using the exact sensitivities from Sections 2 and 3 and wide numerical safety bounds $\eta_q \in [-15, 8]$) finds the MAP estimate $\hat{\mathbf{u}}_m = \arg\min_{\mathbf{u}} E_m(\mathbf{u})$.

Let $\mathbf{J}_m \in \mathbb{R}^{N_1 \times d_m}$ denote the Jacobian of the noise-standardized data residual at $\hat{\mathbf{u}}_m$:

$$
\mathbf{J}_m = \frac{1}{\sigma_y} \left.\frac{\partial \mathbf{f}_{w,1:32}(m, \boldsymbol{\theta}(\mathbf{u}))}{\partial \mathbf{u}}\right|_{\mathbf{u} = \hat{\mathbf{u}}_m} = \frac{1}{\sigma_y} \left.\frac{\partial \mathbf{f}_{w,1:32}}{\partial \boldsymbol{\theta}}\right|_{\hat{\boldsymbol{\theta}}_m} \begin{pmatrix} \mathbf{L}_z & \mathbf{0} \\ \mathbf{0} & \sigma_\eta \mathbf{I}_{K_m} \end{pmatrix}.
$$

Approximating the curvature of $E_m$ at $\hat{\mathbf{u}}_m$ by the positive-definite **Gauss–Newton Hessian**

$$
\mathbf{H}_m = \mathbf{I}_{d_m} + \mathbf{J}_m^\top \mathbf{J}_m \in \mathbb{R}^{d_m \times d_m}
$$

yields a local Gaussian posterior $\mathbf{u} \mid \mathbf{y}_{w,1:32}, m \approx \mathcal{N}(\hat{\mathbf{u}}_m, \mathbf{H}_m^{-1})$ and the **Laplace approximation** to the marginal likelihood (MacKay, 1992, Eq. 2.6):

$$
p(\mathbf{y}_{w,1:32} \mid m) = \int_{\mathbb{R}^{d_m}} p(\mathbf{y}_{w,1:32} \mid \mathbf{u}, m)\,p(\mathbf{u})\,d\mathbf{u} \approx (2\pi\sigma_y^2)^{-N_1/2}\,\exp\!\left(-E_m(\hat{\mathbf{u}}_m)\right)\,|\mathbf{H}_m|^{-1/2}.
$$

Notice that the $(2\pi)^{d_m/2}$ factor from the $d_m$-dimensional Gaussian integral cancels the $(2\pi)^{-d_m/2}$ factor from the prior $p(\mathbf{u})$ exactly, leaving only $(2\pi\sigma_y^2)^{-N_1/2}$, which is shared across all layouts and cancels upon normalization.

Since $N_1 = 32 \ll d_m \approx 400$, factoring $\mathbf{H}_m$ directly is avoided via **Sylvester's determinant identity**:

$$
|\mathbf{I}_{d_m} + \mathbf{J}_m^\top \mathbf{J}_m| = |\mathbf{I}_{N_1} + \mathbf{J}_m \mathbf{J}_m^\top| = |\mathbf{S}_m|, \qquad \mathbf{S}_m = \mathbf{I}_{N_1} + \mathbf{J}_m \mathbf{J}_m^\top \in \mathbb{R}^{32 \times 32}.
$$

Computing the Cholesky factorization $\mathbf{S}_m = \mathbf{C}_m \mathbf{C}_m^\top$ gives $\frac{1}{2}\log |\mathbf{H}_m| = \sum_{i=1}^{32} \log (\mathbf{C}_m)_{ii}$. Combining this with the discrete prior yields the unnormalized log posterior weights:

$$
\log \tilde{w}_m = \log \Pr(M = m) - E_m(\hat{\mathbf{u}}_m) - \sum_{i=1}^{32} \log (\mathbf{C}_m)_{ii}.
$$

Here $-E_m(\hat{\mathbf{u}}_m)$ rewards data fit and proximity to the prior, while $-\frac{1}{2}\log|\mathbf{H}_m|$ is MacKay's **Occam factor**, penalizing layouts whose fit requires fine-tuning parameters into a tiny volume of prior space. Normalizing gives approximate posterior weights $w_m = \tilde{w}_m / \sum_{m'} \tilde{w}_{m'}$. Layouts are sorted in descending order of $w_m$, truncated to the smallest subset $\mathcal{M}_{\text{ret}}$ retaining at least $99.99\%$ of posterior mass, and renormalized on $\mathcal{M}_{\text{ret}}$.

### 5.2 Linearized Joint Predictive Mixture (Hours 33–40)
From hour 32 to hour 40, the west well produces at $-0.6 Q_0$ while any passive monitor has zero rate. Because passive gauges do not perturb the pressure field, a **single** forward-and-sensitivity evaluation per retained layout $m \in \mathcal{M}_{\text{ret}}$ produces forecasts and sensitivities for hours 33–40 at all $17$ gauges simultaneously (the west well plus all $16$ candidate sites).

Work in noise-standardized pressure-change units, $\tilde{\mathbf{y}} = (\mathbf{y} - p_0\mathbf{1})/\sigma_y$ (an invertible affine transformation that leaves mutual information invariant). Let $\boldsymbol{\mu}_m = \tilde{\mathbf{f}}_{\text{fut}}(m, \hat{\boldsymbol{\theta}}_m)$ be the standardized forecast vector at $\hat{\mathbf{u}}_m$, and let $\mathbf{G}_m = \frac{1}{\sigma_y} \left.\frac{\partial \mathbf{f}_{\text{fut}}}{\partial \mathbf{u}}\right|_{\hat{\mathbf{u}}_m}$ be its whitened Jacobian. Linearizing $\tilde{\mathbf{f}}_{\text{fut}}(m, \boldsymbol{\theta}(\mathbf{u})) \approx \boldsymbol{\mu}_m + \mathbf{G}_m(\mathbf{u} - \hat{\mathbf{u}}_m)$ around $\mathbf{u} \mid \mathbf{y}_{w,1:32}, m \approx \mathcal{N}(\hat{\mathbf{u}}_m, \mathbf{H}_m^{-1})$ and adding standardized measurement noise $\mathcal{N}(\mathbf{0}, \mathbf{I})$ yields the conditional Gaussian predictive distribution:

$$
\tilde{\mathbf{Y}}_{\text{fut}} \mid \mathbf{y}_{w,1:32}, m \approx \mathcal{N}\!\left(\boldsymbol{\mu}_m,\, \boldsymbol{\Sigma}_m\right), \qquad \boldsymbol{\Sigma}_m = \mathbf{I} + \mathbf{G}_m \mathbf{H}_m^{-1} \mathbf{G}_m^\top.
$$

Applying the **Woodbury matrix identity**, $\mathbf{H}_m^{-1} = \mathbf{I}_{d_m} - \mathbf{J}_m^\top \mathbf{S}_m^{-1} \mathbf{J}_m$, evaluates the predictive covariance using only the cached $32 \times 32$ Cholesky factor $\mathbf{C}_m$:

$$
\mathbf{G}_m \mathbf{H}_m^{-1} \mathbf{G}_m^\top = \mathbf{G}_m \mathbf{G}_m^\top - (\mathbf{G}_m \mathbf{J}_m^\top)\,\mathbf{S}_m^{-1}\,(\mathbf{J}_m \mathbf{G}_m^\top).
$$

From a Gaussian-process perspective, this is the exact Schur-complement conditional covariance: prior signal covariance ($\mathbf{G}_m \mathbf{G}_m^\top$) minus the variance explained by the first 32 west-well readings.

For a candidate monitor site $s \in \mathcal{S}$, stack the eight west-well forecasts and the eight monitor forecasts to form the joint vector

$$
\tilde{\mathbf{Y}}_{(w,s),33:40} = \left(\tilde{\mathbf{Y}}_{w,33:40}^\top,\, \tilde{\mathbf{Y}}_{s,33:40}^\top\right)^\top \in \mathbb{R}^{16}.
$$

Under layout $m$, the joint vector has predictive distribution $\mathcal{N}(\boldsymbol{\mu}_{m,(w,s)}, \boldsymbol{\Sigma}_{m,(w,s)})$. Its first eight entries have the west-only marginal $\mathcal{N}(\boldsymbol{\mu}_{m,w}, \boldsymbol{\Sigma}_{m,w})$. Marginalizing over retained layouts produces a **Gaussian mixture** predictive density:

$$
p(\tilde{\mathbf{y}}_{(w,s),33:40} \mid \mathbf{y}_{w,1:32}) = \sum_{m \in \mathcal{M}_{\text{ret}}} w_m\,\mathcal{N}\!\left(\tilde{\mathbf{y}}_{(w,s),33:40};\, \boldsymbol{\mu}_{m,(w,s)},\, \boldsymbol{\Sigma}_{m,(w,s)}\right).
$$

### 5.3 Conditional Mutual Information and Optimal Site Selection
The west well will report $\tilde{\mathbf{Y}}_{w,33:40}$ regardless of where the monitor is placed. The utility of site $s$ is therefore the **additional expected information gain** (Lindley, 1956) about the discrete fault layout $M$ provided by the monitor's readings $\tilde{\mathbf{Y}}_{s,33:40}$, conditioned on both the historical west-well readings $\mathbf{y}_{w,1:32}$ and the upcoming west-well readings $\tilde{\mathbf{Y}}_{w,33:40}$. This is the conditional mutual information in bits (the model-discrimination objective in Murphy, 2026, Eq. 51):

$$
\begin{aligned}
\operatorname{EIG}(s) &= I\!\left(M;\, \tilde{\mathbf{Y}}_{s,33:40} \mid \mathbf{y}_{w,1:32}, \tilde{\mathbf{Y}}_{w,33:40}\right) \\
&= \mathbb{E}\!\left[H(M \mid \mathbf{y}_{w,1:32}, \tilde{\mathbf{Y}}_{w,33:40}) - H(M \mid \mathbf{y}_{w,1:32}, \tilde{\mathbf{Y}}_{w,33:40}, \tilde{\mathbf{Y}}_{s,33:40})\right].
\end{aligned}
$$

**Why this criterion finds faults.** Under the predictive mixture, $\operatorname{EIG}(s)$ is large precisely at sites where competing high-posterior fault layouts predict sharply different drawdown curves $\boldsymbol{\mu}_{m,s}$ relative to their within-layout uncertainty $\boldsymbol{\Sigma}_{m,s}$—and where that disagreement is not already resolved by $\tilde{\mathbf{Y}}_{w,33:40}$. Physically, placing a gauge across candidate fault barriers turns the hour 33–40 production pulse into an interference test: layouts that place a sealing fault between the west well and site $s$ predict an attenuated, delayed pressure drop at $s$, while layouts leaving an open flow path predict a strong drawdown. By integrating over $\boldsymbol{\Sigma}_{m,(w,s)}$, EIG automatically avoids sites whose signal is drowned out by background-permeability uncertainty or gauge noise.

By the **mutual-information chain rule** (Cover & Thomas, 2006, Theorem 2.5.2), $\operatorname{EIG}(s)$ decomposes into the information in the joint acquisition minus the information in the west-well acquisition alone, both given the earlier west-well readings:

$$
\operatorname{EIG}(s) = I\!\left(M;\, \tilde{\mathbf{Y}}_{(w,s),33:40} \mid \mathbf{y}_{w,1:32}\right) - I\!\left(M;\, \tilde{\mathbf{Y}}_{w,33:40} \mid \mathbf{y}_{w,1:32}\right),
$$

where for $\mathbf{Y} \in \{\tilde{\mathbf{Y}}_{w,33:40}, \tilde{\mathbf{Y}}_{(w,s),33:40}\}$,

$$
I(M;\, \mathbf{Y} \mid \mathbf{y}_{w,1:32}) = \mathbb{E}_{M \mid \mathbf{y}_{w,1:32}}\,\mathbb{E}_{\mathbf{Y} \mid M, \mathbf{y}_{w,1:32}}\!\left[\log_2 \frac{p(\mathbf{Y} \mid M, \mathbf{y}_{w,1:32})}{\sum_{m' \in \mathcal{M}_{\text{ret}}} w_{m'}\,p(\mathbf{Y} \mid m', \mathbf{y}_{w,1:32})}\right].
$$

Because $M$ is finite, the mixture denominator is evaluated **analytically** without nested Monte Carlo bias—allowing us to optimize the exact model-discrimination EIG directly rather than a heuristic disagreement surrogate—and total learnable information is bounded above by the current layout entropy $H(M \mid \mathbf{y}_{w,1:32}) = -\sum_{m \in \mathcal{M}_{\text{ret}}} w_m \log_2 w_m$.

**Monte Carlo Estimation with Common Random Numbers.** Following Murphy (2026, Eq. 62), draw $B = 4096$ shared pairs $(m^{(b)}, \boldsymbol{\zeta}^{(b)})$ with $m^{(b)} \sim \operatorname{Categorical}(\{w_m\})$ and $\boldsymbol{\zeta}^{(b)} = (\boldsymbol{\zeta}_w^{(b)\top}, \boldsymbol{\zeta}_s^{(b)\top})^\top \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{16})$. Because the west-well coordinates appear first, the lower Cholesky factor of $\boldsymbol{\Sigma}_{m,(w,s)}$ is block-lower-triangular:

$$
\mathbf{L}_{m,(w,s)} = \begin{pmatrix} \mathbf{L}_{m,w} & \mathbf{0} \\ \mathbf{L}_{m,sw} & \mathbf{L}_{m,s|w} \end{pmatrix},
$$

where $\mathbf{L}_{m,w}\mathbf{L}_{m,w}^\top = \boldsymbol{\Sigma}_{m,w}$. For each draw, the joint and west-only samples are

$$
\begin{aligned}
\tilde{\mathbf{y}}_{(w,s),33:40}^{(b)} &= \boldsymbol{\mu}_{m^{(b)},(w,s)} + \mathbf{L}_{m^{(b)},(w,s)}\boldsymbol{\zeta}^{(b)}, \\
\tilde{\mathbf{y}}_{w,33:40}^{(b)} &= \boldsymbol{\mu}_{m^{(b)},w} + \mathbf{L}_{m^{(b)},w}\boldsymbol{\zeta}_w^{(b)}.
\end{aligned}
$$

The west-well sample is identical across candidate sites and the west-only baseline, reducing Monte Carlo variance in the difference:

$$
\begin{aligned}
\Delta I^{(b)}(s) &= \log_2 \frac{p(\tilde{\mathbf{y}}_{(w,s),33:40}^{(b)} \mid m^{(b)}, \mathbf{y}_{w,1:32})}{\sum_{m'} w_{m'}\,p(\tilde{\mathbf{y}}_{(w,s),33:40}^{(b)} \mid m', \mathbf{y}_{w,1:32})} \\
&\quad - \log_2 \frac{p(\tilde{\mathbf{y}}_{w,33:40}^{(b)} \mid m^{(b)}, \mathbf{y}_{w,1:32})}{\sum_{m'} w_{m'}\,p(\tilde{\mathbf{y}}_{w,33:40}^{(b)} \mid m', \mathbf{y}_{w,1:32})}.
\end{aligned}
$$

Averaging over the $B$ draws gives the site score and its Monte Carlo standard error:

$$
\widehat{\operatorname{EIG}}(s) = \frac{1}{B}\sum_{b=1}^{B} \Delta I^{(b)}(s), \qquad \widehat{\operatorname{SE}}(s) = \sqrt{\frac{1}{B(B-1)}\sum_{b=1}^{B}\left(\Delta I^{(b)}(s) - \widehat{\operatorname{EIG}}(s)\right)^2}.
$$

The controller commits to the maximizing site:

$$
s^\star = \arg\max_{s \in \mathcal{S}} \widehat{\operatorname{EIG}}(s).
$$

### 5.4 Post-Acquisition Bayesian Update
Once both wells report readings for hours 33–40, the controller uses the standardized joint observation $\tilde{\mathbf{y}}_{(w,s^\star),33:40}^{\text{obs}}$ to update the retained layout probabilities by Bayes' rule:

$$
\hat{P}(M = m \mid \mathbf{y}_{\text{cond},2}) = \frac{w_m\,\mathcal{N}\!\left(\tilde{\mathbf{y}}_{(w,s^\star),33:40}^{\text{obs}};\, \boldsymbol{\mu}_{m,(w,s^\star)},\, \boldsymbol{\Sigma}_{m,(w,s^\star)}\right)}{\sum_{m' \in \mathcal{M}_{\text{ret}}} w_{m'}\,\mathcal{N}\!\left(\tilde{\mathbf{y}}_{(w,s^\star),33:40}^{\text{obs}};\, \boldsymbol{\mu}_{m',(w,s^\star)},\, \boldsymbol{\Sigma}_{m',(w,s^\star)}\right)}.
$$

The five highest-probability layouts form an approximate shortlist passed into the Round 2 agentic search (Section 6), where the LLM tests and challenges them under full nonlinear ES-MDA fitting and out-of-sample validation scoring.

---

## 6. Agentic Model Discovery Loop, Scoring, and Grading

The adaptive well design in Section 5 chooses *where* to observe next using a fast, linearized Bayesian approximation across all $324$ layouts. Turning those observations into a verified geological model requires full nonlinear parameter inference, out-of-sample probabilistic scoring, and scientific judgment about whether residual patterns still indicate missing structure. Following Murphy's (2026, §3 and Appendix A.3) separation between symbolic structure proposal and numerical inference, `run_adaptive_well.py` embeds the LLM inside a **controller-governed two-round discovery loop** (`adaptive_well/proposer.py`, `adaptive_well/search.py`, `controller/agent_search.py`).

### 6.1 Outer-Loop / Inner-Loop Division of Labor
The architecture enforces a strict boundary between what the language model reasons about and what the numerical controller owns:

| Component | Owned By | Responsibilities |
| :--- | :--- | :--- |
| **Structure search & scientific reasoning** | LLM proposer (outer loop) | Inspect well controls, conditioning pressures, and signed residuals across operating regimes; propose discrete fault geometries (`fault` or `fault_pair`) with explicit rationales; verify or revise approximate suggestions; decide when evidence supports `adequate`, `inadequate`, or `uncertain`. |
| **Parameter inference & forecasting** | Controller (inner loop) | Validate schemas, snap fault centers to legal 5 m grid lines, deduplicate equivalent proposals, run fixed ES-MDA ($N_e = 50$, $N_a = 4$) on conditioning data only, and generate full 64-hour noise-added predictive ensembles. |
| **Adaptive experimental design** | Controller | Compute 324-layout Laplace evidence, maximize $\widehat{\operatorname{EIG}}(s)$, acquire hours 33–40 at $s^\star$, and perform the post-acquisition Bayes update independently of Round 1 proposals. |
| **Governance, scoring, & grading** | Controller | Enforce evaluation and LLM-request budgets, apply ranking rules and the $2\sigma_y$ adequacy gate, prevent data leakage, and grade frozen selections once on protected observations and hidden truth. |

Each round runs a fresh bounded session under two hard limits: at most **4 distinct candidate evaluations** (the predeclared `no_fault` baseline plus up to 3 LLM proposals, capping search simulations at $4 \times 250 = 1000$ PDE solves per round) and at most **6 LLM requests**. On every turn, the proposer must issue **exactly one** strictly typed tool call:

- `evaluate_hypothesis(hypothesis, reason)`: submits a `fault` (`orientation`, `center_fraction`) or `fault_pair` (`vertical_center_fraction`, `horizontal_center_fraction`). The controller snaps centers to the nearest interior 5 m grid line; proposals that snap to an already-evaluated layout reuse the cached result without consuming an evaluation slot.
- `finish_search(outcome, reason)`: requests termination with `outcome` $\in \{\text{"adequate"}, \text{"inadequate"}, \text{"uncertain"}\}$. The controller rejects an `"adequate"` claim if the top-ranked candidate fails the adequacy gate below, giving the proposer a retry within its remaining request budget. If the request limit expires before an accepted finish, the controller automatically freezes the round as `"uncertain"`.

### 6.2 Closed-Loop Coupling Between EIG and the LLM
Combining an LLM proposer with EIG experimental design solves two complementary failure modes: a pure LLM search with a 3-proposal budget cannot reliably explore all $324$ layouts to pick a well site, while the controller's linearized Laplace–EIG calculation is only an approximation that never runs full nonlinear ES-MDA or checks out-of-sample validation CRPS. The two rounds interlock as follows:

1. **Round 1 — West-only exploration and ambiguity surfacing.**
   The controller unconditionally fits and scores the `no_fault` baseline on $\mathbf{y}_{w,1:32}$ first, then hands the proposer the public evidence (controls, well coordinates, background prior specification, hourly pressure changes, and the baseline's hourly and per-period signed residuals across the 0–8 h injection buildup and 8–32 h shut-in decay). Guided by mismatch patterns—for example, excess buildup or delayed pressure recovery indicative of compartmentalization—the LLM tests up to three fault layouts and explains any remaining structural ambiguity. Closing Round 1 freezes a provisional model ranked by conditioning RMSE.
2. **Controller-owned EIG bridge (decoupled from LLM proposals).**
   Independently of the layouts tested in Round 1, the controller evaluates Laplace evidence across all $324$ allowed layouts (Section 5.1), chooses the monitor site $s^\star = \arg\max_{s \in \mathcal{S}} \widehat{\operatorname{EIG}}(s)$ (Section 5.3), installs the passive gauge at hour 32 to acquire $(\mathbf{y}_{w,33:40}, \mathbf{y}_{s^\star,33:40})$, and computes the Bayes-updated layout probabilities $\hat{P}(M = m \mid \mathbf{y}_{\text{cond},2})$ (Section 5.4). Decoupling site selection from the LLM's Round 1 search guarantees that experimental design sees the full structural posterior without confirmation bias from a small initial candidate pool.
3. **Round 2 — Two-well verification, revision, and model selection.**
   The controller opens a second bounded search on the expanded two-well conditioning dataset $\mathbf{y}_{\text{cond},2} \in \mathbb{R}^{48}$ (again starting with the `no_fault` baseline) and passes an `adaptive_follow_up` bundle alongside the updated two-well observations and residuals:
   - Round 1's evaluated layouts, conditioning RMSEs, and provisional selection;
   - the committed monitor site $s^\star$ and its expected gain $\widehat{\operatorname{EIG}}(s^\star)$ in bits; and
   - the top-5 layouts from the Laplace post-acquisition update, explicitly labeled as *approximate numerical suggestions*.

   Crucially, the LLM does not rubber-stamp the Laplace ranking. Because those probabilities come from linearized MAP approximations around the west-only fit and exclude validation data, the Round 2 proposer uses its 3-proposal budget to **test, verify, or overturn** the shortlist under full nonlinear ES-MDA, comparing two-well residual structure (hours 1–40) and out-of-sample validation CRPS (hours 41–48) before freezing the final model.

### 6.3 Information Barriers and Anti-Leakage Governance
To ensure valid model selection and unbiased final grading, the controller enforces strict visibility boundaries across every turn (`adaptive_well/search.py`, `controller/agent_search.py`):

- **No external tools or hidden state:** The proposer has no filesystem, shell, Python interpreter, or access to truth-generation code.
- **Conditioning observations (hours 1–32 in Round 1; hours 1–40 in Round 2):** Exposed in full alongside simulated means and signed residuals.
- **Validation observations (hours 41–48 in Round 2):** Raw readings stay hidden; the proposer sees only aggregate validation metrics (RMSE, CRPS, 90% coverage, and interval width) for each evaluated candidate. Because validation scores guide subsequent proposals, validation participates in search and is not an independent final test.
- **Protected final observations (hours 49–64) and hidden truth:** Completely withheld from both the proposer and the EIG controller until Round 2 freezes its winning layout and parameter ensemble.

### 6.4 Diagnostics, Scoring Rules, and Adequacy Gate
For an evaluated layout $m$, let $\bar{f}_i = \frac{1}{N_e}\sum_{j=1}^{N_e} f_i(m, \boldsymbol{\theta}_j)$ be the posterior ensemble-mean clean response, let $\{\hat{y}_{i,j}\}_{j=1}^{N_e}$ be the noise-added predictive ensemble from Section 4, and let $\hat{\mu}_i = \frac{1}{N_e}\sum_{j=1}^{N_e} \hat{y}_{i,j}$ be the predictive ensemble mean (`numerical/evaluation.py`).

**Standardized signed conditioning residuals** (reported to the proposer by gauge and observation hour, with summaries by operating interval; $e_i > 0$ denotes overprediction):

$$
e_i = \frac{\bar{f}_i - y_i}{\sigma_y}, \qquad i \in \mathcal{I}_{\text{cond}}.
$$

**Conditioning RMSE** (clean ensemble mean against conditioning data):

$$
\operatorname{RMSE}_{\text{cond}} = \sqrt{\frac{1}{|\mathcal{I}_{\text{cond}}|}\sum_{i \in \mathcal{I}_{\text{cond}}}(\bar{f}_i - y_i)^2}.
$$

**Held-out predictive RMSE, 90% interval coverage, and mean width** on phase $\mathcal{I} \in \{\mathcal{I}_{\text{val}}, \mathcal{I}_{\text{test}}\}$:

$$
\operatorname{RMSE}(\mathcal{I}) = \sqrt{\frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}}(\hat{\mu}_i - y_i)^2}, \qquad \operatorname{Cov}_{90}(\mathcal{I}) = \frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} \mathbb{I}\!\left(\hat{q}_{i,0.05} \le y_i \le \hat{q}_{i,0.95}\right),
$$

where $\hat{q}_{i,\tau}$ is the empirical $\tau$-quantile of $\{\hat{y}_{i,j}\}_{j=1}^{N_e}$, and mean 90% interval width is $\frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}}(\hat{q}_{i,0.95} - \hat{q}_{i,0.05})$.

**Empirical Continuous Ranked Probability Score (CRPS).** For a predictive CDF $F$ and scalar observation $y$, CRPS is a strictly proper scoring rule (lower is better) that simultaneously rewards accuracy and calibrated spread (Gneiting & Raftery, 2007, Eq. 21):

$$
\operatorname{CRPS}(F, y) = \int_{-\infty}^{\infty}\left(F(v) - \mathbb{I}(v \ge y)\right)^2 dv = \mathbb{E}_{F}|Y - y| - \frac{1}{2}\,\mathbb{E}_{F \times F}|Y - Y'|.
$$

Evaluated on the empirical ensemble distribution $\hat{F}_i$ with sorted members $\hat{y}_{i,(1)} \le \dots \le \hat{y}_{i,(N_e)}$, the pairwise dispersion term reduces from $O(N_e^2)$ to $O(N_e \log N_e)$ via the order-statistic identity (Hersbach, 2000):

$$
\operatorname{CRPS}(\hat{F}_i, y_i) = \frac{1}{N_e}\sum_{j=1}^{N_e}|\hat{y}_{i,j} - y_i| - \frac{1}{N_e^2}\sum_{j=1}^{N_e}(2j - N_e - 1)\,\hat{y}_{i,(j)},
$$

averaged across observations $i \in \mathcal{I}$ to produce $\overline{\operatorname{CRPS}}(\mathcal{I})$.

**Selection Rule and Adequacy Gate.** When search closes, the controller automatically freezes the candidate with the lowest **conditioning RMSE** in Round 1 and the lowest **validation CRPS**, $\overline{\operatorname{CRPS}}(\mathcal{I}_{\text{val}})$, in Round 2. The controller rejects an `"adequate"` claim unless the top-ranked candidate satisfies $\operatorname{RMSE}_{\text{cond}} \le 2\sigma_y$ ($2000\text{ Pa}$) and, in Round 2, also $\operatorname{RMSE}(\mathcal{I}_{\text{val}}) \le 2\sigma_y$. This $2\sigma_y$ rule acts as a heuristic mismatch screen rather than a proof of geological truth.

### 6.5 Protected Post-Freeze Grading
Once Round 2 freezes its winning candidate $m_{\text{sel}}$, `evaluate_selection` grades the model (and compares Round 1 vs. Round 2) against hidden ground truth without refitting:

**1. Structural recovery.** Exact layout recovery $\mathbb{I}(m_{\text{sel}} = m^\star)$, structural family match, and per-orientation placement recovery.

**2. Background (host) log-permeability RMSE** (compared across west-only Round 1 and two-well Round 2):

$$
\operatorname{RMSE}_{\log k_{\text{bg}}} = \sqrt{\frac{1}{400}\sum_{c=1}^{400}\left(\bar{z}_c - z_c^\star\right)^2}, \qquad \bar{\mathbf{z}} = \frac{1}{N_e}\sum_{j=1}^{N_e}\mathbf{z}_j.
$$

**3. Full composite log-permeability RMSE:**

$$
\operatorname{RMSE}_{\log k} = \sqrt{\frac{1}{400}\sum_{c=1}^{400}\left(\frac{1}{N_e}\sum_{j=1}^{N_e}\log k_c(m_{\text{sel}}, \boldsymbol{\theta}_j) - \log k_c^\star\right)^2}.
$$

**4. Fault contrast recovery** (when $m_{\text{sel}} = m^\star$). Relative error of the posterior median $|\operatorname{med}(r_q) - r_q^\star| / r_q^\star$ and 90% posterior interval containment $\mathbb{I}(\hat{q}_{q,0.05} \le r_q^\star \le \hat{q}_{q,0.95})$.

**5. Protected final forecast scores.** $\operatorname{RMSE}(\mathcal{I}_{\text{test}})$, $\overline{\operatorname{CRPS}}(\mathcal{I}_{\text{test}})$, $\operatorname{Cov}_{90}(\mathcal{I}_{\text{test}})$, and mean 90% interval width on the 32 held-out observations from hours 49–64.

---

## 7. End-to-End Pipeline Recap

In order of execution inside `run_adaptive_well.py`:

1. **Synthetic data generation:** Sample hidden background $\mathbf{z}^\star$, implant fault pair $m^\star$ with contrasts $(0.05, 0.10)$, solve the Darcy PDE with FiPy, and add $\mathcal{N}(0, \sigma_y^2)$ noise to produce $\mathbf{y}_{w,1:32} \in \mathbb{R}^{32}$.
2. **Round 1 agentic search (west-only):** Run the LLM proposer over $\mathcal{M}$ (baseline + up to 3 candidates), fitting each $\boldsymbol{\theta} \mid \mathbf{y}_{w,1:32}, m$ by ES-MDA ($N_a = 4$, $N_e = 50$) and freezing the lowest-$\operatorname{RMSE}_{\text{cond}}$ provisional layout.
3. **Optimal monitor placement and acquisition (EIG):**
   - Independently of Round 1 proposals, compute Laplace weights $w_m \propto \Pr(M=m)\,e^{-E_m(\hat{\mathbf{u}}_m)}|\mathbf{I}_{32} + \mathbf{J}_m\mathbf{J}_m^\top|^{-1/2}$ for all $324$ layouts; retain $99.99\%$ posterior mass.
   - Propagate linearized predictive covariances $\boldsymbol{\Sigma}_m = \mathbf{I} + \mathbf{G}_m(\mathbf{I} - \mathbf{J}_m^\top\mathbf{S}_m^{-1}\mathbf{J}_m)\mathbf{G}_m^\top$ over hours 33–40 for all $16$ candidate sites.
   - Maximize $\widehat{I}(M; \tilde{\mathbf{Y}}_{s,33:40} \mid \mathbf{y}_{w,1:32}, \tilde{\mathbf{Y}}_{w,33:40})$ over $s \in \mathcal{S}$ using $B = 4096$ common-random-number mixture draws, acquire $(\mathbf{y}_{w,33:40}, \mathbf{y}_{s^\star,33:40})$, and compute Bayes-updated probabilities $\hat{P}(M=m \mid \mathbf{y}_{\text{cond},2})$.
4. **Round 2 agentic verification and protected grading:** Run the LLM proposer on $\mathbf{y}_{\text{cond},2} \in \mathbb{R}^{48}$ with Round 1 history, $s^\star$ and $\widehat{\operatorname{EIG}}(s^\star)$, and the approximate top-5 shortlist; verify or revise layouts under full ES-MDA; freeze the lowest-validation-CRPS model (hours 41–48); and grade structural recovery, permeability RMSE, and forecast calibration on the protected final window (hours 49–64).

---

## References

- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed., §2.5). Wiley.
- Emerick, A. A., & Reynolds, A. C. (2013). Ensemble smoother with multiple data assimilation. *Computers & Geosciences*, 55, 3–15.
- Gazi, N. H., Abdulla, F. A., Al-Naqi, M., Al-Kandari, I., Dashti, L., Al-Qattan, A., Al-Farhan, F. A., & Maizeret, P.-D. (2013). Design and analysis of interference tests – Application to a seven-spot inverted-pattern waterflood pilot in the Wara Formation of the Greater Burgan Field, Kuwait. *SPE Middle East Oil and Gas Show and Conference*, [SPE-164362-MS](https://doi.org/10.2118/164362-MS).
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- Guyer, J. E., Wheeler, D., & Warren, J. A. (2009). FiPy: Partial differential equations with Python. *Computing in Science & Engineering*, 11(3), 6–15.
- Hersbach, H. (2000). Decomposition of the continuous ranked probability score for ensemble prediction systems. *Weather and Forecasting*, 15(5), 559–570.
- Lie, K.-A. (2019). *An Introduction to Reservoir Simulation Using MATLAB/GNU Octave* (Ch. 4). Cambridge University Press.
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *Annals of Mathematical Statistics*, 27(4), 986–1005.
- MacKay, D. J. C. (1992). Bayesian interpolation. *Neural Computation*, 4(3), 415–447.
- Murphy, K. (2026). *Model Discovery Agent: LLM-Assisted Bayesian Experiment Design for Data-Efficient Discovery of Mechanistic World Models*. arXiv:2608.09696v5.
- Rasmussen, C. E., & Williams, C. K. (2006). *Gaussian Processes for Machine Learning* (§4.2). MIT Press.
