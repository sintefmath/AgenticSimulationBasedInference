# Agentic history matching

Two experiments use a language model to propose geological structures and ES-MDA to fit their permeability parameters against synthetic pressure measurements. Each experiment freezes its selection before scoring it against protected final observations.

| Experiment | Script | 
| --- | --- |
| [Fixed wells](fixed-wells.md): find a single low-permeability band using four prescribed wells | [`run_fixed_wells.py`](run_fixed_wells.py) |
| [Adaptive well](adaptive-well.md): locate faults by choosing where to place a second pressure gauge | [`run_adaptive_well.py`](run_adaptive_well.py) |

## Quick start

Requires `uv` and Python 3.13. Both scripts require `--model`. To use `gpt-6.2-sol` via GitHub Copilot's Responses API with low reasoning effort, pass `--model github-copilot-responses:gpt-6.2-sol`. Copy [`.env.example`](.env.example) to `.env` in this directory and set `GITHUB_COPILOT_API_KEY`.

For an OpenAI or OpenAI-compatible model, pass an `openai-responses:` or `openai-chat:` model ID, set `OPENAI_API_KEY`, and set `OPENAI_BASE_URL` if using a custom endpoint. Python callers can pass a model ID or an existing Pydantic AI `Model` to `main(model=...)`.

From the repository root:

```bash
uv sync --project agentic-history-matching --locked
uv --directory agentic-history-matching run --locked --env-file .env python run_fixed_wells.py \
  --model github-copilot-responses:gpt-6.2-sol
uv --directory agentic-history-matching run --locked --env-file .env python run_adaptive_well.py \
  --model github-copilot-responses:gpt-6.2-sol
```

## References

- Murphy, K. (2026). [*Model Discovery Agent: LLM-Assisted Bayesian Experiment Design for Data-Efficient Discovery of Mechanistic World Models*](https://arxiv.org/abs/2608.09696v5). arXiv:2608.09696v5. Reference key: `murphy2026`; source PDF: [`murphy2026_model_discovery_agent.pdf`](https://arxiv.org/pdf/2608.09696v5).
- Emerick, A. A., and Reynolds, A. C. (2013). [Ensemble smoother with multiple data assimilation](https://doi.org/10.1016/j.cageo.2012.03.011). *Computers & Geosciences*, 55, 3–15. The experiments use Equinor's [`iterative-ensemble-smoother`](https://github.com/equinor/iterative_ensemble_smoother) implementation.
- Gneiting, T., and Raftery, A. E. (2007). [Strictly proper scoring rules, prediction, and estimation](https://doi.org/10.1198/016214506000001437). *Journal of the American Statistical Association*, 102(477), 359–378. Equation (21) gives the expectation form of CRPS; the experiments report it as a loss (smaller is better).
- Hersbach, H. (2000). [Decomposition of the continuous ranked probability score for ensemble prediction systems](https://journals.ametsoc.org/view/journals/wefo/15/5/1520-0434_2000_015_0559_dotcrp_2_0_co_2.xml). *Weather and Forecasting*, 15(5), 559–570. Section 4b describes computing CRPS from ordered ensemble members.
- Lie, K.-A. (2019). [Mathematical models for single-phase flow](https://doi.org/10.1017/9781108591416.007). In *An Introduction to Reservoir Simulation Using MATLAB/GNU Octave*, Chapter 4. Cambridge University Press.
- Guyer, J. E., Wheeler, D., and Warren, J. A. (2009). [FiPy: Partial differential equations with Python](https://doi.org/10.1109/MCSE.2009.52). *Computing in Science & Engineering*, 11(3), 6–15.
