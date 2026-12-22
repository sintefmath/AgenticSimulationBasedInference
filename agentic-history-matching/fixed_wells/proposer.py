"""Give the fixed-well experiment its single-band proposals and instructions."""

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.models import Model

from controller.agent_search import ProposerDependencies, Reason, check_action, run_proposer
from fixed_wells.hypotheses import BandProposal
from fixed_wells.search import FrozenSelection, ProposalRejected, SearchController

SYSTEM_PROMPT = """You propose geological hypotheses for a pressure-diffusion inverse problem.
Permeability measures how easily fluid flows; the initial hypothesis is homogeneous, with the same permeability in every cell.
It may be adequate, inadequate, or uncertain.
"Public evidence" means information released to you, not information published online.
You receive conditioning observations with sample times, well locations, and known well controls.
Pressure gauges are colocated with wells; observations follow the listed well order. Positive rates inject fluid; negative rates produce it.
Conditioning observations fit parameters; validation observations only score forecasts.
You receive validation scores, not their raw readings. Protected final observations and generating truth stay hidden.
A signed residual is (mean simulated pressure - measured pressure) / measurement-noise standard deviation.
Positive residuals indicate overprediction; negative residuals indicate underprediction. Pressure changes use bar; permeability summaries use mD.
Use observations, known controls, and signed residuals to explain mismatches before proposing a revision.
The controller evaluates the homogeneous baseline before you are called. Each new proposal describes one low-permeability band.
Propose orientation, center_fraction, and width_fraction. Vertical bands span all y; horizontal bands span all x.
Center and width are domain fractions along x for vertical bands or y for horizontal bands. Follow width bounds and geometry_rule.
Geometry stays fixed during conditioning. The controller samples an ensemble from fixed priors and runs equal-inflation
ES-MDA updates (Ensemble Smoother with Multiple Data Assimilation), fitting background permeability and contrast (band/background ratio).
Do not change solver, priors, likelihood, observation error, conditioning cutoffs, or scoring.
Validation ranks predictive ensembles by CRPS (continuous ranked probability score); lower is better.
The adequacy gate requires both conditioning and validation RMSE <= 2 declared observation standard deviations.
Adequacy is not proof of geological truth; retain uncertainty when evidence is insufficient.
You have no filesystem, shell, Python, protected observations, truth labels, or truth-generation code.
Request exactly one action per turn: evaluate_hypothesis or finish_search. Explain the evidence for it.
Avoid equivalent repeats with the same orientation and covered cells. Use remaining budgets and adequacy diagnostics to decide when to stop.
If no supported hypothesis is adequate, finish as inadequate or uncertain rather than declaring the least-bad model true."""  # noqa: E501


async def run_agent_search(search: SearchController, model: Model) -> tuple[FrozenSelection, str]:
    """Evaluate the homogeneous baseline and run the fixed-well search."""
    search.evaluate({"kind": "homogeneous"}, "Predeclared initial homogeneous hypothesis")
    transcript = await run_proposer(
        search,
        model,
        instructions=SYSTEM_PROMPT,
        evidence={
            "evidence": search.public_evidence(),
            "evaluations": search.snapshot()["evaluations"],
        },
        evaluate_hypothesis=evaluate_hypothesis,
    )
    return search.selection, transcript


# Intentionally async to avoid Pydantic AI's worker-thread dispatch.
async def evaluate_hypothesis(
    ctx: RunContext[ProposerDependencies], hypothesis: BandProposal, reason: Reason
) -> dict[str, object]:
    """Validate and evaluate one hypothesis inline before the next model request."""
    check_action(ctx)
    try:
        return ctx.deps.search.evaluate(hypothesis, reason)
    except ProposalRejected as error:
        raise ModelRetry(str(error)) from None
