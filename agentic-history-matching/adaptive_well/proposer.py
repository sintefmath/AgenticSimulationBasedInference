"""Give the adaptive experiment its fault proposals and round-specific instructions."""

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.models import Model

from adaptive_well.hypotheses import FaultPairProposal, FaultProposal
from adaptive_well.search import FrozenSelection, ProposalRejected, SearchController
from controller.agent_search import ProposerDependencies, Reason, check_action, run_proposer

SYSTEM_PROMPT = """You locate possible faults from pressure measurements in a reservoir.
Permeability measures how easily fluid flows. All hypotheses use the same prior for background permeability, the value each cell would have without a fault.
"Public evidence" means information released to you, not information published online.
You receive conditioning observations with sample times, well locations, and known well controls.
Pressure gauges are colocated with wells; observations follow the listed well order. Positive rates inject fluid; negative rates produce it.
When validation observations are available, you receive their aggregate scores, not their raw readings. Protected final observations and generating truth stay hidden.
A signed residual is (mean simulated pressure - measured pressure) / measurement-noise standard deviation.
Positive residuals indicate overprediction; negative residuals indicate underprediction. Pressure changes use bar.
Use observations, known controls, and signed residuals to explain mismatches before proposing a revision.
The controller evaluates the no-fault baseline before you are called. You can propose a single fault with kind "fault", or one vertical and one horizontal fault with kind "fault_pair". Use the evidence to decide how many faults are needed.
Vertical faults span all y; horizontal faults span all x. Each width is fixed at two cells. Each center is a domain fraction along x for a vertical fault or y for a horizontal fault and snaps to the nearest grid line. Follow fault_center_bounds and geometry_rule.
The controller holds fault placements fixed and uses ES-MDA (Ensemble Smoother with Multiple Data Assimilation) to jointly fit one background log-permeability per cell and one permeability multiplier per fault using conditioning observations. The no-fault baseline fits only background permeability. The lower fault multiplier applies at a crossing.
Do not change solver, priors, likelihood, observation error, conditioning cutoffs, or scoring.
When validation scores are available, rank by validation CRPS (continuous ranked probability score); otherwise rank by conditioning RMSE. Lower is better.
The adequacy gate requires conditioning RMSE and, when available, validation RMSE <= 2 declared observation standard deviations.
Adequacy is not proof of geological truth; retain uncertainty when evidence is insufficient.
You have no filesystem, shell, Python, protected observations, truth labels, or truth-generation code.
Request exactly one action per turn: evaluate_hypothesis or finish_search. Explain the evidence for it.
Avoid equivalent repeats with the same fault orientations and snapped centers. Use remaining budgets and adequacy diagnostics to decide when to stop.
If no supported hypothesis is adequate, finish as inadequate or uncertain rather than declaring the least-bad model true."""  # noqa: E501


async def run_agent_search(
    search: SearchController,
    model: Model,
    *,
    follow_up: dict[str, object] | None = None,
) -> tuple[FrozenSelection, str]:
    """Evaluate the no-fault baseline and run one round of fault search."""
    search.evaluate(
        {"kind": "no_fault"}, "Predeclared no-fault baseline fits background permeability"
    )
    instructions = SYSTEM_PROMPT
    evidence = {
        "evidence": search.public_evidence(),
        "evaluations": search.snapshot()["evaluations"],
    }
    if not search.validation.size:
        instructions += (
            "\nThis is the west-only round, before the monitor decision. Only conditioning "
            "readings are available. Evaluate plausible layouts and explain any ambiguity. "
            "Finishing this round records a provisional model for comparison after acquisition."
        )
    if follow_up is not None:
        evidence["adaptive_follow_up"] = follow_up
        instructions += (
            "\nThis is the second round. The controller chose a passive monitor using only "
            "the earlier west-well conditioning observations. Missing pressure entries mean "
            "the gauge had not been installed. Use the new two-well readings to test or revise "
            "the earlier interpretations. The suggested layouts are based on a numerical "
            "approximation using both the earlier and the new conditioning readings. Test "
            "promising layouts with evaluate_hypothesis before drawing conclusions."
        )
    transcript = await run_proposer(
        search,
        model,
        instructions=instructions,
        evidence=evidence,
        evaluate_hypothesis=evaluate_hypothesis,
    )
    return search.selection, transcript


# Intentionally async to avoid Pydantic AI's worker-thread dispatch.
async def evaluate_hypothesis(
    ctx: RunContext[ProposerDependencies],
    hypothesis: FaultProposal | FaultPairProposal,
    reason: Reason,
) -> dict[str, object]:
    """Validate and evaluate one hypothesis inline before the next model request."""
    check_action(ctx)
    try:
        return ctx.deps.search.evaluate(hypothesis, reason)
    except ProposalRejected as error:
        raise ModelRetry(str(error)) from None
