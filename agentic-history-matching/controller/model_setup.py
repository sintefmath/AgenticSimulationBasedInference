"""Resolve model configuration at the experiment entry points."""

from contextlib import AbstractAsyncContextManager, nullcontext

from pydantic_ai.models import Model, infer_model, parse_model_id
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

from controller.progress import logger


def configured_model(model: str | Model) -> AbstractAsyncContextManager[Model]:
    """Manage models created here and leave injected models in the caller's care."""
    if isinstance(model, Model):
        return nullcontext(model)

    provider, model_name = parse_model_id(model)
    if not model_name.strip():
        raise ValueError("model ID must include a model name")

    logger.info("Configuring model provider for %s", model)
    if provider == "github-copilot-responses":
        return OpenAIResponsesModel(
            model_name,
            provider="github-copilot",
            settings=OpenAIResponsesModelSettings(openai_reasoning_effort="low"),
        )
    return infer_model(model)
