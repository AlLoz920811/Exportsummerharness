from strands.models import CacheConfig
from strands.models.bedrock import BedrockModel


def load_model(*, prompt_caching: bool = True) -> BedrockModel:
    """Get Bedrock model client using IAM credentials."""
    return BedrockModel(
        # Cache the system prompt and tool definitions automatically.
        cache_config=CacheConfig(strategy="auto", system_prompt_ttl=True, tools_ttl=True) if prompt_caching else None,
        model_id="global.amazon.ergo-1.0",
    )


def load_aux_model() -> BedrockModel:
    """The model for the agent's side calls, such as conversation summaries: this model, uncached.

    A summary request shares no prefix with later requests, so caching it would only bill its input
    as a cache write that is never read.
    """
    return load_model(prompt_caching=False)
