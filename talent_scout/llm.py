"""The only place that constructs a chat model.

Swap the provider here. Every other file asks for a structured object or a
tool call and does not know this is Gemini.
"""

from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from talent_scout.config import get_settings


def get_chat_model() -> ChatGoogleGenerativeAI:
    """Gemini free tier. Model id comes from GEMINI_MODEL.

    Docs: ChatGoogleGenerativeAI.with_structured_output uses native JSON schema
    by default (method='json_schema'), which is what we want for Pydantic.
    """
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env. "
            "Get a free key at https://aistudio.google.com"
        )
    # temperature 0 keeps the qualifiers and the skill lists stable across reruns.
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
    )


def structured_invoke(schema: type, prompt: str):
    """One shot, schema in, schema out. Callers retry if this raises."""
    model = get_chat_model().with_structured_output(schema)
    return model.invoke(prompt)


def tool_calling_invoke(messages: list[BaseMessage], tools: list) -> BaseMessage:
    """Bind the same tools the tool node can run, then let the model choose args."""
    model = get_chat_model().bind_tools(tools)
    return model.invoke(messages)
