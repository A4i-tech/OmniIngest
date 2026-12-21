from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, overload

from pydantic import BaseModel, SecretStr
from pydantic_ai.embeddings import EmbeddingModel, infer_embedding_model
from pydantic_ai.models import Model, infer_model
from pydantic_ai.providers import infer_provider_class

from .config import settings

T = TypeVar("T")

if TYPE_CHECKING:
    from .pipeline import IngestionContext


@dataclass(frozen=True, repr=False)
class ModelChoice:
    model: str | None = None
    engine: str | None = None
    api_key: SecretStr | None = None
    base_url: str | None = None

    def __repr__(self) -> str:
        return f"ModelChoice(model={self.model!r}, engine={self.engine!r}, base_url={self.base_url!r})"

    def key(self) -> str | None:
        return self.api_key.get_secret_value() if self.api_key else None


@dataclass(frozen=True, repr=False)
class EngineChoice(ModelChoice):
    engine: str = ""


class CredentialResolver(Protocol):
    def __call__(self, task: str, ctx: IngestionContext[Any]) -> ModelChoice | None: ...


def _build(infer: Callable[..., T], choice: ModelChoice, default: str) -> T | str:
    model = choice.model or default
    name = f"{choice.engine}:{model}" if choice.engine and ":" not in model else model
    if choice.api_key is None and choice.base_url is None:
        return name
    kwargs = {k: v for k, v in (("api_key", choice.key()), ("base_url", choice.base_url)) if v is not None}
    return infer(name, provider_factory=lambda provider: infer_provider_class(provider)(**kwargs))


def chat_model(choice: ModelChoice, default: str) -> Model | str:
    return _build(infer_model, choice, default)


def embedding_model(choice: ModelChoice, default: str) -> EmbeddingModel | str:
    return _build(infer_embedding_model, choice, default)


def reject_unsupported(engine: str, **fields: str | None) -> None:
    if given := [name for name, value in fields.items() if value is not None]:
        raise ValueError(f"The {engine} engine does not support {' or '.join(given)}. Remove it from the credential resolver result or the step config.")


@overload
def resolve(ctx: IngestionContext[Any], task: str | None, *, model: str | None = None, engine: str) -> EngineChoice: ...
@overload
def resolve(ctx: IngestionContext[Any], task: str | None, *, model: str | None = None, engine: None = None) -> ModelChoice: ...
def resolve(ctx: IngestionContext[Any], task: str | None, *, model: str | None = None, engine: str | None = None) -> ModelChoice:
    from .pipeline import _CURRENT_STEP

    if ctx.resolver is None:
        return ModelChoice(model=model, engine=engine)
    if task is None:
        current = _CURRENT_STEP.get()
        assert current is not None
        task = current[0]
    choice = ctx.resolver(task, ctx)
    if choice is None:
        return ModelChoice(model=model, engine=engine)
    if choice.base_url is not None and choice.api_key is None:
        raise ValueError(f"The credential resolver returned a base URL without an API key for task '{task}'. A base URL needs an API key. Return both, or remove the base URL.")
    if choice.api_key is not None:
        secret = choice.api_key.get_secret_value()
        if not secret:
            raise ValueError(f"The credential resolver returned an empty API key for task '{task}'. Return a non-empty key, or return None to use the YAML and Settings values.")
        ctx.secrets.add(secret)
    return ModelChoice(model=choice.model or model, engine=choice.engine or engine, api_key=choice.api_key, base_url=choice.base_url)


def _secret_values(model: BaseModel) -> set[str]:
    found = set()
    for value in vars(model).values():
        if isinstance(value, SecretStr):
            found.add(value.get_secret_value())
        elif isinstance(value, BaseModel):
            found |= _secret_values(value)
    return found


def redact(ctx: IngestionContext[Any], text: str) -> str:
    keys = ctx.secrets | _secret_values(settings)
    for secret in sorted(filter(None, keys), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text
