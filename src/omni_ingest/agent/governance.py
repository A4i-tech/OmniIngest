"""Agents for pipeline validation, audit logging, and lineage metadata."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.model import ResolvedResource, Step, StepResult, StepStatus
from .page import ReviewFlag


class IngestionLoggerAgent(BaseModel, Step):
    """
    Records operational metadata for ingestion pipeline execution.

    This agent logs audit information—including execution timestamps
    and item counts—to the metadata store, providing a record for
    monitoring and auditing purposes.
    """

    async def run(self, ctx: IngestionContext) -> StepResult:
        if not ctx.store or not ctx.run_id:
            return StepResult(status=StepStatus.SKIPPED, error="No store/run context")

        audit_entry = {
            "event": "pipeline_checkpoint",
            "timestamp": str(datetime.now(UTC)),
            "items_in_context": len(ctx.items) if ctx.items else 0,
        }
        return StepResult(status=StepStatus.SUCCESS, metadata=audit_entry)


class DataLineageAgent(BaseModel, Step):
    """
    Maintains data provenance and lineage information for KnowledgeItems.

    This agent attaches metadata documenting the origin and transformation
    history of each KnowledgeItem, ensuring traceability from the source
    data to the finalized index.
    """

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        lineage = {
            "run_id": str(ctx.run_id),
            "tenant_id": str(ctx.tenant_id),
            "source_uri": ctx.resource.uri,
            "items_count": len(ctx.items) if ctx.items else 0,
            "timestamp": str(datetime.now(UTC)),
        }
        return StepResult(status=StepStatus.SUCCESS, metadata=lineage)


class AggregateReviewFeedbackAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        merged = 0
        for item in ctx.items:
            merged += any(flag["code"] == "ocr_failed" for flag in item.metadata.get("page_flags") or [])
            blocks = (item.metadata.get("remediation") or {}).get("blocks") or []
            for owner, holder in [(f"page {item.metadata.get('page')} block {block.get('id')}", block) for block in blocks] + [(f"item {item.id}", item.metadata.get("accessibility"))]:
                if not isinstance(holder, dict) or "flags" not in holder:
                    continue
                try:
                    flags = TypeAdapter(list[ReviewFlag]).validate_python(holder["flags"])
                except ValidationError as e:
                    raise ValueError(f"{owner}: invalid review flag: {e}") from e
                holder["review_needed"] = bool(flags)
                holder["review_reason"] = "; ".join(dict.fromkeys(flag.reason for flag in flags))
                merged += bool(flags)
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"flagged": merged})
