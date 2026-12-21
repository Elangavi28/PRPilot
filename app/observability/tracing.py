"""Configurable node-level tracing (Langfuse when enabled, local latency logging always)."""

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class NodeTraceSpan:
    """Holds latency and token usage recorded for a single agent node."""

    node_name: str
    run_id: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def record_tokens(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


def _emit_to_langfuse(span: NodeTraceSpan) -> None:
    """Send span metrics to Langfuse if installed and keys are configured."""
    settings = get_settings()
    if not (
        settings.tracing_enabled
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    ):
        return
    try:
        from langfuse import Langfuse  # type: ignore[import-not-found]

        lf = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url or settings.langfuse_host,
        )
        if hasattr(lf, "start_observation"):
            obs = lf.start_observation(
                name=span.node_name,
                as_type="generation",
                usage_details={"input": span.input_tokens, "output": span.output_tokens},
                metadata={"run_id": span.run_id, "latency_ms": round(span.latency_ms, 2)},
            )
            obs.end()
        elif hasattr(lf, "trace"):
            trace = lf.trace(name="prpilot-run", id=f"run-{span.run_id}" if span.run_id else None)
            trace.generation(
                name=span.node_name,
                usage={"input": span.input_tokens, "output": span.output_tokens},
                metadata={"latency_ms": round(span.latency_ms, 2)},
            )
        lf.flush()
    except Exception as exc:
        logger.debug("Langfuse tracing skipped: %s", exc)


@contextmanager
def trace_node(node_name: str, run_id: int | None = None) -> Generator[NodeTraceSpan, None, None]:
    """Measure node latency and optionally emit token/latency telemetry to Langfuse."""
    span = NodeTraceSpan(node_name=node_name, run_id=run_id)
    start = time.perf_counter()
    try:
        yield span
    finally:
        span.latency_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "Node '%s' finished in %.1fms (in_tokens=%d, out_tokens=%d)",
            span.node_name,
            span.latency_ms,
            span.input_tokens,
            span.output_tokens,
        )
        _emit_to_langfuse(span)
