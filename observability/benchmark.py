"""Per-run LLM round metrics to test the decode-vs-prefill latency hypothesis."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from cat_agent.log import logger
from cat_agent.observability.events import EventEnvelope


@dataclass
class LlmRound:
    index: int
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    has_tool_call: bool
    model: Optional[str]
    ttft_ms: Optional[float] = None

    @property
    def ms_per_output_token(self) -> float:
        if self.completion_tokens <= 0:
            return 0.0
        return self.duration_ms / self.completion_tokens

    @property
    def decode_share_estimate(self) -> float:
        """Rough: attribute wall time by token count (not exact TTFT/TPOT split)."""
        total = self.prompt_tokens + self.completion_tokens
        if total <= 0:
            return 0.0
        return self.completion_tokens / total


@dataclass
class ToolRound:
    name: str
    duration_ms: float
    result_chars: int


@dataclass
class RunBenchmark:
    agent: str
    model: Optional[str]
    wall_ms: float = 0.0
    llm_rounds: List[LlmRound] = field(default_factory=list)
    tools: List[ToolRound] = field(default_factory=list)
    _llm_started: Dict[str, float] = field(default_factory=dict, repr=False)
    _llm_ttft: Dict[str, float] = field(default_factory=dict, repr=False)
    _llm_index: int = field(default=0, repr=False)

    def record_llm_start(self, span_id: str) -> None:
        self._llm_started[span_id] = time.monotonic()

    def record_llm_chunk(self, span_id: str) -> None:
        if span_id in self._llm_started and span_id not in self._llm_ttft:
            self._llm_ttft[span_id] = (time.monotonic() - self._llm_started[span_id]) * 1000

    def record_llm_end(self, payload: Dict[str, Any]) -> None:
        self._llm_index += 1
        usage = payload.get("usage") or {}
        span_id = payload.get("_span_id")
        ttft = self._llm_ttft.get(span_id) if span_id else None
        model = payload.get("model")
        if model and not self.model:
            self.model = model
        self.llm_rounds.append(
            LlmRound(
                index=self._llm_index,
                duration_ms=float(payload.get("duration_ms") or 0),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                has_tool_call=bool(payload.get("has_tool_call")),
                model=model,
                ttft_ms=ttft,
            )
        )

    def record_tool_end(self, payload: Dict[str, Any]) -> None:
        self.tools.append(
            ToolRound(
                name=str(payload.get("tool_name") or "?"),
                duration_ms=float(payload.get("duration_ms") or 0),
                result_chars=int(payload.get("result_chars") or 0),
            )
        )


class HypothesisBenchmarkHandler:
    """Collect llm.end / tool.end events for one scout run."""

    def __init__(self, level: str = "INFO") -> None:
        self.level = level.upper()
        self._runs: Dict[str, RunBenchmark] = {}

    def on_event(self, event: EventEnvelope) -> None:
        run_id = event.run_id or ""
        agent = event.agent_name or event.agent_class or "agent"
        payload = dict(event.payload or {})

        if event.event_type == "run.start":
            self._runs[run_id] = RunBenchmark(agent=agent, model=None)
            return

        state = self._runs.get(run_id)
        if state is None:
            return

        # Ignore nested Memory / empty sub-runs; keep Funding Scout (or last active run).
        if event.event_type == "run.end" and not state.llm_rounds:
            self._runs.pop(run_id, None)
            return

        if event.event_type == "llm.start":
            state.record_llm_start(event.span_id)
            return

        if event.event_type == "llm.chunk":
            state.record_llm_chunk(event.span_id)
            return

        if event.event_type == "llm.end":
            payload["_span_id"] = event.span_id
            state.record_llm_end(payload)
            usage = payload.get("usage") or {}
            prompt_tok = usage.get("prompt_tokens")
            compl_tok = usage.get("completion_tokens")
            usage_note = ""
            if prompt_tok is None and compl_tok is None:
                usage_note = " usage=not_reported"
            logger.log(
                self.level,
                "bench.llm #{idx} duration_ms={dur:.0f} ttft_ms={ttft} "
                "prompt={p} completion={c} tools={tools} model={model}{note}",
                idx=len(state.llm_rounds),
                dur=float(payload.get("duration_ms") or 0),
                ttft=(
                    f"{state.llm_rounds[-1].ttft_ms:.0f}"
                    if state.llm_rounds and state.llm_rounds[-1].ttft_ms is not None
                    else "n/a"
                ),
                p=prompt_tok,
                c=compl_tok,
                tools=payload.get("has_tool_call"),
                model=payload.get("model"),
                note=usage_note,
            )
            return

        if event.event_type == "tool.end":
            state.record_tool_end(payload)
            return

        if event.event_type in {"run.end", "run.error"}:
            metrics = payload.get("metrics") or {}
            state.wall_ms = float(payload.get("duration_ms") or state.wall_ms)
            report = format_hypothesis_report(state, metrics)
            logger.log(self.level, "\n{}", report)
            self._runs.pop(run_id, None)


def format_hypothesis_report(state: RunBenchmark, metrics: Optional[Dict[str, Any]] = None) -> str:
    metrics = metrics or {}
    llm_ms = float(metrics.get("llm_ms") or sum(r.duration_ms for r in state.llm_rounds))
    tool_ms = float(metrics.get("tool_ms") or sum(t.duration_ms for t in state.tools))
    wall_ms = state.wall_ms or (llm_ms + tool_ms)

    lines = [
        "=== funding.benchmark (decode vs prefill hypothesis) ===",
        f"agent={state.agent} model={state.model or '?'} wall_ms={wall_ms:.0f}",
        f"llm_ms={llm_ms:.0f} tool_ms={tool_ms:.0f} llm_rounds={len(state.llm_rounds)}",
        "",
        "Round | ms_total | ttft_ms | prompt | completion | ms/out_tok | tools?",
    ]

    total_completion = sum(r.completion_tokens for r in state.llm_rounds)
    total_prompt = sum(r.prompt_tokens for r in state.llm_rounds)
    total_duration = sum(r.duration_ms for r in state.llm_rounds)

    for r in state.llm_rounds:
        ttft = f"{r.ttft_ms:.0f}" if r.ttft_ms is not None else "n/a"
        ms_out = f"{r.ms_per_output_token:.1f}" if r.completion_tokens else "n/a"
        lines.append(
            f"  #{r.index}  {r.duration_ms:6.0f}   {ttft:>7}   "
            f"{r.prompt_tokens:6d}   {r.completion_tokens:10d}   {ms_out:>8}   {r.has_tool_call}"
        )

    lines.append("")
    if total_completion > 0:
        avg_ms_out = total_duration / total_completion
        decode_est_ms = total_completion * avg_ms_out
        lines.append(f"avg_ms_per_output_token (all rounds): {avg_ms_out:.1f}")
        lines.append(
            "naive_decode_estimate: {:.0f}ms (= sum(completion) × avg ms/out_tok)".format(
                decode_est_ms
            )
        )

    if state.llm_rounds:
        final = state.llm_rounds[-1]
        if final.ttft_ms is not None and final.duration_ms > 0:
            decode_after_ttft = max(0.0, final.duration_ms - final.ttft_ms)
            lines.append("")
            lines.append("FINAL ROUND (report, no tools):")
            lines.append(
                f"  duration={final.duration_ms:.0f}ms ttft={final.ttft_ms:.0f}ms "
                f"decode_after_ttft~={decode_after_ttft:.0f}ms "
                f"completion_tokens={final.completion_tokens}"
            )
            if final.duration_ms > 0:
                ttft_pct = final.ttft_ms / final.duration_ms * 100
                decode_pct = decode_after_ttft / final.duration_ms * 100
                lines.append(
                    f"  split: ttft~{ttft_pct:.0f}% decode~{decode_pct:.0f}% "
                    f"(if ttft measured)"
                )
            if final.completion_tokens > 0:
                tpot = decode_after_ttft / final.completion_tokens
                lines.append(f"  tpot~={tpot:.1f}ms/token (after ttft)")

        # Hypothesis verdict
        lines.append("")
        if not final.has_tool_call and final.completion_tokens >= 200:
            if final.ttft_ms is not None:
                decode_ms = max(0.0, final.duration_ms - final.ttft_ms)
                if decode_ms > final.ttft_ms * 2 and decode_ms > 5000:
                    verdict = "DECODE-DOMINATED on final round (long generation after first token)"
                elif final.ttft_ms > decode_ms:
                    verdict = "PREFILL-DOMINATED on final round (TTFT > decode time)"
                else:
                    verdict = "MIXED on final round"
            else:
                # Without TTFT: use completion token share across final round duration
                if final.completion_tokens >= 800 and final.prompt_tokens >= 10000:
                    verdict = (
                        "LIKELY DECODE + large context (high completion on final round); "
                        "re-run with emit_stream_chunks for TTFT"
                    )
                elif final.prompt_tokens > final.completion_tokens * 5:
                    verdict = "LIKELY PREFILL/CONTEXT heavy (prompt >> completion on final round)"
                else:
                    verdict = "INCONCLUSIVE without TTFT — enable sync run or stream chunks"
        else:
            verdict = "Final round not a plain report — check tool rounds separately"
        lines.append(f"VERDICT: {verdict}")

    if state.tools:
        lines.append("")
        lines.append("Tools:")
        for t in state.tools:
            lines.append(
                f"  {t.name}  {t.duration_ms:.0f}ms  {t.result_chars / 1024:.1f}KB"
            )
        search_n = sum(1 for t in state.tools if t.name == "sedia_search")
        get_n = sum(1 for t in state.tools if t.name == "sedia_get_call")
        lines.append(f"quality: sedia_search={search_n} sedia_get_call={get_n}")
        if get_n == 0 and state.llm_rounds and not state.llm_rounds[-1].has_tool_call:
            lines.append(
                "  warning: final report without any get_call — eligibility not grounded"
            )
        if state.llm_rounds and not state.llm_rounds[-1].has_tool_call:
            if state.llm_rounds[-1].prompt_tokens == 0 and state.llm_rounds[-1].completion_tokens == 0:
                lines.append(
                    "  warning: final round usage not reported by provider — "
                    "decode/prefill split unreliable for round 3"
                )

    token_share = (
        total_completion / (total_prompt + total_completion)
        if (total_prompt + total_completion)
        else 0.0
    )
    lines.append("")
    lines.append(
        f"Token mix: prompt={total_prompt} completion={total_completion} "
        f"(completion share {token_share:.0%} of reported usage)"
    )
    return "\n".join(lines)
