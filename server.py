"""
second-opinion — MCP server that cross-examines your AI with other AIs.

Three providers: OpenAI, xAI (Grok), Anthropic.
Graceful degradation: if a provider is broke/down, the others pick up.

Tools:
  consult      — Ask one model a question
  debate       — Two models argue FOR/AGAINST, a judge picks the winner
  panel        — N models answer independently, then synthesis
  roast        — Brutal dual code review
  gut_check    — Quick YES/NO/MAYBE from 3 models
  brainstorm   — Multi-turn back-and-forth between models until convergence
  maelstrom    — Full 5-agent forced-debate pipeline with contract enforcement
"""

import asyncio
import os
from typing import Optional

from fastmcp import FastMCP
from openai import AsyncOpenAI

mcp = FastMCP(
    "second-opinion",
    description="Cross-examine your AI with other AIs. Debate, panel, roast, brainstorm, maelstrom.",
)

# ── Provider setup ──────────────────────────────────────────────
# All three use OpenAI-compatible APIs. Grok is at api.x.ai.
# Each provider is optional — missing key = provider unavailable.

_providers: dict[str, AsyncOpenAI | None] = {}


def _init_providers():
    """Lazy init so env vars are read at first use, not import time."""
    if _providers:
        return

    openai_key = os.environ.get("OPENAI_API_KEY", "")
    xai_key = os.environ.get("XAI_API_KEY", "")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")

    _providers["openai"] = AsyncOpenAI(api_key=openai_key) if openai_key else None
    _providers["xai"] = (
        AsyncOpenAI(api_key=xai_key, base_url="https://api.x.ai/v1")
        if xai_key
        else None
    )
    # Anthropic through their OpenAI-compatible endpoint
    _providers["anthropic"] = (
        AsyncOpenAI(api_key=anthropic_key, base_url="https://api.anthropic.com/v1/")
        if anthropic_key
        else None
    )

    live = [k for k, v in _providers.items() if v is not None]
    dead = [k for k, v in _providers.items() if v is None]
    if dead:
        print(f"[second-opinion] providers up: {live}, down: {dead} (missing API keys)")


# Model registry: name → (provider, model_id)
MODELS = {
    # OpenAI
    "gpt-5.2": ("openai", "gpt-5.2"),
    "o3": ("openai", "o3"),
    "o4-mini": ("openai", "o4-mini"),
    "gpt-4o": ("openai", "gpt-4o"),
    "gpt-4o-mini": ("openai", "gpt-4o-mini"),
    # xAI / Grok
    "grok-3": ("xai", "grok-3"),
    "grok-3-mini": ("xai", "grok-3-mini"),
    # Anthropic (via OpenAI-compat — may not work for all features)
    "claude-sonnet": ("anthropic", "claude-sonnet-4-6"),
    "claude-haiku": ("anthropic", "claude-haiku-4-5-20251001"),
}

# Preference order for fallback
FALLBACK_ORDER = [
    "gpt-5.2", "grok-3", "gpt-4o", "grok-3-mini", "gpt-4o-mini",
]

# Track which providers are currently failing (circuit breaker)
_provider_failures: dict[str, int] = {"openai": 0, "xai": 0, "anthropic": 0}
FAILURE_THRESHOLD = 3  # after 3 consecutive fails, skip provider


def _get_available_models() -> list[str]:
    """Return models whose providers are online and not circuit-broken."""
    _init_providers()
    available = []
    for name, (provider, _) in MODELS.items():
        if _providers.get(provider) and _provider_failures.get(provider, 0) < FAILURE_THRESHOLD:
            available.append(name)
    return available


def _pick_fallback(exclude: str = "") -> str:
    """Pick the best available model, optionally excluding one."""
    available = _get_available_models()
    for model in FALLBACK_ORDER:
        if model in available and model != exclude:
            return model
    # Everything is down
    raise RuntimeError("All providers are down or out of credits. No models available.")


async def _ask(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> str:
    """Send a query to a model. Falls back to another provider on failure."""
    _init_providers()

    model_entry = MODELS.get(model)
    if not model_entry:
        # Unknown model, try as raw OpenAI model ID
        model_entry = ("openai", model)

    provider, model_id = model_entry
    client = _providers.get(provider)

    if not client or _provider_failures.get(provider, 0) >= FAILURE_THRESHOLD:
        # Provider is down, fall back
        fallback = _pick_fallback(exclude=model)
        return await _ask(fallback, system, user, temperature, max_tokens)

    try:
        # Reasoning models (o3, o4-mini, grok-3-mini in reasoning mode)
        # don't support system messages or temperature
        is_reasoning = model_id in ("o3", "o4-mini")

        if is_reasoning:
            resp = await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": f"{system}\n\n{user}"}],
                max_completion_tokens=max_tokens,
            )
        else:
            resp = await client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )

        # Success — reset failure counter
        _provider_failures[provider] = 0
        return resp.choices[0].message.content or "(empty response)"

    except Exception as e:
        error_str = str(e).lower()

        # Detect billing/quota errors
        is_billing = any(
            word in error_str
            for word in ["quota", "billing", "insufficient", "rate_limit", "429", "402", "payment"]
        )

        if is_billing:
            _provider_failures[provider] = FAILURE_THRESHOLD  # circuit break immediately
            tag = f"[{provider} is out of credits — falling back]"
        else:
            _provider_failures[provider] = _provider_failures.get(provider, 0) + 1
            tag = f"[{provider}/{model_id} error: {e}]"

        # Try fallback
        try:
            fallback = _pick_fallback(exclude=model)
            result = await _ask(fallback, system, user, temperature, max_tokens)
            return f"{tag}\n\n{result}"
        except RuntimeError:
            return f"[ALL PROVIDERS DOWN] Original error from {provider}: {e}"


def _status_line() -> str:
    """Return a one-line status of which providers are up."""
    _init_providers()
    parts = []
    for provider in ["openai", "xai", "anthropic"]:
        client = _providers.get(provider)
        failures = _provider_failures.get(provider, 0)
        if not client:
            parts.append(f"{provider}: no key")
        elif failures >= FAILURE_THRESHOLD:
            parts.append(f"{provider}: DOWN")
        else:
            parts.append(f"{provider}: ok")
    return " | ".join(parts)


# ── Tool 1: consult ─────────────────────────────────────────────

@mcp.tool()
async def consult(
    question: str,
    context: str = "",
    model: str = "gpt-5.2",
    mode: str = "general",
) -> str:
    """Ask a single model for its opinion.

    Args:
        question: What you want answered.
        context: Code, logs, or config to include.
        mode: Shapes the response — general, review, architecture, debug.
        model: Which model (gpt-5.2, o3, gpt-4o, grok-3, grok-3-mini, claude-sonnet).
    """
    system_prompts = {
        "general": "You are a sharp, experienced engineer giving a second opinion. Be direct.",
        "review": "You are a senior code reviewer. Be specific about what's wrong and why. No hand-waving.",
        "architecture": "You are a systems architect. Evaluate tradeoffs, find missing pieces, poke holes.",
        "debug": "You are a debugger. Trace the logic step by step. Find the root cause, not symptoms.",
    }
    system = system_prompts.get(mode, system_prompts["general"])
    user = f"{question}\n\n```\n{context}\n```" if context else question
    response = await _ask(model, system, user)
    return f"**[{model} — {mode}]** ({_status_line()})\n\n{response}"


# ── Tool 2: debate ──────────────────────────────────────────────

@mcp.tool()
async def debate(
    question: str,
    context: str = "",
    model_a: str = "gpt-5.2",
    model_b: str = "grok-3",
    rounds: int = 1,
) -> str:
    """Two models argue a question, then a judge picks the winner.

    Args:
        question: The question or decision to debate.
        context: Code or context both sides can see.
        model_a: First model (argues FOR).
        model_b: Second model (argues AGAINST).
        rounds: Number of back-and-forth rounds (1-3).
    """
    rounds = min(max(rounds, 1), 3)
    user_block = f"{question}\n\n```\n{context}\n```" if context else question
    transcript: list[str] = []

    side_a, side_b = await asyncio.gather(
        _ask(model_a, "You are arguing IN FAVOR of the proposed approach. Be specific and cite the code.", user_block),
        _ask(model_b, "You are arguing AGAINST the proposed approach. Find flaws, risks, and alternatives. Be specific.", user_block),
    )
    same_provider = MODELS.get(model_a, ("?",))[0] == MODELS.get(model_b, ("?",))[0]
    if same_provider:
        transcript.append(f"*Note: both debaters on same provider — only one available*")
    transcript.append(f"**FOR ({model_a}):**\n{side_a}")
    transcript.append(f"**AGAINST ({model_b}):**\n{side_b}")

    for r in range(1, rounds):
        rebuttal_a, rebuttal_b = await asyncio.gather(
            _ask(model_a, "Rebut the opposition's points. Stay on offense.", f"Opposition said:\n{side_b}\n\nOriginal:\n{user_block}"),
            _ask(model_b, "Rebut the proponent's points. Stay on offense.", f"Proponent said:\n{side_a}\n\nOriginal:\n{user_block}"),
        )
        side_a, side_b = rebuttal_a, rebuttal_b
        transcript.append(f"**FOR rebuttal {r} ({model_a}):**\n{side_a}")
        transcript.append(f"**AGAINST rebuttal {r} ({model_b}):**\n{side_b}")

    # Judge — use a third provider if possible
    judge_model = _pick_fallback(exclude=model_a)
    if judge_model == model_b:
        try:
            judge_model = _pick_fallback(exclude=model_b)
        except RuntimeError:
            pass  # two providers is fine

    verdict = await _ask(
        judge_model,
        "You are a neutral judge. Pick a winner. Be specific about why. End with VERDICT: [FOR] or [AGAINST].",
        f"Question: {question}\n\n" + "\n\n".join(transcript),
    )
    transcript.append(f"**JUDGE ({judge_model}):**\n{verdict}")

    return "\n\n---\n\n".join(transcript)


# ── Tool 3: panel ───────────────────────────────────────────────

@mcp.tool()
async def panel(
    question: str,
    context: str = "",
    models: str = "gpt-5.2,grok-3,gpt-4o",
) -> str:
    """Ask multiple models the same question, then synthesize.

    Args:
        question: What you want answered.
        context: Code or context for the panel.
        models: Comma-separated list of models to query.
    """
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    # Filter to available models, fall back if needed
    available = _get_available_models()
    model_list = [m if m in available else _pick_fallback(exclude="") for m in model_list]

    user_block = f"{question}\n\n```\n{context}\n```" if context else question
    system = "You are an expert giving your independent assessment. Be concise and specific."

    responses = await asyncio.gather(
        *[_ask(m, system, user_block) for m in model_list]
    )

    parts: list[str] = []
    for model, response in zip(model_list, responses):
        parts.append(f"**[{model}]:**\n{response}")

    # Synthesize with a different model
    synth_model = _pick_fallback(exclude=model_list[0] if model_list else "")
    all_opinions = "\n\n".join(parts)
    synthesis = await _ask(
        synth_model,
        "Read all expert opinions. Find where they agree, disagree, and what each missed. Bullet points only.",
        f"Question: {question}\n\nOpinions:\n{all_opinions}",
    )
    parts.append(f"**[Synthesis by {synth_model}]:**\n{synthesis}")

    return "\n\n---\n\n".join(parts)


# ── Tool 4: roast ──────────────────────────────────────────────

@mcp.tool()
async def roast(
    code: str,
    language: str = "typescript",
    severity: str = "medium",
) -> str:
    """Send code for a brutal, no-mercy review from two different providers.

    Args:
        code: The code to roast.
        language: Programming language.
        severity: How harsh — mild, medium, brutal.
    """
    severity_prompts = {
        "mild": "Review this code. Be honest but constructive.",
        "medium": "Review this code like a senior who's seen too much. No participation trophies.",
        "brutal": (
            "You are the meanest code reviewer alive. Zero patience for mediocrity. "
            "Tear this apart — but only on things that actually matter. "
            "Attack logic, architecture, and decisions. Not formatting."
        ),
    }
    system = severity_prompts.get(severity, severity_prompts["medium"])
    system += f"\n\nLanguage: {language}"

    # Pick two different providers for diversity
    model_a = _pick_fallback()
    try:
        model_b = _pick_fallback(exclude=model_a)
    except RuntimeError:
        model_b = model_a

    same_model = model_a == model_b
    review_a, review_b = await asyncio.gather(
        _ask(model_a, system, code, temperature=0.8),
        _ask(model_b, system, code, temperature=0.9 if same_model else 0.7),
    )

    note = " *(same model twice — only one provider available)*" if same_model else ""
    return (
        f"**Reviewer 1 ({model_a}):**\n{review_a}\n\n---\n\n"
        f"**Reviewer 2 ({model_b}):**{note}\n{review_b}"
    )


# ── Tool 5: gut_check ──────────────────────────────────────────

@mcp.tool()
async def gut_check(
    question: str,
    context: str = "",
) -> str:
    """Quick YES/NO/MAYBE from 3 models simultaneously.

    Args:
        question: A yes/no question or decision.
        context: Optional context.
    """
    system = (
        "Answer with exactly one line in this format:\n"
        "[YES/NO/MAYBE] — one sentence reason\n"
        "Nothing else."
    )
    user_block = f"{question}\n\n{context}" if context else question

    # Pick 3 models from different providers if possible
    available = _get_available_models()
    models = []
    seen_providers = set()
    for m in FALLBACK_ORDER:
        if m in available and len(models) < 3:
            provider = MODELS[m][0]
            if provider not in seen_providers or len(models) < 3:
                models.append(m)
                seen_providers.add(provider)
    # Pad if we don't have 3
    while len(models) < 3 and available:
        models.append(available[0])

    responses = await asyncio.gather(
        *[_ask(m, system, user_block, temperature=0.3) for m in models]
    )

    lines = []
    for model, response in zip(models, responses):
        first_line = response.strip().split("\n")[0]
        lines.append(f"**{model}:** {first_line}")

    return "\n".join(lines)


# ── Tool 6: brainstorm ─────────────────────────────────────────

@mcp.tool()
async def brainstorm(
    topic: str,
    max_turns: int = 10,
    models: str = "gpt-5.2,grok-3",
) -> str:
    """Multi-turn brainstorm between models. They go back and forth until
    one says BRAINSTORM_COMPLETE or max_turns is reached.

    Args:
        topic: What to brainstorm about.
        max_turns: Maximum back-and-forth turns (2-20).
        models: Comma-separated list of 2-3 models to rotate.
    """
    max_turns = min(max(max_turns, 2), 20)
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if len(model_list) < 2:
        model_list = ["gpt-5.2", "grok-3"]

    # Verify models are available, swap in fallbacks
    available = _get_available_models()
    for i, m in enumerate(model_list):
        if m not in available:
            model_list[i] = _pick_fallback(exclude=model_list[0] if i > 0 else "")

    transcript: list[str] = []
    history: list[dict] = []

    system_base = (
        "You are in a brainstorming session with other AIs about: {topic}\n\n"
        "Rules:\n"
        "- Build on ideas, challenge assumptions, propose new angles\n"
        "- Be concise (2-3 paragraphs max)\n"
        "- Push back when you disagree\n"
        "- When the brainstorm has reached solid conclusions, start your message with BRAINSTORM_COMPLETE and summarize the key insights\n"
    )

    for turn in range(max_turns):
        model = model_list[turn % len(model_list)]
        other_names = [m for m in model_list if m != model]

        system = system_base.format(topic=topic)
        system += f"You are {model}. The other participants: {', '.join(other_names)}."

        # Build context from history
        if not history:
            user_msg = f"Let's brainstorm about: {topic}. What are your initial thoughts?"
        else:
            prior = "\n\n".join(
                f"[{h['model']}]: {h['content']}" for h in history[-6:]  # last 6 to manage tokens
            )
            user_msg = f"Continue the brainstorm. Prior discussion:\n\n{prior}"

        response = await _ask(model, system, user_msg, temperature=0.9)
        history.append({"model": model, "content": response})
        transcript.append(f"**[{model} — turn {turn + 1}]:**\n{response}")

        if "BRAINSTORM_COMPLETE" in response:
            transcript.append(f"\n*{model} concluded the brainstorm after {turn + 1} turns.*")
            break

    if turn + 1 >= max_turns:
        # Force a summary from the last model
        summary = await _ask(
            model_list[0],
            "The brainstorm has hit its turn limit. Summarize the key insights and actionable ideas in bullet points.",
            "\n\n".join(f"[{h['model']}]: {h['content']}" for h in history),
        )
        transcript.append(f"**[{model_list[0]} — forced summary]:**\n{summary}")

    return "\n\n---\n\n".join(transcript)


# ── Tool 7: maelstrom ──────────────────────────────────────────

# Kill phrase lists from quorum_protocol
_DIVERGENCE_KILL = [
    "i agree", "building on", "this highlights",
    "another way to look at this", "in conclusion",
]
_GLOBAL_KILL = [
    "it's worth noting", "it's important to", "let's explore",
    "that said", "having said that", "to be fair",
]


def _check_kills(text: str, extra_kills: list, agent: str) -> list[str]:
    lower = text.lower()
    violations = []
    for phrase in extra_kills + _GLOBAL_KILL:
        if phrase in lower:
            violations.append(f"[{agent}] forbidden phrase: '{phrase}'")
    return violations


@mcp.tool()
async def maelstrom(
    topic: str,
    max_loops: int = 3,
) -> str:
    """Full 5-agent forced-debate pipeline with contract enforcement.

    Agents: Divergence (creative) → Historian (constraints) → Adversarial (attack)
    → Synthesis (collapse) → Termination (circuit breaker). Loops until novelty exhausted.

    Uses all available providers, spreading agents across them for diversity.

    Args:
        topic: The topic to run through the pipeline.
        max_loops: Maximum pipeline loops (1-5).
    """
    max_loops = min(max(max_loops, 1), 5)

    # Assign agents to models — spread across providers
    available = _get_available_models()
    if not available:
        return "[ALL PROVIDERS DOWN] Cannot run maelstrom."

    # Prefer diversity: creative agents on one provider, analytical on another
    def pick(preference: str, exclude: str = "") -> str:
        if preference in available:
            return preference
        return _pick_fallback(exclude=exclude)

    agents = {
        "divergence": pick("grok-3"),        # weird creative energy
        "historian": pick("gpt-5.2"),         # factual constraint
        "adversarial": pick("grok-3-mini", exclude="grok-3"),  # terse attacks
        "synthesis": pick("gpt-5.2"),         # structured collapse
        "termination": pick("gpt-4o-mini"),   # cheap, cold decisions
    }

    all_frames: list[str] = []
    all_violations: list[str] = []
    output_parts: list[str] = []
    output_parts.append(f"**MAELSTROM — {topic}**\nAgents: {agents}\n")

    for loop in range(1, max_loops + 1):
        loop_parts: list[str] = []
        loop_parts.append(f"### Loop {loop}")

        # ── Divergence ──
        prior_constraint = ""
        if all_frames:
            prior_constraint = (
                f"\nYou have already produced these frames: {all_frames}\n"
                "You are FORBIDDEN from reusing or rephrasing them.\n"
                "If you cannot produce genuinely novel frames, output ONLY: DIVERGENCE_EXHAUSTED"
            )

        div_response = await _ask(
            agents["divergence"],
            f"You are the DIVERGENCE AGENT. Force conceptual expansion. No agreement. No summarizing.\n"
            f"Produce 4-7 frames, each with: FRAME_ID, CORE CLAIM, UNCOMFORTABLE IMPLICATION.\n"
            f"At least 3 must be operational (buildable). Kill phrases cause failure: {_DIVERGENCE_KILL}\n"
            f"{prior_constraint}",
            f"Generate divergent frames for: {topic}",
        )
        div_violations = _check_kills(div_response, _DIVERGENCE_KILL, "DIVERGENCE")
        all_violations.extend(div_violations)
        loop_parts.append(f"**Divergence ({agents['divergence']}):**\n{div_response}")

        if "DIVERGENCE_EXHAUSTED" in div_response:
            loop_parts.append("*Divergence exhausted — pipeline terminating.*")
            output_parts.append("\n\n".join(loop_parts))
            break

        # Extract frame IDs loosely
        import re
        frame_ids = re.findall(r'FRAME_ID:\s*(\S+)', div_response, re.IGNORECASE)
        all_frames.extend(frame_ids)

        # ── Historian ──
        hist_response = await _ask(
            agents["historian"],
            "You are the HISTORIAN. Create operational constraints. Cite real systems. No trivia.\n"
            "5-10 constraints, each with: CONSTRAINT_ID, CLAIM, COMPARABLE_SYSTEM, FAILURE_MODE.",
            f"Topic: {topic}\n\nDivergence output:\n{div_response}",
        )
        hist_violations = _check_kills(hist_response, [], "HISTORIAN")
        all_violations.extend(hist_violations)
        loop_parts.append(f"**Historian ({agents['historian']}):**\n{hist_response}")

        # ── Adversarial ──
        adv_response = await _ask(
            agents["adversarial"],
            "You are the ADVERSARIAL AGENT. Attack the legitimacy of the entire inquiry.\n"
            "Not 'the other side' — 'this is the wrong game.' Terse. Surgical contempt.\n"
            "Include: PRIMARY ATTACK, WHY MISFRAMED, STEELMAN, WHY STEELMAN FAILS.",
            f"Topic: {topic}\n\nDivergence:\n{div_response}\n\nConstraints:\n{hist_response}",
        )
        adv_violations = _check_kills(adv_response, [], "ADVERSARIAL")
        all_violations.extend(adv_violations)
        loop_parts.append(f"**Adversarial ({agents['adversarial']}):**\n{adv_response}")

        # ── Synthesis ──
        synth_response = await _ask(
            agents["synthesis"],
            "You are SYNTHESIS. Collapse entropy into decisions. Discard at least 40%.\n"
            "Include: DISCARD_PERCENTAGE, 3-5 SURVIVING CLAIMS, BINARY DECISION (YES/NO), 5 ACTION STEPS.\n"
            "If your stance feels 'balanced,' you failed.",
            f"Topic: {topic}\n\nDivergence:\n{div_response}\n\nConstraints:\n{hist_response}\n\nAttack:\n{adv_response}",
            temperature=0.5,
        )
        synth_violations = _check_kills(synth_response, [], "SYNTHESIS")
        all_violations.extend(synth_violations)
        loop_parts.append(f"**Synthesis ({agents['synthesis']}):**\n{synth_response}")

        # ── Termination ──
        term_response = await _ask(
            agents["termination"],
            f"You are the TERMINATION JUDGE. Loop {loop}/{max_loops}.\n"
            f"Frames so far: {all_frames}\n"
            f"Violations: {len(all_violations)}\n"
            "Output: STOP_DECISION: STOP or CONTINUE. STOP_REASON. NOVEL_FRAMES_REMAINING.",
            f"Synthesis output:\n{synth_response}",
            temperature=0.2,
        )
        loop_parts.append(f"**Termination ({agents['termination']}):**\n{term_response}")

        output_parts.append("\n\n".join(loop_parts))

        if "STOP_DECISION: STOP" in term_response.upper() or "STOP_DECISION:STOP" in term_response.upper():
            break

    # Footer
    if all_violations:
        output_parts.append(f"**Contract violations ({len(all_violations)}):**\n" + "\n".join(f"- {v}" for v in all_violations))

    output_parts.append(f"\n*Providers: {_status_line()}*")

    return "\n\n---\n\n".join(output_parts)


if __name__ == "__main__":
    mcp.run()
