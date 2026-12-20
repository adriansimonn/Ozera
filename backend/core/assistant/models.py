"""
The assistant's models and limits (ASSISTANT_PLAN.md).

Each chat runs on one model, picked by the user: Sonnet 5.5 by default, Opus 5.5 or Haiku 5.5.
All three run adaptive thinking (Opus 5.5's can't be turned off). Sonnet 5.5, the default, runs at
effort medium: on the assistant benchmark (2026-11-27) it passed 52 of 97 chats at
medium against 45 and 46 at low and 55 at high, at low's cost (high cost about 17% more). Opus
5.5 and Haiku 5.5 stay at low, which keeps replies quick and cheap; neither was measured. Refusals fall back server-side on Opus and Sonnet
(`fallbacks: "default"`, which picks the target by refusal category); Haiku 5.5 has no
fallback. A refused attempt and its fallback are both billed, so a call's hold covers the call
on its own model and again on the dearest model it can fall back to.

Prices are in services/credit_service.py (CLAUDE_PRICES).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AssistantModel:
    id: str
    name: str
    # output_config.effort, set explicitly (Opus 5.5 and Haiku 5.5 default to medium)
    effort: str
    # The request's `fallbacks` ("default"), or None where the model has no server-side fallback
    fallbacks: Optional[str]
    # Models a refused call may continue on (what "default" can route to); the hold assumes the dearest
    fallback_models: tuple[str, ...]
    # Whether the day's free messages run on it
    free: bool = False


SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"

# In the model picker's order
MODELS = {
    SONNET: AssistantModel(SONNET, "Claude Sonnet 5.5", "medium", "default", ("claude-sonnet-5",)),
    OPUS: AssistantModel(OPUS, "Claude Opus 5.5", "low", "default", ("claude-opus-5", "claude-opus-4-8")),
    HAIKU: AssistantModel(HAIKU, "Claude Haiku 5.5", "low", None, (), free=True),
}

# Decided 2026-11-12: new chats start on Sonnet 5.5 (on Haiku 5.5 when the balance can't cover
# Sonnet's hold and the user has free messages left)
DEFAULT_MODEL = SONNET
FREE_MODEL = HAIKU

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Output tokens per call, thinking included
MAX_TOKENS = 4096
# Limits: API calls per turn (one user message and everything before the reply), a tool
# result's size, a chat's prompt (it also keeps Haiku 5.5 under its 100k long-prompt rate), and
# a page snapshot's size
MAX_CALLS_PER_TURN = 8
MAX_RESULT_TOKENS = 6000
CHAT_TOKEN_CAP = 100_000
SNAPSHOT_TOKENS = 1500
# Text runs about 3 bytes per token or more (JSON, English), so results and snapshots are cut
# at this many bytes per token. Billing bounds never assume this: they count a token per byte.
CUT_BYTES_PER_TOKEN = 3

# Free messages: the day's first ones on FREE_MODEL (UTC), paid by Ozera. A message is a turn.
FREE_MESSAGES_PER_DAY = 10

# Long chats (core/assistant/context.py): once a call's prompt would pass CLEAR_TRIGGER_TOKENS,
# the oldest tool results are cleared server-side until it's about CLEAR_TARGET_TOKENS. The
# current turn's results and the KEEP_TOOL_RESULTS newest are never cleared. The trigger
# leaves room under CHAT_TOKEN_CAP for a call's worth of new results. Both count the static
# prefix (about 49,000 tokens, see below), so the target leaves a chat about 16,000 of its own.
CONTEXT_BETA = "context-management-2025-06-27"
CLEAR_TRIGGER_TOKENS = 85_000
CLEAR_TARGET_TOKENS = 65_000
KEEP_TOOL_RESULTS = 4

# A chat's mode: manual (every tool call waits for the user's approval) or auto (tool calls run
# without asking). New chats start in manual.
MODES = ("manual", "auto")
DEFAULT_MODE = "manual"
# A chat's hard budget (none by default): what it may cost in all, its replies and runs. Near it, a
# call's max_tokens shrinks so the call can't pass it; below MIN_CALL_TOKENS the turn stops.
MAX_BUDGET_USD = 1000.0
MIN_CALL_TOKENS = 1024

# An input bound is the previous call's reported prompt plus what was appended since, at least
# a token per UTF-8 byte (a token is at least one byte), plus this many tokens per message and
# per content block (role markers, tool-call framing)
BLOCK_MARGIN_TOKENS = 32

# Rate limits and overloads (shared with autointerp's single-feature calls): wait for
# retry-after (at most RETRY_WAIT_SECONDS) and try again, this many times
RATE_LIMIT_RETRIES = 3
RETRY_WAIT_SECONDS = 30
# A call whose connection is lost before its first event is made again this many times, after this wait
CONNECTION_RETRIES = 1
CONNECTION_RETRY_SECONDS = 1
# Seconds a call may take before it's given up on
CALL_TIMEOUT_SECONDS = 300
# A running turn writes its chat's heartbeat this often; a chat marked running whose heartbeat
# is older than TURN_DEAD_SECONDS (or was never written) has a turn that died with its process
TURN_HEARTBEAT_SECONDS = 20
TURN_DEAD_SECONDS = 120
# How often a running turn looks for a Stop that reached another replica
TURN_STOP_POLL_SECONDS = 5

# The static prefix (the system prompt and the 48 tools), counted 2026-12-19 with the
# token-counting endpoint: 49,426 with a one-word message on Sonnet 5.5, Haiku 5.5 and Opus 5.5,
# which is 49,350 for the prefix (on 2026-12-17 the same count gave 49,060 where a real Sonnet
# 5.5 call's usage reported 48,984 written for it, cache_creation's ephemeral_1h_input_tokens:
# 76 fewer). By the same count the prompt recorded as 44,018 tokens on 2026-11-27 is 47,250, so
# that figure was low. PREFIX_CHARS is the prompt's size when it was measured (the system
# prompt's characters plus the tools' as compact JSON): tests/test_assistant_guide.py fails once
# it has moved by more than PREFIX_DRIFT, which is when to measure again (a call's usage reports
# it, and the token-counting endpoint is free).
PREFIX_TOKENS = 49_350
PREFIX_CHARS = 138_570
PREFIX_DRIFT = 0.03

# Per-turn estimates for the model picker and the note on what a message costs: a turn takes
# two or three calls, each reading the prefix from the cache. The shape is the one measured
# 2026-11-27 on the assistant benchmark's chats (Sonnet 5.5: two calls' worth of the prefix
# read, 3,000 tokens written for the message with its page state and tool results, 600
# generated), scaled to the prefix as it is now, not measured again on chats. Turns later in a
# chat read more, and cost more. Priced call by call ("calls"): together a turn's calls pass
# Haiku 5.5's long-prompt line, singly none does.
TYPICAL_TURN_TOKENS = {"written": 3000, "read": 98_700, "output": 600, "calls": 2}
# A first call's input bound: the static prefix (with a margin of about 2,000) and a short
# message with its page state
TYPICAL_FIRST_PROMPT_TOKENS = 51_400


def model(model_id: str) -> AssistantModel:
    if model_id not in MODELS:
        raise ValueError(f"Unknown assistant model: {model_id}")
    return MODELS[model_id]
