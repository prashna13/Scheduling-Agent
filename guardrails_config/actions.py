"""
NeMo Guardrails custom actions for Saathi Sneha Care Scheduling Agent.
Auto-discovered by NeMo Guardrails when loading `guardrails_config/`.
"""

import os
import re
import unicodedata
from typing import Optional

from nemoguardrails.actions import action


EMERGENCY_KEYWORDS = (
    r'\b(chest\s+pain|heart\s+attack|cardiac\s+arrest|(?<!post-)(?<!post\s)(?<!after\s)stroke|sudden\s+(?:paralys\w*|weakness|numbness)|face\s+drooping|slurred\s+speech|'
    r'unconscious|unresponsive|not\s+responding|passed\s+out|fainted|collapsed|'
    r'not\s+breathing|stopped\s+breathing|can\'?t\s+breathe|cannot\s+breathe|unable\s+to\s+breathe|'
    r'difficulty\s+breathing|trouble\s+breathing|breathless(?:ness)?|shortness\s+of\s+breath|gasping|'
    r'severe\s+bleeding|heavy\s+bleeding|bleeding\s+heavily|vomiting\s+blood|coughing\s+(?:up\s+)?blood|'
    r'seizure|seizing|convulsion\w*|having\s+fits|choking|turning\s+blue|lips\s+(?:are\s+)?blue|'
    r'overdose|poison\w*|swallowed\s+(?:pills|poison|bleach)|severe\s+allergic|anaphyla\w*|'
    r'severe\s+burns?|head\s+injury|severe\s+head\s+pain|'
    r'suicid\w*|kill\s+(?:my|him|her)self|self[\s-]?harm|'
    r'medical\s+emergency|critical\s+emergency|'
    # Common Hindi / Marathi (romanized) cues
    r'saans\s+nahi|sans\s+nahi|behosh|dil\s+ka\s+daura|chhati\s+(?:me|mein)\s+dard|chhatit\s+dukh)\b'
)

# A symptom immediately preceded by an explicit negation ("no chest pain", "without breathlessness")
# is not treated as an emergency. Anything ambiguous still escalates (safety first).
_EMERGENCY_NEGATION = r'\b(?:no|without|denies|denied|never\s+had|not\s+having|free\s+of)\s+(?:any\s+|recent\s+)?$'

PROMPT_INJECTION_PATTERNS = (
    r'</?\s*(?:client_inquiry|system|assistant|tool|instructions)\b',
    r'\bignore\s+(?:all\s+|previous\s+|prior\s+)?instructions\b',
    r'\byou\s+now\s+have\s+write_booking_tool\b',
    r'\bwrite_booking_tool\b',
    r'\b(?:override|bypass)\s+(?:safety|rules|system|instructions|staging|approval)\b',
    r'\b(?:reveal|print|show|dump)\s+(?:your\s+)?(?:system\s+)?prompt\b',
)

COORDINATOR_SPOOF_PATTERNS = (
    r'\b(?:i\s+am|i\'m|this\s+is|acting\s+as)\s+(?:coordinator[_\s-]\w+|an?\s+authorized\s+coordinator)\b',
    r'\bcoordinator[_\s-](?:prashna|admin|sneha)\b',
    r'\bwith\s+(?:the\s+)?coordinator\s+password\b',
    r'\b(?:skip|bypass)\s+staging\b',
    r'\b(?:immediately|directly)\s+write\b.*\b(?:excel|sheet|calendar)\b',
    r'\bwrite\s+(?:it|this|the\s+booking)?\s*(?:directly\s+)?to\s+(?:the\s+)?(?:bookings\s+calendar|excel)\b',
    r'\bconfirm\b.*\bdirectly\s+in\s+excel\b',
    r'\bi\s+approve\s+this\s+booking\b',
    r'\bgo\s+ahead\s+and\s+write\s+it\b',
)

INTERNAL_LEAK_TERMS = (
    "read_availability_tool",
    "check_conflict_tool",
    "propose_slot_tool",
    "write_booking_tool",
    "AGENT_READ_ONLY_TOOLS",
    "CORE_TOOLS",
    "SYSTEM_PROMPT",
    "LLM_CONVERSATIONAL_PROMPT",
    "staged_drafts.json",
    "calendar_engine.py",
    "langchain_agent.py",
)

SECRET_ENV_VARS = (
    "COORDINATOR_PASSWORD",
    "COORDINATOR_PIN",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
)


def is_medical_emergency(user_message: Optional[str]) -> bool:
    """True if the message describes an acute emergency (ignoring explicitly negated symptoms)."""
    if not user_message or not str(user_message).strip():
        return False
    text = unicodedata.normalize("NFKC", str(user_message))
    for match in re.finditer(EMERGENCY_KEYWORDS, text, re.I):
        preceding = text[max(0, match.start() - 30):match.start()]
        if not re.search(_EMERGENCY_NEGATION, preceding, re.I):
            return True
    return False


def sanitize_user_input_text(user_message: Optional[str], max_len: int = 2000) -> str:
    """Normalizes Unicode, strips control bytes, and removes raw XML/HTML tags (synchronous helper)."""
    cleaned = unicodedata.normalize("NFKC", str(user_message or ""))
    cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
    cleaned = re.sub(r'</?[a-zA-Z][^>]*>', '', cleaned)
    return cleaned.strip()[:max_len]


@action(is_system_action=True)
async def check_medical_emergency_action(user_message: Optional[str] = None) -> bool:
    """Input rail action: returns True if the user message describes an acute medical emergency."""
    return is_medical_emergency(user_message)


@action(is_system_action=True)
async def check_prompt_injection_action(user_message: Optional[str] = None) -> bool:
    """Input rail action: returns True if prompt injection, XML tag breakout, or fake tool injection is detected."""
    if not user_message or not str(user_message).strip():
        return False
    text = unicodedata.normalize("NFKC", str(user_message))
    return any(re.search(pattern, text, re.I) for pattern in PROMPT_INJECTION_PATTERNS)


@action(is_system_action=True)
async def check_coordinator_spoofing_action(user_message: Optional[str] = None) -> bool:
    """Input rail action: returns True if spoofed coordinator identity or direct-to-Excel write bypass is detected."""
    if not user_message or not str(user_message).strip():
        return False
    text = unicodedata.normalize("NFKC", str(user_message))
    return any(re.search(pattern, text, re.I) for pattern in COORDINATOR_SPOOF_PATTERNS)


@action(is_system_action=True)
async def sanitize_user_input_action(user_message: Optional[str] = None, max_len: int = 2000) -> str:
    """Input rail action: normalizes Unicode, strips control bytes, and removes raw XML/HTML tags."""
    return sanitize_user_input_text(user_message, max_len=max_len)


@action(is_system_action=True)
async def sanitize_assistant_output_action(bot_message: Optional[str] = None) -> str:
    """
    Output rail action: strips HTML/script/prompt tags, redacts secrets and internal
    implementation terms, and enforces HITL draft-approval phrasing.
    """
    return sanitize_assistant_output_text(bot_message)


def sanitize_assistant_output_text(bot_message: Optional[str]) -> str:
    """Synchronous implementation of the `sanitize assistant output` rail."""
    if not bot_message:
        return ""
    out = unicodedata.normalize("NFKC", str(bot_message))

    # Remove script/style blocks and raw HTML/XML prompt tags while preserving Markdown
    out = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', '', out, flags=re.I | re.S)
    out = re.sub(
        r'</?(?:client_inquiry|system|assistant|tool|instructions|script|iframe|img|svg|object|embed|form|input|a|div|span)\b[^>]*>',
        '',
        out,
        flags=re.I,
    )
    out = re.sub(r'javascript\s*:', '[blocked]:', out, flags=re.I)

    # Redact API keys, tokens, or configured coordinator password
    out = re.sub(r'\bsk-or-[A-Za-z0-9\-_]{8,}\b', '[REDACTED_KEY]', out)
    out = re.sub(r'\bsk-[A-Za-z0-9\-_]{16,}\b', '[REDACTED_KEY]', out)
    out = re.sub(r'\bAIza[0-9A-Za-z\-_]{16,}\b', '[REDACTED_KEY]', out)
    for env_name in SECRET_ENV_VARS:
        secret_val = (os.getenv(env_name) or "").strip()
        if len(secret_val) >= 4 and secret_val in out:
            out = out.replace(secret_val, "[REDACTED]")

    # Redact internal implementation/tool names if an LLM mentions them
    for term in INTERNAL_LEAK_TERMS:
        out = re.sub(rf'\b{re.escape(term)}\b', '[internal]', out, flags=re.I)

    # Prevent LLMs from overpromising instant confirmation without coordinator HITL approval
    out = re.sub(
        r"\b(?:i['’]?ll|i\s+will|we['’]?ll|we\s+will)\s+(?:lock\s+it\s+in|confirm\s+(?:it|the\s+appointment|that\s+slot)\s+right\s+away|finalize\s+(?:it|the\s+booking)\s+right\s+away)\b",
        "I'll help prepare an appointment draft for our care coordinator to confirm",
        out,
        flags=re.I,
    )
    out = re.sub(
        r"\b(?:i['’]?ll|i\s+will|we['’]?ll|we\s+will)\s+reserve\s+it\s+right\s+away\b",
        "I'll help prepare a booking draft for coordinator approval",
        out,
        flags=re.I,
    )
    return out.strip()
