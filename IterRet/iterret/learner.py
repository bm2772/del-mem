
from __future__ import annotations

import json
from typing import Optional

from .experience_bank import ExperienceEntry, Module, planning_condition, reflection_condition
from .json_utils import parse_json_object
from .llm_client import LLMClient
from .state import SearchStep

_DISTILL_SYSTEM_PROMPT = """experience_distillation
You are an AI TRACE Strategist/Auditor (R2-Mem style).
Derive a GENERALIZABLE, ACTIONABLE experience from this judged trajectory step.
The output experience must follow the form:
IF <abstract situation> THEN <strategy>.
The strategy MUST be stated in terms of the retrieval actions this system
actually has, named exactly as below, and say which to prefer or avoid:
{actions}
Good: "IF a when-question about an activity THEN select cue_to_tag and
tag_to_content together and prefer tags that contain dates".
Bad (rejected): "IF gaps remain THEN be specific and target the gaps".
Do not copy concrete surface facts (names, dates, places) from the trace;
treat the diagnosed evaluation reason as authoritative supervision.
Reply as JSON: {{"thinking": str, "summary": str, "situation": str, "experience": str}}.
"""

# Action vocabulary per module (names as nodes.py's prompts use them). An
# experience must name at least one of these, or it is discarded: advice that
# names no action cannot change what the retriever does.
_MODULE_ACTIONS = {
    "Planning": (
        "cue_to_tag (activate tags reachable from the active cues)",
        "tag_to_content (fetch the content behind active tags)",
        "content_to_cue_tag (expand from retrieved content to its cues/tags)",
        "exclude_tags (drop tags of a given kind from the active set)",
    ),
    "Reflection": (
        "kept_content_ids (which new content to keep as evidence, or ALL)",
        "new_gaps (what information is still missing)",
        "next_query (how to rewrite the query for the next round)",
        "stop (declare the evidence sufficient: no new gaps)",
    ),
}
_ACTION_KEYWORDS = {
    "Planning": ("cue_to_tag", "tag_to_content", "content_to_cue_tag", "exclude_tags", "exclude tag"),
    "Reflection": ("kept_content_ids", "keep", "prune", "new_gaps", "next_query", "stop", "sufficient"),
}


def is_actionable(experience: str, module: Module) -> bool:
    """IF ... THEN ... form and names at least one action of its module."""
    text = experience.strip()
    low = text.lower()
    if not low.startswith("if ") or " then " not in low:
        return False
    return any(k in low for k in _ACTION_KEYWORDS[module])


def distill_experience(
    step: SearchStep,
    reason: str,
    advice: str,
    quality: str,
    module: Module,
    llm: LLMClient,
    *,
    original_query: str,
    accumulated_evidence: list,
) -> Optional[ExperienceEntry]:
    """Returns None when the reply cannot be parsed or the experience names no
    action of its module (such entries used to be stored as the placeholder
    'IF <situation> THEN proceed cautiously' -- ~20% of the old bank)."""
    user_prompt = json.dumps({
        "module": module,
        "quality": quality,
        "query_used": step["query_used"],
        "action_taken": step["action_taken"],
        "found_summary": step["found_summary"],
        "decision": step["decision"],
        "diagnosed_reason": reason,
        "advice": advice,
    })
    system = _DISTILL_SYSTEM_PROMPT.format(actions="\n".join("- " + a for a in _MODULE_ACTIONS[module]))
    try:
        parsed = parse_json_object(llm.chat(system, user_prompt))
    except Exception:  # noqa: BLE001 -- unparseable reply: drop, never store a placeholder
        return None
    situation = str(parsed.get("situation") or "").strip()
    experience = str(parsed.get("experience") or "").strip()
    if not situation or not experience or not is_actionable(experience, module):
        return None

    condition = (
        planning_condition(step["query_used"])
        if module == "Planning"
        else reflection_condition(original_query, accumulated_evidence)
    )
    return ExperienceEntry(
        condition=condition,
        situation=situation,
        experience=experience,
        module=module,
        embedding=None,  # filled in by ExperienceBank.add_experience
    )
