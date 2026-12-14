
from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from typing import Optional

# Defaults match `vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 ...`.
# The "model" field in chat-completions requests MUST equal the name vLLM
# reports at /v1/models (the full HF repo id, unless --served-model-name
# was passed), so these are overridable via CLI flags or env vars rather
# than hardcoded -- see resolve_llm_base_url / resolve_llm_model below.
DEFAULT_LLM_BASE_URL = "http://localhost:8000/v1"
DEFAULT_LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ENV_LLM_BASE_URL = "ITERRET_LLM_BASE_URL"
ENV_LLM_MODEL = "ITERRET_LLM_MODEL"


def resolve_llm_base_url(cli_value: Optional[str] = None) -> str:
    return cli_value or os.environ.get(ENV_LLM_BASE_URL) or DEFAULT_LLM_BASE_URL


def resolve_llm_model(cli_value: Optional[str] = None) -> str:
    return cli_value or os.environ.get(ENV_LLM_MODEL) or DEFAULT_LLM_MODEL


class LLMClient(ABC):
    @abstractmethod
    def chat(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0,
             max_tokens: Optional[int] = None, json_schema: Optional[dict] = None) -> str:
        """Return the raw text content of the model's reply.

        ``json_schema``, if given, asks the server to constrain the reply to
        that JSON schema (vLLM guided decoding). Clients that cannot enforce
        it ignore it; callers must still validate the reply.

        ``max_tokens`` overrides the client's own default for this one call.
        It exists because the callers have genuinely different output-size
        needs -- a situation abstraction is one short sentence, while a
        routing reply has to carry up to 25 content ids plus three more
        fields -- and a single shared cap sized for the former silently
        truncates the latter (see nodes.ROUTING_MAX_TOKENS).
        """


class OpenAICompatibleLLMClient(LLMClient):
    """Wraps an OpenAI-compatible chat-completions endpoint.

    Construction never raises even if the ``openai`` package is missing --
    that only surfaces as a clear RuntimeError the first time ``chat()`` is
    actually called, so importing this module stays side-effect free.
    """

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: str = "not-needed", max_tokens: int = 256) -> None:
        self.base_url = resolve_llm_base_url(base_url)
        self.model = resolve_llm_model(model)
        self.api_key = api_key
        self.max_tokens = max_tokens
        # Running totals for cost reporting (calls, prompt/completion tokens as
        # reported by the server). Thread-safe: graph building calls chat()
        # from a thread pool. Read with usage(); diff two snapshots per question.
        self._usage_lock = threading.Lock()
        self._usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._client = None
        self._guided_unsupported = False
        try:
            import openai  # noqa: F401
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=api_key)
        except Exception:
            self._client = None

    def chat(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0,
             max_tokens: Optional[int] = None, json_schema: Optional[dict] = None) -> str:
        if self._client is None:
            raise RuntimeError(
                "OpenAICompatibleLLMClient has no usable client (the `openai` package is "
                "missing or the endpoint could not be reached). Install `openai` and point "
                f"--llm-base-url at a running server (tried {self.base_url})."
            )
        kwargs = dict(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        response = None
        if json_schema is not None and not self._guided_unsupported:
            # vLLM's OpenAI server reads guided_json from the request body.
            # A server without guided decoding rejects the field; remember
            # that and fall back to unconstrained calls from then on.
            try:
                response = self._client.chat.completions.create(
                    **kwargs, extra_body={"guided_json": json_schema})
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status_code", None) not in (400, 422):
                    raise
                self._guided_unsupported = True
        if response is None:
            response = self._client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        with self._usage_lock:
            self._usage["llm_calls"] += 1
            if usage is not None:
                self._usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                self._usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
        return response.choices[0].message.content or ""

    def usage(self) -> dict:
        """Snapshot of the running call/token totals."""
        with self._usage_lock:
            return dict(self._usage)


def usage_delta(before: dict, after: dict) -> dict:
    """Per-step cost from two usage() snapshots ({} if either is missing)."""
    if not before or not after:
        return {}
    return {k: after.get(k, 0) - before.get(k, 0) for k in after}


class MockLLMClient(LLMClient):
    """Deterministic, stateful mock so the whole pipeline (offline + online)
    runs without a real model. It inspects the prompt for a handful of
    keywords this package's own modules use and returns plausible JSON.
    """

    def __init__(self) -> None:
        self._call_count = 0

    def chat(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0,
             max_tokens: Optional[int] = None, json_schema: Optional[dict] = None) -> str:
        # max_tokens / json_schema accepted for signature compatibility; the canned replies
        # below are short by construction, so there is nothing to truncate.
        self._call_count += 1
        text = system_prompt + "\n" + user_prompt

        if "situation_abstraction" in text:
            return self._situation_reply(user_prompt)
        if "action_selection" in text:
            return self._action_selection_reply(user_prompt)
        if "routing_and_reflection" in text:
            return self._routing_reply(user_prompt)
        if "rubric_evaluation" in text:
            return self._evaluation_reply()
        if "experience_distillation" in text:
            return self._distillation_reply(user_prompt)
        if "final_answer" in text:
            return self._answer_reply(user_prompt)
        if "episode_extraction" in text:
            return self._episode_extraction_reply(user_prompt)
        if "semantic_extraction" in text:
            return self._semantic_extraction_reply(user_prompt)
        if "topic_abstraction" in text:
            return self._topic_abstraction_reply(user_prompt)
        if "answer_judge" in text:
            return self._judge_reply(user_prompt)
        return json.dumps({})

    # -- canned replies, shaped to match what each caller parses --------
    def _situation_reply(self, user_prompt: str) -> str:
        try:
            condition = json.loads(user_prompt).get("condition", "")
        except (json.JSONDecodeError, AttributeError):
            condition = user_prompt
        return json.dumps({"situation": f"a query situation abstracted from: {condition[:60]}"})

    def _action_selection_reply(self, user_prompt: str) -> str:
        actions = ["cue_to_tag", "tag_to_content"]
        if self._call_count > 4:
            actions = ["content_to_cue_tag"]
        return json.dumps({"actions": actions, "exclude_tags": []})

    def _routing_reply(self, user_prompt: str) -> str:
        # progressively resolve gaps so the mock demo converges in a few iterations
        resolved_all = self._call_count >= 3
        return json.dumps({
            "kept_content_ids": "ALL",
            "resolved_gaps": ["initial: no evidence gathered yet"] if self._call_count == 1 else [],
            "new_gaps": [] if resolved_all else ["need more supporting detail"],
            "next_query": "" if resolved_all else "additional supporting detail",
        })

    def _evaluation_reply(self) -> str:
        # alternate good/bad scores so both quality branches get exercised offline
        score = 11 if self._call_count % 2 == 0 else 3
        return json.dumps({
            "score": score,
            "reason": "mock rubric reason for step %d" % self._call_count,
            "advice": "mock actionable advice for step %d" % self._call_count,
        })

    def _distillation_reply(self, user_prompt: str) -> str:
        return json.dumps({
            "thinking": "mock analysis",
            "summary": "mock trajectory summary",
            "situation": "a query requiring iterative graph traversal",
            "experience": "IF the situation is ambiguous THEN prefer cue_to_tag before "
                          "tag_to_content and avoid re-expanding already-visited tags",
        })

    def _answer_reply(self, user_prompt: str) -> str:
        return "Based on the gathered evidence, here is the answer (mock LLM)."

    def _episode_extraction_reply(self, user_prompt: str) -> str:
        try:
            turn = json.loads(user_prompt)
        except (json.JSONDecodeError, TypeError):
            turn = {}
        text = str(turn.get("text", ""))
        speaker = str(turn.get("speaker", ""))
        # crude proper-noun heuristic: capitalized words that aren't the first word
        words = text.replace(",", " ").replace(".", " ").split()
        cues = [w for i, w in enumerate(words) if i > 0 and w[:1].isupper()]
        if speaker:
            cues.append(speaker)
        seen, deduped = set(), []
        for cue in cues:
            if cue not in seen:
                seen.add(cue)
                deduped.append(cue)
        return json.dumps({"tag": "Mention", "cues": deduped[:6] or [speaker or "Unknown"]})

    def _semantic_extraction_reply(self, user_prompt: str) -> str:
        first_line = user_prompt.splitlines()[0] if user_prompt else ""
        speaker = first_line.split(":")[0].strip() if ":" in first_line else "Unknown"
        return json.dumps({"semantics": [
            {"cue": speaker, "tag": "General", "content": f"{speaker} appears across this conversation."}
        ]})

    def _judge_reply(self, user_prompt: str) -> str:
        try:
            parsed = json.loads(user_prompt)
        except (json.JSONDecodeError, TypeError):
            parsed = {}
        predicted = str(parsed.get("predicted_answer", "")).lower()
        correct = bool(predicted) and "cannot be determined" not in predicted and "mock llm" not in predicted
        return json.dumps({"correct": correct, "reason": "mock heuristic judge"})

    def _topic_abstraction_reply(self, user_prompt: str) -> str:
        try:
            episodes = json.loads(user_prompt).get("episodes", [])
        except (json.JSONDecodeError, AttributeError):
            episodes = []
        ids = [e["content_id"] for e in episodes if isinstance(e, dict) and "content_id" in e]
        if len(ids) < 2:
            return json.dumps({"topics": []})
        return json.dumps({"topics": [{"topic": "General conversation", "episode_ids": ids}]})
