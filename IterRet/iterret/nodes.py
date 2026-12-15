
from __future__ import annotations

import json
import os
from typing import Literal, Optional

from .ctc_graph import CueTagContentGraph
from .experience_bank import ExperienceBank, planning_condition, reflection_condition
from .json_utils import parse_json_object, salvage_json_fields
from .llm_client import LLMClient
from .state import DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_STUCK_REFLECTS, IterRetState, SearchStep

MAX_ACTIVE_CUES = 40

MAX_ACTIVE_TAGS = 15
MAX_NEW_CONTENT_PER_ROUND = 25

# Recall top-up threshold. When cue-gated traversal returns FEWER than this many
# new content nodes in a round, supplement (not replace) with the closest unseen
# nodes by embedding similarity, up to MAX_NEW_CONTENT_PER_ROUND total.
#
# The old behaviour only fired the semantic fallback when the cue gate returned
# NOTHING at all (an implicit threshold of 1), so a thin-but-nonempty round --
# e.g. 3 nodes, none of them the answer -- suppressed the safety net entirely
# and locked in a low-recall round. That is exactly the "partial-but-wrong
# retrieval blocks the fallback" gap. Env-overridable so the threshold can be
# swept; set to 1 to reproduce the pre-fix empty-only trigger.
FALLBACK_TOPUP_MIN = int(os.environ.get("ITERRET_FALLBACK_TOPUP_MIN", "8"))

# Max NEW nodes the top-up may add PER ROUND -- its weightage. The first version
# filled all the way to MAX_NEW_CONTENT_PER_ROUND (25) whenever it fired, which
# on LoCoMo saturated: the cue gate is thin nearly every round, so the fallback
# effectively replaced graph traversal with 25-way semantic top-k (67% of
# questions topped up >=75 across rounds, evidence 35->51/q, open-domain -0.048).
# Capping the ADDITION keeps the top-up a supplement to cue-gated retrieval, not
# a takeover of it. Env-overridable so it can be swept independently of the
# trigger threshold.
#
# Default 10, chosen by a conv-0 sweep (guided path, 152 Q): ADD in {5,10,15}
# scored overall {0.327, 0.371, 0.367}. 5 starves multi-hop (0.326) by cutting
# evidence to 28/q; 15 over-feeds it (0.529) but drowns open-domain (0.163) and
# temporal (0.182). 10 is best-or-near-best in EVERY category at once (MULTI
# 0.474, TEMP 0.210, OPEN 0.214, SINGLE 0.438) at ~37 evidence/q -- the same
# volume as the pre-topup baseline but better composed. Confirm on the full
# 10-conversation run before treating this as final.
FALLBACK_TOPUP_ADD = int(os.environ.get("ITERRET_FALLBACK_TOPUP_ADD", "10"))

# EM-LLM-style content-graph expansion (node->node), OFF by default so the
# current pipeline is unchanged. Both expand from THIS round's cue-gated hits:
#   ITERRET_CONTENT_KNN=1  -> spreading activation over a content<->content k-NN
#                             similarity graph (pull nodes near found nodes).
#   ITERRET_CONTIGUITY=1   -> pull temporally adjacent episodic nodes (EM-LLM's
#                             contiguity buffer); cheap, no embedder needed.
# These COMPLEMENT the query->node seeding/top-up above; they do not replace it
# (a node->node graph can't know what is relevant to the query on its own).
CONTENT_KNN_ENABLED = os.environ.get("ITERRET_CONTENT_KNN", "0") == "1"
CONTENT_KNN_K = int(os.environ.get("ITERRET_CONTENT_KNN_K", "5"))       # neighbours per seed
CONTENT_KNN_ADD = int(os.environ.get("ITERRET_CONTENT_KNN_ADD", "10"))  # max added per round
CONTIGUITY_ENABLED = os.environ.get("ITERRET_CONTIGUITY", "0") == "1"
CONTIGUITY_WINDOW = int(os.environ.get("ITERRET_CONTIGUITY_WINDOW", "1"))
CONTIGUITY_ADD = int(os.environ.get("ITERRET_CONTIGUITY_ADD", "6"))  # max added per round
# Expand from only the top query-relevant hits, not all ~25. The first version
# seeded from every hit with UNCAPPED contiguity, which flooded evidence (86
# contiguity nodes/q on the 584 set), pushed the relevant cue-gated node out of
# reflect's fail-open top-6, and produced 109 'no_relevant_evidence' skips.
EXPAND_MAX_SEEDS = int(os.environ.get("ITERRET_EXPAND_MAX_SEEDS", "8"))

# When the routing LLM's kept_content_ids can't be trusted (explicit "ALL",
# a missing/unparseable field defaulting to "ALL", or ids that don't match
# anything it was shown), this is how many candidates the relevance-ranked
# fallback keeps instead of admitting the whole batch untouched.
FAIL_OPEN_FALLBACK_TOP_K = 6

# Guided decoding for the routing call: constrain kept_content_ids to the ids
# actually shown this round (or "ALL"), so the model cannot return invented,
# reformatted or text-instead-of-id entries. Off by default so earlier results
# stay reproducible; needs a server that honours guided_json (vLLM).
GUIDED_ROUTING = os.environ.get("ITERRET_GUIDED_ROUTING", "0") == "1"
# Drop the "ALL" option from the routing prompt and schema, so the model must list
# the ids it keeps. "ALL" is treated as a non-answer (top-6 relevance fallback,
# route_mode fail_open_all); Mistral chose it in 40% of routing calls. Off by
# default so earlier results stay reproducible.
ROUTING_NO_ALL = os.environ.get("ITERRET_ROUTING_NO_ALL", "0") == "1"
# Recover routing replies cut off at ROUTING_MAX_TOKENS instead of discarding them.
# Llama-3.1-8B tends to repeat the same few questions in new_gaps until the cap,
# so the JSON never closes even though kept_content_ids was complete; the
# unparsed reply left no gaps, which ended the search after round 1. With this
# flag the complete fields are salvaged, and new_gaps is de-duplicated and
# capped at MAX_NEW_GAPS_PER_ROUND; if no gap survives the cut, the original
# question is kept as the open gap. Off by default so earlier results stay
# reproducible.
ROUTE_SALVAGE = os.environ.get("ITERRET_ROUTE_SALVAGE", "0") == "1"
MAX_NEW_GAPS_PER_ROUND = 3
_ROUTING_KEYS = ("kept_content_ids", "resolved_gaps", "new_gaps", "next_query")


def routing_json_schema(candidate_ids: list) -> Optional[dict]:
    """JSON schema for the routing reply, with kept ids limited to ``candidate_ids``.

    No minItems/maxItems: vLLM 0.8.5 treats those as unsupported by xgrammar and
    falls back to llguidance, which panics on Mistral-7B-v0.3's tokenizer.
    """
    if not candidate_ids:
        return None
    ids = list(dict.fromkeys(candidate_ids))
    return {
        "type": "object",
        "properties": {
            "kept_content_ids": (
                {"type": "array", "items": {"type": "string", "enum": ids}}
                if ROUTING_NO_ALL else
                {"anyOf": [
                    {"type": "string", "enum": ["ALL"]},
                    {"type": "array", "items": {"type": "string", "enum": ids}},
                ]}
            ),
            "resolved_gaps": {"type": "array", "items": {"type": "string"}},
            "new_gaps": {"type": "array", "items": {"type": "string"}},
            "next_query": {"type": "string"},
        },
        "required": ["kept_content_ids", "resolved_gaps", "new_gaps", "next_query"],
    }

# Output budget for the routing/reflection call specifically. The shared
# client default (256) has to cover a JSON object carrying up to
# MAX_NEW_CONTENT_PER_ROUND (25) content ids PLUS resolved_gaps, new_gaps and
# next_query -- and a reply truncated mid-JSON fails parse_json_object, which
# returns {}, which makes kept_content_ids default to "ALL", which silently
# routes the round into _fail_open_fallback. So a budget overrun does not
# surface as an error; it surfaces as retrieval quietly degrading. 512 doubles
# the headroom while adding only 256 tokens to the worst case against vLLM's
# 8192-token context (the reflect prompt itself is already the large half).
# route_diagnostics below records whether this is still binding, so the next
# run can tell us whether 512 was enough instead of us guessing again.
ROUTING_MAX_TOKENS = 512

_SITUATION_SYSTEM_PROMPT = """situation_abstraction
Abstract the given condition into a short, general situation description
(no concrete entity names), so it can be matched against past experience.
Reply as JSON: {"situation": str}.
"""

_ACTION_SELECTION_SYSTEM_PROMPT = """action_selection
You control traversal over a Cue-Tag-Content memory graph (MRAgent style).
Given the query, the current active set, and any retrieved Planning
experience advice, choose which traversal action(s) to take this round:
"cue_to_tag", "tag_to_content", and/or "content_to_cue_tag". Also list any
tags that should be excluded based on the experience advice.
In most rounds you should select BOTH "cue_to_tag" AND "tag_to_content"
together: activating tags without then fetching the content behind them
makes no progress and wastes a round. The active_set's tags/cues are
already ordered with the most relevant ones first, so it is normal (and
expected) for later entries to look unrelated -- do not let that stop you
from selecting "tag_to_content" once any clearly relevant tag is present.
Only select "cue_to_tag" alone if there are currently no tags at all yet.
Reply as JSON: {"actions": [str, ...], "exclude_tags": [str, ...]}.
"""

_ROUTING_SYSTEM_PROMPT = """routing_and_reflection
You perform f_route (prune/merge newly retrieved content into evidence)
and f_reflect (judge whether gaps remain and propose a refined query) for
an active memory reconstruction loop (MRAgent + MemR3 style), informed by
retrieved Reflection experience advice.
"new_content" is a list of {"id": str, "text": str} objects -- each "id"
is that item's unique content id. "kept_content_ids" MUST be either the
literal string "ALL", or a list containing only those "id" values for the
items worth keeping as evidence (never the "text" itself, and never an id
that isn't in "new_content").
Reply as JSON: {"kept_content_ids": "ALL" or [str, ...], "resolved_gaps": [str, ...],
"new_gaps": [str, ...], "next_query": str}.
"""
_ROUTING_SYSTEM_PROMPT_NO_ALL = """routing_and_reflection
You perform f_route (prune/merge newly retrieved content into evidence)
and f_reflect (judge whether gaps remain and propose a refined query) for
an active memory reconstruction loop (MRAgent + MemR3 style), informed by
retrieved Reflection experience advice.
"new_content" is a list of {"id": str, "text": str} objects -- each "id"
is that item's unique content id. "kept_content_ids" MUST be a list
containing only those "id" values for the items worth keeping as evidence
(never the "text" itself, and never an id that isn't in "new_content").
List every item you want to keep by its id.
Reply as JSON: {"kept_content_ids": [str, ...], "resolved_gaps": [str, ...],
"new_gaps": [str, ...], "next_query": str}.
"""

_ANSWER_SYSTEM_PROMPT = """final_answer
Synthesize a final answer to the question using ONLY the provided evidence
bullets. Do not reference gaps, search trajectory, or graph internals.
"""


def abstract_situation(condition: str, llm: LLMClient) -> str:
    """LLM_sigma(c_i): abstracts a condition into a matchable situation (R2-Mem Eq. 11)."""
    raw = llm.chat(_SITUATION_SYSTEM_PROMPT, json.dumps({"condition": condition}))
    return parse_json_object(raw).get("situation") or condition


def _fail_open_fallback(graph: CueTagContentGraph, query: str, candidate_ids: list) -> list:
    """Routing couldn't be trusted -- rank ``candidate_ids`` and keep only the
    top FAIL_OPEN_FALLBACK_TOP_K, instead of admitting the whole batch
    untouched. Degrades to returning every candidate unchanged (the old
    behaviour) if the graph has no embedder attached (``attach_embedder`` was
    never called), so callers that haven't opted in are unaffected.

    Ranks with ``rank_contents_by_relevance`` (IDF-weighted lexical overlap
    fused with embedding similarity via RRF), NOT ``semantic_rank_contents``
    (embedding cosine alone). This used to call the latter, which meant the
    one path that decides what actually becomes evidence was using the
    weakest ranker available while every other call site used the strongest:
    measured offline over LoCoMo's gold evidence, cosine-alone ranks worst of
    the four scorers tested (R@1 0.186 / MRR 0.321) against IDF-weighted
    overlap (R@1 0.353 / MRR 0.491) and the fused ranker this now uses.
    Cosine is also blind in exactly the place it hurts most here -- it has no
    notion of an exact date token, so on "when did X happen" questions it
    scores a turn discussing X above the turn that carries X's timestamp.
    """
    if not candidate_ids or not graph.semantic_enabled:
        return candidate_ids
    return graph.rank_contents_by_relevance(candidate_ids, query)[:FAIL_OPEN_FALLBACK_TOP_K]


def retrieve_node(state: IterRetState, graph: CueTagContentGraph, bank: ExperienceBank,
                   llm: LLMClient) -> IterRetState:
    query = state.get("current_refined_query") or state["original_query"]
    active_set = state.setdefault("active_set", {"cues": [], "tags": [], "contents": []})
    visited = set(state.get("visited_content_ids", []))

    if graph.semantic_enabled:
        # Semantic seeding: re-match cues against the CURRENT (refined) query
        # EVERY round and union them in, so query refinement across iterations
        # can expand/repair the anchor set. Replaces the strict-issubset
        # match_query_to_cues seed-once path (docs/HANDOFF.md Sec. 6: "the
        # suspected largest ceiling") -- questions rarely share tokens with the
        # answer's cues, so the lexical gate seeds empty and retrieval stalls.
        matched = graph.semantic_match_cues(query, max_matches=MAX_ACTIVE_CUES)
        merged = list(dict.fromkeys(list(active_set["cues"]) + sorted(matched)))
        active_set["cues"] = merged[:MAX_ACTIVE_CUES]
    elif not active_set["cues"]:
        active_set["cues"] = sorted(graph.match_query_to_cues(query, max_matches=MAX_ACTIVE_CUES))

    # Planning experience retrieval (R2-Mem Eq. 12, c_i = q_i)
    condition = planning_condition(query)
    situation = abstract_situation(condition, llm)
    advice_entries = bank.retrieve(condition, situation, module="Planning")
    advice_text = "; ".join(entry["experience"] for entry in advice_entries)

    # Action selection f_select (Eq. 10), Planning-experience-guided
    selection_prompt = json.dumps({
        "query": query,
        "active_set": active_set,
        "planning_advice": advice_text,
    })
    raw = llm.chat(_ACTION_SELECTION_SYSTEM_PROMPT, selection_prompt)
    parsed = parse_json_object(raw)
    if not parsed:
        # Same silent-degradation shape as the routing call below: an
        # unparseable reply falls through to the default action pair without
        # anything recording that the LLM's actual choice was never used.
        state["action_parse_failures"] = state.get("action_parse_failures", 0) + 1
    actions = parsed.get("actions") or ["cue_to_tag", "tag_to_content"]
    exclude_tags = set(parsed.get("exclude_tags", []))

    # Controlled traversal (Eq. 11), masked against visited_content_ids (MemR3 Eq. 5)
    new_tags = set(active_set["tags"])
    new_contents: set = set()
    if "cue_to_tag" in actions:
        new_tags |= graph.forward_cue_to_tag(active_set["cues"])
        if len(new_tags) > MAX_ACTIVE_TAGS:
            new_tags = set(graph.rank_tags_by_relevance(new_tags, query)[:MAX_ACTIVE_TAGS])
    if "tag_to_content" in actions:
        new_contents |= graph.forward_tag_to_content(
            active_set["cues"], new_tags, exclude_tags=exclude_tags, exclude_content_ids=visited,
        )
        if len(new_contents) > MAX_NEW_CONTENT_PER_ROUND:
            new_contents = set(graph.rank_contents_by_relevance(new_contents, query)[:MAX_NEW_CONTENT_PER_ROUND])
    if "content_to_cue_tag" in actions and active_set["contents"]:
        for cue_id, tag in graph.reverse_content_to_cue_tag(active_set["contents"]):
            if cue_id not in active_set["cues"] and len(active_set["cues"]) < MAX_ACTIVE_CUES:
                active_set["cues"].append(cue_id)
            if len(new_tags) < MAX_ACTIVE_TAGS:
                new_tags.add(tag)

    # EM-LLM-style content-graph expansion (node->node), from THIS round's
    # cue-gated hits. Runs BEFORE the top-up so it counts as a recall channel:
    # anything it adds reduces how much the query->node fallback has to fill.
    # Flag-gated; both default off, so behaviour is unchanged unless enabled.
    n_knn = 0
    n_contig = 0
    raw_seeds = list(new_contents) if new_contents else list(active_set["contents"])
    if raw_seeds and (CONTIGUITY_ENABLED or (CONTENT_KNN_ENABLED and graph.semantic_enabled)):
        # Expand only from the most query-relevant hits, so both channels stay
        # small supplements (see EXPAND_MAX_SEEDS / the flooding it prevents).
        seeds = graph.rank_contents_by_relevance(raw_seeds, query)[:EXPAND_MAX_SEEDS]
        seen_all = set(visited) | new_contents
        # Contiguity: pull temporally adjacent episodic nodes (cheap, no embedder),
        # then cap the addition -- an uncapped version floods (see CONTIGUITY_ADD).
        if CONTIGUITY_ENABLED:
            contig: set = set()
            for cid in seeds:
                for nb in graph.content_contiguity_neighbors(cid, window=CONTIGUITY_WINDOW):
                    if nb not in seen_all:
                        contig.add(nb)
            contig_list = graph.rank_contents_by_relevance(contig, query)[:CONTIGUITY_ADD]
            n_contig = len(contig_list)
            new_contents |= set(contig_list)
            seen_all |= set(contig_list)
        # Similarity k-NN: pull nodes near the found nodes, then rank that
        # neighbourhood by query relevance and cap -- biases toward the found
        # evidence's locality (multi-hop chaining) without global topical drift.
        if CONTENT_KNN_ENABLED and graph.semantic_enabled:
            pool: set = set()
            for cid in seeds:
                for nb in graph.content_similarity_neighbors(cid, k=CONTENT_KNN_K):
                    if nb not in seen_all:
                        pool.add(nb)
            if pool:
                ranked = graph.rank_contents_by_relevance(pool, query)[:CONTENT_KNN_ADD]
                n_knn = len(ranked)
                new_contents |= set(ranked)
    state["knn_expand_total"] = state.get("knn_expand_total", 0) + n_knn
    state["contiguity_expand_total"] = state.get("contiguity_expand_total", 0) + n_contig

    # Recall safety net / top-up: when cue-gated traversal surfaced FEW (or no)
    # new nodes this round, fill the rest of the round's budget with the closest
    # unseen content by embedding similarity, bypassing the cue gate. This is a
    # UNION (top-up), not a replacement: nodes that DID pass the cue gate are
    # kept, and the fallback only adds up to MAX_NEW_CONTENT_PER_ROUND total.
    #
    # Firing on "thin", not just "empty", closes the gap where a partial cue
    # match (say 3 nodes, none the answer) previously blocked the fallback
    # entirely and locked in a low-recall round (HANDOFF.md Sec. 6 ceiling). The
    # old empty-only behaviour is the FALLBACK_TOPUP_MIN=1 extreme of this.
    n_topup = 0
    if graph.semantic_enabled and len(new_contents) < FALLBACK_TOPUP_MIN:
        # Add at most FALLBACK_TOPUP_ADD nodes (weightage cap), and never exceed
        # the round's overall MAX_NEW_CONTENT_PER_ROUND budget.
        need = min(FALLBACK_TOPUP_ADD, MAX_NEW_CONTENT_PER_ROUND - len(new_contents))
        if need > 0:
            # Exclude both already-consumed nodes AND this round's cue-gated
            # hits, so the fallback strictly ADDS and can't just re-propose them.
            topup = graph.semantic_fallback_contents(
                query, top_k=need, exclude_content_ids=visited | new_contents)
            topup_set = set(topup) - new_contents
            n_topup = len(topup_set)
            new_contents |= topup_set
    state["fallback_topup_total"] = state.get("fallback_topup_total", 0) + n_topup

    # Order by relevance to the current query, not alphabetically: the whole point of capping
    # via rank_*_by_relevance above is to put the genuinely relevant items first, and an LLM
    # reading a long list pays the most attention to what's earliest in it -- re-sorting
    # alphabetically here would undo that by burying e.g. "LGBTQ Support Group" behind 50+
    # alphabetically-earlier but irrelevant tags before the model ever reads that far.
    active_set["tags"] = graph.rank_tags_by_relevance(new_tags, query)
    active_set["contents"] = sorted(set(active_set["contents"]) | new_contents)

    state["_scratch_new_retrieval"] = graph.rank_contents_by_relevance(new_contents, query)
    state["active_set"] = active_set
    state["iteration_count"] = state.get("iteration_count", 0) + 1

    trajectory = state.setdefault("search_trajectory", [])
    trajectory.append(SearchStep(
        iteration=state["iteration_count"],
        module="Planning",
        query_used=query,
        action_taken="+".join(actions) + (f" (excluded tags: {sorted(exclude_tags)})" if exclude_tags else ""),
        found_summary=(f"{len(new_contents)} new content node(s)"
                       + (f" (+{n_contig} contiguity)" if n_contig else "")
                       + (f" (+{n_knn} knn)" if n_knn else "")
                       + (f" (+{n_topup} semantic top-up)" if n_topup else "")),
        decision="retrieve",
    ))
    return state


def reflect_node(state: IterRetState, graph: CueTagContentGraph, bank: ExperienceBank,
                  llm: LLMClient) -> IterRetState:
    new_content_ids = state.get("_scratch_new_retrieval", [])
    new_content_ids = [cid for cid in new_content_ids if cid in graph.contents]
    # The LLM can only return ids for content it was actually shown an id
    # for, so pair each id with its text rather than handing over bare text
    # (which it would otherwise just echo back, never matching a real id).
    new_content_payload = [{"id": cid, "text": graph.contents[cid].display_text()} for cid in new_content_ids]

    original_query = state["original_query"]
    evidence = state.setdefault("accumulated_evidence", [])
    gaps = state.setdefault("information_gaps", [])

    # Reflection experience retrieval (R2-Mem Eq. 12, c_i = [Q + m_i])
    condition = reflection_condition(original_query, evidence)
    situation = abstract_situation(condition, llm)
    advice_entries = bank.retrieve(condition, situation, module="Reflection")
    advice_text = "; ".join(entry["experience"] for entry in advice_entries)

    routing_prompt = json.dumps({
        "original_query": original_query,
        "evidence": evidence,
        "gaps": gaps,
        "new_content": new_content_payload,
        "reflection_advice": advice_text,
    })
    schema = routing_json_schema(new_content_ids) if GUIDED_ROUTING else None
    raw = llm.chat(_ROUTING_SYSTEM_PROMPT_NO_ALL if ROUTING_NO_ALL else _ROUTING_SYSTEM_PROMPT,
                   routing_prompt, max_tokens=ROUTING_MAX_TOKENS,
                   json_schema=schema)
    parsed = parse_json_object(raw)
    # parse_json_object returns {} on failure, which is indistinguishable from
    # a valid-but-empty reply once it reaches .get() below -- capture it here,
    # while the difference still exists, so route_mode can tell "the model
    # chose ALL" apart from "we never understood the model's answer".
    route_parse_ok = bool(parsed)
    route_salvaged = False
    if ROUTE_SALVAGE and not route_parse_ok:
        parsed = salvage_json_fields(raw, _ROUTING_KEYS)
        route_parse_ok = route_salvaged = "kept_content_ids" in parsed

    kept = parsed.get("kept_content_ids", "ALL")
    if kept == "ALL":
        # Explicit "keep everything", or the field was missing/unparseable
        # and silently defaulted here -- don't trust that at face value.
        # Rank by relevance instead of admitting the whole batch untouched
        # (falls back to the old keep-everything behaviour only if no
        # embedder is attached to the graph).
        kept_ids = _fail_open_fallback(graph, original_query, new_content_ids)
        route_mode = "fail_open_all" if route_parse_ok else "fail_open_parse_failed"
    else:
        kept_ids = [cid for cid in kept if cid in graph.contents]
        if not kept_ids and new_content_ids:
            # The model didn't return ids that match anything it was shown
            # (e.g. it echoed text instead of ids) -- same fallback, not
            # "keep everything": a formatting mistake isn't evidence that
            # every candidate is relevant.
            kept_ids = _fail_open_fallback(graph, original_query, new_content_ids)
            route_mode = "fail_open_invalid_ids"
        else:
            route_mode = "explicit_salvaged" if route_salvaged else "explicit"
    kept_texts = [graph.contents[cid].display_text() for cid in kept_ids]
    made_progress = bool(kept_texts)
    # Track ids alongside texts so downstream consumers can report WHICH graph
    # nodes became evidence, not just how many. Appended in lockstep under the
    # same dedup condition as `evidence` so the two lists stay index-aligned.
    evidence_ids = state.setdefault("accumulated_evidence_ids", [])
    for cid, text in zip(kept_ids, kept_texts):
        if text not in evidence:
            evidence.append(text)
            evidence_ids.append(cid)

    # Per-round record of how this round's evidence was actually chosen. Until
    # now nothing anywhere logged whether f_route made a real decision or the
    # fallback made it, so "is routing degenerate?" was unanswerable from a
    # finished run's artifacts. raw_len is kept because a reply truncated at
    # the token cap is the leading suspected cause of parse failure.
    state.setdefault("route_diagnostics", []).append({
        "iteration": state.get("iteration_count", 0),
        "route_mode": route_mode,
        "n_candidates": len(new_content_ids),
        "n_kept": len(kept_ids),
        "raw_len": len(raw or ""),
    })

    resolved = set(parsed.get("resolved_gaps", []))
    remaining_gaps = [g for g in gaps if g not in resolved]
    n_added = 0
    for new_gap in parsed.get("new_gaps", []):
        if ROUTE_SALVAGE and n_added >= MAX_NEW_GAPS_PER_ROUND:
            break
        if new_gap not in remaining_gaps:
            remaining_gaps.append(new_gap)
            n_added += 1
    if route_salvaged and not remaining_gaps:
        # A truncated reply means the model was still writing, not that it judged
        # the evidence complete; keep searching on the original question instead
        # of letting the missing gap fields end the loop.
        remaining_gaps = [original_query]

    state["information_gaps"] = remaining_gaps
    state["accumulated_evidence"] = evidence
    state["visited_content_ids"] = sorted(set(state.get("visited_content_ids", [])) | set(new_content_ids))
    state["_scratch_new_retrieval"] = []
    state["consecutive_stuck_reflects"] = 0 if made_progress else state.get("consecutive_stuck_reflects", 0) + 1

    next_query = parsed.get("next_query") or ""
    if remaining_gaps and next_query:
        state["current_refined_query"] = f"{original_query} | {next_query}"
    elif not remaining_gaps:
        state["current_refined_query"] = original_query

    trajectory = state.setdefault("search_trajectory", [])
    trajectory.append(SearchStep(
        iteration=state.get("iteration_count", 0),
        module="Reflection",
        query_used=state.get("current_refined_query", original_query),
        action_taken="f_route+gap_update",
        found_summary=f"kept {len(kept_texts)} item(s); {len(remaining_gaps)} gap(s) remain",
        decision="reflect",
    ))
    return state


def route_passthrough_node(state: IterRetState) -> IterRetState:
    """No-op node so routing has its own graph node, mirroring MemR3's
    explicit `router` node (paper Sec. 3.4)."""
    return state


def route_after_reflect(state: IterRetState) -> Literal["retrieve", "answer"]:
    """MemR3 Algorithm 1's router policy: pure function of state, no mutation."""
    iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
    gaps = state.get("information_gaps", [])
    stuck = state.get("consecutive_stuck_reflects", 0)

    if iteration >= max_iterations:
        return "answer"
    if not gaps:
        return "answer"
    if stuck >= DEFAULT_MAX_STUCK_REFLECTS:
        return "answer"
    return "retrieve"


def answer_node(state: IterRetState, llm: LLMClient) -> IterRetState:
    evidence_block = "\n".join(f"- {item}" for item in state.get("accumulated_evidence", []))
    user_prompt = f"Question: {state['original_query']}\nEvidence:\n{evidence_block}"
    state["final_answer"] = llm.chat(_ANSWER_SYSTEM_PROMPT, user_prompt)

    trajectory = state.setdefault("search_trajectory", [])
    trajectory.append(SearchStep(
        iteration=state.get("iteration_count", 0),
        module="Reflection",
        query_used=state["original_query"],
        action_taken="answer",
        found_summary="final answer synthesized",
        decision="answer",
    ))
    return state
