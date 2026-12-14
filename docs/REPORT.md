# IterRet with δ-mem: tests, changes and final configuration

*Status: draft, 2026-12-14. Two runs are still in progress; their results are marked `[RESULT PENDING: …]`.*

## 1. Starting point and goals

This report covers our work on the IterRet paper's retrieval system. It records every test we ran, every change we made to the system the paper describes, and the configuration we ended up with.

**IterRet** answers questions about very long conversations or documents. It does this by retrieving evidence step by step from a graph. The graph is the **Anchor–Facet–Content (AFC) graph**:

- **Content nodes** hold the original text passages, such as individual conversation turns.
- **Facet nodes** are topical tags attached to those passages.
- **Anchor nodes** are short cue phrases that point to facets.

In our code the same graph is called the cue–tag–content (CTC) graph: anchor = cue, facet = tag.

Retrieval works in **rounds**. In each round:

1. A **planning** step decides which cues and tags to follow for the current question.
2. The graph returns the content reached that way.
3. A **reflection** step decides which content to keep, what information is still missing, and whether to stop or to issue a refined query for the next round.

The paper also describes an **experience bank**. This is a store of short "IF situation THEN action" rules, learned offline from earlier retrieval attempts, that the planning and reflection steps can consult.

The work had two goals.

**Goal 1: answer the reviewers.** The paper's two reviews asked for:
- component ablations, meaning runs with one part removed or changed so its contribution can be measured;
- results on more benchmarks and with another model family;
- implementation detail and code;
- an account of the experience bank's cost and value.

**Goal 2: combine IterRet with δ-mem.** δ-mem (arXiv 2605.12357) is a separately published method. It adds a small, trainable memory to a frozen language model. The δ-mem paper reports large accuracy gains from this memory, and we wanted to know whether those gains carry over when it is combined with IterRet.

All experiments use **Qwen3-4B-Instruct-2507** as the language model unless stated otherwise. Qwen3-4B is a 4-billion-parameter instruction-tuned model, served with **vLLM**, a fast inference server. Most runs were on single NVIDIA A100 80 GB GPUs rented through Brev, a cloud GPU service.

### 1.1 Benchmarks and metrics

**LoCoMo** is a benchmark of 10 very long two-person conversations, with 1,540 scored questions in four categories:
- **single-hop:** the answer is in one turn;
- **multi-hop:** the answer must be combined from several turns;
- **temporal:** questions about when something happened;
- **open-domain:** questions that need some world knowledge.

LoCoMo's adversarial category is excluded. Its correct answer is a refusal, which would reward a model for declining to answer.

**LoCoMo-4** is the first four conversations of LoCoMo, 584 questions. We use it for most comparisons because a full LoCoMo run takes about a day.

**MemoryAgentBench** is a benchmark suite for memory systems. We use one part of it:
- **LongMemEval (LME):** five chat histories of about 363,000 tokens each, with 60 questions per history, 300 in total. That is far longer than the model can read at once.
- **Accurate Retrieval (AR):** one of the suite's categories, which we refer to when comparing with the δ-mem paper.

**Qasper** is a question-answering benchmark over scientific papers. We use up to 200 papers.

**Metrics:**
- **F1** is the token-overlap F1 between the predicted and the reference answer, after Porter stemming (a standard way of reducing words to their root forms). It ranges from 0 to 1. The δ-mem authors' own evaluation code reports F1 as a percentage under a slightly different protocol, so their numbers (for example 39.75) are not on the same scale as ours (for example 0.471).
- **Judge accuracy** is the fraction of answers an LLM grader marks correct. It is LongMemEval's official metric.
- **EM** (exact match) and **substring EM** check whether the prediction equals, or contains, the reference answer.

**How comparisons are reported:** unless stated otherwise, every comparison is **paired**: two configurations are compared on the same questions. The 95% confidence interval (CI) comes from bootstrap resampling of the per-question score differences. A change is called **significant** when its 95% CI excludes zero. Running the same configuration twice (Section 4.6) differs by about ±0.015 F1, so smaller differences should be read as noise.

## 2. From the prototype to a working pipeline

The first working prototype combined IterRet retrieval with δ-mem. It scored **0.276 F1** on full LoCoMo. A series of fixes raised this to **0.314**:

- **Ranking:** adding inverse-document-frequency weighting to how candidate passages are ranked, so that rare, informative words count more (0.294 → 0.302).
- **Answer prompt:** placing the instruction about time expressions immediately after the question, and removing a list of example time phrases that the model had begun copying into its answers. This raised temporal F1 from 0.243 to 0.323.
- **Diagnostics:** offline analysis showed that 98% of the reference evidence turns that retrieval missed still shared a content word with the question. So the missing evidence was a ranking problem, not one of the evidence being unreachable in the graph.

Several later changes, each tested with a paired comparison, brought the pipeline to its current form.

**Relative-date resolution.** Conversation turns contain phrases like "last Friday". When the graph is built, these are now rewritten into absolute dates, using the date of the conversation session. On a paired 300-question test this raised temporal F1 by **+0.283**. Section 4.4 confirms the effect as an ablation.

**Passage-only, chronologically ordered evidence.** Evidence used to be shown to the answer model in relevance order, mixed with LLM-written summary facts. It is now the original passages only, in their original order. On Qasper (50 papers) this raised F1 from **0.355 to 0.462**. On LoCoMo-4 it made no difference: 0.471 → 0.470, CI −0.020 to +0.019. We kept it because it is simpler and helps on documents.

**Surprise-based episode segmentation.** The graph's episodic layer, which groups turns into episodes, used to treat each conversation turn as its own episode. It is now built by splitting the text where a small local language model finds the next passage surprising, meaning it has high next-token loss. This groups consecutive turns about the same event.

**Semantic top-up.** When the graph search in a round returns fewer than 8 new passages, the pipeline adds up to 10 more of the closest unseen passages by embedding similarity, bypassing the graph. An earlier version filled the round all the way to 25 passages. In practice that replaced graph search with plain similarity search and hurt open-domain questions, so the addition was capped. A sweep on one conversation over a cap of 5, 10 or 15 scored 0.327, 0.371 and 0.367, so the default cap is 10. Section 6 tests how much this top-up matters.

## 3. Headline results with the final retrieval configuration

With these changes, we measured the pipeline on all three benchmarks.

| Benchmark | Result |
|---|---|
| Full LoCoMo (1,540 questions) | F1 **0.487**: multi-hop 0.435, temporal 0.579, open-domain 0.111, single-hop 0.513 |
| LongMemEval (300 questions) | judge accuracy 0.480, F1 0.381 |
| Qasper (200 papers) | F1 0.450 |

On LongMemEval we also tried a **recent window**: adding the last 8,192 tokens of the history, ending at the question's date, to the retrieved evidence. The motivation was that retrieval was losing questions about the latest state of something, such as a user's current preference. The window raised judge accuracy by +0.017, which is not significant (CI −0.027 to +0.060). It helped on preference questions (+0.133) and hurt slightly on others, so it is not part of the final configuration.

## 4. Component ablations

Each ablation below changes one thing from the final configuration and is run on LoCoMo-4 and, where relevant, on LongMemEval.

### 4.1 Retrieval rounds

The paper's central claim is that iterative retrieval helps. This had never been isolated, so we compared 5 rounds with 1.

- **LoCoMo-4:** one round lowered F1 from 0.470 to 0.345 (−0.125, CI −0.157 to −0.095). Multi-hop questions lost the most (−0.257).
- **LongMemEval:** judge accuracy fell from 0.480 to 0.297 (−0.183).
  - With one round, 77 of the 300 questions ended with no evidence at all.
  - Even on the questions that did get evidence, accuracy fell by 0.10.

Iteration is therefore the system's main source of accuracy. Section 5 maps the curve in more detail.

### 4.2 The AFC graph against plain vector search

To test whether the graph does better than ordinary embedding search, we replaced it with a **flat retriever**. The flat retriever returns the top-k passages by similarity, using the same embedding model and the same passages. k was set to IterRet's median evidence count, 36 on LoCoMo and 15 on LongMemEval.

- **LoCoMo-4:** the graph wins. F1 0.470 vs 0.412 (−0.058 for flat, CI −0.080 to −0.036), with the largest gap on multi-hop questions (−0.094).
- **LongMemEval:** no significant difference (judge −0.017, CI −0.063 to +0.030).
- **Cost:** the flat retriever is about 20 times cheaper to run.

### 4.3 Experience bank, first version

All published IterRet numbers used an empty bank, because an early bank built from one conversation had hurt accuracy. We built a larger bank, offline, from 90 retrieval trajectories on LoCoMo conversations 5–10, which are not in the evaluation set. Building it took about an hour.

The bank made no difference:
- LoCoMo-4: F1 −0.003, CI −0.021 to +0.016.
- LongMemEval: judge accuracy −0.007.

Since iteration might be recovering whatever the bank's hints would have found, we repeated the test with one retrieval round. It still had no effect (LoCoMo-4 0.200 → 0.204).

Section 5 explains why, and what changed.

### 4.4 Relative-date resolution

Turning off date resolution lowered LoCoMo-4 F1 by 0.094 (CI −0.123 to −0.065). Almost all of the loss was in temporal questions, which fell from 0.617 to 0.207 (99 questions got worse, 7 got better). The paper's strong temporal results depend on this step.

### 4.5 Facet ranking: keywords only vs keywords plus meaning

When a cue reaches more than 15 facets, they are ranked to pick which ones to follow. The ranking combines keyword overlap with embedding similarity, using reciprocal-rank fusion: each item's ranks in the two lists are combined into one score. An earlier test on an older configuration had measured +0.081 F1 from adding the embedding part.

In the final configuration, removing it made no measurable difference:
- LoCoMo-4: −0.010, CI −0.032 to +0.013.
- LongMemEval: judge +0.017, also not significant.

**Checking for a bug:** to make sure the null result was not a broken switch, we compared which evidence was retrieved. The overlap between runs with and without fusion (Jaccard similarity, the shared fraction of retrieved passages) was 0.34. Two identical runs overlap by 0.45. So fusion does change what is retrieved; it just doesn't change the answers.

### 4.6 Reproducibility

Running the identical configuration twice on LoCoMo-4 gave 0.485 vs 0.470 (+0.015, CI −0.002 to +0.032). 93 questions changed one way and 81 the other. The cause is nondeterminism in vLLM's batched inference. We treat ±0.015 F1 as run-to-run noise.

The retrieval graphs, on the other hand, rebuild identically on fresh machines. Two 1-round runs on graphs rebuilt on different instances gave the same answers and scores on every one of the 584 questions.

### 4.7 Another model family

To test whether the pipeline is tied to Qwen, we ran the whole system without δ-mem with two other models: **Mistral-7B-Instruct-v0.3** and **Llama-3.1-8B-Instruct**. Each model built its own graph, drove retrieval, and answered.

| Model | LoCoMo-4 F1 | vs Qwen3-4B |
|---|---|---|
| Qwen3-4B | 0.435 | — |
| Mistral-7B | 0.344 | −0.091 (CI −0.119 to −0.063) |
| Llama-3.1-8B | 0.333 | −0.102 (CI −0.136 to −0.068) |

The pipeline works with both, at about 0.10 lower F1. Most of the gap is on single-hop and temporal questions, so it reflects the older models' answering ability rather than a dependence on Qwen. Multi-hop stays poor for all three models (0.07–0.14).

## 5. The experience bank, rebuilt

Since the bank had no effect, we read what it actually stored. Of its 898 planning and 898 reflection entries:

- **About 20%** were the same placeholder, "IF an ambiguous retrieval situation THEN proceed cautiously". The code wrote this placeholder whenever the model's distillation output could not be parsed.
- **Most of the rest** was generic advice that never named any retrieval action, such as "consider broader context". The planning step had no way to act on it.

We changed how the bank is built in three ways:

1. **Unparseable outputs are dropped** instead of stored as the placeholder.
2. **Every rule must start with "IF", contain "then", and name an action from its step's vocabulary**, or it is rejected:
   - **planning:** follow a cue to a tag, follow a tag to content, expand from content to new cues or tags, or exclude a tag;
   - **reflection:** keep or prune content, add a missing-information note, issue the next query, or stop.

   The prompt that produces the rules now lists these actions and shows one good example and one bad example.
3. **Near-duplicates are removed:** rules whose embeddings have cosine similarity of at least 0.92 to an existing rule (using the MiniLM sentence-embedding model), or whose normalised text is identical.

The rebuilt bank (**bank v2**), built from the same held-out conversations, keeps 126 planning and 140 reflection rules:
- dropped as unparseable or naming no action: 747 planning and 730 reflection;
- removed as duplicates: 1 planning and 4 reflection.

So roughly 85% of what the old procedure produced was unusable.

### 5.1 Bank v2 with one retrieval round

| Benchmark | Empty bank | Bank v2 | Change |
|---|---|---|---|
| LoCoMo-4, F1 | 0.201 | 0.297 | **+0.096** (CI +0.074 to +0.120) |
| LoCoMo-4, questions with no evidence | 236 of 584 | 120 | about half |
| LongMemEval, judge accuracy | 0.304 | 0.388 | **+0.084** (CI +0.037 to +0.130) |
| LongMemEval, F1 | 0.254 | 0.312 | +0.059 (CI +0.023 to +0.093) |
| LongMemEval, questions with no evidence | 77 | 33 | |

The old bank gave +0.004 in the same LoCoMo test, so the gain comes from the cleanup.

The bank helps in two ways:
- **It halves the questions with no evidence.** Its planning rules steer the first round toward cues that actually reach content.
- **It improves answers even when both runs find evidence:** 0.339 → 0.396 on the 320 such LoCoMo questions.

### 5.2 Bank v2 against the number of rounds

We then measured the bank at 1, 2, 3 and 5 rounds on LoCoMo-4.

| Rounds | Empty bank | Bank v2 | Bank effect (95% CI) |
|---|---|---|---|
| 1 | 0.201 | 0.297 | +0.096 (+0.074 to +0.120) |
| 2 | 0.418 | 0.417 | −0.001 (−0.024 to +0.021) |
| 3 | 0.458 | 0.441 | −0.017 (−0.037 to +0.003) |
| 5 | 0.471 | 0.459 | −0.012 (−0.033 to +0.009) |

**The second round does most of the work.** Without a bank it doubles F1, from 0.201 to 0.418. Rounds 3 and 5 add 0.04 and 0.01.

**From two rounds on, the bank adds nothing.** By then iteration has already fixed the empty retrievals the bank was fixing: only 2 of 584 questions lack evidence at 2 rounds even with no bank. The bank is therefore a substitute for iteration, not an addition to it.

Even as a cost saving it loses: one round with the bank (0.297) is far below two rounds without it (0.418).

## 6. Top-up ablation

Section 5 showed that the bank helps exactly where retrieval comes back empty. The semantic top-up (Section 2) is the other mechanism that fills thin retrievals, and the logs showed it fires on almost every question:

| Rounds | Top-up passages added per question, empty bank | Questions where it fires | Added per question, bank v2 |
|---|---|---|---|
| 1 | 9.6 | 96% | 4.4 (fires on 44%) |
| 3 | — | — | 17.0 |
| 5 | 35.6 | 100% | 34.9 |

We therefore asked two things:
- How much does the system depend on the top-up?
- Can the bank take over its role?

We set the cap on passages added per round to 10 (the default), 5 (half) or 0 (none), and crossed this with an empty bank or bank v2, and with 1, 3 or 5 rounds. Everything else was kept the same.

### 6.1 Results

LoCoMo-4 F1. The number of questions that ended with no evidence is in brackets.

| Bank | Top-up cap | 1 round | 3 rounds | 5 rounds |
|---|---|---|---|---|
| Empty | 10 (full) | 0.201 (236) | 0.458 (0) | **0.471** (0) |
| Empty | 5 (half) | 0.141 (313) | [RESULT PENDING: run T_locomo4_3round_add5_empty; partial 305 questions: 0.415 vs 0.473 full, −0.058] | [RESULT PENDING: run T_locomo4_5round_add5_empty] |
| Empty | 0 (none) | 0.019 (557) | 0.361 (61) | 0.377 (58) |
| Bank v2 | 10 (full) | 0.297 (120) | 0.441 (0) | 0.459 (0) |
| Bank v2 | 5 (half) | 0.277 (153) | 0.426 (1) | 0.455 (1) |
| Bank v2 | 0 (none) | 0.224 (251) | 0.365 (29) | 0.379 (28) |

### 6.2 What the results show

**The top-up is essential.**
- Without it, one round with an empty bank finds evidence for only 27 of 584 questions, and F1 collapses to 0.019.
- Even at five rounds, removing it costs 0.094 F1 (0.471 → 0.377, CI −0.121 to −0.067) and leaves 58 questions with no evidence.
- Halving it costs 0.059 at one round (CI −0.077 to −0.041). [RESULT PENDING: half top-up at 3 and 5 rounds, empty bank]

So the graph search alone reaches too little content, and a large part of the evidence comes from the similarity-based safety net. This matches Section 4.2: plain similarity search is competitive on its own.

**The bank partly replaces the top-up only when there is a single round.** At one round, bank v2 raises F1 by:
- +0.204 with no top-up (0.019 → 0.224, CI +0.178 to +0.233);
- +0.136 with half (0.141 → 0.277, CI +0.109 to +0.162);
- +0.096 with the full top-up.

The less top-up there is, the more the bank's planning rules matter. At three and five rounds the bank does not help even with no top-up (+0.004 and +0.002, neither significant), although it does halve the number of questions with no evidence.

**With the bank at five rounds, the top-up can be halved at no measurable cost** (0.459 → 0.455, CI −0.023 to +0.016), cutting evidence per question by 22%. But this configuration is still not better than the best one (0.471).

## 7. δ-mem

### 7.1 What δ-mem is and how we use it

δ-mem attaches a small associative memory to each attention layer of a frozen model. The memory in each layer is a matrix S of size r × r, with r = 8. Text is written into S as the model reads it, using a gated "delta rule": each new write first erases what S currently stores along the new key's direction. When the model later processes the question, S is read, and corrections to the attention queries and outputs are computed from it.

Only the small adapter that reads and writes S is trained. The base model's weights do not change. The δ-mem paper reports large gains with this memory, for example LoCoMo 40.79 → 46.53 on Qwen3-4B. In that setting the whole conversation is both written into S and placed in the prompt. We used the paper's released adapter, trained with its token-level write scheme (called TSW in the paper).

We combined δ-mem with IterRet in three ways:

| Mode | Written into S | Placed in the prompt |
|---|---|---|
| **combined** | Retrieved evidence | Retrieved evidence |
| **hybrid** | Whole conversation | Retrieved evidence |
| **vanilla** | Whole conversation | Whole conversation (the paper's own setting) |

### 7.2 Reproducing the δ-mem paper

We first checked that the paper's results reproduce, using the authors' own evaluation code.

**LoCoMo:** reproduced. Without δ-mem 39.75, with δ-mem 45.97 (+6.22, CI +4.62 to +7.73), close to the paper's 40.79 → 46.53. Two caveats:
- Multi-hop questions got worse (37.6 → 35.3), while the paper reports a gain.
- δ-mem's answers are much shorter (6.3 vs 11.2 words on average) and it almost never declines to answer (2 refusals vs 55). Since F1 rewards short answers and penalises refusals, part of the gain is a change in answer style rather than better recall.

**LongMemEval (MemoryAgentBench), with a 128,000-token window:** not reproduced. δ-mem improved substring EM 15.0 → 16.3, EM 6.7 → 9.0 and F1 17.4 → 19.6. All three are in the expected direction, but none is significant. The paper's +7 Accurate Retrieval figure averages four datasets, so it is not directly comparable.

### 7.3 δ-mem inside IterRet

On LoCoMo-4, with retrieval fixed at 5 rounds:

| Setup | F1 | vs no δ-mem |
|---|---|---|
| No δ-mem | 0.435 | — |
| δ-mem, combined | 0.471 | **+0.036** (CI +0.019 to +0.054) |
| δ-mem, hybrid | 0.472 | **+0.037** (CI +0.019 to +0.055) |

**δ-mem gives a small, consistent gain.** It is about the same size as on Qasper: with a context cap of 1,024 tokens and our retrained adapter, F1 rose 0.369 → 0.412 (+0.043, CI +0.008 to +0.078).

**Writing the whole conversation into S (hybrid) adds nothing over writing only the evidence (combined):** +0.001, CI −0.009 to +0.009. If S were acting as a store of the conversation, the extra content would help questions whose answer retrieval missed. It does not.

Together with the earlier finding that removing evidence from the prompt and relying on S alone costs 0.26 F1, this indicates that S is not working as a memory of content. Its benefit looks more like a learned adjustment to how the model answers. An adapter we retrained on our own data was similarly inert as a memory: its +0.05 came from the style of the written question block, not from stored content.

**A performance fix made the hybrid test feasible.** In hybrid mode the code rebuilt S from the whole conversation for every question, and it re-tokenised the entire conversation prefix for every chunk it wrote. The cost grew roughly with the square of the conversation length, and on the longest LoCoMo conversations throughput fell to about 14 questions per hour. Since S depends only on the conversation, we now build it once per conversation, save a copy, and reload that copy for each later question. This produces the same answers, apart from the GPU nondeterminism in Section 4.6 (276 of 286 answers identical), and the run takes about 5 hours instead of more than 50.

We did not run vanilla mode inside our pipeline. The authors' own code had already reproduced the paper's full-context gain (Section 7.2), and vanilla mode cannot reuse the saved S, so a full run would have taken several days.

## 8. Final configuration

**Retrieval (IterRet):**
- the AFC graph built by the same model, with relative dates rewritten into absolute dates and surprise-based episodes;
- **5 retrieval rounds;**
- **semantic top-up on:** triggered below 8 new passages, adding up to 10;
- **empty experience bank;**
- facet ranking with keyword and embedding fusion. This has no measurable effect and is kept as the default.

**Evidence:** original passages only, in their original order.

**Answering:** Qwen3-4B-Instruct-2507 with δ-mem in **combined** mode, using the released adapter.

**Results:**

| Benchmark | Result |
|---|---|
| LoCoMo-4 | F1 **0.471** (0.435 without δ-mem) |
| Full LoCoMo, retrieval configuration of Section 3 | F1 0.487 |
| LongMemEval, 300 questions | judge accuracy 0.480 |
| Qasper, 200 papers | F1 0.450 |

| Setting | Value |
|---|---|
| Rounds | `ITERRET_MAX_ITERATIONS=5` |
| Top-up trigger | `ITERRET_FALLBACK_TOPUP_MIN=8` |
| Top-up cap | `ITERRET_FALLBACK_TOPUP_ADD=10` |
| Bank | no `ITERRET_BANK_PATH` |
| Evidence layers | `WORKMEM_EVIDENCE_LAYERS=episodic` |
| Evidence order | `WORKMEM_EVIDENCE_ORDER=document` |
| δ-mem mode | `WORKMEM_OSAM_MODE=combined` |

**Cheaper alternatives,** in order of preference:
- **2 rounds, empty bank** (0.418): about 40% of the retrieval calls.
- **5 rounds, bank v2 and half top-up** (0.455): 22% less evidence for the answer model to read.
- **1 round with bank v2** (0.297): only if a single retrieval call is a hard constraint.

## 9. Summary of findings

1. **Iteration is the main source of accuracy.** One round to two roughly doubles F1 (0.20 → 0.42); rounds 3–5 add about 0.05 more.
2. **The semantic top-up is essential.** Removing it costs 0.09 F1 even at five rounds and leaves 1 question in 10 with no evidence. The graph search contributes on multi-hop questions (it beats flat search by 0.06 on LoCoMo), but it is not sufficient on its own.
3. **The experience bank helps only when retrieval is limited to one round.** Once its unusable rules were removed, it gives +0.10 F1 at one round, and up to +0.20 when the top-up is also removed. With two or more rounds it adds nothing.
4. **Relative-date resolution** accounts for most of the temporal-question performance (+0.41 on that category).
5. **Facet-ranking fusion** changes what is retrieved but not the answers.
6. **δ-mem's gains reproduce in the setting the paper uses,** but part of that gain is answer style. Inside IterRet it adds a consistent +0.04, and it does not act as a store of conversation content.
7. **The pipeline transfers to Mistral-7B and Llama-3.1-8B** at about 0.10 lower F1. It is reproducible to within ±0.015 F1, and the graphs rebuild identically.

*Results data: `cached_results/stageA` through `stageF` and `cached_results/stageD` (cross-model, δ-mem modes, bank v2, rounds and top-up ablations). Code: the `del-mem` repository, `main` branch.*
