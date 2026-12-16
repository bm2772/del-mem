# IterRet with δ-mem: tests, changes and final configuration

*Status: draft, 2026-12-16. All runs reported here are complete.*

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

**Goal 2: combine IterRet with δ-mem.** δ-mem (arXiv 2605.12357) is a separately published method. It adds a small, trainable memory to a frozen language model. The δ-mem paper reports large accuracy gains from this memory, and we wanted to know whether those gains carry over when it is combined with IterRet. The intended combination is that the evidence IterRet retrieves is written into δ-mem's memory, so it can influence the answer without being pasted into the prompt.

All experiments use **Qwen3-4B-Instruct-2507** as the language model unless stated otherwise. Qwen3-4B is a 4-billion-parameter instruction-tuned model. In IterRet it builds the graph, drives retrieval and answers the question. It is served with **vLLM**, a fast inference server. Early experiments ran on lab machines with 24 GB RTX 4090 GPUs; most later runs used single NVIDIA A100 80 GB GPUs rented through Brev, a cloud GPU service.

### 1.1 Benchmarks and metrics

**LoCoMo** is a benchmark of 10 very long two-person conversations, with 1,540 scored questions in four categories:
- **single-hop:** the answer is in one turn;
- **multi-hop:** the answer must be combined from several turns;
- **temporal:** questions about when something happened;
- **open-domain:** questions that need some world knowledge.

LoCoMo's adversarial category is excluded. Its correct answer is a refusal, which would reward a model for declining to answer.

**LoCoMo-4** is the first four conversations of LoCoMo, 584 questions. We use it for most comparisons because a full LoCoMo run takes about a day. A few early tests use only the first conversation (152 questions).

**MemoryAgentBench** is a benchmark suite for memory systems. We use four of its datasets:
- **LongMemEval (LME):** five chat histories of about 363,000 tokens each, with 60 questions per history, 300 in total. That is far longer than the model can read at once. Some early tests use one history and its first 20 questions.
- **EventQA:** questions about events in a long story, here in its 65,000-token version.
- **FactConsolidation:** questions where a fact is later changed and the model must give the latest version, here in its 32,000-token single-hop and multi-hop versions.

The δ-mem paper groups LongMemEval and EventQA into an **Accurate Retrieval (AR)** category, and FactConsolidation into a **Selective Forgetting (SF)** category.

**Qasper** is a question-answering benchmark over scientific papers. We use up to 200 papers.

**Metrics:**
- **F1** is the token-overlap F1 between the predicted and the reference answer, after Porter stemming (a standard way of reducing words to their root forms). It ranges from 0 to 1. The δ-mem authors' own evaluation code reports F1 as a percentage under a slightly different protocol, so their numbers (for example 39.75) are not on the same scale as ours (for example 0.471).
- **Judge accuracy** is the fraction of answers an LLM grader marks correct. It is LongMemEval's official metric, and it forgives differences of wording that F1 punishes.
- **EM** (exact match) and **substring EM** check whether the prediction equals, or contains, the reference answer.

**How comparisons are reported:** unless stated otherwise, every comparison is **paired**: two configurations are compared on the same questions. The 95% confidence interval (CI) comes from bootstrap resampling of the per-question score differences. A change is called **significant** when its 95% CI excludes zero. Running the same configuration twice (Section 5.7) differs by about ±0.015 F1, so smaller differences should be read as noise. Tests on 20–50 questions are small and only indicate a direction.

## 2. From the prototype to a working pipeline

### 2.1 The first prototype and early fixes

The first working prototype combined IterRet retrieval with δ-mem. It scored **0.276 F1** on full LoCoMo. A series of fixes raised this to **0.314**:

- **Ranking:** adding inverse-document-frequency weighting to how candidate passages are ranked, so that rare, informative words count more (0.294 → 0.302).
- **Answer prompt:** placing the instruction about time expressions immediately after the question, and removing a list of example time phrases that the model had begun copying into its answers. This raised temporal F1 from 0.243 to 0.323.
  - The same round of prompt changes added an instruction for yes/no questions to "start with Yes/No, then add a short phrase". That instruction hurt open-domain questions (−0.083): the scorer compares against one-word reference answers, so any added phrase cost precision. It was later removed.

**Offline diagnostics** shaped what came next:
- **Missing evidence is a ranking problem.** We scored passage-ranking methods against LoCoMo's annotated evidence turns.
  - Raw word overlap found the right turn in the top 12 for 47% of questions; adding stopword removal and IDF weighting raised this to 62%.
  - BM25, a standard search ranking, added nothing beyond IDF, and embedding similarity alone was worst.
  - 98% of the evidence turns that were missed still shared a content word with the question. So they were reachable, just ranked too low.
- **Refusing is not calibrated.** The model's decision to answer "I don't know" was unrelated to whether the evidence was actually present (correlation −0.03). It refused on about 27% of questions whose evidence it had, and answered about 70% of those it didn't. Refusing never scores on LoCoMo's four categories, so later prompts discourage it only through standard task instructions.
- **Temporal scores mostly reflect answer length.** Reference answers to temporal questions average 3.35 words, and only answers of 3–5 words can hold a full date. That length band scored 0.42–0.52 in every run, so the category's score moved with how often the model produced answers of that length.

### 2.2 Making δ-mem active, and ranking facets by meaning

Two problems surfaced next, one in δ-mem and one in retrieval. A parallel team working on the same code found them first; we then ported both fixes into our version.

**A masking bug had switched δ-mem off.** On the main code path (evidence in the prompt), δ-mem's measured contribution was exactly zero on every question. The cause was the attention mask used when the question was added after the evidence had been read: it marked every token as invalid, so δ-mem's correction was never applied. After the fix, δ-mem's correction was live on every question, at about 3.4% of the size of the attention output. **Making it live did not raise the score.**

**Facet ranking by meaning.** Facets used to be ranked by keyword overlap only. We added reciprocal-rank fusion with embedding similarity: each facet's ranks in the keyword list and in the embedding list are combined into one score. Facets with no keyword match at all are collapsed to the bottom. The parallel team measured +0.081 F1 on full LoCoMo from this, reaching 0.421. Our own version, without the parallel team's answer prompt, scored 0.414:

| Category | Ours | Parallel team |
|---|---|---|
| Multi-hop | 0.448 | 0.361 |
| Single-hop | 0.507 | 0.477 |
| Temporal | 0.222 | 0.404 |
| Open-domain | 0.143 | 0.173 |

The whole gap was on temporal questions, which the parallel team's prompt helped with date formatting.

**Most remaining errors were format, not retrieval.** We read the 46 zero-F1 answers on one conversation:
- 18 gave a relative date ("yesterday") where the reference had an absolute one ("5 July 2023");
- 9 used the first person ("my daughter" instead of "Melanie's daughter");
- several were paraphrases or numbers written as words;
- only about 8–10 were real retrieval or reasoning failures.

**A prompt-engineering ablation measured how much of this is formatting.** We added instructions to ground dates, use the third person and be concise. Full LoCoMo rose from **0.414 to 0.497**:
- temporal 0.222 → 0.433;
- single-hop 0.507 → 0.576, with answers shortening from 25.4 to 11.9 words on average;
- multi-hop and open-domain unchanged.

The instruction discouraging refusals barely fired (answers resembling refusals fell from 54 to 39). So the gain came from formatting, not from forcing guesses. Because these instructions are fitted to LoCoMo's answer style, we did not adopt them. Instead we moved date handling into the memory itself, which is the next change.

### 2.3 Resolving relative dates in memory

Conversation turns contain phrases like "last Friday". When the graph is built (and whenever it is loaded), these are now rewritten into absolute dates using the date of the conversation session, for example "yesterday" → "yesterday (7 May, 2023)". This is a transformation of the stored text. It never looks at questions or answers, and it works for any timestamped data.

On a paired 300-question test it raised temporal F1 from 0.502 to 0.785 (**+0.283**). That is larger than the gain from prompt instructions, and more defensible. The model copies dates reliably but does date arithmetic badly, so the arithmetic is done once, in the memory. Section 5.5 confirms the effect as an ablation.

### 2.4 The semantic top-up

The graph search in a round often reaches very little content. We added a **semantic top-up**: when the graph search in a round returns fewer than 8 new passages, the pipeline adds the closest unseen passages by embedding similarity, bypassing the graph. It adds to the graph results rather than replacing them.

**Capping the top-up:**
- The first version filled each round all the way to 25 passages. Because the graph search is thin in almost every round, this effectively replaced graph search with plain similarity search:
  - 67% of questions received 75 or more top-up passages over their rounds;
  - evidence rose from 35 to 51 passages per question;
  - open-domain F1 fell by 0.048.
- We therefore capped how many passages the top-up may add per round. On one conversation, a cap of 5, 10 or 15 scored 0.327, 0.371 and 0.367.
  - A cap of 5 starved multi-hop questions.
  - A cap of 15 helped multi-hop but hurt open-domain and temporal questions.
  - A cap of 10 was best or near-best in every category, at about 37 passages per question. It became the default.

Section 7 measures how much the system depends on the top-up.

### 2.5 Content-graph expansion, tested and rejected

We tested two extra retrieval channels taken from EM-LLM, a long-context memory method. Both expand outward from the passages a round has already found, without creating new episodes:
- **contiguity:** add the passages immediately before and after each passage found;
- **k-nearest neighbours:** add the passages most similar to each passage found.

On LoCoMo-4, against a baseline of 0.405:
- contiguity alone scored 0.392 (−0.013); it helped only temporal questions (+0.013);
- both channels together, capped, scored 0.395 (−0.010);
- uncapped, contiguity flooded the evidence (86 passages per question) and scored 0.327.

The graph plus top-up already retrieves about 36 relevant passages per question, so expansion mostly re-surfaced known evidence plus loosely related text, which diluted the answer model's attention. Both channels stay off.

### 2.6 Surprise-based episode segmentation

The graph's episodic layer, which groups turns into episodes, originally treated every turn as its own episode. Following EM-LLM, we added **surprise segmentation**:
- a small local language model reads the conversation;
- a new episode starts where the next text is surprising, meaning it has high next-token loss;
- a second step refines these boundaries by how similar the attention keys are within each segment.

We fixed two implementation errors in the module we adopted:
- it computed surprise at the wrong token position;
- in 16-bit arithmetic, the refinement step overflowed and merged everything into one episode.

**Tuning the threshold:** in dialogue, the token after every line break is the next speaker's name, which is always surprising. So the default threshold (1.5) put a boundary at every turn. On one 40-turn conversation, thresholds of 1.5, 2.5, 4.0 and 6.0 gave 40, 27, 7 and 1 episodes. At 4.0 the boundaries fell on real topic changes.

**Effect:** on Qasper (50 papers), surprise segmentation scored 0.335 against 0.355 for the per-passage episodes, which is within noise for 50 papers. We did not test it separately on LoCoMo.

### 2.7 How evidence is presented

On Qasper the evidence used to be shown in relevance order, mixed with LLM-written summary facts. On 50 papers this scored 0.355, against 0.436 for simply putting the whole paper in the prompt. Two changes closed that gap:
- showing only original passages: 0.401;
- also putting them in their original document order: **0.462**, equal to the whole paper.

On LoCoMo-4 the same change made no difference: 0.471 → 0.470, CI −0.020 to +0.019. Judge accuracy moved by +0.021, which is not significant. We kept it because it is simpler and helps on documents.

### 2.8 Run safety

One full run was silently invalid. A leftover server from an earlier run was still answering on the inference port, so every retrieval round failed and fell back to a fixed 6 passages, giving 0.295. The launch script now waits for the port to be free and checks that the served model is the expected one. The evaluation stops early if the first 15 questions almost all fall back.

## 3. Headline results with the final retrieval configuration

With these changes in place, we measured the pipeline on all three benchmarks.

| Benchmark | Result |
|---|---|
| Full LoCoMo (1,540 questions) | F1 **0.487**: multi-hop 0.435, temporal 0.579, open-domain 0.111, single-hop 0.513. Runs at about 70 questions per hour |
| LongMemEval (300 questions) | judge accuracy 0.480, F1 0.381, substring EM 0.313 |
| Qasper (200 papers) | F1 0.450, with 11.8 evidence passages per question |

## 4. A recent window for LongMemEval

On one LongMemEval history (20 questions), retrieval doubled judge accuracy compared with reading only the last 32,000 tokens of the history (0.25 → 0.50). Temporal questions went from 0 of 5 to 4 of 5 correct.

But retrieval lost **knowledge-update** and **preference** questions, which ask for the most recent value of something. So we tested adding a **recent window** (the last part of the history) to the retrieved evidence.

**Window taken from the end of the history:**
- sizes of 512, 1,024, 2,048 and 8,192 tokens scored 0.50, 0.45, 0.50 and 0.50, against 0.50 with retrieval alone;
- knowledge-update questions stayed at 1 of 3.

The likely cause: the questions are dated between March and November 2023, inside a history spanning several years. So the end of the history is not the state at the time of the question.

**Window ending at the question's date:**
- 512 tokens: 0.50; 2,048: 0.50; 8,192: 0.60 (+0.05, CI −0.15 to +0.25);
- knowledge-update questions improved from 1 of 3 to 2 of 3.

The same retrieval-only configuration scored 0.50 on one machine and 0.55 on another, so these differences are at noise level.

**Full 300-question test of the 8,192-token, date-aligned window:**
- judge +0.017 (CI −0.027 to +0.060, 24 questions better and 19 worse);
- F1 +0.011;
- preference questions +0.133 and knowledge-update +0.067, but a small loss on questions about what the user said (−0.044).

The overall gain is not significant, so the window is not part of the final configuration.

## 5. Component ablations

Each ablation below changes one thing from the final configuration and is run on LoCoMo-4 and, where relevant, on LongMemEval.

### 5.1 Retrieval rounds

The paper's central claim is that iterative retrieval helps. This had never been isolated, so we compared 5 rounds with 1.

- **LoCoMo-4:** one round lowered F1 from 0.470 to 0.345 (−0.125, CI −0.157 to −0.095). Multi-hop questions lost the most (−0.257).
- **LongMemEval:** judge accuracy fell from 0.480 to 0.297 (−0.183, CI −0.24 to −0.13).
  - With one round, 77 of the 300 questions ended with no evidence at all.
  - Even on the 223 that did get evidence, accuracy fell by 0.10.

Iteration is therefore the system's main source of accuracy. Section 6.2 maps the curve in more detail.

### 5.2 The AFC graph against plain vector search

To test whether the graph does better than ordinary embedding search, we replaced it with a **flat retriever**. The flat retriever returns the top-k passages by similarity, using the same embedding model and the same passages. k was set to IterRet's median evidence count, 36 on LoCoMo and 15 on LongMemEval.

- **LoCoMo-4:** the graph wins. F1 0.470 vs 0.412 (−0.058 for flat, CI −0.080 to −0.036). The gap is largest on multi-hop (−0.094) and single-hop (−0.054) questions.
- **LongMemEval:** no significant difference (judge −0.017, CI −0.063 to +0.030; F1 +0.019).
- **Cost:** the flat run took about 35 minutes, against about 11 hours for IterRet.

### 5.3 Experience bank, first version

All published IterRet numbers used an empty bank, because an early bank built from one conversation had hurt accuracy. We built a larger bank, offline, from 90 retrieval trajectories on LoCoMo conversations 5–10, which are not in the evaluation set. Building it took about an hour, and the bank file was 9.3 MB.

The bank made no difference:
- LoCoMo-4: F1 −0.003, CI −0.021 to +0.016.
- LongMemEval: judge accuracy −0.007, CI −0.047 to +0.033.

Since iteration might be recovering whatever the bank's hints would have found, we repeated the test with one retrieval round. It still had no effect: LoCoMo-4 0.200 → 0.204, LongMemEval judge +0.009.

A test with a larger or more varied bank was planned, but it needs training conversations from outside LoCoMo and was set aside. Section 6 explains why the bank had no effect, and what changed.

### 5.4 Bank cost

Building the bank took about an hour for 90 trajectories. At answer time, the bank adds one embedding lookup per planning or reflection step, to find the three rules closest to the current situation. Every new run records LLM calls, tokens and seconds per question. Retrieval with 5 rounds averaged 19.9 LLM calls per question on LoCoMo-4.

### 5.5 Relative-date resolution

Turning off date resolution lowered LoCoMo-4 F1 by 0.094 (CI −0.123 to −0.065). Almost all of the loss was in temporal questions, which fell from 0.617 to 0.207 (99 questions got worse, 7 got better). Other categories were unchanged. The paper's strong temporal results depend on this step.

### 5.6 Facet ranking: keywords only vs keywords plus meaning

The +0.081 from Section 2.2 was measured on an older configuration, so we re-measured it. Removing the embedding part of facet ranking made no measurable difference in the final configuration:
- LoCoMo-4: −0.010, CI −0.032 to +0.013 (multi-hop −0.028, not significant).
- LongMemEval: judge +0.017, CI −0.027 to +0.063.

**Checking for a bug:** to make sure the null result was not a broken switch, we compared which evidence was retrieved. The overlap between runs with and without fusion (Jaccard similarity, the shared fraction of retrieved passages) was 0.34. Two identical runs overlap by 0.45. So fusion does change what is retrieved; it just doesn't change the answers.

Ranking only applies when a cue reaches more than 15 facets. Most likely, the semantic top-up and later rounds now recover what the ranking used to decide.

### 5.7 Reproducibility

Running the identical configuration twice on LoCoMo-4 gave 0.485 vs 0.470 (+0.015, CI −0.002 to +0.032). 93 questions changed one way and 81 the other. The cause is nondeterminism in vLLM's batched inference. We treat ±0.015 F1 as run-to-run noise.

The retrieval graphs, on the other hand, rebuild identically on fresh machines. Two 1-round runs on graphs rebuilt on different instances gave the same answers and scores on every one of the 584 questions.

### 5.8 Full-conversation baseline

The simplest alternative to retrieval is to give the model the whole conversation. LoCoMo conversations are about 16,000–26,000 tokens long, so each one fits in Qwen3-4B's prompt when the server's context limit is raised to 32,768 tokens. We ran this baseline without δ-mem, on the same passages IterRet uses (with relative dates already resolved), so the only difference is how much of the conversation the model reads.

| System | LoCoMo-4 F1 | Passages in the prompt |
|---|---|---|
| Whole conversation, no retrieval, no δ-mem | 0.448 | all (about 16,000–26,000 tokens) |
| IterRet, no δ-mem | 0.435 | median 23 |
| IterRet + δ-mem (final configuration) | **0.471** | median 23 |

- **IterRet without δ-mem matches the whole conversation** (−0.013, CI −0.035 to +0.010) while reading a small fraction of it.
- **The final configuration beats the whole conversation by +0.023** (CI 0.000 to +0.049), just at the edge of significance.
- **By category, the gain comes from temporal questions** (+0.089, CI +0.037 to +0.141), with a smaller, non-significant gain on multi-hop (+0.044). On single-hop questions the two are tied (−0.009), and on open-domain they are identical. Since the whole-conversation prompt already had dates resolved, this is not only date handling: collecting the few relevant turns and putting them in order seems to help the model reason about time.

On LoCoMo, where every conversation fits in the model's window, retrieval's main benefit is a much shorter prompt at equal or slightly better accuracy. Its accuracy advantage would be expected to grow on histories that do not fit, as in Section 8.5.

## 6. The experience bank, rebuilt

### 6.1 What the first bank stored, and the rebuild

Since the bank had no effect, we read what it actually stored. Of its 898 planning and 898 reflection entries:

- **About 20%** were the same placeholder, "IF an ambiguous retrieval situation THEN proceed cautiously". The code wrote this placeholder whenever the model's output could not be parsed.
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

### 6.2 Bank v2 against the number of rounds

At one retrieval round, bank v2 helps on both benchmarks:

| Benchmark | Empty bank | Bank v2 | Change |
|---|---|---|---|
| LoCoMo-4, F1 | 0.201 | 0.297 | **+0.096** (CI +0.074 to +0.120) |
| LoCoMo-4, questions with no evidence | 236 of 584 | 120 | about half |
| LongMemEval, judge accuracy | 0.304 | 0.388 | **+0.084** (CI +0.037 to +0.130) |
| LongMemEval, F1 | 0.254 | 0.312 | +0.059 (CI +0.023 to +0.093) |
| LongMemEval, questions with no evidence | 77 | 33 | |

The old bank gave +0.004 in the same LoCoMo test, so the gain comes from the cleanup. The bank helps in two ways:
- **It halves the questions with no evidence.** Its planning rules steer the first round toward cues that actually reach content.
- **It improves answers even when both runs find evidence:** 0.339 → 0.396 on the 320 such LoCoMo questions.

We then measured the bank at 1, 2, 3 and 5 rounds on LoCoMo-4:

| Rounds | Empty bank | Bank v2 | Bank effect (95% CI) |
|---|---|---|---|
| 1 | 0.201 | 0.297 | +0.096 (+0.074 to +0.120) |
| 2 | 0.418 | 0.417 | −0.001 (−0.024 to +0.021) |
| 3 | 0.458 | 0.441 | −0.017 (−0.037 to +0.003) |
| 5 | 0.471 | 0.459 | −0.012 (−0.033 to +0.009) |

**The second round does most of the work.** Without a bank it doubles F1, from 0.201 to 0.418. Rounds 3 and 5 add 0.04 and 0.01.

**From two rounds on, the bank adds nothing.** By then iteration has already fixed the empty retrievals the bank was fixing: only 2 of 584 questions lack evidence at 2 rounds even with no bank. The bank is therefore a substitute for iteration, not an addition to it.

Even as a cost saving it loses: one round with the bank (0.297) is far below two rounds without it (0.418).

## 7. Top-up ablation

Section 6 showed that the bank helps exactly where retrieval comes back empty. The semantic top-up (Section 2.4) is the other mechanism that fills thin retrievals, and the logs showed it fires on almost every question:

| Rounds | Top-up passages added per question, empty bank | Questions where it fires | Added per question, bank v2 |
|---|---|---|---|
| 1 | 9.6 | 96% | 4.4 (fires on 44%) |
| 3 | — | — | 17.0 |
| 5 | 35.6 | 100% | 34.9 |

We therefore asked two things:
- How much does the system depend on the top-up?
- Can the bank take over its role?

We set the cap on passages added per round to 10 (the default), 5 (half) or 0 (none), and crossed this with an empty bank or bank v2, and with 1, 3 or 5 rounds. Everything else was kept the same.

### 7.1 Results

LoCoMo-4 F1. The number of questions that ended with no evidence is in brackets.

| Bank | Top-up cap | 1 round | 3 rounds | 5 rounds |
|---|---|---|---|---|
| Empty | 10 (full) | 0.201 (236) | 0.458 (0) | **0.471** (0) |
| Empty | 5 (half) | 0.141 (313) | 0.424 (0) | 0.452 (0) |
| Empty | 0 (none) | 0.019 (557) | 0.361 (61) | 0.377 (58) |
| Bank v2 | 10 (full) | 0.297 (120) | 0.441 (0) | 0.459 (0) |
| Bank v2 | 5 (half) | 0.277 (153) | 0.426 (1) | 0.455 (1) |
| Bank v2 | 0 (none) | 0.224 (251) | 0.365 (29) | 0.379 (28) |

### 7.2 What the results show

**The top-up is essential.**
- Without it, one round with an empty bank finds evidence for only 27 of 584 questions, and F1 collapses to 0.019.
- Even at five rounds, removing it costs 0.094 F1 (0.471 → 0.377, CI −0.121 to −0.067) and leaves 58 questions with no evidence.
- Halving it costs 0.059 at one round (CI −0.077 to −0.041) and 0.034 at three rounds (0.458 → 0.424, CI −0.055 to −0.013). At five rounds the cost shrinks to 0.019 (0.471 → 0.452, CI −0.041 to +0.002), which is not significant. Every extra round gives the graph search another chance to find what a smaller top-up misses.
- With half the top-up, no question is left without evidence at three or five rounds.

So the graph search alone reaches too little content, and a large part of the evidence comes from the similarity-based safety net. This matches Section 5.2: plain similarity search is competitive on its own.

**The bank partly replaces the top-up only when there is a single round.** At one round, bank v2 raises F1 by:
- +0.204 with no top-up (0.019 → 0.224, CI +0.178 to +0.233);
- +0.136 with half (0.141 → 0.277, CI +0.109 to +0.162);
- +0.096 with the full top-up.

The less top-up there is, the more the bank's planning rules matter. At three and five rounds the bank does not help even with no top-up (+0.004 and +0.002, neither significant), although it does halve the number of questions with no evidence.

**At five rounds, the top-up can be halved at little or no measurable cost**, with or without the bank:
- with bank v2: 0.459 → 0.455 (CI −0.023 to +0.016), cutting evidence per question by 22%;
- with an empty bank: 0.471 → 0.452 (CI −0.041 to +0.002).

With half the top-up, the bank makes no difference at three or five rounds (+0.001 and +0.003, neither significant). Neither half-top-up configuration beats the best one (0.471).

## 8. δ-mem

### 8.1 What δ-mem is

δ-mem attaches a small associative memory to each attention layer of a frozen model. The memory in each layer is a matrix S of size r × r, with r = 8, so 64 numbers per layer.

**Writing:** text is written into S as the model reads it, using a gated "delta rule". Each new write first erases what S currently stores along the new key's direction, then writes the new value.

**Reading:** when the model processes later text, S is read and used to compute small corrections to the attention queries and outputs. In the released adapter only these two corrections are active. The size of the correction is scaled by a fixed factor, the gain.

**Training:** only the small adapter that reads and writes S is trained; the base model's weights do not change. The paper trains three variants that differ in how often S is written: after every token (TSW), every sentence (SSW) or every message (MSW). We used the paper's released TSW adapter, which was trained on Qasper.

The δ-mem paper reports large gains on Qwen3-4B:
- LoCoMo 40.79 → 46.53;
- Accurate Retrieval 29.54 → 36.48;
- Selective Forgetting 14.37 → 15.88.

In the paper's setting, the whole conversation is both written into S and placed in the prompt.

We combined δ-mem with IterRet in three ways:

| Mode | Written into S | Placed in the prompt |
|---|---|---|
| **combined** | Retrieved evidence | Retrieved evidence |
| **hybrid** | Whole conversation | Retrieved evidence |
| **vanilla** | Whole conversation | Whole conversation (the paper's own setting) |

Answering has two phases. In Phase 1 the content is written into S. In Phase 2 the instruction and question are read, and also written into S unless that write is switched off, and then the answer is generated.

### 8.2 Can δ-mem carry the evidence on its own?

Our project's design says retrieved evidence should influence the answer only through S, not be pasted into the prompt. We tested this directly: evidence was written into S as normal, then removed from the prompt before the question was read.

- **LoCoMo, 23 questions:** removing the evidence from the prompt cost **0.259 F1** (CI −0.431 to −0.083).
- **LoCoMo-4:** S-only answering scored about 0.09–0.10 F1.

This matches the δ-mem paper's own ablation without context, where accuracy fell from about 46–51% to 8%.

Two further tests showed S cannot be pushed to carry the evidence:
- **Capacity:** S has only 8 independent directions per layer, and about 12 evidence writes already exceed them.
- **Gain sweep:** we scaled δ-mem's correction by 1, 2, 4 and 10 times. The correction grew in proportion, but F1 did not recover. At 10 times, generation broke down into repeated tokens.

So evidence stays in the prompt, which is why "combined" mode writes the same evidence into both.

### 8.3 Smaller δ-mem checks

- **Write granularity:** writing evidence into S once per passage (averaged) or once per token made no difference (paired, 380 questions: +0.0005, CI −0.011 to +0.011), even though 37% of answers changed.
  - An earlier bug had made every run write per token regardless of setting: evidence was written with a "system" role, which the code excludes from per-passage writes.
  - On LongMemEval (20 questions), per-token writing also matched per-passage writing.
- **Gain off:** setting the gain to zero (δ-mem disabled at answer time) on LongMemEval (20 questions) gave judge 0.55, against 0.50 with δ-mem on, which is within noise.

### 8.4 Why S does not act as memory here: the training regime

The released adapter was trained in a specific way: S is written from older messages while the model attends only to the most recent ones, so S and the visible text never overlap. In combined mode, S and the prompt hold the same evidence. The adapter was never trained for that.

**Retraining:** we retrained the adapter on 910 Qasper training papers:
- the training mixed in examples with the context removed;
- it started from the released weights;
- the evidence budget was 1,024 tokens (1,536 ran out of memory on a 24 GB GPU).

On 200 Qasper papers, with evidence capped at 1,024 tokens:
- the base model without δ-mem scored 0.369;
- the released adapter scored 0.374;
- the retrained adapter scored 0.424 (**+0.050** over released, CI +0.019 to +0.083).

Two probes showed this gain is not memory:
- **S-swap:** writing a different paper into S changed nothing (50 papers: 0.312 with another paper vs 0.358 with the right one, within noise for 50 papers; released adapter 0.328 vs 0.306).
- **No question write:** turning off the Phase-2 write of the question into S removed the gain (0.387 retrained vs 0.378 released, +0.009).

So the gain comes from the question being written into S, which shifts the answer style toward Qasper's (longer answers, more "unanswerable"). It is not stored evidence. Without the 1,024-token cap (about 13 passages), retrained and released scored the same.

### 8.5 Whole histories longer than the model's window

The case where δ-mem should matter most is a history too long to read at once. We tested it on one LongMemEval history (about 400,000 tokens, 20 questions):

| Setup | Judge accuracy |
|---|---|
| Whole history streamed into S, plus the last 32,000 tokens in the prompt | 0.25 |
| Last 32,000 tokens only | 0.25 (18 of 20 answers identical) |
| Retrieval, evidence in S and prompt (combined) | 0.50 |
| Retrieval, whole history in S (hybrid) | 0.50 (same as combined) |

Streaming the whole history into S added nothing. A smaller 8,192-token window with S scored 0.10, against 0.15 with the gain set to zero.

### 8.6 Reproducing the δ-mem paper

We then ran the authors' own evaluation code to check whether the paper's results reproduce.

**LongMemEval on a 24 GB GPU, 64,000-token window** (the paper used about 258,000), 300 questions:
- δ-mem 9.67 vs base 10.00 substring EM (−0.33, CI −2.33 to +1.67);
- EM +1.33 and F1 +0.71, neither significant;
- only 18 of 300 answers identical;
- δ-mem declined to answer far less often (66 vs 194 times) and gave shorter answers.

**Answer inside the window:**
- **EventQA, 65,000 tokens, 500 questions:** 82.6 vs 80.4 (+2.2, CI −0.2 to +4.6). F1 +2.0 is significant (CI +0.5 to +3.7).
- **FactConsolidation, 32,000 tokens:** single-hop 51 vs 49 (not significant); multi-hop 4 vs 4.

So δ-mem is at most a small aid to attention when the answer is already in the prompt.

**Attention mask:** our fix to δ-mem's attention mask (Section 2.2) does not affect the authors' setting. Their code uses FlashAttention, which never passes a mask: none of 2,592 calls received one, and the original and fixed code gave identical answers on 60 of 60 questions.

**On an A100 80 GB, with the paper's settings:**
- **LoCoMo, full history:** **reproduced.** Without δ-mem 39.75, with δ-mem 45.97 (+6.22, CI +4.62 to +7.73), close to the paper's 40.79 → 46.53.

| Category | Without δ-mem | With δ-mem |
|---|---|---|
| Multi-hop | 37.6 | 35.3 (the paper reports a gain, 38.4 → 42.1) |
| Temporal | 30.8 | 35.4 |
| Open-domain | 10.8 | 14.7 |
| Single-hop | 47.2 | 57.2 |

  δ-mem's answers are much shorter (6.3 vs 11.2 words on average) and it almost never declines (2 refusals vs 55). Since F1 rewards short answers and penalises refusals, part of the gain is answer style.
- **LongMemEval, 128,000-token window, 300 questions:** substring EM 15.0 → 16.3, EM 6.7 → 9.0, F1 17.4 → 19.6. All three are in the expected direction, but none is significant. The larger window raised both arms from about 10. The paper's +7 AR figure averages four datasets, so it is not directly comparable.

**A reproducibility issue in the authors' code:** it never resets δ-mem's state between questions, so each answer can depend on which questions came before. A run restarted halfway matched an uninterrupted run on only 6 of 50 answers (with the same accuracy). Two uninterrupted runs matched on all 60. We did not run the confirming tests.

**Memory span:** with δ-mem writing once per passage, a 32,000-token window covers about 110 of 1,260 passages in a LongMemEval history. A 5-question check gave 0 correct answers, so this is a smoke test only.

### 8.7 δ-mem inside IterRet, final measurements

On LoCoMo-4, with retrieval fixed at 5 rounds:

| Setup | F1 | vs no δ-mem |
|---|---|---|
| No δ-mem | 0.435 | — |
| δ-mem, combined | 0.471 | **+0.036** (CI +0.019 to +0.054) |
| δ-mem, hybrid | 0.472 | **+0.037** (CI +0.019 to +0.055) |

**δ-mem gives a small, consistent gain inside IterRet.** It is about the size of the Qasper gain in Section 8.4.

**Writing the whole conversation into S (hybrid) adds nothing over writing only the evidence (combined):** +0.001, CI −0.009 to +0.009. The same holds on Qasper, where hybrid and combined scored 0.352 and 0.335 on 50 papers. If S were acting as a store of the conversation, the extra content would help questions whose answer retrieval missed. It does not. Together with Sections 8.2–8.5, this indicates that S is not working as a memory of content in our setting. Its benefit looks more like a learned adjustment to how the model answers.

**A performance fix made the hybrid test feasible.** In hybrid mode the code rebuilt S from the whole conversation for every question, and it re-tokenised the entire conversation prefix for every chunk it wrote. The cost grew roughly with the square of the conversation length, and on the longest LoCoMo conversations throughput fell to about 14 questions per hour. Since S depends only on the conversation, we now build it once per conversation, save a copy, and reload that copy for each later question. This produces the same answers, apart from the GPU nondeterminism in Section 5.7 (276 of 286 answers identical), and the run takes about 5 hours instead of more than 50.

We did not run vanilla mode inside our pipeline on LoCoMo. The authors' own code had already reproduced the paper's full-context gain, and vanilla mode cannot reuse the saved S, so a full run would have taken several days.

## 9. Tests not completed

- **LongMemEval scored by the official LLM judge, authors' code:** blocked by lack of disk space for the judge model on the 24 GB machine. Our own judge accuracy is reported instead.
- **A larger, more varied experience bank:** needs training conversations from outside LoCoMo. Given Section 6.2, it is unlikely to change the conclusion at two or more rounds.
- **Confirming the authors' state-reset issue** (Section 8.6): not run.
- **Vanilla mode inside IterRet on LoCoMo:** not run (Section 8.7).

## 10. Final configuration

**Retrieval (IterRet):**
- the AFC graph built by the same model, with relative dates rewritten into absolute dates and surprise-based episodes;
- **5 retrieval rounds;**
- **semantic top-up on:** triggered below 8 new passages, adding up to 10;
- **empty experience bank;**
- facet ranking with keyword and embedding fusion. This has no measurable effect and is kept as the default;
- content-graph expansion off.

**Evidence:** original passages only, in their original order. No recent window.

**Answering:** Qwen3-4B-Instruct-2507 with δ-mem in **combined** mode, using the released adapter. The standard LoCoMo answer prompt is used, without the LoCoMo-specific formatting instructions.

**Results:**

| Benchmark | Result |
|---|---|
| LoCoMo-4 | F1 **0.471** (0.435 without δ-mem) |
| Full LoCoMo, retrieval configuration of Section 3 | F1 0.487 |
| LongMemEval, 300 questions | judge accuracy 0.480 |
| Qasper, 200 papers | F1 0.450 |

**Against the baselines (Qwen3-4B-Instruct-2507, LoCoMo-4, 584 questions).** Every row uses the same date-resolved passages. The last column is the final configuration's F1 minus the row's F1, paired by question, with a 95% bootstrap interval.

| System | F1 | Multi-hop | Temporal | Open-domain | Single-hop | Passages read (median) | Final config. minus this row |
|---|---|---|---|---|---|---|---|
| Flat top-36 similarity search + δ-mem | 0.412 | 0.375 | 0.551 | 0.075 | 0.402 | 36 | **+0.059** (+0.035 to +0.083) |
| IterRet, no δ-mem | 0.435 | 0.411 | 0.572 | 0.069 | 0.424 | 23 | **+0.036** (+0.020 to +0.055) |
| Whole conversation, no retrieval, no δ-mem | 0.448 | 0.395 | 0.508 | 0.108 | **0.476** | all | +0.023 (0.000 to +0.049) |
| **IterRet + δ-mem (final configuration)** | **0.471** | **0.439** | **0.597** | **0.108** | 0.467 | 23 | — |

- The final configuration is ahead of all three baselines. The lead over flat similarity search and over IterRet without δ-mem is significant; the lead over the whole conversation is at the edge of significance.
- The whole conversation is still the best on single-hop questions (0.476 vs 0.467). The final configuration's advantage comes from temporal (+0.089 over the whole conversation) and multi-hop (+0.044) questions.
- The final configuration reads a median of 23 passages, fewer than flat search's 36 and a small fraction of the whole conversation.

| Setting | Value |
|---|---|
| Rounds | `ITERRET_MAX_ITERATIONS=5` |
| Top-up trigger | `ITERRET_FALLBACK_TOPUP_MIN=8` |
| Top-up cap | `ITERRET_FALLBACK_TOPUP_ADD=10` |
| Bank | no `ITERRET_BANK_PATH` |
| Date resolution | `ITERRET_RESOLVE_DATES=1` |
| Evidence layers | `WORKMEM_EVIDENCE_LAYERS=episodic` |
| Evidence order | `WORKMEM_EVIDENCE_ORDER=document` |
| δ-mem mode | `WORKMEM_OSAM_MODE=combined` |
| Formatting instructions | `OSAM_PROMPT_ENGINEERING=0` |

**Cheaper alternatives,** in order of preference:
- **2 rounds, empty bank** (0.418): fewer than half the retrieval calls.
- **5 rounds, bank v2 and half top-up** (0.455): 22% less evidence for the answer model to read.
- **1 round with bank v2** (0.297): only if a single retrieval call is a hard constraint.

## 11. Summary of findings

1. **Iteration is the main source of accuracy.** One round to two roughly doubles F1 (0.20 → 0.42); rounds 3–5 add about 0.05 more.
2. **The semantic top-up is essential.** Removing it costs 0.09 F1 even at five rounds and leaves 1 question in 10 with no evidence. The graph search contributes on multi-hop questions (it beats flat search by 0.06 on LoCoMo), but it is not sufficient on its own.
3. **The experience bank helps only when retrieval is limited to one round.** Once its unusable rules were removed, it gives +0.10 F1 at one round, and up to +0.20 when the top-up is also removed. With two or more rounds it adds nothing.
4. **Relative-date resolution** accounts for most of the temporal-question performance (+0.41 on that category). It is a better fix than prompt instructions, which can add +0.08 F1 overall but are fitted to LoCoMo's answer format.
5. **Facet-ranking fusion, content-graph expansion and a recent window** do not improve the final configuration.
6. **Evidence must stay in the prompt.** δ-mem's 64-number memory per layer cannot carry it (−0.26 F1 without it).
7. **δ-mem's gains reproduce in the setting the paper uses,** but part of that gain is answer style, and it does not reproduce on LongMemEval. Inside IterRet it adds a consistent +0.04 that does not depend on what is stored in S. Retraining the adapter gives a larger gain only through the question written into S.
8. **Against giving the model the whole conversation,** the final configuration is ahead by +0.023 F1 on LoCoMo, mostly on temporal questions, while reading a median of 23 passages instead of the full conversation.
9. **The pipeline is reproducible** to within ±0.015 F1, and the graphs rebuild identically.

*Results data: `cached_results/` (stage folders `stageA`–`stageF`, Qasper `lb_qasper_*`, LongMemEval `mab_*`, authors'-code results in `mab_official/`). Code: the `del-mem` repository, `main` branch.*
