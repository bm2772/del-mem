# Test plan — IterRet paper revision + δ-mem questions

Created 2026-10-20. Motivated by the two reviews of the IterRet paper (both ask
for component ablations, more benchmarks / another model family, implementation
detail + code; reviewer 2 asks about experience-bank cost, conflicts and scale)
and by the open δ-mem questions. GPU times are rough, for one 24 GB RTX 4090.

Terminology: the paper's Anchor–Facet–Content (AFC) graph is the code's
cue–tag–content (CTC) graph (anchor = cue, facet = tag). "LoCoMo-4" = the first
4 conversations (584 questions); "LME" = MemoryAgentBench LongMemEval
(`longmemeval_s*`, 5 histories × 60 questions, ~363k tokens each).

Status legend: ✅ done · ⏳ queued/running · 🔧 code ready, needs a run ·
⛔ blocked · ✏️ needs code

## Stage 0 — running or blocked

| # | Test | Why | Status | How |
|---|---|---|---|---|
| 0.1 | EventQA 65k (500 q): base vs δ-mem, authors' harness | δ-mem claim where the answer IS in the 64k window | ✅ δ-mem 82.6 vs base 80.4 (+2.2, CI −0.2..+4.6; F1 +2.0, CI +0.5..+3.7) | `MAB_SOURCE=eventqa_65536 bash scripts/run_mab_official.sh` |
| 0.2 | Fact consolidation 32k (sh, mh): base vs δ-mem | second category of the paper (selective forgetting), fits fully | ✅ sh 51 vs 49 (+2, n.s.); mh 4 vs 4 | `MAB_SOURCE=factconsolidation_sh_32k …` |
| 0.3 | δ-mem with the original token-mask logic, LME 1 history | confirm our mask fix is inert in the authors' setup (FlashAttention passes no mask) | ✅ mask never reached (attention_mask=None in all 2,592 calls); legacy == fixed re-run, 60/60 identical | `DELTAMEM_LEGACY_TOKEN_MASK=1 MAB_MAX_TEST_SAMPLES=1 ARMS=deltamem bash scripts/run_mab_official.sh` |
| 0.4 | Official LLM-judge re-scoring of LME base vs δ-mem (300 q) | LME's official metric is an LLM judge, not substring match | ⛔ disk space for the judge model | `DOWNLOAD_JUDGE=1 bash scripts/judge_mab_longmemeval.sh` |

## Stage A — settle IterRet's final configuration (before any ablation)

| # | Test | Why | Status | How |
|---|---|---|---|---|
| A1 | Passages-only + chronological evidence on LoCoMo | +0.107 on Qasper; LoCoMo still uses relevance order + LLM facts | ✅ neutral on LoCoMo-4 (584 q paired): F1 0.4711 → 0.4704 (−0.001, CI −0.020..+0.019), judge 0.711 → 0.731 (+0.021, CI −0.010..+0.053); multi-hop +0.044 F1 (n.s.). Same retrieval cost (19.9 LLM calls/q). `cached_results/stageA/` | `WORKMEM_EVIDENCE_LAYERS=episodic WORKMEM_EVIDENCE_ORDER=document WORKMEM_MAX_SAMPLES=4 WORKMEM_OUTPUT_FILE=… bash scripts/run_pipeline.sh` |
| A2 | IterRet evidence + recent window (LME) | retrieval lost knowledge-update/preference q's (need the latest state) to the window | ✅ no gain at any size (1 history, 20 q, paired, judge): evidence only 0.50; +512 tok 0.50 (identical verdicts); +1024 0.45; +2048 0.50; +8192 0.50. Knowledge-update 1/3 throughout. Likely cause: questions are dated 2023/03–11 inside a multi-year history, so the history's last tokens are not the state at question time. Date-aligned follow-up (window ends at the question's date, `MAB_RECENT_ALIGN=question_date`; Brev A100, `*_A2brev*`): evidence only 0.55; +512 0.50; +2048 0.50; +8192 0.60 (+0.05, CI −0.15..+0.25, 3 wins / 2 losses; knowledge-update 1/3 → 2/3, temporal 4/5 → 3/5). Noise-level at n=20; same-code evidence-only differs 0.50 vs 0.55 across machines, so compare within a machine only. Keep evidence-only; the 8192 date-aligned window is the only candidate worth testing at scale (B2). `cached_results/stageA/` |

## Stage B — headline numbers (final configuration)

| # | Test | Why | Status |
|---|---|---|---|
| B1 | Full LoCoMo (1,540 q) | headline must reflect dates-in-memory + final evidence format | ✅ 1,540 q (10 conversations), final config (passages only, chronological), Brev A100: F1 **0.487**, 0 skipped; multi-hop 0.435, temporal 0.579, open-domain 0.111, single-hop 0.513. Conversations 1–4 vs A1 (same config, other machine): +0.015 (CI −0.001..+0.032), i.e. run-to-run noise. ~70 q/h. `cached_results/stageB/` |
| B2 | Full LME (300 q): retrieval vs recent window, judge | strongest generalisation evidence (histories ≫ window); only 20 q so far | ✅ 300 q (5 histories), Brev A100, paired: evidence only judge 0.480 / F1 0.381 / subEM 0.313; +8192-tok window ending at question date judge 0.497 / F1 0.391 / subEM 0.327 (judge +0.017, CI −0.027..+0.060, 24 vs 19 wins; F1 +0.011, CI −0.017..+0.039). Gains where the latest state matters (preference +0.133, CI 0..+0.30; knowledge-update +0.067), small losses on single-session-user (−0.044). Not significant overall; graph build ~21 min/history on A100. `cached_results/stageB/` |
| B3 | Qasper, all 200 papers | document QA; 50 papers give ±0.07 CIs | ✅ 200 papers, final config (passages only, paper order; released adapter), Brev A100: F1 0.450, 0 skipped, 11.8 evidence passages/q. `cached_results/stageB/` |

## Stage C — component ablations (main reviewer request)

Each changes ONE thing from the final configuration; run on LoCoMo-4 and LME.
File names get a suffix automatically in `run_mab.sh`; for LoCoMo name
`WORKMEM_OUTPUT_FILE` per ablation.

| # | Ablation | Why | Status | Switch |
|---|---|---|---|---|
| C1 | 1 retrieval round vs 5 | the paper's core claim (iteration helps), never isolated | ✅ iteration clearly helps. LoCoMo-4 F1 0.470 → 0.345 (−0.125, CI −0.157..−0.095; multi-hop −0.257); LME judge 0.480 → 0.297 (−0.183, CI −0.24..−0.13), F1 −0.127. With 1 round 77/300 LME questions end with no evidence; on the 223 with evidence judge still −0.10 (CI −0.17..−0.04). Baselines A1 / B2 (other machines). `cached_results/stageC/` | `ITERRET_MAX_ITERATIONS=1` |
| C2 | AFC graph vs plain embedding top-k (same encoder, same passages, matched size) | does the graph beat ordinary vector search? | ✅ k = IterRet's median evidence count (36 LoCoMo, 15 LME). LoCoMo-4 F1 0.470 → 0.412 (−0.058, CI −0.080..−0.036; multi-hop −0.094, single-hop −0.054); LME no difference: judge 0.480 → 0.463 (−0.017, CI −0.063..+0.030), F1 +0.019 (n.s.). Flat retrieval run took ~35 min total vs ~11 h. `cached_results/stageC/` | `RETRIEVER=flat FLAT_TOP_K=<IterRet's median evidence count>` |
| C3 | experience bank: bootstrapped (held-out) vs empty | R1: contribution; R2: cost/conflicts. A 1-conversation bank previously hurt; all published runs use an empty bank | ✅ bank from 90 trajectories on conversations 5–10 (~1 h to build, 9.3 MB): no effect. LoCoMo-4 vs D2 (same machine) F1 −0.003 (CI −0.021..+0.016); LME vs B2 judge −0.007 (CI −0.047..+0.033). No longer hurts, but adds nothing. `cached_results/stageC/` | `bash scripts/run_c3.sh` (`ITERRET_BANK_PATH=…`) |
| C4 | relative-date resolution on/off | R1 praises temporal results; much of that comes from this step | ✅ LoCoMo-4 vs D2 (same machine): F1 −0.094 (CI −0.123..−0.065), almost all from temporal 0.617 → 0.207 (−0.410, 99 losses / 7 wins); other categories unchanged. `cached_results/stageC/` | `ITERRET_RESOLVE_DATES=0` |
| C5 | facet ranking keyword-only vs keyword+meaning | +0.081 measured on an older config; re-measure | ✅ no measurable effect in the final config. LoCoMo-4 vs D2 F1 −0.010 (CI −0.032..+0.013; multi-hop −0.028 n.s.); LME vs B2 judge +0.017 (CI −0.027..+0.063). The earlier +0.081 does not carry over. `cached_results/stageC/` | `DISABLE_TAG_EMBEDDER_FUSION=1` |
| C3b | experience bank at 1 retrieval round: empty vs held-out bank, same machine | does the bank help when iteration can't recover what it hints at? (C3 was only tested at 5 rounds) | ✅ no effect at 1 round either. LoCoMo-4 F1 0.200 → 0.204 (answered-paired +0.004, CI −0.006..+0.014); LME judge +0.009 (CI −0.014..+0.037), F1 +0.000. Bank does not help even when iteration is removed. Note: this machine's 1-round LoCoMo-4 has 237/584 no-evidence questions (C1: 0.345 overall), so the rebuilt graphs differ; compare within stage F only. `cached_results/stageF/` | `ITERRET_MAX_ITERATIONS=1 [ITERRET_BANK_PATH=…]` |
| C3c | larger / more diverse bank | C3's bank used the only 6 held-out LoCoMo conversations; more data might help | ✏️ needs a source beyond LoCoMo (e.g. LME histories, MSC); run after C3b shows whether the bank can help at all | — |
| C3d | rebuilt bank (v2): unparseable distillations dropped (were stored as "IF … THEN proceed cautiously", ~20% of the old bank), experiences must name an IterRet action (cue_to_tag / tag_to_content / content_to_cue_tag / exclude_tags; keep / new_gaps / next_query / stop), near-duplicate rules removed (MiniLM cos ≥ 0.92) | the old bank's content was mostly placeholders and generic advice naming no action | ⏳ bench-gpu11 after H: build v2 on conversations 5–10; LoCoMo-4 1 round (vs C1r same machine) and 5 rounds (vs H combined); LME 1 round | `EVAL_MODULE=deltamem.workmem.build_heldout_bank` then `ITERRET_BANK_PATH=…v2.json` |
| C5b | facet fusion: switch audit | C5 showed no F1 change; check it is not a bug | ✅ no bug found. Switch is live (embedder attached in both LoCoMo and LME runners). C5 vs D2 evidence overlap (Jaccard) 0.34, vs 0.45 between two identical-config runs: fusion does change retrieval, but F1 is unchanged. Not logged: how often the 15-tag cap actually binds | — |
| C6 | evidence presentation | free from A1 (LoCoMo) / done on Qasper | ✅ Qasper | — |

## Stage D — generalisation and reproducibility

| # | Test | Why | Status |
|---|---|---|---|
| D1 | Second model family (Llama-3.1-8B / Mistral-7B) for graph, search and answering | R1: another LLM family; R2: justify model choice | 🔧 `WORKMEM_ANSWER_BACKEND=vllm` (served model answers, no δ-mem) + Qwen-without-δ-mem reference arm; `D1_MODEL=<hf repo> bash scripts/run_d1.sh` (Llama/Mistral are gated: `hf auth login` first) |
| D2 | Same configuration twice (LoCoMo-4) | R2 doubts reproducibility; quantify run-to-run noise (vLLM nondeterminism) next to released cached graphs | ✅ final config re-run (Brev A100, same machine as C3–C5) vs A1 (resiliente): F1 0.485 vs 0.470 (+0.015, CI −0.002..+0.032), 93/81 questions differ in each direction; B1's conversations 1–4 gave 0.486. Run-to-run / machine noise ≈ ±0.015 F1. Use D2 as the same-machine baseline for C3–C5. |
| D3 | Cost: LLM calls / tokens / seconds per question; graph-build cost | R2: cost and scaling | 🔧 recorded in every new run; `python3 scripts/cost_report.py --results … --graphs …` |

## Stage E — remaining δ-mem questions (lower priority)

| # | Test | Why | Status |
|---|---|---|---|
| E1 | Retrained adapter (w1024) vs base model, Qasper 200 | beat the released adapter by +0.05, never compared with plain Qwen | ✅ cap 1024, same machine: base 0.369, w1024 0.412 (+0.043, CI [+0.008,+0.078]). Released (uncapped, B3) 0.450 — not same cap, so w1024 vs released is unresolved |
| E2 | S memory span with per-passage (message_mean) writes | span (~5 writes) measured only with token writes | ✅ ran 5 LME q, 32k window covers ~110 of ~1260 passages; 0/5 judge-correct, mean Δo/o ≈0.035. Smoke-level only |

## Stage F — δ-mem paper reproduction (A100 80 GB)

Paper (arXiv 2605.12357, Table 1, Qwen3-4B-Instruct, TSW): LoCoMo avg 40.79 → 46.53; MemoryAgentBench AR 29.54 → 36.48; SF 14.37 → 15.88.

| # | Test | Status |
|---|---|---|
| R1 | Authors' LoCoMo harness (`deltamem.eval.locomo_delta`, full history), base vs TSW | ✅ **reproduced.** 1,540 q: base 39.75 vs TSW 45.97 (+6.22, CI +4.62..+7.73); paper 40.79 → 46.53. Per category base/TSW: multi-hop 37.6/35.3 (paper 38.4/42.1), temporal 30.8/35.4, open 10.8/14.7, single 47.2/57.2. δ-mem answers are shorter (6.3 vs 11.2 words) and almost never refuse (2 vs 55 refusal-style answers), so part of the gain is answer style |
| R2 | Authors' MemoryAgentBench harness, LongMemEval S*, 128k window (we only fit 64k before), base vs TSW | ✅ 300 q: substring EM 15.0 → 16.3 (+1.3, CI −2..+5); EM 6.7 → 9.0 (+2.3, CI 0..+5); F1 17.4 → 19.6 (+2.2, CI −1..+5). Not significant; 128k raised both from ~10 (64k). Paper's AR +7 averages 4 datasets, not directly comparable |

## Order

1. Stage 0 (running) → 0.4 when disk is freed.
2. A1, A2 → B1–B3 → C1, C2, C4, C5 (+ C3 once built) → D1, D2 → E1, E2.

Total ≈ 150 GPU-hours. Minimum set answering both reviews: A1, B1, B2, C1, C2, C3, C4, D1.

## δ-mem reproducibility note (found 2026-10-20)

The authors' harness never resets δ-mem's state between questions
(`reset_delta_state=False`). A run restarted mid-way agreed with an
uninterrupted run on only 6/50 answers (same accuracy), while two uninterrupted
runs agreed 60/60: δ-mem's answers depend on which questions were processed
before. Pending (not run, by request): base-model re-run and a reset-per-question
δ-mem run to confirm.

## Results so far that feed the revision

- Tag-layer meaning+keyword fusion: +0.081 F1 full LoCoMo (other team, run 12a→12b).
- Date resolution in memory: temporal +0.283 (paired 300 q).
- Evidence presentation (Qasper 50): 0.355 → 0.462 (= whole paper 0.458).
- LME (20 q): retrieval doubles judge accuracy vs recent window (0.25 → 0.50).
- Experience bank: a 1-conversation bank hurt LoCoMo; every published number uses an empty bank.
- δ-mem vs base, authors' harness, LME 300 q, 64k window: no accuracy difference
  (substring 9.67 vs 10.00, CI −2.33..+1.67); δ-mem refuses far less (66 vs 194).
