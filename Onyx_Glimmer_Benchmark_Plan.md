# Onyx and Glimmer benchmark plan

*Engineering roadmap, 29 December 2026*

Compare a private AI appliance running Muse Glimmer 1.5 30B FP8 on two Radeon AI PRO R9700 GPUs with published Toryx STRATUM results.

> **First decision**
>
> Start with 2WikiMultiHopQA. Give Glimmer the correct passages first, then add distractors. The score difference helps decide whether to improve how the model answers or how the system selects evidence.

## Five tests in development order

| Benchmark | Capability | Toryx | Target | Metric |
| --- | --- | ---: | ---: | --- |
| 1. 2WikiMultiHopQA | Link related facts | 86.3% | 90% | Exact match |
| 2. HotpotQA | Compare sources | 69.0% | 75% | Exact match |
| 3. MuSiQue retrieval | Find supporting text | 82.7% | 87% | Recall@5 |
| 4. MuSiQue QA | Follow longer chains | 55.0% | 65% | Exact match |
| 5. EnterpriseRAG-Bench | Search a full archive | 86.75 | 90+ | Overall score |

The targets are proposed milestones. No local benchmark results are available yet. Stretch goals are 70% exact match on MuSiQue QA and 93 points on EnterpriseRAG-Bench.

## How to interpret the comparisons

1. **Fixed passages.** In tests 1, 2 and 4, Toryx supplied all necessary evidence among roughly 35 to 45 passages, then selected up to ten. Its adapted Glimmer 30B ran in BF16 on an A100. We will use a different checkpoint, precision and hardware.

2. **Retrieval.** Test 3 measures the share of relevant passages in the top five. Toryx used 1,000 questions and a research-only embedding model. Match the corpus and scoring procedure before comparing retrieval quality.

3. **Complete system.** Test 5 evaluates the full product on 500 questions. The leaderboard identifies Toryx as a local open-weight system. Its exact model configuration remains unconfirmed.

Toryx has not published the complete per-question records for its fixed-passage study. Treat its results as reference points. Use identical inputs for direct comparisons between your own versions.

**Sources**

[Toryx STRATUM paper](https://arxiv.org/abs/2611.39207) (Tables 2 to 4 and Appendix C.4), [Toryx KMS retrieval study](https://toryx.ai/kms) and the [EnterpriseRAG-Bench leaderboard](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard).

## Phases 0 and 1. Start with 2WikiMultiHopQA

Can Glimmer link two facts when the right passages are present? The first experiment isolates the answering model before adding Onyx search.

### Freeze the test conditions

1. **Verify the endpoint.** Record the exact FP8 repository, revision, tokenizer, vLLM build, ROCm version and GPU configuration. Check a plain answer, a single tool call, two streamed tool calls and a follow-up turn. Save the raw responses.

2. **Separate development and testing.** Draw 200 development and 300 disjoint held-out questions from [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop). Stratify by question type. Freeze the IDs, seed, passage order and reference answers before tuning.

3. **Prepare the candidate pools.** Retain all supporting passages and supplied distractors. Add similar, unrelated passages until each pool has about 35 entries. Hide relevance labels and use the same pool for every selection method.

### Run five variants on the same questions

| ID | Input to Glimmer | What the comparison reveals |
| --- | --- | --- |
| A | Reference evidence only | Can Glimmer answer when retrieval succeeds? Use this as a diagnostic reference. |
| B | All candidate passages | Compare with A to estimate how distracting extra passages are. |
| C | Top 10 by embedding | Check whether similarity search preserves both links in the chain. |
| D | Top 10 by cross-encoder | Rescore the same pool. Compare D with C to isolate reranking. |
| E | Up to 10 chosen by an agent | Find the intermediate entity, then look for the second link. Compare with D at the same final passage limit. |

> **Decision rule**
>
> If A falls short of 90% exact match, inspect answer formatting and reasoning first. If A is strong but D loses a required passage, improve retrieval. Keep E only if the gain justifies its extra model calls.

Fix the answering prompt, decoding and output cap across variants. Use the dataset scorer. For the final test, lock the selected configuration and compare it with the baseline once. Record the 1,838-token Toryx mean alongside the proposed 2,500-token final prompt budget.

**Measure the cost of selection.** Run B through E on the same development questions. Compare the number of correct answers gained and lost by question ID. Record p95 latency in the [results worksheet](#results-worksheet) and keep search counts in the run log.

## Phases 2 and 3. Find the missing evidence

Use HotpotQA to test how an agent divides a question. Then switch to MuSiQue retrieval to measure what the search engine can find across a collection.

### Phase 2. HotpotQA — target 75% exact match

Begin with the [HotpotQA](https://hotpotqa.github.io/) distractor data. Build frozen pools of about 35 passages as in phase 1. Keep the same 200-question development and 300-question held-out design. Compare a single search with a planner that routes two types of question.

| Question type | Search strategy | Failure to check |
| --- | --- | --- |
| Comparison | Run one branch per subject in parallel. Give both branches room in the final ten passages. | Did the more prominent subject crowd out evidence for the other one? |
| Bridge | Identify the connecting entity first. Use its name to retrieve the next supporting passage. | Did the second search follow the right person, company or event? |

Track exact match, token F1 and supporting-fact F1 by question type. Toryx reported 69.0% exact match and 97.3% complete passage selection. Use 2,500 final prompt tokens as an initial budget against its mean of 1,537.

### Phase 3. MuSiQue retrieval — target 87% Recall@5

Index the [MuSiQue](https://github.com/StonyBrookNLP/musique) passage collection once per embedding setup. Use identical document IDs, corpus and scoring rules. Keep these queries disjoint from the held-out QA test in phase 4. Search the collection without inserting known answers or required passages into the results.

| Run | Change | Reason for the test |
| --- | --- | --- |
| R1 to R3 | Keyword search, vector search, then a hybrid of both | Measure which retriever finds rare names and which finds paraphrases. |
| R4 to R5 | Add a cross-encoder, then query expansion | Check whether better ranking or a larger candidate pool recovers more evidence. |
| R6 to R7 | Follow named entities, then add graph traversal | Compare the value of graph edges with a simpler second search. |
| R8 to R9 | Search for missing links, then combine the best components | Remove each added component in turn to verify its contribution. |

Report Recall@5, @10 and @20 plus the share of questions with all required passages. For each question, divide relevant passages found by all required passages, then average across questions.

Toryx reported 82.7% Recall@5 in nested cross-validation with NV-Embed-v2. Record the embedding model and evaluation split separately for a commercial build. See the [retrieval research and data](https://huggingface.co/datasets/toryx-ai/commercial-tax-musique-embeddings).

## Phases 4 and 5. Test longer chains and enterprise search

Keep the question-answering experiment separate from the archive search. A correct answer depends on both finding the evidence and using it well.

### Phase 4. MuSiQue QA — target 65% exact match

Toryx selected every required passage on 81.7% of its held-out MuSiQue questions. Exact match was 64.5% when selection was complete and 12.7% when evidence was missing. The groups differ in difficulty, so the gap alone cannot establish causation.

1. **Match the passage limit.** Use about 45 candidates including all supporting passages, then select up to ten. Record results separately for two-, three- and four-hop questions.

2. **Test a second search.** Have Glimmer identify the missing relationship and issue one targeted follow-up within the pool. Keep the ten-passage cap and count every model call.

3. **Relax the cap in a separate run.** Allow more evidence only for incomplete chains. Compare the gain with the added latency. The initial final-prompt budget is 4,000 tokens against Toryx’s mean of 1,676.

### Phase 5. EnterpriseRAG-Bench — target 90 points

Ingest all 511,962 synthetic documents from the [EnterpriseRAG-Bench dataset](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) into Onyx. Preserve source IDs. Exclude questions and answer keys from the index, disable web retrieval and use a fresh conversation for each question.

| Run | Configuration | Comparison |
| --- | --- | --- |
| Baseline | Stock Onyx with Glimmer 1.5 FP8. Freeze the index and model settings. | Record all 500 answers and cited document IDs. |
| Selection | Add the best evidence selector from phases 1 to 4. | Check recall, contradictions and missing facts. |
| Investigation | Enable follow-up searches. Run Deep Research separately. | Compare accuracy, p95 latency and tokens per answer. |

> **Scoring and public comparison**
>
> Use the [official scoring scripts](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/answer_evaluation/README.md) and the leaderboard’s GPT-5.4 judge. Average correctness multiplied by completeness per question. Report failures separately and show a second score that counts missing answers as zero.

Toryx scored 86.75 overall. The stretch goal is 93 points. Report all ten categories separately, especially conflicting information, exhaustive answers, high-level synthesis and questions with no answer.

## Results worksheet

Save one copy per 2Wiki experiment. Enter scores as percentages and count timeouts, malformed outputs and missing answers as failures in the all-case score.

### Run conditions

| Run condition | Value |
| --- | --- |
| Model repository and revision |  |
| Inference build and GPU setup |  |
| Dataset revision, split and seed |  |
| Prompt version and output cap |  |

### 2Wiki results

| Variant | EM % | F1 % | All refs % | Fails | Input tok. | p95 sec. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Reference only |  |  |  |  |  |  |
| B. All passages |  |  |  |  |  |  |
| C. Embedding |  |  |  |  |  |  |
| D. Cross-encoder |  |  |  |  |  |  |
| E. Agent |  |  |  |  |  |  |

EM measures normalized exact answers. F1 measures answer token overlap. All refs is the percentage of questions for which the selected set contains every required passage. Input tok. is the mean final prompt length. The p95 time covers the entire request.

### Decision and next change

- **Decision** — _Record the variant to keep and why._
- **Next change** — _Describe the next test and the result you expect._

### Run log and pilot checks

**For all five tests,** retain each question ID, retrieved and cited IDs, final answer, tool errors, total input and output tokens, and elapsed time. Compare the same questions across runs. Repeat the baseline to estimate normal variability.

**Before a customer pilot,** test permission changes, conflicting document versions and unanswerable questions on an authorized private corpus. Measure GPU-seconds and energy per correct answer at a fixed concurrency. Record the power measurement boundary.

### Setup references

[Onyx model selection](https://docs.onyx.app/overview/core_features/chat) · [Glimmer 1.5 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [Example community FP8 checkpoint](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8).
