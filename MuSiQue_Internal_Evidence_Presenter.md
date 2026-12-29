# Internal Evidence Presenter for MuSiQue

**Engineering proposal for an Onyx and Muse Glimmer 1.5 FP8 appliance**  
December 29, 2026 · Companion to `MuSiQue_Presenter.zip`

**Recommendation.** Give the answering model a short, source-backed map of how facts connect. Test it first on questions where retrieval already found every required passage. Then measure how much a targeted second search helps when a link is missing.

The opportunity is substantial. On Toryx’s 300-question MuSiQue test, **87 of 135 errors occurred with all required passages present**. The first experiment should determine how many of those types of errors better evidence presentation can prevent.

## 1. Why MuSiQue is particularly interesting

MuSiQue tests whether a system can combine facts across two to four steps. Some questions follow a single sequence. Others require separate branches to converge. A model can retrieve a passage about the right subject and still choose the wrong person, date, relationship or final answer.

### Published baseline

The [Toryx STRATUM study](https://arxiv.org/abs/2611.39207) reports the following held-out results for an adapted Glimmer 30B reader. **Exact match (EM)** is the percentage of answers that match an accepted reference after normalization. **Complete selection** means the selected set includes every annotated supporting passage.

| Metric | Toryx STRATUM |
|---|---:|
| Held-out questions | 300 |
| Complete evidence selection | 81.7% (245/300) |
| EM when evidence was complete | 64.5% |
| EM when evidence was incomplete | 12.7% |
| Overall EM | 55.0% |
| Grounded EM | 43.7% |
| Mean answering-model input | 1,676 tokens |

Grounded EM additionally requires citing every annotated supporting passage. It does not establish that each cited passage supports the claim attached to it. The token count covers the answering request only.

### Where the errors occurred

The reported sample sizes and rounded percentages imply the following counts.

| Evidence selected | Correct | Incorrect | Total |
|---|---:|---:|---:|
| Complete | 158 | **87** | 245 |
| Incomplete | 7 | 48 | 55 |
| **Total** | **165** | **135** | **300** |

The 87 errors represent **64.4% of all failures**. This gives us two separate engineering questions.

1. When the evidence is present, can the reader use it more effectively?
2. When evidence is missing, can the system identify the specific relationship it needs and retrieve it?

The first question deserves priority. Even if every selection became complete, holding complete-case accuracy at 64.5% would leave the system just below our original 65% goal. This is a sensitivity calculation. Question difficulty differs across the groups, and some errors may stem from ambiguity, reasoning or answer formatting. Only a paired experiment can establish the effect of the presenter.

## 2. Proposed architecture

The internal presenter sits between passage selection and answer generation. It provides the same underlying evidence to two audiences. The model receives a compact dependency map. A human reviewer can later inspect the original source behind each entry.

```mermaid
flowchart TD
    Q["Question"] --> R["Onyx retrieval"]
    R --> S["Select up to ten passages"]
    S --> P["Internal Evidence Presenter"]
    P --> X["Select source spans"]
    X --> G["Link facts and prerequisites"]
    G --> V{"Gap and retry available?"}
    V -->|Yes| F["Search for one missing relation"]
    F --> M["Replace one unused passage"]
    M --> P
    V -->|No| B["Evidence brief"]
    B --> L["Glimmer reader"]
    L --> A["Short answer and citations"]
    B --> H["Human review"]

    style P fill:#11695b,color:#fff
    style X fill:#11695b,color:#fff
    style G fill:#11695b,color:#fff
    style B fill:#11695b,color:#fff
```

| Role | Responsibility | Output |
|---|---|---|
| Retrieval and selection | Find relevant candidates and freeze their order for comparison. | Ranked paragraph IDs and source text |
| Internal Evidence Presenter | Identify useful spans, connect prerequisites and flag missing relationships. | Source references, dependencies and an optional gap query |
| Answering model | Check the suggested links against the passages and answer the question. | Minimal answer and supporting paragraph IDs |

One vLLM instance serving `muse-glimmer-1.5-FP8` can be the starting design for both model roles, subject to local compatibility testing. The reference harness accepts frozen Onyx rankings. Its default lexical ranker lets us test the workflow independently of a live Onyx deployment.

## 3. How the internal presenter works

Consider a fictional four-hop question.

> What is the capital of the country in which the author of *The Silent River* was born?

Assume retrieval returns ten passages. The following table shows excerpts from the candidate set.

| Passage | Source text or description |
|---|---|
| P1 | The Silent River was written by John Smith. |
| P2 | The Silent River was adapted into a film. |
| P3 | John Smith, author of The Silent River, was born in Lyon. |
| P4 | John Smith was a British politician. |
| P5 | Lyon is located in France. |
| P6 | France’s capital is Paris. |
| P7–P10 | Other distractors |

The author and the politician share a name. P3 makes the identity match explicit. The presenter should retain that qualifier when selecting the span.

```mermaid
flowchart TD
    A["The Silent River"] -->|P1 · author| B["John Smith"]
    B -->|P3 · birthplace| C["Lyon"]
    C -->|P5 · country| D["France"]
    D -->|P6 · capital| E["Paris"]
    B -.->|P4 · same name only| F["British politician"]

    style E fill:#11695b,color:#fff
    style F fill:#fee2e2,color:#752020
```

### What the reader receives

The presenter model emits span references and dependency links. The application looks up each reference and copies the source text into the reader’s prompt. In the example below, `3.2` means the second span in paragraph 3. The reader also receives the original passages so it can check each hint in context.

```json
{
  "hints": [
    {
      "ref": "1.1",
      "idx": 1,
      "quote": "The Silent River was written by John Smith.",
      "needs": []
    },
    {
      "ref": "3.2",
      "idx": 3,
      "quote": "John Smith, author of The Silent River, was born in Lyon.",
      "needs": ["1.1"]
    },
    {
      "ref": "5.1",
      "idx": 5,
      "quote": "Lyon is located in France.",
      "needs": ["3.2"]
    },
    {
      "ref": "6.3",
      "idx": 6,
      "quote": "France’s capital is Paris.",
      "needs": ["5.1"]
    }
  ]
}
```

The expected short answer is **Paris**, supported by paragraphs 1, 3, 5 and 6.

The application rejects unknown span IDs, repeated references and dependencies on later or nonexistent links. Reconstructing quotations from source text prevents the presenter from rewriting them. A structurally valid dependency can still connect the wrong entities. That is why the reader retains the original passages.

## 4. How the agent repairs a missing relationship

Now remove P5 from the selected ten while keeping it in the larger candidate pool.

| Required relationship | Status |
|---|---|
| Book → author | Found in P1 |
| Author → birthplace | Found in P3 |
| Birthplace → country | **Missing** |
| Country → capital | P6 is a candidate whose relevance depends on the missing link |

The presenter can turn the missing relationship into a follow-up query.

```json
{
  "links": [
    {"ref": "1.1", "needs": []},
    {"ref": "3.2", "needs": ["1.1"]}
  ],
  "gap": "Lyon located in which country"
}
```

The prototype allows one repair attempt per question.

1. Search the unselected candidate paragraphs with the gap query.
2. Replace the lowest-ranked selected paragraph that the evidence plan does not use.
3. Rebuild the dependency map while retaining the original passage limit.
4. Accept the swap only if the new plan uses the replacement and reports no remaining gap. Otherwise retain the original graph result.

The new plan’s assessment can be wrong. Record both **rescues**, where an incomplete set becomes complete, and **losses**, where a previously complete set loses a required passage. Score answer changes separately. A successful retrieval can still lead to an incorrect answer.

For branching questions, independent facts retain separate references. A later fact can depend on several earlier references. This allows the reader to see where two branches converge without forcing every question into a single sequence.

## 5. How much improvement could this produce?

Let **C** be the fraction of questions with complete evidence, **A_c** the answering accuracy for complete selections, and **A_i** the accuracy for incomplete selections. Overall accuracy is the weighted average.

```text
EM = C × A_c + (1 − C) × A_i
```

Holding incomplete-case accuracy at Toryx’s reported 12.7% gives the following scenarios. Each column represents a different level of complete-case reader accuracy.

| Complete selection | 64.5% reader | 70% reader | 75% reader | 80% reader |
|---|---:|---:|---:|---:|
| 81.7% | 55.0% | 59.5% | 63.6% | 67.7% |
| 85% | 56.7% | 61.4% | 65.7% | 69.9% |
| 90% | 59.3% | 64.3% | **68.8%** | 73.3% |
| 95% | 61.9% | 67.1% | **71.9%** | 76.6% |
| 100% | 64.5% | 70.0% | 75.0% | 80.0% |

At 90% coverage, the reader needs approximately **70.8% complete-case accuracy to reach 65% overall EM**. To reach 70% overall EM at that same coverage, it needs approximately **76.4%**.

| Metric | Toryx reported | Initial engineering scenario | Stretch scenario |
|---|---:|---:|---:|
| Complete selection | 81.7% | 90% | 95% |
| Complete-case EM | 64.5% | 75% | 80% |
| Implied overall EM | 55.0% | 68.8% | 76.6% |

**Keep 65% as the first milestone and 70% as the next.** These scenarios are mathematical illustrations. Increasing coverage can move harder questions into the complete group, changing both conditional accuracies. No local Glimmer score has been measured.

## 6. Implementation and benchmark plan

### Four controlled experiments

| Experiment | Reader input | Model calls per independent run |
|---|---|---:|
| A · Flat | Original selected passages in rank order | 1 |
| B · Highlights | Same passages plus selected excerpts in source order | 2 |
| C · Evidence graph | Same passages and excerpts, ordered by dependency with explicit references | 2 |
| D · Agentic repair | Evidence graph with at most one targeted passage substitution | 2–4 |

**B versus C is the decisive comparison.** Both receive the same source passages, selected excerpts and number of model calls. The difference measures the combined effect of ordering and dependency cues. The cues add tokens, so record actual prompt lengths.

A versus B measures whether selecting and repeating excerpts helps. C versus D measures the incremental value of searching for a missing relationship. The harness shares the presenter call across B and C, so it uses four calls for all three primary conditions together and up to six with repair.

### Two evaluation settings

| Setting | Candidate pool | Purpose |
|---|---|---|
| Standard MuSiQue-Ans | Original 20 paragraphs per question | Establish the baseline under the published dataset format. |
| Expanded candidate stress test | About 45 passages including all required evidence, then select up to ten | Approximate the difficulty of Toryx’s fixed-pool study. Report separately. |

The Toryx configuration used an adapted reader, its own split and additional distractors. Direct comparisons between our variants should use the same questions and identical frozen candidate sets. Keep open-index Recall@5 as a separate retrieval evaluation. The prototype targets MuSiQue-Ans. MuSiQue-Full requires paired sufficiency evaluation.

### Companion implementation

The separately supplied `MuSiQue_Presenter.zip` includes the following files.

| File | Purpose |
|---|---|
| `presenter.py` | Agent prompts, source-span lookup, dependency validation, reader and repair |
| `diagnose.py` | Split results by original coverage and hop count, then invoke the official evaluator |
| `test_presenter.py` | Automated tests using synthetic records and a mock inference server |
| `README.md` | Setup, ranking format, experiment controls and limitations |

Use Python 3.10 or newer. Obtain the labeled development set and scorer from the [official MuSiQue repository](https://github.com/StonyBrookNLP/musique). Install the scorer’s dependencies and start a trusted local OpenAI-compatible endpoint. Run the commands from the extracted package directory. Substitute the actual model name and paths.

```bash
python -m unittest -v

python presenter.py musique_ans_v1.0_dev.jsonl experiment_01 \
  --model muse-glimmer-1.5-FP8 \
  --base-url http://127.0.0.1:8000/v1 \
  --k 10 \
  --limit 200 \
  --repair

python diagnose.py musique_ans_v1.0_dev.jsonl experiment_01 \
  --evaluator /path/to/musique/evaluate_v1.0.py
```

Use `--ranking rankings.jsonl` for frozen Onyx rankings. Without that argument the prototype uses a local lexical ranker. The limit flag takes the first rows, so prepare a randomized, frozen input file before treating the sample as an evaluation set.

### Evaluation sequence

1. Run ten questions first. Check JSON validity, source IDs, reader prompts and error logs.
2. Use 200 development questions to compare the four variants. Keep the initial top ten fixed for A, B and C. Break down complete and incomplete cases by two, three and four hops.
3. Exclude answers, support labels, gold decompositions and question IDs from model prompts. Use gold labels only during offline diagnosis. Freeze group membership to the original selection even after repair.
4. Lock the configuration and run a separate 300-question set. Report answer EM, answer F1, support F1, complete selection, wins and losses, paired confidence intervals, latency and token cost. Count malformed outputs and timeouts.
5. Treat a three-point overall EM improvement over flat with no support-F1 regression as an initial engineering threshold. At 300 questions, three points represents nine net additional correct answers. Check uncertainty before investing in extra model calls.

If C and B perform similarly, retain the simpler highlights design. If D helps incomplete cases but damages complete ones, improve the repair trigger before expanding the search budget.

## 7. Optimization for the private appliance

Start by sharing Glimmer between the presenter and reader on the proposed dual Radeon AI PRO R9700 system. Measure baseline quality, GPU memory use, input processing time, generation time and concurrent throughput on the actual ROCm and vLLM build. A second resident model consumes memory that could otherwise serve the KV cache.

| Component | Initial design | Optimization to test |
|---|---|---|
| Retrieval | Frozen Onyx rankings | Hybrid retrieval and reranking |
| Span selection | Glimmer 30B | Smaller specialized model |
| Dependency construction | Glimmer 30B | Fine-tuned 4B–8B presenter |
| Source verification | Deterministic Python checks | Batched CPU validation |
| Final answering | Glimmer 30B FP8, pending local testing | Optimized inference and batching |
| Evidence reuse | Per-question records | Versioned document spans and reusable reviewed relationships |

A smaller presenter has a focused learning objective. It must select source spans, connect entity relationships, identify missing dependencies and emit valid structured output. The MuSiQue training split supplies decompositions and annotated supporting passages that can help construct supervised examples. Exact sentence spans need additional alignment or review.

**Measure cost per correct answer.** A shorter final prompt can still cost more overall once the presenter and repair calls are included. Track all stages. Test prefix reuse only for identical, authorized token prefixes. Keep reusable source spans separate from question-specific choices about which evidence matters.

## 8. The broader commercial opportunity

One evidence representation can serve both the model and the reviewer.

| Internal presenter | Human-facing presenter |
|---|---|
| Identifies useful source spans | Highlights the original words or table cells |
| Connects prerequisite facts | Shows which sources support each conclusion |
| Flags missing relationships | Identifies missing documents or unresolved exceptions |
| Requests another search | Requests human input when the search is exhausted |
| Reuses validated relationships | Records corrections and review decisions |
| Measured by QA accuracy and support quality | Measured by verification time and decision accuracy |

For example, the same structure that links a book, its author, a birthplace and a country can link an invoice, a price schedule, a base contract and an amendment. In the enterprise version, a reviewer can inspect which clause applies, flag a disputed relationship and trigger a new calculation. Production use also requires current access checks, document versioning and invalidation when a new source changes an earlier conclusion.

**Build sequence.** Validate the internal presenter against MuSiQue first. Connect the winning representation to live Onyx retrieval. Then map paragraph references to versioned OpenContracts annotations and expose them in the human-facing Evidence Presenter. This lets the benchmark answer a product question before committing to the full interface.

**Current status.** Four automated tests passed with synthetic data and a mock inference server. Live Onyx integration, FP8 compatibility, GPU performance and accuracy gains on the real benchmark remain unverified.

---

### References

- [Trivedi et al., MuSiQue: Multihop Questions via Single-hop Question Composition](https://aclanthology.org/2022.tacl-1.31/) — dataset design, reasoning structures and candidate paragraphs.
- [Official MuSiQue repository and evaluation scripts](https://github.com/StonyBrookNLP/musique) — data access, prediction format and scoring.
- [Toryx STRATUM study](https://arxiv.org/abs/2611.39207) — Section 3 and Tables 2–4 cover candidate construction, held-out scores, input tokens and evidence coverage.
- [Toryx KMS retrieval study](https://toryx.ai/kms) — separate Recall@5 evaluation and its experimental scope.
