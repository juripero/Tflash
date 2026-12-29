# Evidence Presenter for a private AI appliance

**Product and engineering proposal · Pilot 01 · Procurement**

**Decision requested** — Fund a two-week integration test followed by a four-week pilot if source access, precise highlights and local execution work. Start with one procurement team, one agreement family and one invoice format. All figures below are fictional examples or proposed targets.

**Product promise** — A buyer can click any material part of an answer, inspect the original words or row, see what could change the outcome, and record a correction that applies to future runs.

## 1. The first answer worth buying

> Did Northwind Components bill us above the agreed price on invoice INV-2048, line 7? Show me exactly how you know.

**Proposed answer card**

> **$30,000 potential variance** on July 1, 2026. Amendment 1 allows a 5% increase on item P-21 [B]. The June 30 price was $100 [C], so the ceiling was $105. Northwind billed $108 for 10,000 units [D]. Procurement should reconcile the difference, including any later credits, before treating it as recoverable.

Every bracket opens the referenced source. Selecting **$105** opens its two inputs and the rule that connects them. Selecting **5%** shows the original 3% beside the amendment and highlights the words that limit the change to P-21. Selecting **$30,000** opens the entire calculation and its evidence status.

| Record | Exact location | Contribution |
|---|---|---|
| A · Master agreement | MSA-17 v1, p. 12, §4.2 | Preserves the June 30 reference date. The original 3% is superseded for this item. |
| B · Amendment 1 | AMD-17-1 v1, p. 2, §2 | Explicitly replaces 3% with 5% for P-21 effective July 1, 2026. |
| C · Price schedule | SCH-B v4, row 14 | $100 per unit in USD, net of tax, on June 30. |
| D · Invoice | INV-2048 v1, p. 1, line 7 | July 1, P-21, 10,000 units, $108 per unit. |
| R · Owner check | REG-17, July 2 snapshot | Execution status, reviewed sources, scope and open exceptions. |

A perfectly accurate quotation from A alone produces **$50,000**, overstating the variance by **$20,000**. The most valuable part of the system is identifying which words still apply. A search score cannot settle that question.

### What the reviewer sees when evidence changes

Open **Evidence_Presenter_Demo.html** locally. Switch scenarios, click a number, then flag a source. The example is self-contained and uses simulated excerpts. All review state is temporary.

| Case | Required behavior | Reason |
|---|---|---|
| Signed amendment and checked register | $30,000 potential variance | ($108 − $100 × 1.05) × 10,000 |
| Email suggests an 8% exception | Withhold amount and request the executed rider or owner resolution | Negotiation is relevant contrary evidence. The agent cannot settle it. |
| Verified 8% rider covers this item and date | $0 positive variance | ($108 − $100 × 1.08) × 10,000 |
| June 30 price missing | Withhold amount and request the schedule | The ceiling is unknown. |

The pilot handles positive gross line variances. It excludes recovery decisions, payments, credit reconciliation, complex indexation, bundles, FX, rebates and automated supplier contact. Send these cases to a reviewer. A checked register bounds the conclusion to the specified sources and date.

## 2. What to build and what to reuse

| Component | Ownership | Responsibility |
|---|---|---|
| Onyx | Reuse | Question entry, agent tool selection and link to a case. Use one dedicated procurement agent. |
| OpenContracts | Reuse | Document custody, parsing, annotations, relationships, extraction fieldsets and review of candidate values. |
| Open Source Legal React viewer | Evaluate for reuse | Navigate to the annotation on the original PDF. Pilot PDF first. |
| Local vLLM with muse-glimmer-1.5-FP8 | Proposed, pending verification | Identify candidate clauses, classify relationships, suggest checks and describe gaps. Limit output to a typed schema and authorized record IDs. |
| Evidence service with PostgreSQL | Build | Bind claims to sources, resolve the approved scope, evaluate arithmetic, invalidate stale conclusions and enforce access. |
| Evidence Presenter | Build | Show source context, competing clauses, calculations, unanswered questions and accountable review actions. |

Use an authenticated companion page for the first release. Onyx opens a case through a server-issued link. The page can later become a side panel inside Onyx. Keep OpenContracts as the document authority. Store dependencies and review events in the new service. Reuse the existing search indexes until a measured retrieval failure justifies another one.

### The integration boundary

1. **Onyx → evidence service**. Register an MCP or OpenAPI integration. Start with a short-lived case reference. Keep sensitive amounts and excerpts out of persistent Onyx transcripts until history, sharing and revocation are tested. Render the answer card on the authorized page.
2. **Evidence service → OpenContracts**. Use a delegated identity. Test the authenticated `/mcp/me/` endpoint with an allowlist of read tools such as `search_corpus`, `list_annotations` and `list_relationships`. Use permission-checked GraphQL for precise anchor data and extract metadata where needed. Check the deployed schema before committing to a query. Never assume an extracted value already has an exact span.
3. **Evidence service → business data**. Begin with a read-only export of invoice lines, price schedules and a contract register. Bind each to a snapshot ID, immutable row key, column name and source permissions. Add a read-only ERP adapter after proving value.
4. **Presenter → viewer**. Resolve the version and authorized annotation set, then call `scrollToAnnotation(id, { select: true })`. If the jump fails, show an unresolved anchor, request repair and block dependent conclusions. Avoid quietly opening the first page.
5. **Presenter → reviewer API**. Only a signed-in human with the right role can confirm a fact, dispute a source or resolve an exception. Never expose approval tools to the model. Check the case revision on every write.

Onyx documents source permission sync for Enterprise and Cloud. For a Community deployment, keep restricted documents behind the live service. Prove that the caller's identity survives every hop. If delegation fails, require a separate sign-in on the companion page and do retrieval there. Never use a shared all-access credential as a substitute.

## 3. How the agent investigates a claim

Run one bounded workflow with auditable tool results. Multiple model instances are unnecessary for the pilot.

| Step | Agent task | Enforced by the service |
|---|---|---|
| Identify | Find the agreement and clause family for the line. | Resolve the invoice, entity, agreement, SKU, price date, currency and unit from authorized records. Reject ambiguous joins. |
| Collect | Propose supporting passages, definitions and exceptions. | Traverse registered amendments, schedules and riders. Retrieve parent sections and referenced definitions. Keep exact anchors. |
| Challenge | Ask what would make the proposed answer wrong. | Check execution status, term, scope, later overrides, exception register and authorized correspondence. Record missing inputs, conflicts and search failures. |
| Decide applicability | Propose which clause replaces which words. | Apply only reviewed relationships and a narrow policy for explicit substitutions. Preserve the rest of the original clause. Escalate conflicting dates, ambiguous language or unverified signatures. |
| Calculate | Request the appropriate computation. | Validate every input and compute in decimal arithmetic. Model-supplied totals are ignored. |
| Present | Suggest a concise explanation and next action. | Render factual sentences, numbers, citations and links from the validated record. Reject unknown IDs and unsupported fields. |

**What makes this agentic** — The first retrieval creates new questions. Finding “replace 3%” triggers a lookup of the clause it modifies. That clause creates a June 30 price lookup. Finding a possible rider triggers a separate exception check. A lookup can finish with evidence, a request for missing material, or an escalation. The presenter shows the business facts and checks behind the answer.

**Stop rule** — After two unsuccessful searches for the same required evidence, a tool timeout, or an unresolved scope conflict, return a specific open task. An exhausted search budget never proves that an exception does not exist. For a portfolio query, enumerate authorized invoice rows first and checkpoint every row. Top-k semantic retrieval alone cannot establish the denominator.

## 4. A record that survives a model change

The following is a proposed internal representation, independent of the upstream schemas. Short IDs denote foreign keys to immutable revisions. The service derives identity and access policy from the session.

```json
{
  "case_id": "case_2048_7",
  "revision": 3,
  "scope": {
    "agreement": "MSA-17", "item": "P-21", "price_date": "2026-07-01",
    "currency": "USD", "unit": "each", "basis": "net_ex_tax"
  },
  "facts": [
    {"id": "cap", "value": "0.05", "anchors": ["B"], "relation": "rel_7"},
    {"id": "baseline", "value": "100.00", "anchors": ["C"]},
    {"id": "billed", "value": "108.00", "anchors": ["D_price"]},
    {"id": "quantity", "value": "10000", "anchors": ["D_qty"]}
  ],
  "relations": [
    {"id": "rel_7", "source": "B", "target": "A", "kind": "replaces_field",
     "field": "annual_cap", "scope_ref": "scope", "review_ref": "evt_42"}
  ],
  "coverage": {"register": "R", "as_of": "2026-07-02", "open_items": []},
  "derived": [
    {"id": "ceiling", "rule": "unit_ceiling_v1", "inputs": ["baseline", "cap"], "value": "105.00"},
    {"id": "variance", "rule": "positive_line_variance_v1", "inputs": ["billed", "ceiling", "quantity"], "value": "30000.00"}
  ],
  "state": "calculated_pending_review"
}
```

| Persistent record | Minimum contents |
|---|---|
| Source anchor | Tenant, source ID, immutable version, file digest, parser revision, annotation ID, exact text and page/token coordinates. For structured records use snapshot, row, column, raw value and unit. |
| Fact | Typed value, source anchors, extraction run, validation and review state. A human approval of the quoted value is separate from approval of its applicability. |
| Relationship | Source and target, field affected, effective interval, entities, item scope, author and reviewer. A link between documents alone conveys no precedence. |
| Derived claim | Input IDs, rule version, precision policy, computed result, exception dependencies and coverage snapshot. |
| Review event | Actor, role, timestamp, decision, reason, old and new revisions. Preserve the old record subject to retention policy. |

**Three distinct checks** — The highlight must resolve to the stored text. The text must support the fact. The fact must apply to this transaction. Matching the text proves only the first. Defer uncertain OCR, inferred relationships and semantic disputes to a human.

### Service contract for the pilot

| Operation | Request | Response |
|---|---|---|
| `open_price_case` | Invoice key, line key, as-of date | Opaque reference and authorized case URL |
| `find_case_evidence` | Case reference, enumerated evidence role | Scoped candidate IDs and permitted fields |
| `evaluate_price_case` | Case reference, expected revision, candidate IDs | Validated claim IDs or required review tasks |
| `GET /cases/{id}` | Human session | Freshly authorized answer, fact cards and status |
| `GET /anchors/{id}` | Human session, case revision | Authorized document slice and geometry or table cells |
| `POST /cases/{id}/decisions` | Human session, expected revision, decision and reason | New revision, impacted claims and audit receipt |

The first three operations are proposed agent tools. When transcript retention is unresolved, run the detailed investigation inside the evidence service and expose only the opaque case-opening operation to Onyx.

### Every new source can change prior answers

Index dependencies by agreement, item, date range and evidence type in addition to direct source IDs. A new rider has no prior link to the case. Its arrival must still invalidate matching results. Recompute only affected cases and present a before/after difference to authorized reviewers. A resolved exception creates a new revision. A rejected fact requires a replacement or a blocked case.

A stale or incomplete case contributes **no value** to the subtotal. Preserve a genuine zero as a calculated result. Display portfolio coverage separately, for example “84 of 100 authorized lines evaluated, 16 awaiting review.” Never disclose the existence, count, titles or amounts of inaccessible records. If completeness cannot be established within the approved scope, withhold the conclusion and use a generic unavailable status.

## 5. Appliance design and privacy tests

- Pin upstream releases, model revision, tokenizer, prompt, tool parser, rule bundle and document parser. Record these per run. Confirm model redistribution terms separately before shipping an appliance.
- On the proposed dual R9700 system, test FP8 loading, structured output, tool calls and concurrency with the actual ROCm/vLLM build. Measure both interactive review and ingestion traffic. Schedule bulk extraction at lower priority. Reopening a reviewed case should need no model call.
- Keep inference, embeddings, OCR, reranking, PDF workers and viewer assets local. Disable or replace provider-specific analyzers and external branding tasks. Test a full run with outbound connections denied, including cold start.
- Enforce current permissions at retrieval, computation, display, replay and export. An opaque link grants no rights. Use tenant and access scope in caches. Deny stale authorization. Prevent prompts, snippets and figures from leaking through logs, chat history, exports or aggregates. Start with export disabled.
- Treat document text as untrusted. Never allow a clause or email to issue commands, change tool permissions, approve evidence or bypass a missing-data check.

## 6. Pilot plan and acceptance criteria

**Planning estimate** — Two engineers, a part-time procurement reviewer and one design partner. Six weeks assumes an accessible local model endpoint, approved data exports and a narrow pricing rule. Revisit the schedule after the first integration test.

| Time | Deliverable | Exit test |
|---|---|---|
| Weeks 1–2 | One end-to-end case, delegated read, exact PDF jump, invoice row and local model tool call | Two users with different rights see only authorized information. A revoked user cannot reopen the case. Complete one run with egress blocked. |
| Weeks 3–4 | Structured fields, approved overrides, challenge checks, calculations and review events | Reproduce all four exhibit cases. Add an earlier-dated rider after the first run and show invalidation. |
| Weeks 5–6 | Batch reconciliation, coverage reporting and blinded reviewer comparison | Score held-out agreements, review failure cases and decide whether to expand. |

### A practical evaluation that isolates the added value

Use 30 agreement families and 100 invoice lines for the first pilot. Develop on 10 families with 40 lines. Hold out 20 families with 60 lines, including amendments, irrelevant riders, genuine zeroes, missing prices and conflicts. Keep versions of each family together. Have procurement annotate applicable terms, source locations, expected arithmetic and the decision to withhold before scoring.

Compare three variants with the same model, source material and user permissions. **A** uses ordinary Onyx retrieval and citations. **B** adds OpenContracts candidate fields and relationships. **C** adds the scoped checks, calculation service and presenter. Balance reviewer assignments so nobody sees the same case twice. Record elapsed time to a correct decision, including time spent opening sources. Use simple replay scripts and a CSV scorecard.

| Metric | Proposed pilot gate |
|---|---|
| Correct resolved answers | At least 95% of reported numeric answers match the reviewed amount and applicable clause. Report numerator and denominator. |
| Answer coverage | Resolve at least 85% of answerable held-out lines. Count unjustified withholding as a miss. |
| Mandatory withholding | Zero published amounts on designated missing, conflicting or stale cases. |
| Traceability and math | Every displayed material input opens the right version and span or cell. Every calculation reproduces exactly. |
| Access control | Zero leaks in denial, revocation, shared-link, log, cache and aggregate tests. A single leak stops the pilot. |
| Reviewer productivity | Target at least 40% lower median time to a correct decision versus A, with no drop in decision accuracy. |

These are pilot thresholds, not measured performance or a production reliability claim. Report case counts, uncertainty and failure categories. Track model latency, cost per reviewed line and GPU utilization separately from reviewer time.

## 7. Commercial decision

Offer the first module to procurement or accounts payable as a **private invoice review capability**. Sell a paid pilot scoped to one vendor category. Track verified time saved, exceptions accepted by procurement and actual credits received as three separate measures. Do not count flagged dollars as savings.

If B performs as well as C on review time and correctness, simplify the presenter. If C improves the result, retain the verified relationships, reusable decisions, scoped rules and correction workflow as the core product. The next module can reuse those foundations for renewal deadlines and notice requirements. Defer broader contract drafting and autonomous actions.

## Upstream references

These sources describe available building blocks. The evidence service, policy, case schema, demo and performance targets are proposed work.

- [OpenContracts repository](https://github.com/Open-Source-Legal/OpenContracts) covers extraction fieldsets, human review, GraphQL, PAWLS and annotations.
- [OpenContracts MCP guide](https://github.com/Open-Source-Legal/OpenContracts/blob/main/docs/mcp/README.md) lists authenticated access, scope and tools.
- [React Contract Annotate](https://github.com/Open-Source-Legal/react-contract-annotate) documents viewer selection, highlights and scrolling.
- [Onyx integrations](https://docs.onyx.app/admins/plugins/overview) covers live MCP and OpenAPI tools.
- [Onyx internal search](https://docs.onyx.app/overview/core_features/internal_search) describes document permission sync availability.
- [OpenContracts LLM architecture](https://github.com/Open-Source-Legal/OpenContracts/blob/main/docs/architecture/llms/README.md) describes endpoint routing and provider-specific tasks.
