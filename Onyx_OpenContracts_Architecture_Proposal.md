# Integrating OpenContracts and Onyx at the architecture level

**Engineering proposal for a private enterprise AI appliance**  
December 31, 2026 · Design for a single-server deployment with two AMD Radeon AI PRO R9700 GPUs

**Recommendation.** Use Onyx as the application foundation. Embed the standalone OpenContracts parsing, extraction, data model and viewer components. Build a shared evidence layer that connects every material claim to the exact document version, text span or structured record that supports it.

The central design decision is to **give evidence a persistent identity independent of search chunks**. An engineer should be able to replace an embedding model or rebuild the search index without losing a reviewer’s correction. A procurement analyst should be able to click a price variance and inspect the applicable amendment, source figures and calculation.

**Status.** This proposal draws on the upstream repositories and documentation linked below. The integrated application has yet to be built or benchmarked. The schema, module layout, processing policies and schedule are proposed engineering choices.

## 1. Understanding the two existing architectures

OpenContracts uses Django. Onyx uses FastAPI and SQLAlchemy. The two Python applications overlap in ingestion, search, background processing, identity, agent orchestration and user interaction. Running both in full would leave two systems responsible for representing the same enterprise documents.

| Component | Onyx | OpenContracts |
|---|---|---|
| Backend | FastAPI | Django |
| ORM | SQLAlchemy | Django ORM |
| Application API | REST | GraphQL and REST |
| Frontend | Next.js and React | React and TypeScript |
| Metadata database | PostgreSQL | PostgreSQL |
| Vector search | OpenSearch | pgvector |
| Background processing | Celery | Celery |
| Ingestion focus | Enterprise connectors | Document processing pipelines |
| Parsing | General-purpose extraction | Layout-aware structural extraction |
| Knowledge representation | Documents, sections and chunks | Annotations, relationships and corpora |
| LLM orchestration | Agents and deep research | Document and corpus agents |
| User management | Native | Native |
| Citation | Search results and source links | Precise document annotations |
| Structured extraction | General-purpose AI workflows | Fieldsets and grounded extraction |

The integration should assign one owner to each responsibility. Onyx should own the user session, enterprise connections, search workflow and agent execution. The evidence layer should own immutable source references, extracted facts, review decisions and the dependencies behind conclusions.

**Upstream references** — [Onyx API entry point](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/main.py), [Onyx web dependencies](https://github.com/onyx-dot-app/onyx/blob/main/web/package.json), [Onyx internal search](https://docs.onyx.app/overview/core_features/internal_search) and [OpenContracts architecture notes](https://github.com/Open-Source-Legal/OpenContracts/blob/main/CLAUDE.md).

## 2. Reusable components from the OpenContracts ecosystem

The [OpenContracts project](https://github.com/Open-Source-Legal/OpenContracts) has separated several core technologies into reusable packages. This makes it practical to embed document intelligence in Onyx without operating a second full application.

| Component | Proposed use | Repository license |
|---|---|---|
| [Doc Chipper](https://github.com/Open-Source-Legal/doc-chipper) | Parse documents into text, layout, structural annotations and relationships | MIT |
| [Warp-Ingest](https://github.com/Open-Source-Legal/Warp-Ingest) | Evaluate deterministic CPU-based PDF layout analysis for suitable documents | Apache 2.0 |
| [Tabula Razer](https://github.com/Open-Source-Legal/tabula-razer) | Extract typed fields and check supporting quotations | MIT |
| [Contract Data Model](https://github.com/Open-Source-Legal/contract-data-model) | Validate token, annotation, relationship and export structures | MIT |
| [React Contract Annotate](https://github.com/Open-Source-Legal/react-contract-annotate) | Embed PDF and DOCX annotation views in the Onyx interface | MIT |

Record the exact releases, dependencies and applicable license notices before distributing the appliance. Onyx separates its Community and Enterprise features. The proposal assumes Community Edition unless a separate agreement covers additional functionality.

### 2.1 Doc Chipper

Doc Chipper exposes a Python parsing pipeline independent of the original Django application and its database. For the first prototype, call it from a background worker.

```python
from doc_chipper import DocumentInput
from doc_chipper.pipeline import PipelineOptions, run_pipeline

document = DocumentInput.from_path("contract.pdf")
result = run_pipeline(
    document,
    PipelineOptions(compact_pawls=True, token_offsets=True),
)
export = result.export
```

Retain the extracted text, page dimensions, token positions, structural annotations, section relationships and available parser provenance. PAWLS is the token layout representation that connects document text to positions on the page. Validate the chosen parser’s output against representative PDFs, including scans, tables and multi-column layouts.

### 2.2 Tabula Razer

Tabula Razer supports offline document bundles and a shared in-memory document index. Its extraction engine can follow section relationships and cross-references, validate typed output and check quotations against the document. The OpenContracts server uses the engine and supplies its own persistence.

Provide a document adapter and a local model configuration. Store each extracted field as a candidate fact with a source reference, field definition, model revision and extraction run. A valid quotation establishes where the text came from. Deciding whether it applies to a transaction requires a separate check.

### 2.3 React Contract Annotate

Use the viewer inside the Onyx web application. Supply the authorized document version, its token layout and the annotations needed for the current case. Start with PDF. Add DOCX after confirming that client rendering and server parsing agree on character offsets.

## 3. Integration options

| Approach | Engineering effort | Expected runtime overhead | Integration depth | Best use |
|---|---|---|---|---|
| Separate applications connected through MCP | Low | High | Low | Demonstrate a workflow quickly |
| Onyx frontend and headless OpenContracts backend | Medium | Medium to high | Medium | Retain the full OpenContracts corpus, review and collaboration workflows |
| **Onyx with embedded OpenContracts components** | **Medium to high** | **Lower** | **High** | **Recommended appliance architecture** |
| Rewrite both applications | Very high | Potentially lowest | Maximum | Reconsider only after measuring constraints in the integrated product |

Use a **modular monolith with independently scalable workers**. The application has one API and one user experience. Workers can run in separate processes or containers for resource control, dependency isolation and crash recovery.

The tradeoff is ownership. Embedding libraries leaves our team responsible for the subset of persistence, review, permission and collaboration features that the product needs. If a design partner requires the full OpenContracts workflow immediately, the headless option deserves another evaluation.

## 4. Unified appliance architecture

```mermaid
flowchart TD
    subgraph UI["Onyx web application"]
        A["Chat and deep research"]
        B["Evidence Presenter"]
        C["Document review"]
    end
    subgraph APP["Application modules"]
        D["FastAPI and authorization"]
        E["Agent orchestration"]
        G["Evidence service"]
    end
    subgraph ING["Background workers"]
        H["Onyx connectors"]
        I["Document parsing"]
        J["Field extraction"]
        K["Evidence construction"]
    end
    subgraph DATA["Shared storage"]
        L["PostgreSQL"]
        M["OpenSearch"]
        N["Object storage"]
    end
    subgraph AI["Local inference"]
        O["vLLM"]
        P["Embedding and reranking"]
    end
    A --> D
    B --> D
    C --> D
    D --> E
    D --> G
    E --> G
    H --> I
    I --> J
    I --> K
    J --> K
    I --> N
    K --> L
    K --> M
    K --> P
    G --> L
    G --> M
    G --> N
    G --> P
    E --> O
    J --> O
    style B fill:#14685c,color:#fff
    style G fill:#14685c,color:#fff
    style K fill:#14685c,color:#fff
```

The green components are the main areas of proprietary development. Authorization must also govern background processing, storage access and downstream reads, even where omitted from the diagram for clarity.

| Retain from Onyx | Reuse from the OpenContracts ecosystem | Build for the appliance |
|---|---|---|
| Enterprise connectors | Structural document parsing | Parser routing and source mapping |
| FastAPI, user sessions and web shell | Annotation data model | Evidence API and access checks |
| OpenSearch and background processing | Document hierarchy and relationships | Versioned facts and review history |
| Agents and deep research | Grounded field extraction | Internal Evidence Presenter |
| Search and chat interface | PDF and DOCX annotation viewer | Human Evidence Presenter |

The proposed deployment avoids a second Django application server, ORM, frontend, user directory, persistent vector index and general agent framework. Share model-serving infrastructure across interactive and background work. Protect interactive requests with separate queues and limits on background concurrency.

## 5. The first integration point — document ingestion

### 5.1 Existing Onyx interfaces

| Upstream file | Role in the integration |
|---|---|
| [file_processing/extract_file_text.py](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/file_processing/extract_file_text.py) | Identify where PDF and DOCX bytes are available before flattening to text. |
| [connectors/models.py](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/connectors/models.py) | Adapt canonical content to Onyx documents, sections, metadata and file references. |
| [indexing/models.py](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/indexing/models.py) | Maintain chunk-to-source mapping through splitting, merging and reindexing. |
| [main.py](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/main.py) | Register evidence API routes in the existing application. |

Onyx defines text, image and tabular sections. Its chunk model carries source links. A general source link alone cannot reliably identify a clause spanning multiple pages or a specific table cell. Preserve the exact mapping before the initial layout is lost.

**Simplified existing path**

```mermaid
flowchart TD
    A["Original document"] --> B["Text extraction"]
    B --> C["Document sections"]
    C --> D["Chunking"]
    D --> E["Embedding"]
    E --> F["OpenSearch"]
```

### 5.2 Proposed ingestion path

```mermaid
flowchart TD
    A["Original document"] --> B["Document type router"]
    B --> C["Native Onyx parser"]
    B --> D["Doc Chipper or Warp-Ingest"]
    B --> E["Structured data parser"]
    C --> F["Canonical document"]
    D --> F
    E --> F
    F --> G["Structure-aware chunking"]
    F --> H["Entity extraction"]
    F --> I["Fact extraction"]
    F --> J["Source coordinate mapping"]
    G --> K["OpenSearch"]
    H --> L["Entity relationships"]
    I --> M["Evidence relationships"]
    J --> M
    style F fill:#14685c,color:#fff
    style M fill:#14685c,color:#fff
```

Select one primary parser for each document version. Preserve its output so downstream jobs can regenerate search chunks, annotations and candidate facts without rereading the original file. Record parser upgrades and fallback attempts as distinct runs.

Onyx v6 provides a dedicated [document conversion stage](https://docs.onyx.app/deployment/production/conversion_stage) for Google Drive and SharePoint. Reuse that worker boundary for those connectors. Other connectors need their own call-site checks. Begin with one connector that exposes the original PDF bytes.

## 6. Unified document representation

The internal representation should produce both Onyx-compatible sections and OpenContracts-compatible annotation exports. The following Python sketch describes the proposed fields and leaves the domain types to the implementation.

```python
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class EnterpriseDocument:
    document_id: str
    version_id: str
    content_hash: str
    source_uri: str
    original_file_id: str
    mime_type: str
    text: str
    pages: list[Page]
    sections: list[Section]
    annotations: list[Annotation]
    relationships: list[Relationship]
    entities: list[Entity]
    facts: list[Fact]
    access_policy_id: str
    parser_version: str
```

Use this representation as a logical contract. Large token layers and page images can live in object storage and load on demand. Every source reference must resolve inside the correct customer and document version.

### 6.1 Search chunks should be replaceable

| Object | Identity and lifetime |
|---|---|
| Logical document | Stable across source revisions, subject to retention rules |
| Document version | Immutable snapshot of source content |
| Source annotation | Bound to a version and parsing revision |
| Verified fact | Versioned assertion with provenance and review status |
| Human review decision | Auditable event tied to the reviewed revision |
| Search chunk | Regenerable, identified within an indexing run |
| Embedding | Regenerable for each embedding model |
| Reranking score | Temporary and query-specific |

If an engineer changes chunk size or the embedding model, rebuild the search index and chunk mappings. Preserve the source annotations and decisions. If a parser upgrade changes offsets, keep the old mapping until the replacement anchors have been verified.

## 7. Evidence database and graph

Start with a separate evidence schema in the existing PostgreSQL deployment. Manage it through SQLAlchemy and versioned migrations. Keep the original bytes and large layout objects in object storage. OpenSearch remains the serving index for hybrid retrieval.

```mermaid
erDiagram
    DOCUMENT ||--o{ DOCUMENT_VERSION : contains
    DOCUMENT_VERSION ||--o{ SOURCE_SPAN : contains
    DOCUMENT_VERSION ||--o{ SEARCH_CHUNK : generates
    SEARCH_CHUNK ||--o{ CHUNK_SPAN : maps
    SOURCE_SPAN ||--o{ CHUNK_SPAN : anchors
    SOURCE_SPAN ||--o{ FACT_SOURCE : supports
    FACT ||--o{ FACT_SOURCE : references
    ENTITY ||--o{ FACT : describes
    FACT ||--o{ FACT_RELATION : originates
    FACT ||--o{ FACT_RELATION : targets
    FACT ||--o{ REVIEW_EVENT : receives
    CLAIM ||--o{ CLAIM_EVIDENCE : requires
    FACT ||--o{ CLAIM_EVIDENCE : supports
```

| Proposed table | Persistent responsibility |
|---|---|
| `evidence_document` | Logical identity, source system, customer and access policy |
| `evidence_version` | Immutable source snapshot, content digest and file reference |
| `evidence_span` | Exact quotation, parser revision, page and token range or table coordinates |
| `evidence_entity` | Resolved identity, source identifiers and aliases |
| `evidence_fact` | Typed assertion, value, unit, scope, effective dates and validation status |
| `evidence_fact_source` | Many-to-many fact-to-span mapping |
| `evidence_relation` | Directed relation, affected field, applicability and provenance |
| `evidence_claim` | Derived conclusion, rule version, result and freshness status |
| `evidence_claim_source` | Claim dependencies and the role of each supporting or conflicting fact |
| `evidence_review` | Reviewer, decision, reason, timestamp and affected revision |
| `evidence_chunk_map` | Onyx document, index generation, chunk ID and covered source ranges |

The entity graph answers which supplier, contract and invoice belong together. The evidence graph records which clause controls a price, which amendment changes it, which invoice establishes the billed amount and which source contradicts the proposed conclusion.

### 7.1 When to consider Neo4j

| Criterion | PostgreSQL | Neo4j |
|---|---|---|
| Financial filtering and aggregation | Strong fit for structured data | May require a separate relational workflow |
| Transactional review and audit records | Fits the existing relational schema | Supported, with an additional persistence boundary |
| Two-to-four-hop traversal | Test indexed edge tables and recursive queries | Natural graph traversal model |
| Complex path exploration | More custom query work | Dedicated graph query capabilities |
| Appliance operations | Reuses existing infrastructure | Adds deployment, backup and recovery work |

Start with indexes on customer, relation type, both edge endpoints and relevant effective dates. Measure traversal latency on high-degree entities and multi-hop questions before introducing another database.

## 8. Evidence-aware retrieval

Onyx provides [hybrid keyword and vector retrieval](https://docs.onyx.app/overview/core_features/internal_search). Extend the retrieval planner so it can select the most appropriate sources for a question.

| Retrieval mechanism | Purpose |
|---|---|
| Keyword search | Exact terms, supplier names and identifiers |
| Vector search | Semantic similarity across differently worded documents |
| Structural search | Clauses, definitions, sections and their parents |
| Entity search | Relationships across people, organizations, contracts and transactions |
| SQL fact retrieval | Exact dates, amounts, quantities, units and scoped aggregates |
| Evidence traversal | Supporting, contradictory and superseding facts |

```mermaid
flowchart TD
    A["User question"] --> B["Query planner"]
    B --> C["OpenSearch hybrid retrieval"]
    B --> D["Entity traversal"]
    B --> E["SQL fact retrieval"]
    B --> F["Structural retrieval"]
    C --> G["Combine authorized candidates"]
    D --> G
    E --> G
    F --> G
    G --> H["Internal Evidence Presenter"]
    H --> I{"Evidence status"}
    I -->|Missing link and retry available| J["Targeted retrieval"]
    J --> G
    I -->|Sufficient| K["Calculate and answer"]
    I -->|Unresolved or budget exhausted| L["Human review"]
    K --> M["Human Evidence Presenter"]
    L --> M
    style H fill:#14685c,color:#fff
    style M fill:#14685c,color:#fff
```

The internal presenter selects source references, organizes their dependencies and flags missing relationships. The application reconstructs quotations directly from the authorized source spans. The answering model receives those references and enough surrounding context to check the proposed relationships. The human-facing presenter uses the same references to open original sources.

### 8.1 Worked example — a supplier price increase

1. Resolve the supplier, agreement, invoice line, item and price date.
2. Retrieve the original pricing clause and referenced definitions.
3. Traverse amendments and exceptions relevant to the item and date.
4. Retrieve the agreed baseline and invoice values using typed queries.
5. Check the units, currency, effective dates, execution status and unresolved exceptions.
6. Calculate the variance deterministically and save the input dependencies.
7. Show the result with links to each clause and source figure. If a material input is unresolved, withhold the amount and identify the missing evidence.

For a fictional baseline of $100, a signed 5% cap, a billed price of $108 and 10,000 units, the potential variance is **$30,000**. If the original 3% cap had been used, the result would have been $50,000. The analyst should be able to inspect exactly which amendment changes the figure by $20,000.

For a portfolio question, enumerate authorized invoice lines and track how many were evaluated, blocked or excluded. A handful of relevant search results cannot establish coverage across all suppliers.

## 9. Hierarchical extraction and GPU scheduling

A corpus of one million documents averaging 2,000 tokens contains approximately two billion tokens. Repeated full-text extraction can dominate the cost of a single-server appliance.

| Illustrative workload | Input volume |
|---|---:|
| One full-corpus reading pass | 2 billion tokens |
| Five independent full-text passes | 10 billion tokens |
| Ten independent full-text passes | 20 billion tokens |

These are workload illustrations, not measured token counts. Tabula Razer extracts fields individually and can share a document index across fields. Actual model input depends on document length, retrieved excerpts, field prompts and retries.

| Level | Processing | Timing | Primary compute |
|---|---|---|---|
| L0 | Parsing, layout and metadata | Ingestion | CPU where practical |
| L1 | Embeddings and inexpensive entity detection | Ingestion | CPU or GPU |
| L2 | Structured facts and relationships | Selective background work | GPU |
| L3 | Deep investigation and missing evidence recovery | On demand | GPU |

| Document type | Suggested processing policy |
|---|---|
| Routine email | L0–L1 |
| Meeting transcript | L0–L1, selective L2 |
| Purchase order | L0–L2 |
| Invoice | L0–L2 |
| Master service agreement | L0–L2 |
| Contract under investigation | L0–L3 |

Schedule background work below interactive questions. Cap extraction concurrency on the dual-R9700 appliance and monitor queue age, GPU memory, time to first token and total response latency under mixed load. Keep the inference endpoint local and verify structured output against the chosen model.

Persist reusable L3 discoveries as **candidate facts** with source, scope and model provenance. A later query may reuse the fact after checking authorization, version freshness and applicability. A model-generated value does not acquire human approval through repeated reuse.

## 10. One user experience inside Onyx

### 10.1 Evidence drawer

Selecting a citation opens the authorized document version, highlights the relevant clause or cell and shows the page, section and review status. A derived figure opens its formula and input records. A broken anchor should trigger a repair request and clearly mark the affected claim.

### 10.2 Evidence workspace

Provide a cross-document review table. The following records are illustrative.

| Supplier | Price cap | Effective date | Source | Review status |
|---|---:|---|---|---|
| ABC | 5% | July 2026 | Amendment §2 | Verified |
| XYZ | 3% | January 2026 | Contract §4 | Verified |
| DEF | 8% | Unclear | Email | Pending |

A reviewer can confirm a quoted value, dispute its interpretation or approve the scope of an amendment. Store those decisions separately so that confirming a quotation cannot accidentally approve a business conclusion.

### 10.3 Relationship explorer

Let users move between an entity, its documents, the facts extracted from them and any dependent calculations. Display conflicting evidence alongside supporting material. Keep the graph focused on the current question.

**Frontend integration issue.** At the time of the source review, the [Onyx web package](https://github.com/onyx-dot-app/onyx/blob/main/web/package.json) pinned `pdfjs-dist` to `6.3.289`. [React Contract Annotate](https://github.com/Open-Source-Legal/react-contract-annotate) declared `^6.5.438` for PDF support. Recheck the pinned releases during implementation. Either upgrade and regression-test the shared dependency or isolate the viewer with its matching locally served PDF worker. Test multi-page highlights and native Onyx PDF previews.

## 11. Authorization and evidence invalidation

### 11.1 Unified authorization

Onyx documents [source permission synchronization](https://docs.onyx.app/overview/core_features/internal_search) as available on Enterprise and Cloud. A Community Edition deployment must supply appropriate authorization for restricted data or use licensed functionality. Begin with a controlled corpus until enforcement has been tested.

- Resolve the authenticated user and customer before retrieval. Filter documents, facts, relationships and aggregate inputs by current access.
- Recheck authorization when opening a citation, replaying a saved result, sharing a case or exporting an artifact.
- If required source access is unavailable, withhold the dependent result. Avoid revealing restricted names, counts or amounts through warnings.
- Invalidate affected caches on revocation. Test the same case with two users who have different rights, then revoke one user’s access.
- Keep review actions behind explicit role checks. Store actor, reason, timestamp and revision for every change.

For example, an employee who cannot open a compensation file must also be prevented from recovering its figures through SQL queries, graph traversal, a cached answer or an evidence preview.

### 11.2 Changes and invalidation

```mermaid
flowchart TD
    A["New amendment arrives"] --> B["Store immutable source version"]
    B --> C["Extract affected terms and scope"]
    C --> D["Find matching facts and cases"]
    D --> E["Mark dependent claims stale"]
    E --> F["Recalculate with current evidence"]
    F --> G{"Outcome resolved?"}
    G -->|Yes| H["Publish updated views"]
    G -->|No| I["Request human review"]
```

A newly signed rider can change an earlier answer even if none of its previous inputs changed. Track dependencies by agreement, item, entity and date range as well as by direct source ID. Register incoming documents before background extraction completes so affected results can be treated as pending.

Use idempotent jobs and a transactional outbox to coordinate PostgreSQL writes with search updates. A retry must not duplicate facts or review events. Reject stale search hits until the new revision is visible. Preserve earlier results for authorized historical review under the applicable retention policy.

## 12. Proposed software organization

Keep the evidence package independently testable. Limit upstream Onyx changes to explicit adapters and a small set of integration points. The following is a proposed repository layout.

```text
private-ai-appliance/
├── upstream/
│   └── onyx/
├── evidence/
│   ├── domain/
│   │   ├── document.py
│   │   ├── annotation.py
│   │   ├── entity.py
│   │   └── fact.py
│   ├── ingestion/
│   │   ├── doc_chipper_adapter.py
│   │   ├── parser_router.py
│   │   └── structural_chunker.py
│   ├── extraction/
│   │   ├── tabula_razer_adapter.py
│   │   ├── entity_resolution.py
│   │   └── fact_validation.py
│   ├── retrieval/
│   │   ├── evidence_search.py
│   │   ├── graph_search.py
│   │   └── fusion.py
│   ├── agents/
│   │   ├── evidence_presenter.py
│   │   ├── evidence_repair.py
│   │   └── verification.py
│   ├── persistence/
│   ├── permissions/
│   └── api/
├── integrations/
│   └── onyx/
│       ├── ingestion_adapter.py
│       ├── retrieval_adapter.py
│       └── citation_adapter.py
├── web/
│   └── evidence-components/
└── benchmarks/
    ├── musique/
    ├── hotpotqa/
    ├── enterprise_rag/
    └── contract_review/
```

Pin upstream releases and run compatibility tests before upgrades. Verify parser output, document-section conversion, chunk mapping, authorization and viewer navigation. Keep the model, parser, fieldset and rule revisions in each extraction record so an unexpected result can be reproduced.

## 13. Implementation roadmap

| Phase | Estimate | Deliverable and exit test |
|---|---:|---|
| 1. Architectural integration | 2 weeks | Parse one PDF through an Onyx connector with Doc Chipper. Verify that ordinary Onyx search still returns it. |
| 2. Canonical evidence model | 2 weeks | Persist versions, spans and chunk mappings. Rebuild the search index and reopen the original annotation. |
| 3. Native evidence viewer | 2 weeks | Click a citation in Onyx and highlight the correct clause, including a multi-page example. |
| 4. Structured extraction | 2–3 weeks | Run Tabula Razer locally and validate typed facts against the original text. |
| 5. Internal Evidence Presenter | 2–3 weeks | Compare flat passages, highlights, dependency ordering and bounded repair on frozen inputs. |
| 6. Enterprise hardening | 3–4 weeks | Test access revocation, stale results, duplicate jobs, backup restoration, offline operation and mixed-load performance. |
| **Total** | **13–16 weeks** | **Initial integrated appliance with a limited connector set** |

This preliminary estimate assumes a small experienced team and an operational local inference environment. It covers a focused first release. Additional connectors, complex document formats and production assurance may extend the schedule. Define authorization in phase 1 and enforce it throughout. Phase 6 stress-tests those controls.

**Evaluation plan.** Use MuSiQue and HotpotQA to isolate multi-hop retrieval and evidence presentation. Use EnterpriseRAG-Bench to assess the complete enterprise search workflow. Use reviewed contract cases to measure clause applicability, exact citation location, numerical reproducibility, missing-data handling and time to a correct human decision.

## 14. Overall recommendation

| Technology | Strategic role |
|---|---|
| **Onyx** | Enterprise application, connectors, hybrid search and agent infrastructure |
| **OpenContracts components** | Document structure, annotation, field extraction and source visualization |
| **Proprietary evidence layer** | Persistent facts, dependencies, validation, review and investigation |
| **AMD GPU appliance** | Local inference and scheduled background processing |

Build the first end-to-end path around one contract PDF, one amendment and one invoice. Ingest the source files, preserve token coordinates, extract the applicable cap and calculate the potential variance. Let a reviewer open every input, flag a mistake and see which claims require recalculation.

**The decisive acceptance test is a reindex.** Change the chunking strategy, rebuild OpenSearch and open the same reviewed claim. The system should still locate the original words, preserve the reviewer’s decision and reproduce the calculation. Then introduce a new amendment and verify that the earlier conclusion becomes stale.

Once this foundation works, extend it to procurement, contract intelligence, financial reconciliation, medical-legal chronology, compliance and auditable reporting. Each application can reuse the same connection between searchable information, verified evidence and the person responsible for a decision.
