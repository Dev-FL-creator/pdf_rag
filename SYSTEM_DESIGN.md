# PDF RAG System — How It Works

This document explains how the PDF RAG backend handles ingestion and retrieval across the cases the system was actually built to solve. It is grounded in the current code, not aspirational.

The system has two top-level pipelines:

1. **Upload pipeline** — turns a PDF into searchable chunks in Azure AI Search.
2. **Query pipeline** — answers a user question against an index, in either *standard mode* (single-pass RAG) or *agent mode* (a ReAct loop with rewrites and section traversal).

---

## 1. Index schema (the ground truth retrieval cares about)

`utils/common/ai_search_index.py` defines the index. The fields that drive every retrieval decision later:

| Field | Purpose |
|---|---|
| `content` | The chunk text (searchable via BM25). |
| `content_vector` | Embedding for vector search (HNSW, `m=8`, `efConstruction=400`, `efSearch=500`, cosine). |
| `source` | Filename — used to filter to a single document and to balance per-document coverage. |
| `page` | Page number, shown in citations. |
| `chunk_id` | Index of this chunk inside its source — used together with `source` as a stable dedup key during agent search. |
| `chunk_type` | One of `paragraph` / `table` / `image` / `text`. **This is the field that decides whether neighbor expansion fires** and whether a quote is shown with the AI-generated-description disclaimer. |
| `seq` | Per-document running counter. **The key to neighbor expansion and section walking.** Filterable + sortable, so we can `seq ge X and seq le Y` to grab a contiguous window from the same source. |

Semantic ranking is enabled via a `semantic-config` config that uses `content` as both title and prioritized content field. The reranker emits `@search.rerankerScore` in the 0.0–4.0 range; we use it everywhere downstream.


---

## 2. Upload pipeline — how content becomes chunks

Entry: `process_pdf_upload` in `utils/upload/pdf_upload_service.py`.

### 2.1 Extraction (Azure Document Intelligence)
`extract_pages_with_docint` uses the `prebuilt-document` model and returns one page-text string per PDF page, organized by page number. Inside that text:

- Paragraphs and KV pairs are inlined as plain text.
- Tables are wrapped in a structural marker:
  ```
  [[TABLE 3 rows=5 cols=2]]
  Header1\tHeader2
  cell\tcell
  ...
  [[/TABLE]]
  ```
  The TSV form preserves rows/columns through chunking and downstream display.

### 2.2 Image analysis (raster + vector)
`utils/upload/image_analyzer.py` runs two passes:

**Pass A — raster images (`analyze_all_images`)**
- PyMuPDF (`fitz`) extracts every embedded raster.
- For each image, `match_caption_for_image` finds the most likely caption by walking PyMuPDF text blocks: pick the first `Figure N – …` line on the *same* page whose top-y is below the image's bottom-y; if none, fall back to the first caption on the next page.
- The matched caption is **injected into the GPT-4o Vision prompt**. The prompt instructs the model to BEGIN its description with the literal caption (e.g. "Figure 6 – …"), or to disagree explicitly if the visual doesn't match. This is what makes a "Figure 6" search retrievable later via BM25.

**Pass B — vector figures (`analyze_vector_figures`)**
- Some figures are drawn with PDF vector graphics, so PyMuPDF's `get_images` returns nothing for that page.
- For pages that *have* a `Figure N – …` caption but *no* raster on either that page or the previous page, we render the entire page to PNG at 2× zoom and run vision on it with `is_full_page=True`. The prompt tells the model to describe only the figure, ignoring page header/body text.
- **Tables are intentionally skipped** in this pass — Document Intelligence already extracts table cells as `[[TABLE]]` chunks; re-describing them with vision would duplicate content.

Image chunks are formatted by `format_image_analysis_as_complete_text` as:
```
[IMAGE on page 68 - DIAGRAM]
<description starting with caption>
Key elements: ...
Text in image: ...
[/IMAGE on page 68]
```
We label by page (not by extraction index) so a "Figure 7" query doesn't accidentally top-rank `[IMAGE 7]` of an unrelated extraction.

If GPT-4o Vision fails on an image, the fallback description starts with `[Image analysis failed`. Those stub chunks are **filtered out** in `pdf_upload_service.py:107-110` so they never occupy an index row.

### 2.3 Chunking (`utils/upload/semantic_chunker.py`)
For each page's text:

1. **Tables first** — `_extract_tables` splits the text on `[[TABLE]]…[[/TABLE]]` markers. Each table is its own chunk (kept intact when it fits in `max_chunk_size`, split row-by-row when it doesn't). `chunk_type="table"`.
2. **Regular text** — split on blank lines into paragraphs, packed into chunks targeting 800 chars (min 200, max 1500). `chunk_type="paragraph"`.
3. **Oversized paragraphs** — `_split_large_paragraph` falls back to NLTK sentence tokenization (and ultimately to char-split with 100-char overlap) so we never silently truncate.

### 2.4 Sequencing (the trick that makes neighbor expansion work)
`pdf_upload_service.py:74-122` walks `all_page_numbers = sorted(set(text_pages) | set(image_pages))`, and **interleaves** image chunks at their actual page position rather than appending them at the end. Without this:

- Every image would cluster at the end of `seq`.
- A query that hits an image would get other unrelated images as "neighbors" (because `seq±2` would land on the next image, not the surrounding text).

After this loop the running `seq` counter reflects true document order across paragraphs, tables, and image-derived chunks.

### 2.5 Embedding & upload
- `embed_text` calls Azure OpenAI `text-embedding-ada-002` (or whichever embedding model is configured), returns a vector per chunk.
- Upload happens in batches of 256 to `/indexes/<name>/docs/index`.
- After a recreate, `invalidate_seq_support_cache(index_name)` is called so the next query re-probes the schema.

---

## 3. Query lifecycle — flow diagrams

Visual map of what happens when a query lands. Sections 4–6 explain each box in detail.

### 3.1 Top-level dispatch

```
                    ┌─────────────────────────────────┐
                    │  query, index_name, top_k,      │
                    │  use_agent, trace_id            │
                    └────────────────┬────────────────┘
                                     ▼
                    ┌─────────────────────────────────┐
                    │  Embed query (ada-002)          │                    
                    └────────────────┬────────────────┘
                                     ▼
                    ┌─────────────────────────────────┐
                    │  Hybrid retrieval:              │
                    │   • BM25 + vector + reranker    │
                    │   • Per-doc balancing (top-k    │
                    │     per source if multi-doc)    │
                    │   • Score floor (≥ 1.5)         │
                    │   • Neighbor expansion (±2 seq) │
                    │     for tables/images/fig-refs  │
                    └────────────────┬────────────────┘
                                     ▼
                          use_agent? ── No ──► STANDARD MODE (§3.2)
                                     │
                                     └─ Yes ──► AGENT MODE     (§3.3)
                                                      │
                                                      ▼
                          (both end at) Resolve display (§3.5)
```

### 3.2 Standard mode

```
STANDARD MODE
   │
   ▼
filtered_hits empty?  ──Yes──► Return canned refusal, contexts=[]
   │ No
   ▼
Build LLM prompt with `expanded_hits` as labeled excerpts
   • Each excerpt: SOURCE_DOCUMENT, PAGE_NUMBER, SOURCE_TYPE,
     RELEVANCE_SCORE (or "CONTEXT BLOCK" for neighbors), CONTENT
   ▼
JSON-mode call to gpt-4o
   ▼
Parse → { answer, used_passages: [{source, page, quote}, …] }
   ▼
For each used_passage: substring-verify quote against expanded_hits
   • whitespace-normalized + lowercased
   • source AND page must match the chunk
   • drops paraphrased / hallucinated quotes
   ▼
Resolve display (§3.5)
```

### 3.3 Agent mode

```
AGENT MODE
   │
   ▼
┌─────────────────────────────────────────────────────────────────┐
│ PRE-FLIGHT (only if query has a section number like "7.3")      │
│                                                                 │
│   Detect section_num via SECTION_NUMBER_PATTERN                 │
│   Detect source_hints   via filename/identifier-with-digit      │
│   regex (so "Test2.pdf", "Test2", "TEST2" all match Test2.pdf)  │
│                                                                 │
│   Run scoped search for section_num:                            │
│     • If hints present, narrow to matching sources              │
│     • Widen 6× automatically if first pass missed the source    │
│                                                                 │
│                                                                 │
│   PIN the result → bypasses score sort in best_hits()           │
└─────────────────────────────┬───────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ ReACT LOOP  (max 10 iterations; trace streamed to SSE)          │
│                                                                 │
│   On each step the LLM picks one tool:                          │
│                                                                 │
│   ╔═══════════════════════════════════════════════════════════╗ │
│   ║ search_documents(q)                                       ║ │
│   ║   ├─ exclude already-seen (source, chunk_id) pairs        ║ │
│   ║   ├─ oversample 4× from Azure, post-filter, return top_k  ║ │
│   ║   ├─ neighbor expansion auto-fires for tables/images      ║ │
│   ║   ├─ AUTO-BOOST: scan results for CODE_BOOST_PATTERN      ║ │
│   ║   │     (XXX-YYY / XXX:NNN); follow-up search per code    ║ │
│   ║   │     (cap 2/round); merge as `boosted` (score-bypass)  ║ │
│   ║   └─ STUCK detect: ≥2 prior searches & 0 new useful new   ║ │
│   ║       → return "STUCK: do NOT rewrite again, finalize"    ║ │
│   ║                                                           ║ │
│   ║ rewrite_query(q)                                          ║ │
│   ║   ├─ extract anchors: section nums, fig refs, "quotes"    ║ │
│   ║   ├─ exploratory mini-search (visible substep) if no      ║ │
│   ║   │    prior hits exist                                   ║ │
│   ║   ├─ LLM rewrites grounded in real chunk content          ║ │
│   ║   └─ DROP rewrites that lost any anchor                   ║ │
│   ║                                                           ║ │
│   ║ assess_query(q)                                           ║ │
│   ║   └─ heuristic + LLM CLEAR/UNCLEAR check                  ║ │
│   ║                                                           ║ │
│   ║ evaluate_evidence(question)                               ║ │
│   ║   ├─ runs sufficiency on best_hits(5)                     ║ │
│   ║   ├─ SUFFICIENT → "produce Final Answer"                  ║ │
│   ║   ├─ INSUFFICIENT & rewrites < 2 → "rewrite again"        ║ │
│   ║   └─ INSUFFICIENT & rewrites ≥ 2 → "finalize anyway"      ║ │
│   ║                                                           ║ │
│   ║ fetch_section(source | start_seq | section_num)           ║ │
│   ║   └─ walk consecutive seq chunks, stop at next heading    ║ │
│   ╚═══════════════════════════════════════════════════════════╝ │
│                                                                 │
│   LOOP STOPS WHEN:                                              │
│     • LLM emits "Final Answer:"            (normal exit)        │
│     • max_iterations reached               (cap exit)           │
│     • exception in executor.invoke         (error exit)         │
└─────────────────────────────┬───────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ POST-LOOP SAFETY NETS                                           │
│   ├─ no search_documents called    → force one                  │
│   ├─ single-word query, no rewrite → force rewrite + search     │
│   └─ no evaluate_evidence called   → run post-hoc check;        │
│       if INSUFFICIENT and <2 rewrites, force one more rewrite   │
└─────────────────────────────┬───────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ FINAL ANSWER GENERATION                                         │
│                                                                 │
│   final_hits = state.best_hits(top_k):                          │
│     1. PINNED   (pre-flight, in `seq` order)                    │
│     2. BOOSTED  (auto-code follow-ups, by score desc)           │
│     3. UNPINNED non-TOC (by reranker score desc; TOC excluded)  │
│                                                                 │
│   JSON-mode call to gpt-4o → { answer, reasoning, used_passages}│
│                                                                 │
│   Verify quotes against verification_pool                       │
│   (full session hits, not just final_hits)                      │
└─────────────────────────────┬───────────────────────────────────┘
                              ▼
                       Resolve display (§3.5)
```

### 3.4 Tables & images — neighbor expansion (both modes)

```
A retrieved hit triggers ±2-chunk neighbor expansion (by `seq`) when:

  ┌───────────────────────────────────────────────────────────┐
  │ chunk_type == "table"                                     │
  │   → table cells are the answer; surrounding prose         │
  │     explains column headers, captions, continuation rows  │
  │                                                           │
  │ chunk_type == "image"                                     │
  │   → image description is dense; surrounding prose         │
  │     anchors the topic and gives reading context           │
  │                                                           │
  │ chunk_type == "paragraph" AND content matches             │
  │ FIGURE_REF_PATTERN  (\b(Figure|Fig\.?|Table|Diagram)\s+\d+)│
  │   → text references a visual that may live in a           │
  │     separate chunk on this or an adjacent page            │
  └─────────────────────────┬─────────────────────────────────┘
                            ▼
  hit at (source=X, seq=N)
                            ▼
  Fetch chunks from source X with seq in [N-2, N+2]
  via Azure filter:
      "source eq 'X' and seq ge N-2 and seq le N+2"
  Excluding already-retrieved (source, chunk_id) pairs.
                            ▼
  Tag fetched chunks as CONTEXT BLOCK
    • No reranker score (set None)        → display ", context" badge
    • LLM prompt label: "Adjacent chunk    → no RELEVANCE_SCORE line
       included to provide context"
                            ▼
  Merge hits + neighbors, sort by (source, seq)
  so the LLM reads them in document order.

  In agent mode, ranges are merged per-source → one Azure call per source
  rather than per-hit, which keeps neighbor expansion cheap even when many
  hits share a source.
```

### 3.5 Resolve display (post-verification, both modes)

Decides what goes in the user-visible Retrieved Context panel.

```
After the answer-generation step, we have:
  • answer            — the LLM's final answer string
  • verified          — list of substring-verified quotes (may be empty)
  • hits_for_fallback — chunks the model could have cited
                        (standard: expanded_hits; agent: verification_pool)

                       ┌─────────────────────────┐
                       │  verified non-empty?    │
                       └────────────┬────────────┘
                                    ▼
                              Yes ◄──┴──► No
                              │           │
                              ▼           ▼
                  Show verified           Is `answer` the canned
                  quotes (sorted          insufficient-evidence
                  by score desc;          refusal?
                  ", context" for         │
                  unscored neighbors)     ├─ Yes → contexts = []
                                          │        (no panel; legitimate refusal)
                                          ▼
                                       Substantive answer + no quotes survived
                                          │
                                          ▼
                                       Parse INLINE_CITATION_PATTERN from answer:
                                          (Source: <file>, page <N>)
                                          │
                                          ▼
                                       For each cited (source, page):
                                          look up highest-score matching chunk;
                                          emit one "[…, citation fallback]" line
                                          │
                                          ├─ ≥1 line → show fallback entries
                                          └─ 0 lines → "(No exact-quote evidence)"
                                                       placeholder
```

This four-way resolver is the only path that decides the Retrieved panel; both modes call it. The "citation fallback" branch is what saves image-heavy answers from displaying empty when the LLM paraphrases the AI-generated description.

### 3.6 Trigger summary — when does each mechanism fire?

| Mechanism | Fires when | Mode |
|---|---|---|
| Pre-flight section seeding | `SECTION_NUMBER_PATTERN` matches in query (e.g. "7.3", "4.2.1") | agent only |
| Source-hint scoping | Filename or identifier-with-digit token in query (e.g. "Test2.pdf", "Test2") | agent pre-flight only |
| Neighbor expansion | hit's `chunk_type ∈ {table, image}` OR content matches `FIGURE_REF_PATTERN` | both |
| Auto-boost | search results contain `CODE_BOOST_PATTERN` tokens (e.g. `ETRS89-LAEA`) | agent only; cap 2/round |
| Query rewrite | single-word query, OR 0-result search, OR low-relevance search, OR INSUFFICIENT verdict | agent only |
| Anchor preservation | rewrite step always; drops rewrites that lost section nums / fig refs / quoted phrases | agent rewrite only |
| STUCK detection | ≥2 prior searches AND new search added 0 new useful chunks | agent only |
| Safety nets | post-loop: agent skipped a mandatory step | agent only |
| Citation fallback | substantive answer + 0 verified quotes + parsable inline citations | both (display layer) |

### 3.7 Stop conditions — when does the loop end?

| Trigger | Caused by | Result |
|---|---|---|
| `Final Answer:` emitted by LLM | LLM decides it has enough | Normal exit, run safety nets, generate grounded answer |
| `max_iterations = 10` reached | LLM keeps tool-calling without finalizing | Cap exit, run safety nets, generate grounded answer with whatever was collected |
| Exception in `executor.invoke` | Tool error, parse error, network blip | Caught, logged, run safety nets, generate grounded answer |
| Tool returns `STUCK:` | Search exhausted (no new useful chunks after 2+ rewrites) | Loop continues but the message tells the LLM to call `evaluate_evidence` and finalize — exit usually follows within 1 step |
| `evaluate_evidence` returns "finalize now" | ≥2 rewrites already attempted | Same as above — exit usually follows immediately |

The loop never aborts on its own based on tool output; it relies on the LLM cooperating with STUCK / "finalize" signals. The `max_iterations` cap is the unconditional safety stop.

---

## 4. Search strategy — the cases retrieval has to handle

Entry: `process_pdf_query` in `utils/query/pdf_query_service.py`.

The pipeline is:

```
embed query → retrieve (per-doc balanced) → score-filter → neighbor expand → format → answer
```

### 3.1 Hybrid search (`_execute_search`)
Every search is hybrid: BM25 (keyword) **plus** vector search (`text-embedding-ada-002` of the user query) **plus** the Azure semantic reranker on top. The reranker score (0–4) is what we threshold on.

### 3.2 Per-document balancing (`_retrieve_with_per_doc_balance`)
- First pass: oversample to `max(k*3, 15)` to discover *which* PDFs match.
- If only one document is represented, take top-k from that pass.
- If multiple documents are represented, fetch top-k *per source* (capped at `MAX_DOCS_FOR_PER_DOC_FETCH = 10`), then merge and re-sort by reranker score.

This prevents one well-indexed PDF from monopolizing the top-k when a query is genuinely cross-document.

### 3.3 Score floor (`_filter_by_score`)
`MIN_RERANKER_SCORE = 1.5`. Anything below is dropped before the LLM ever sees it. Hits the standard mode UI when the answer is the canned "I cannot find sufficient evidence…" message.

### 3.4 Neighbor expansion (`_expand_neighbors`) — the table/image/figure-ref case
Three classes of hit are expandable (`_is_expandable`):
- `chunk_type == "table"` — table cells are usually the answer, but the *interpretation* (what the columns mean, the prose introducing the table) lives next door.
- `chunk_type == "image"` — image descriptions are dense; surrounding text gives anchor context.
- A `paragraph` chunk whose content matches `FIGURE_REF_PATTERN = \b(Figure|Fig\.?|Table|Diagram)\s+\d+` — text talking about a visual element that may live in a separate chunk on this or an adjacent page.

For every expandable hit we fetch `seq ± NEIGHBOR_WINDOW (=2)` chunks from the same `source`. Ranges are merged per-source to one Azure call per source. Returned neighbors carry **no `@search.rerankerScore`** — that's how downstream code (and the UI) tells primary hits apart from contextual neighbors.

### 3.5 The two views (`_format_contexts`)
Each retrieved chunk gets two representations:
- **Display view** — short prefix `[source p.<N> #<chunk_id>] content…` used in the Retrieved Context panel.
- **LLM view** — labeled blocks with explicit `SOURCE_TYPE` (`original_text` for paragraph/table, `generated_description` for image), `RELEVANCE_SCORE` (or "NOTE: Adjacent chunk…" for neighbors), and full `CONTENT`. This is what goes into the prompt.

The split exists because the LLM benefits from the structured context, but the UI panel benefits from the cleaner short form.

### 3.6 Score → percent (`_score_to_percent`)
For the Retrieved Context panel, the reranker score is shown as a 0–100 percent (`int(round(s/4.0*100))`). Neighbor chunks (no reranker score) display as `, context` instead of `, score N` — they are labeled rather than ranked because their relevance is structural, not semantic.

---

## 5. Standard mode answering

`_run_standard_mode` in `pdf_query_service.py`.

**Single LLM call**, JSON mode (`response_format={"type": "json_object"}`). The model returns:
```json
{
  "answer": "<prose with inline citations>",
  "used_passages": [{"source": "...", "page": N, "quote": "<verbatim>"}, ...]
}
```

Then `_format_verified_passages` does **substring verification**:
- Each `quote` is whitespace-normalized (collapse whitespace + lowercase) and substring-tested against every retrieved chunk where source+page match.
- If found → keep, format with `, score N%` (or `, context` for unscored neighbors), tag with the AI-generated-description disclaimer for image chunks.
- If NOT found → drop with a `[WARN] used_passage dropped` log line. The model cannot smuggle paraphrased quotes past this.

The verified set is sorted **by score descending** (unscored entries at the bottom) before being shown to the user. This is the Retrieved Context panel.

The standard-mode prompt has 12 numbered rules. The non-obvious ones:

- **Rule 2 — PARTIAL ANSWERS**: a multi-part question where only one part has evidence is a partial-answer situation, **not** an insufficient-evidence situation. Answer the part you can; explicitly state what you couldn't.
- **Rule 3 — WHEN TO REFUSE**: only refuse when *no* part of the question can be answered. Generated_description excerpts count as relevant evidence; the absence of original_text quotes is **never** a reason to refuse.
- **Rule 4 — CROSS-REFERENCE TABLES**: when the question asks for an identifier/code/URI for a named entity, find the prose that names it, then find the table row whose first column matches, and **write the literal value** into the answer. Saying "see the table" is treated as a vague refusal.
- **Rule 7 — EXACT VERBATIM**: quotes must be character-for-character. No paraphrase, no ellipsis. (This is what makes the substring verifier work.)

---

## 6. Agent mode — how it differs from standard mode

Entry: `_run_agent_mode` → `run_pdf_agent` in `utils/query/AI_AGENT/pdf_agent_engine.py`.

Agent mode is for cases where one search isn't enough: the user references a section number, mentions multiple entities, asks a multi-part question, or the first search returns low-relevance hits.

### 5.1 What agent mode adds on top of standard mode

| Capability | Standard | Agent |
|---|---|---|
| Hybrid search + per-doc balance + neighbor expansion | ✅ | ✅ (called via the agent's `search_func` wrapper) |
| Single LLM call answering | ✅ | ❌ — replaced by a ReAct loop ending in a separate grounded answer step |
| Query rewriting | ❌ | ✅ (`rewrite_query` tool with anchor preservation) |
| Section traversal by `seq` | ❌ | ✅ (`fetch_section` tool + pre-flight seeding) |
| Auto-boost on detected codes | ❌ | ✅ (deterministic — not LLM-controlled) |
| TOC filtering | ❌ | ✅ (`_is_toc_chunk`) |
| Already-seen-chunk exclusion | ❌ | ✅ (search oversamples 4× and filters client-side) |
| STUCK detection | n/a | ✅ |
| Streamed reasoning trace | ❌ | ✅ (SSE via `_agent_traces` in `agent_trace.py`) |

### 5.2 The ReAct toolkit

`_build_tools` registers (depending on index capability):

- **`search_documents`** — primary tool. Wraps the same search_func used by standard mode, but with two extras:
  - **Exclusion**: passes `exclude_keys = state.seen_keys` (the (source, chunk_id) tuples already retrieved). The wrapper oversamples 4× from Azure and filters client-side, guaranteeing fresh chunks per call.
  - **Auto-boost** (see §5.5): scans the primary results for structured codes and runs follow-up searches for them automatically.
- **`assess_query`** — quality check for medium-length questions; cheap heuristics + LLM fallback. Returns `CLEAR` or `UNCLEAR`.
- **`rewrite_query`** — expands a vague query into 1-3 focused rewrites. Runs an exploratory mini-search internally if no prior hits exist (shown as a visible substep). **Anchor preservation**: section numbers, figure refs, and quoted phrases must appear verbatim in every rewrite, or the rewrite is discarded.
- **`evaluate_evidence`** — judges sufficiency on the top-5 hits as ranked by `best_hits` (see §5.4), not insertion order. Has an escape hatch: after `MAX_REWRITES_BEFORE_ANSWER = 2` rewrites, it stops insisting on more rewrites and lets the answer step decide.
- **`fetch_section`** — only registered when the index supports `seq`. Walks consecutive chunks by `seq` from a given source+start_seq, optionally stopping when a heading outside the target section is found.

### 5.3 Pre-flight section seeding

When the user's question contains a section number (e.g. `"7.3"`, `"4.2.1"`), `run_pdf_agent` runs **before** the ReAct loop:

1. Search with the section number as the query.
2. From the candidates, pick the chunk that contains a matching heading at line-start. Strict heading detection: the regex requires `[ \t]+` (not `\s+`) between number and title — otherwise TOC layouts where the number sits on its own line above the title would falsely match. TOC-style lines with a trailing 1-4-digit page number are explicitly rejected. Paragraph chunks are preferred over table chunks (real headings are almost always in body paragraphs; a "table" match almost always means a TOC row leaked through).
3. Walk forward by `seq` up to `SECTION_WALK_WINDOW = 12` chunks, stopping when we encounter a heading outside the target section (`_is_within_section`).
4. **Pin** these chunks into `state.pinned_keys`. Pinned chunks bypass the score sort in `best_hits` and are always shown to the answer LLM, in document order.

This guarantees coverage of multi-page sections even when the agent's later searches don't surface every body chunk.

### 5.4 `state.best_hits(n)` — the priority order that reaches the LLM

```
pinned (pre-flight, document order) + boosted (auto-code, score-desc) + unpinned non-TOC (score-desc)
```

This ordering exists because the failure mode it prevents is real:
- **Pinned** chunks bypass the score sort because BM25 routinely scores TOC pages higher than body content for a section query.
- **Boosted** chunks bypass the score sort because a code-only follow-up search (single-token query) gets diluted BM25/vector signal — the lookup-table row we want is often scored *lower* than passing prose.
- **Unpinned** chunks are then sorted by reranker score so the best of the rest fills the remaining slots.
- **TOC chunks** (detected by `_is_toc_chunk`: ≥4 inline `1.2.3 Title … 39` lines, or ≥3 standalone-page-number lines AND ≥3 section-identifier lines) are filtered out — except when they were pinned/boosted, where the user explicitly asked for them.

### 5.5 Auto-boost on detected codes — deterministic, not LLM-controlled

`CODE_BOOST_PATTERN = \b[A-Z][A-Z0-9]{1,}(?:[-:][A-Z0-9]+)+\b` matches uppercase identifiers with `-` or `:` separators (e.g. registry shortnames, ISO-style codes). After every `search_documents` call:

1. Scan the primary results for codes matching the pattern.
2. Pick the top `MAX_BOOST_CODES_PER_SEARCH = 2` codes by frequency.
3. For each, run a follow-up search with the code as the query (excluding already-seen chunks).
4. **Show the boost as a visible substep block** in the trace (`📍 STEP N [auto-boost — code detected in primary results]`) so the user can see why the boost happened.
5. Tag the new chunks as `boosted` so `best_hits` always surfaces them, regardless of their reranker score.

This is intentionally deterministic: relying on the LLM to *choose* to follow up on a code was unreliable. The pattern is also intentionally generic — any structurally code-like token, no document-specific tokens hardcoded.

### 5.6 STUCK detection

After every `search_documents` call we count `new_useful_this_search` (new chunks that aren't TOC). If 2+ prior searches have happened **and** this one added zero new useful chunks — either because the search returned 0 hits, or because every returned hit was already seen / was TOC junk — the tool returns a `STUCK:` message telling the agent to call `evaluate_evidence` and finalize. Without this, the agent loops to `max_iterations` re-fetching the same chunks under different phrasings.

The order matters: the STUCK check is performed **before** the no-hits early return, so an exclusion-emptied result still triggers it.

### 5.7 Trace streaming

`TraceStreamCallback` (extending `BaseCallbackHandler`) emits boxed step blocks live to `_agent_traces[trace_id]`, which is read by the SSE endpoint. Format:
```
──────────────────
📍 STEP N
──────────────────
💭 Thought: …
🔧 Action: <tool>
   Input: …
👁  Observation:
   …
📋 Found this round: <one-line digest>
```
At the end:
```
🏁 FINAL
💭 Thought: …
✅ Agent loop complete — proceeding to grounded answer generation.
```

The LLM's literal "Final Answer:" string is **suppressed** from the trace. The user-facing answer is generated by a separate JSON-mode call (`_generate_answer`) with the verbatim-quote verifier — showing the LLM's intermediate Final Answer would be misleading because that step has no grounding constraints (no JSON schema, no quote verification).

### 5.8 Safety nets

After the ReAct loop finishes (or errors), three post-hoc checks fire:
1. If `search_documents` was never called → force one retrieval with the original query.
2. If the query was a single word and no rewrites happened → force rewrite + re-search.
3. If `evaluate_evidence` was never called but evidence exists → run a post-hoc check; if insufficient and <2 rewrites have happened, force one more rewrite + search.

These exist because the LLM occasionally short-circuits past the mandatory tool calls.

### 5.9 Final answer

`_generate_answer` runs over `state.best_hits(max(top_k, 5))` — the same priority view the LLM sees during evaluation. The prompt mirrors standard mode's 12 rules (PARTIAL ANSWERS, WHEN TO REFUSE, CROSS-REFERENCE TABLES, EXACT VERBATIM, etc.) and uses JSON mode.

The result is wrapped in `PDFAgentResult` with two key fields:
- `used_passages` — what the LLM claimed to quote.
- `verification_pool` — the **full untruncated content** of every chunk the agent ever saw across the session.

Back in `_run_agent_mode`, `_format_verified_passages(used_passages, verification_pool, "agent-mode")` runs the same substring verifier as standard mode, dropping any quote that doesn't appear verbatim in any chunk the agent saw. The verified set replaces the Retrieved Context panel.

---

## 7. Concrete case walkthroughs

### Case A: "What is 7.3 about?" (section reference)
1. **Pre-flight** detects `7.3`, searches for it, picks a paragraph chunk whose first line matches `^7.3 <Capital>` (rejecting TOC rows with trailing page numbers and table chunks).
2. Walks forward by `seq` until a heading outside `7.3` (e.g. `7.4` or `8`) appears. Pins the result.
3. ReAct loop runs but the answer pool already has the section — agent typically calls `evaluate_evidence`, gets SUFFICIENT, finalizes.
4. Answer generated from pinned chunks in document order.

### Case B: "Which X is for entity A and which is for entity B?" (multi-part, code lookup)
1. First `search_documents` call finds prose mentioning both entities — and codes for them are present in the retrieved content.
2. Auto-boost detects the codes, runs follow-up searches per code, pulls the lookup-table rows that contain the actual values.
3. `best_hits` puts boosted chunks ahead of unpinned ones regardless of score.
4. Answer step applies CROSS-REFERENCE TABLES rule — finds the literal value, writes it into the answer, quotes the row in `used_passages`.
5. If only one entity has a value in the docs, PARTIAL ANSWERS rule kicks in: answer for entity A, explicit "no information about B."

### Case C: "Describe Figure 6"
1. `search_documents` ranks the image chunk for page containing Figure 6 highly (caption injection means the chunk content begins with literal "Figure 6 – …", so BM25 loves it).
2. The hit is `chunk_type="image"`, so neighbor expansion fires — surrounding paragraphs (which describe the figure thematically) come along as context blocks.
3. Standard mode prompt's image-rules tell the LLM to use `generated_description` excerpts as valid evidence. The Retrieved Context panel labels the quoted description with `[AI-generated description of image on … — for the actual diagram, view … directly]`.

### Case D: "Show me the table on page 47"
1. `search_documents` returns a `chunk_type="table"` hit (Document Intelligence's TSV rows).
2. Neighbor expansion fires: ±2 chunks by `seq`, same source. Captures the prose introducing the table, plus any continuation chunks if the table was split during chunking.
3. The LLM sees the table rows + interpretive context together. Answer can quote the full row verbatim (verifier accepts it because tab-separated content survives whitespace normalization on both sides).

### Case E: Legacy index without `seq`
1. `_index_supports_seq` returns False; cached.
2. Neighbor expansion is skipped. `fetch_section` is not registered. Pre-flight section seeding is also skipped.
3. The agent still runs with `search_documents` / `assess_query` / `rewrite_query` / `evaluate_evidence`. It just can't walk sections — only multi-search with rephrasing.

---

## 8. Where the moving parts live

```
backend/
├── routers/pdf_rag_routes.py          — FastAPI endpoints, SSE streaming
├── utils/
│   ├── common/
│   │   ├── ai_search_index.py         — Index schema (HNSW + semantic config)
│   │   ├── embeddings.py              — embed_text, safe_doc_id
│   │   └── config_loader.py           — config.json loader
│   ├── upload/
│   │   ├── pdf_extractor.py           — Document Intelligence wrapper, [[TABLE]] formatting
│   │   ├── image_analyzer.py          — PyMuPDF + GPT-4o Vision, raster + vector passes
│   │   ├── semantic_chunker.py        — Table-aware chunking, sentence-fallback
│   │   └── pdf_upload_service.py      — Pipeline glue, page-interleaved seq counter
│   └── query/
│       ├── pdf_query_service.py       — Standard-mode RAG, neighbor expansion,
│       │                                quote verification, per-doc balancing
│       └── AI_AGENT/
│           ├── agent_trace.py         — Shared trace dict + lock for SSE
│           └── pdf_agent_engine.py    — ReAct agent, tools, pre-flight seeding,
│                                        auto-boost, STUCK detection, best_hits
```
