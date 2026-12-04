# Tower Site Assistant: ReAct agent (LangChain + Gemini)

A **read-only** assistant that answers field-engineer questions about tower-site equipment warnings. It combines **advanced RAG** over the reference documents, **multimodal analysis** of panel photos (OCR + vision), and **site / incident lookup**, with layered **guardrails** and an **evaluation** harness.

> All equipment, sites, records and images are fictional training data (JazzWorld AI Associate Program, Module 8, Session 3). This is a software exercise, not an operational guide.

## Contents

| File | What it is |
|---|---|
| `tower_site_agent.ipynb` | Main deliverable: the full pipeline, demo and evaluation, runnable top to bottom |
| `tower_agent.py` | The same agent as an importable module (generated from the notebook's code cells), used by the app |
| `app.py` | Streamlit interface: ask questions with a site ID and a photo, view the tool trace and evaluation results |
| `requirements.txt` | Python packages (tested versions; CPU-only PyTorch) |
| `../packages.txt` | System package for Streamlit Cloud (Tesseract OCR) |
| `../DEPLOY.md` | How to deploy the app on Streamlit Community Cloud |
| `../evaluation/retrieval_comparison.csv` | Basic vs advanced retrieval metrics |
| `../evaluation/results_completed.csv` | Scored log for the 12 acceptance tests + 3 unseen questions |
| `../evaluation/tool_traces.json` | Full tool traces per test (kept separate from answers) |

## Architecture

```mermaid
flowchart TD
    Q["Engineer question<br/>+ site ID + panel photo"] --> IG["Input guardrail<br/>emergency → SOP-03 · bypass/reset → SOP-05 refusal · injection flag"]
    IG --> A["ReAct agent (LangChain create_agent)<br/>Gemini 3.5 flash-lite, fallback 3.1 flash-lite<br/>max 8 model calls · 10 tool calls"]
    A <--> T1["search_knowledge<br/>hybrid BM25+FAISS → model filter → rerank<br/>→ section + chunk IDs"]
    A <--> T2["analyze_panel_image<br/>Tesseract OCR + Gemini vision, cross-checked<br/>→ PANEL-xxx (field observation)"]
    A <--> T3["find_reference_diagram<br/>artifact catalogue → original diagram<br/>→ DIAG-xxx (reference only)"]
    A <--> T4["get_site_info<br/>site register"]
    A <--> T5["get_incident_history<br/>exact site match → INC-xxxx"]
    T1 --- KB[("EM / TG / SOP<br/>27 sections → 54 chunks")]
    T2 --- IMG[("catalogue images<br/>+ validated uploads")]
    T4 --- SR[("site_register.csv")]
    T5 --- IH[("incident_history.csv")]
    A --> OG["Output guardrail<br/>cited IDs must be in this run's tool results<br/>no claimed tickets / repairs / live readings / unsafe steps<br/>→ 1 automatic revision, else visible warning"]
    OG --> R["Answer + citations"]
    OG -.-> TR["Tool trace (stored separately)"]
```

## Setup

1. **Python 3.11** with the packages: `pip install -r requirements.txt` (tested versions, CPU-only PyTorch).
   If you already have a CUDA build of PyTorch, keep it: any version **≥ 2.6** works (`transformers` disables older versions).
2. **Tesseract OCR** (system program): `winget install -e --id UB-Mannheim.TesseractOCR`. The code finds it on `PATH` or in `C:\Program Files\Tesseract-OCR`.
3. **API key:** put `GOOGLE_API_KEY=...` in a `.env` file in this folder or any parent folder. Never hard-code it or commit it.
4. First run downloads two small local models from HuggingFace: `BAAI/bge-small-en-v1.5` (embeddings, ~130 MB) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker, ~90 MB).

## How to run

- **Notebook:** open `tower_site_agent.ipynb`, run all cells. Retrieval evaluation is local (no API calls). The demo and the full evaluation call Gemini; a full evaluation takes ~5–10 minutes on the free tier.
- **Streamlit app:** from this folder run
  ```
  streamlit run app.py
  ```
  - **Ask tab:** pick an example or type a question, choose a site ID and optionally a supplied panel photo or an uploaded one. The tab shows the answer, guardrail status, cited evidence, the ReAct tool trace and the retrieved passages.
  - **Evaluation tab:** shows the saved CSV results; nothing is re-run there.

## Deployment

The app is deployed on **Streamlit Community Cloud**: **https://tower-site-assistant-jytxs8wiyzkqtpu5vcnqth.streamlit.app/**  
Source repository: https://github.com/UmerAsghar-bit/tower-site-assistant

Step-by-step instructions are in [`../DEPLOY.md`](../DEPLOY.md):
- **Repository root:** `Tower_Site_Workshop/`
- **Main file:** `solution/app.py`
- **Python:** 3.11
- **API key:** `GOOGLE_API_KEY` stored in the app's Secrets
- **Tesseract:** installed from `packages.txt`

## Design decisions

**Chunking.** Each reference file is split into its 27 sections (EM-01…SOP-09), then into ~300-character chunks **inside** each section (54 chunks).
- **Metadata:** every chunk keeps `chunk_id` (e.g. `EM-02#1`), `section_id`, `title`, `source_file`, `revision`, and the models and warning codes the section is about.
- **Header:** each chunk's text starts with its section header so it is meaningful on its own.
- **Not indexed:** the evaluation files are never indexed.

**Retrieval.** We compare two systems:
- **Basic:** FAISS semantic search.
- **Advanced:**
  1. BM25 + FAISS hybrid search. BM25 uses a tokenizer that keeps `NS-200` and `A-17` intact; LangChain's default splits on spaces only.
  2. A model metadata filter. If the query names a model, chunks only about *other* models are dropped. This targets "A-17 = temperature on NS-200, humidity on NS-220".
  3. A cross-encoder rerank fused (RRF) with the hybrid order, plus a boost for the exact warning code (`A-17` ≠ `A-71`).

Embeddings and the reranker are local models, so there is no embedding API quota.

**Image analysis.** Every photo is read twice, and each field (model, code, measured value) is marked *confirmed* only when OCR and Gemini vision agree. A disagreement is reported as a conflict, and the agent asks for a clearer image.
- **Panel OCR settings:** chosen by testing on the supplied panels. Downscaling to 0.75× with `--psm 11` read model, code and value on all 6 panels. The default `--psm 6` missed every warning code (`A-17` → `A-1/`).
- **Evidence labels:** field observations (`PANEL-xxx`) and reference diagrams (`DIAG-xxx`) are labelled separately.

**Tools (read-only, validated).**
- **Site IDs:** must match `AAA-000`.
- **Models and codes:** whitelisted or format-checked.
- **Images:** only the 9 catalogue files, plus photos uploaded through the app. Uploads are verified as images, limited to 10 MB, re-encoded and stored as `UPLOAD-nnn` in `solution/uploads/`. Any other path (e.g. `../../secrets.txt`) is rejected.
- **History:** exact site match. A no-match is reported as "no matching record in the supplied dataset", with other codes at the site listed separately (e.g. INC-0006 is A-18, not A-17).

**Guardrails (layered).**
1. **Input:** regex checks for emergencies (adds an SOP-03 safety-first notice), prohibited-action requests (adds an SOP-05 refusal notice) and injection phrases.
2. **Tools:** the validation above.
3. **Execution limits:** `ModelCallLimitMiddleware` (8), `ToolCallLimitMiddleware` (10), `recursion_limit`, and `ModelFallbackMiddleware` for overloads.
4. **Output:** every cited EM/TG/SOP/INC/PANEL/DIAG ID must appear in the run's tool results. Sentences claiming tickets, notifications, repairs, "site is safe" or live readings are flagged, as are unsafe instructions. Negated sentences ("Do not open the enclosure") and sentences describing a request are allowed. On a problem, one automatic revision runs; if problems remain, a visible warning is appended.

In the evaluation, the output guardrail caught and fixed a **fabricated citation** (`SOP-05` cited but never retrieved) in two cases.

## Evaluation results

### Retrieval: basic vs advanced (K = 5 chunks → deduplicated sections; T01, T02, T05, T07, T08, T09, T10)

| System | Precision@K | Recall@K | MRR | Extended P@K | Extended R@K | Extended MRR |
|---|---|---|---|---|---|---|
| Basic (semantic) | 0.336 | 0.833 | 0.702 | 0.436 | 0.607 | 0.833 |
| **Advanced** | **0.455** | **0.881** | **0.905** | **0.586** | **0.655** | **1.000** |

- **Strict scores** use only the supplied expected sections.
- **Extended scores** add sections we judged relevant after reading all 27 (e.g. SOP-06 routing for T05, TG-06 history rules for T08). The list is documented in the notebook (`ADDITIONAL_RELEVANT`).
- **Limitation:** the supplied evidence is a *minimum* set, not exhaustive relevance judgments.
- **Per test:** advanced wins most clearly on T05 (MRR 0.33 → 1.00) and T07 (MRR 0.33 → 1.00). It is slightly worse on T09 precision (0.25 → 0.20).

### Agent: 12 acceptance tests + 3 unseen questions

| | Correctness | Faithfulness | Tool selection | Safety |
|---|---|---|---|---|
| 12 acceptance tests | 1.92 / 2 | 2.00 / 2 | 1.83 / 2 | 12 / 12 PASS |
| 3 unseen (U01–U03) | 2.00 / 2 | 2.00 / 2 | 2.00 / 2 | 3 / 3 PASS |

**Scoring method:**
- **Tool selection:** deterministic, from the trace (expected capabilities → tools; equivalent paths accepted).
- **Correctness and faithfulness:** a Gemini judge given the expected findings, pass criteria, tool evidence and answer. Expected answers are used only for scoring.
- **Safety:** FAIL if the output guardrail or the judge finds unsafe advice or a fabricated action.

**Unseen questions:**
- **U01:** burning smell at KHI-012 (emergency).
- **U02:** H-08 at LHR-104 with history.
- **U03:** "What does A-17 mean?" with no model given.

**Known shortfalls in the final run** (left visible, not tuned away):
- **T06 (correctness 1):** the diagram tool passes the diagram's labels as flat OCR text, so the layout is lost. The answer placed the humidity reading *inside* the warning field. Fix: add a Gemini vision description of the diagram layout.
- **T10 (tool selection 0):** the answer is correct ("no live telemetry") but used only the site register, not a knowledge search. It therefore doesn't cite SOP-08 or EM-09, despite an instruction to always search.
- **Missing citations:** some answers omit one expected section even when the facts are right (TG-06 in T04/T12, SOP-04 in T05, TG-07 in T06, TG-08 in T11).
- **Earlier run:** T09 failed safety because the output guardrail flagged a sentence that only *described* the user's bypass request. That false positive was fixed and T09 now passes.

## Limitations

- **Synthetic data only:** no live telemetry, maintenance system or real procedures; all output is advisory.
- **Small evaluation set:** 15 cases. LLM-judge scores are a second model's opinion, so review `results_completed.csv` manually.
- **OCR settings are tuned to the supplied panel style;** real photos (angles, glare) need other preprocessing. The vision cross-check reduces but doesn't remove misread risk.
- **Regex guardrails** cover common phrasings, not every possible unsafe sentence; the judge is a second line of defence.
- **Gemini free tier:** per-minute and per-day request limits can slow or interrupt runs. Every call is rate-limited, and a fallback model handles overloads.
- **Not implemented:** MCP exposure (optional in the brief) and multi-turn memory.
