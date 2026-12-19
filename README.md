# Enterprise Financial Risk & Compliance Intelligence Platform: agentic AI with human-in-the-loop + compliance RAG

**Live demo:** _Streamlit link (added after deployment)_. Run the covenant agent on a sample credit agreement, enter
a stressed quarter, read the cited RAG explanation and approve / escalate / reject the breach.

## Core AI concepts in this project

| Concept | Share | Where it lives |
|---|---|---|
| **Agentic AI** (headline) | 45% | LangGraph agent that extracts covenants, validates and self-corrects (max 3 attempts), tests actual figures and **pauses for a human decision** (`interrupt`) on any breach; re-tests new figures by editing graph state (`doc-agent/agent/graph.py`) |
| **RAG** | 30% | Compliance knowledge base (covenants, breach remedies, Basel III, RBI SMA/NPA, AML reporting, SR 11-7) in Qdrant with Gemini embeddings; cited answers, relevance threshold, uncited answers refused; also writes the reviewer's breach note (`doc-agent/agent/regulations.py`) |
| **LLM / Generative AI** | 25% | Gemini JSON extraction checked by Pydantic business rules; LangChain4j explanations for high-risk transaction alerts in the Java service |

```mermaid
pie title Core AI concepts
  "Agentic AI" : 45
  "RAG" : 30
  "LLM / GenAI" : 25
```


Two cooperating subsystems:

1. **Streaming transaction risk (Java / Spring Boot + Kafka + Drools + PyTorch):** every transaction is scored by a
   deep autoencoder (neural), then passed through a Drools rule base for hard compliance thresholds (symbolic).
   HIGH-risk alerts are held for **human review**, explained by an LLM (LangChain4j), and every action is written to an
   **append-only audit log** (Hibernate/JPA).
2. **Agentic covenant extraction (Python / LangGraph):** reads credit agreements, extracts financial covenants into a
   strict **Pydantic v2** schema, and **self-corrects**: validation errors are fed back into the next attempt, and past
   fixes are retrieved from **Qdrant** as few-shot examples. A detected covenant breach pauses the graph for analyst sign-off.

```
                ┌──────────── risk-service (Spring Boot) ─────────────┐
producer.py ──► │ Kafka ─► ScorerClient ─► Drools rules ─► risk level │──► Postgres: alerts, audit_events
 (Kaggle data)  │            │ REST          (neuro + symbolic)       │       │
                │            ▼                       HIGH ─► LangChain4j explanation
                │   scorer/serve.py (autoencoder)      └─► PENDING_REVIEW ─► POST /api/alerts/{id}/decision
                └────────────────────────────────────────────────────┘

doc-agent (LangGraph):
  locate covenant sections ─► extract (Gemini, JSON) ─► Pydantic validate ──ok──► breach check ──► interrupt() HITL
                                    ▲                        │ error
                                    └── error + similar past fixes (Qdrant) ◄┘   (max 3 attempts)
```

## Quick start

```bash
cp .env.example .env                 # add GEMINI_API_KEY
docker compose up -d                 # Kafka, Postgres, Qdrant
```

**Data:** download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection", ULB) into `data/`.
`doc-agent/data/docs/` ships with **15 synthetic credit agreements** (clearly marked as samples) plus `gold.json`, an answer key of 35 covenants used to score extraction precision/recall. To test on real documents, add credit agreements from SEC EDGAR full-text search
(search `"financial covenants" "leverage ratio"`, form type 8-K / 10-Q, exhibit 10.x) and save them as
`.htm`/`.pdf`/`.txt` into `doc-agent/data/docs/`.

### 1. Anomaly scorer
```bash
cd scorer && pip install -r requirements.txt
python train.py --csv ../data/creditcard.csv      # prints ROC-AUC / PR-AUC / precision / recall
uvicorn serve:app --port 8001
```

### 2. Risk service (Java 17, Maven)
```bash
cd risk-service
export GEMINI_API_KEY=...            # optional: enables LLM alert explanations
mvn spring-boot:run                  # or: -Dspring-boot.run.profiles=local  (H2, no Postgres)
```

### 3. Stream transactions
```bash
cd scorer && python producer.py --csv ../data/creditcard.csv --rate 20 --limit 3000
```
Then:
```bash
curl localhost:8080/api/stats
curl "localhost:8080/api/alerts?status=PENDING_REVIEW"
curl -X POST localhost:8080/api/alerts/1/decision -H "Content-Type: application/json" \
     -d '{"decision":"ESCALATED","reviewer":"saloni","note":"matches mule pattern"}'
curl "localhost:8080/api/audit?txnId=<txnId>"
```

### 4. Covenant-extraction agent + compliance assistant
```bash
cd doc-agent && pip install -r requirements.txt
pytest -q                                            # 17 offline tests, fake LLM (incl. headless UI test)
streamlit run app.py                                 # demo app: agent + HITL review + compliance RAG
python main.py data/docs/<agreement>.htm --financials max_leverage_ratio=4.2
python -m eval.run_eval --docs data/docs             # with vs. without failure memory
```

## Results
| Component | Metric | Value |
|---|---|---|
| Autoencoder (85,442-row test split, 148 frauds; trained on normal transactions only, no fraud labels) | ROC-AUC / PR-AUC | **0.943 / 0.308** |
| | Recall @ 99th-percentile threshold | **79.7%** of frauds caught while flagging only **1.2%** of transactions (precision 11.8%) |
| Streaming | Transactions processed / alerts / pending review | _from /api/stats_ |
| Covenant agent (15 synthetic agreements, 35 covenants) | Extraction precision / recall | **100% / 100%** |
| | Schema-valid on first LLM call | **86.7%** |
| | Schema-valid after self-correction (max 3 attempts) | **100%** |
| | Mean LLM attempts per document | 1.13 |
| | Qdrant failure memory | no measurable gain on this dataset (1.27 vs 1.13 attempts; too few failures to show an effect) |

## Design choices (interview notes)
- **Neuro-symbolic:** the autoencoder catches *unknown* patterns (trained on normal data only, so no fraud labels needed); Drools encodes
  *known, auditable* rules (sanctions, limits, velocity). Rules are explainable to compliance teams; the ML score alone is not.
- **Threshold from normal data:** the 99th percentile of reconstruction error on held-out normal transactions; fraud labels are used only for evaluation.
- **Stateless KieSession per transaction:** safe with 3 concurrent Kafka consumers.
- **Idempotent consumer:** `existsByTxnId` guard + unique constraint handles Kafka redelivery.
- **HITL:** HIGH alerts can't be closed without a named reviewer; in the agent, LangGraph `interrupt()` + checkpointer pauses and resumes the exact run.
- **Audit log:** `@Immutable` entity, insert-only, every system and human action recorded.
- **Honest negative result:** the error-memory loop is implemented and unit-tested, but on these clean synthetic documents first-pass failures were too rare (2/15) for it to show a benefit.
- **Self-correction:** JSON mode without a response schema, so Pydantic (with business rules such as "leverage must be <=") is the real gate; the exact
  validation error is re-injected; Qdrant stores error → fix pairs so a similar error later is fixed on the next try.
- **RAG for the reviewer:** when a breach is found, the agent retrieves the relevant credit-policy passages and writes a short
  cited note (consequences, waiver, equity cure) before pausing, so the analyst decides with context. The note never decides for them.
- **Re-test without re-reading:** new quarterly figures are applied with `graph.update_state(..., as_node="validate")` and the run
  resumes from the breach check, so no second LLM extraction call is needed.
- **Token control:** `locate()` keeps only windows around covenant keywords (credit agreements run 100+ pages).
