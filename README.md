# CRM Data-Unification Agent

Built by Amit Sahu (Bengaluru, India — available full-time now) as a working
example of the data-platform work a Data 360 Forward Deployed Engineer does:
take messy customer records from several sources, resolve them to one
trusted identity, unify them into a single profile, and only then let an
AI agent answer questions over that data — with a confidence gate and a
human review queue for anything conflicting or uncertain.

## The problem
A CRM holds the same customer three times over — once from the CRM itself,
once from a web form, once from a support ticket — with different name
spellings, phone formats and contact preferences. An agent that answers
from the raw records will contradict itself. Before any AI grounding can
happen, those records have to become one profile, and the merge has to be
explainable: which record won, and why.

## What this does
A multi-step agent pipeline, implemented in stdlib-only Python (no
dependencies, no API keys needed):

```
ingest → resolve (identity resolution) → unify (single profile)
       → answer (RAG over the unified profiles) → gate
   gate: high confidence → answer served (logged, with provenance)
         low confidence  → human review queue (nothing served)
         conflicting records → human review queue (never auto-merged)
```

- **Ingest:** validates and normalises each source record — emails
  lower-cased, phones stripped of formatting and the +91 country code.
- **Resolve:** identity resolution, strongest key first — email (0.95),
  phone (0.85), name + city (0.60). A phone match with a *different*
  email is a conflict, not a match: it is held for human review, never
  auto-merged.
- **Unify:** merges a record into one profile. Latest update wins for
  fields such as preferred channel, and the winning value keeps its
  source record as provenance. A record with no email and no phone is
  unresolvable and is queued, not guessed into a junk profile.
- **Answer:** keyword RAG over the unified profiles plus a small
  knowledge base of unification rules — the reply is grounded in the
  retrieved profile, never free-written.
- **Gate:** below 0.75 confidence the question goes to a human review
  queue instead of being answered.
- **Audit log:** every pipeline step logs its decision, so any profile
  or answer can be traced back to its source records.

A deterministic mock stands in where a real LLM API would plug in (marked
`LLM_SEAM` in the code); swap that function for an OpenAI/Gemini/Claude
call and nothing else changes. To run it against LangGraph/LangChain for
real, each step maps 1:1 to a LangGraph node; the retrieval step maps to a
Data 360 retriever / Agentforce grounding call.

Demo data: 8 source records (CRM, web form, support ticket, marketing
list) covering 3 customers, plus 1 conflicting record and 1
unresolvable record. The pipeline unifies them into 3 profiles and
queues 2 records for human review.

## Run it
```bash
python3 main.py        # demo on the sample records in data/
python3 eval.py        # runs the checks and prints a pass/fail report
```

Eval checks (26): identity resolution on the gold set (8 records → 3
profiles), conflict and unresolvable records queued instead of merged,
latest-update-wins with provenance, RAG retrieval returning the right
profile/rule first, grounded answers served only above the confidence
gate, unknown people and partial-name queries queued instead of answered,
and a complete 3-entry-per-record audit log.

## How it maps to a Data 360 FDE Associate role
| Posting requirement | Where it is shown here |
|---|---|
| Data ingestion from multiple sources, data modelling / ETL concepts | Ingest normalises CRM, web-form, ticket and marketing-list records into one schema |
| Identity resolution, unified customer profiles | Resolve + unify: email/phone/name-city keys, one profile per person, provenance per field |
| RAG, vector DBs and unstructured-data pipelines for Agentforce (awareness) | Retrieve + answer: RAG over the unified profiles and a rules KB; grounded answers only |
| Data governance and consent-aware handling | Conflicts and unresolvable records go to human review; nothing is auto-merged or guessed |
| Documenting structured field observations for Product & Engineering | Audit log traces every profile and answer to its source records |
| Python for data scripting and automation | Stdlib-only Python; deterministic mock LLM seam swappable for a real LLM API |

Honest note: this is a small local model of Data 360 concepts, not
hands-on Salesforce Data 360 experience — Amit holds no Salesforce
certifications and has not worked in Salesforce Professional Services.
The project shows the underlying data-platform thinking (ingestion,
identity resolution, unification, grounded retrieval) in working code.

## Push it to GitHub
```bash
cd crm-data-unification-agent
git init
git add .
git commit -m "Initial commit: CRM Data-Unification Agent"
git branch -M main
git remote add origin https://github.com/zach-1o/crm-data-unification-agent.git
git push -u origin main
```
Repo name: `crm-data-unification-agent` — create it on github.com/zach-1o first (empty repo, no README).
