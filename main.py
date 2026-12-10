"""CRM data-unification agent.

The problem this mirrors: a CRM holds the same customer three times over —
once from the CRM itself, once from a web form, once from a support ticket —
with different spellings, phone formats and contact preferences. Before an
AI agent can answer anything about that customer, those records have to
become one trusted profile. That is what Salesforce Data 360 does
(ingestion -> identity resolution -> unified profile -> activation and
AI grounding), and this agent is a small, working model of it.

Pipeline (stdlib-only Python, no API keys, no dependencies):

    ingest -> resolve (identity resolution) -> unify (single profile)
           -> answer (RAG over the unified profiles) -> gate

       gate: high confidence  -> answer served (logged, with provenance)
             low confidence   -> human review queue (nothing served)
             conflicting records -> human review queue (never auto-merged)

A deterministic mock stands in where a real LLM API would plug in
(marked LLM_SEAM); swap that function for an OpenAI/Gemini/Claude call
and nothing else changes. To run it against LangGraph/LangChain for real,
each step maps 1:1 to a LangGraph node; the retrieval step maps to a
Data 360 retriever / Agentforce grounding call.

Run:  python3 main.py     # demo on data/sources.json
      python3 eval.py     # checks and pass/fail report
"""
import json
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
STOP = set("the a an and or of to in on for with is it i my me please what which does do".split())
GATE_THRESHOLD = 0.75


# ---------------------------------------------------------------- LLM seam
def llm_seam(prompt):
    """Deterministic stand-in for an LLM call. Replace with a real
    LLM API call (OpenAI/Gemini/Claude) — same input, same output shape.
    Here it classifies the question intent; entity extraction is
    deterministic string matching below."""
    text = prompt.lower()
    if "channel" in text or "contact" in text or "reach" in text:
        return "channel"
    if "plan" in text:
        return "plan"
    if "email" in text:
        return "email"
    if "city" in text or "where" in text or "based" in text:
        return "city"
    if "conflict" in text or "disagree" in text:
        return "conflict"
    return "general"


# ---------------------------------------------------------------- normalisers
def normalize_email(value):
    return value.strip().lower() if value else None


def normalize_phone(value):
    """Strip formatting; drop the +91 country code so 9810012345,
    +91 98100 12345 and +91-98100-12345 are the same key."""
    if not value:
        return None
    digits = re.sub(r"\D", "", value)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    return digits or None


def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


# ---------------------------------------------------------------- pipeline nodes
def ingest(record):
    """Node 1: validate and normalise one incoming source record."""
    return {"id": record["id"], "source": record["source"],
            "name": (record.get("name") or "").strip(),
            "email": normalize_email(record.get("email")),
            "phone": normalize_phone(record.get("phone")),
            "city": (record.get("city") or "").strip(),
            "plan": record.get("plan"),
            "channel": record.get("channel"),
            "segment": record.get("segment"),
            "updated": record.get("updated", "")}


def resolve(record, profiles):
    """Node 2: identity resolution against the profiles built so far.
    Match keys, strongest first: email (0.95), phone (0.85),
    name + city (0.60). A phone match with a *different* email is a
    conflict, not a match — it must never be auto-merged."""
    if not record["email"] and not record["phone"]:
        return None, "unresolvable", 0.0, False
    for pid, prof in profiles.items():
        if record["email"] and record["email"] in prof["emails"]:
            return pid, "email", 0.95, False
    for pid, prof in profiles.items():
        if record["phone"] and record["phone"] in prof["phones"]:
            if record["email"] and prof["emails"] and \
                    record["email"] not in prof["emails"]:
                return pid, "phone-conflict", 0.60, True
            return pid, "phone", 0.85, False
    for pid, prof in profiles.items():
        name_hit = tokenize(record["name"]) & tokenize(prof["name"])
        if name_hit and record["city"] and \
                record["city"].lower() == prof["city"].lower():
            return pid, "name-city", 0.60, False
    return None, "no-match", 0.0, False


def unify(profile, record):
    """Node 3: merge one record into a unified profile. Latest update
    wins for channel/plan; every field keeps its provenance."""
    profile["source_ids"].append(record["id"])
    profile["sources"].append(record["source"])
    if record["email"]:
        profile["emails"].add(record["email"])
    if record["phone"]:
        profile["phones"].add(record["phone"])
    if not profile["name"] or len(record["name"]) > len(profile["name"]):
        profile["name"] = record["name"]
    if record["city"] and not profile["city"]:
        profile["city"] = record["city"]
    for field in ("plan", "channel", "segment"):
        if record[field] and (not profile.get(field) or
                              record["updated"] >= profile.get(field + "_updated", "")):
            profile[field] = record[field]
            profile[field + "_updated"] = record["updated"]
            profile["provenance"][field] = record["id"]
    return profile


def new_profile(record):
    prof = {"name": record["name"], "emails": set(), "phones": set(),
            "city": record["city"], "plan": None, "channel": None,
            "segment": None, "source_ids": [], "sources": [],
            "provenance": {}}
    return unify(prof, record)


def retrieve(query, profiles, kb, top_n=1):
    """Node 4a: RAG — keyword retrieval over the unified profiles and
    over the unification-rule knowledge base. The answer is grounded
    in the retrieved profile, never free-written."""
    words = tokenize(query)
    scored = []
    for pid, prof in profiles.items():
        name_words = tokenize(prof["name"])
        email_words = set()
        for e in prof["emails"]:
            email_words |= tokenize(e.replace("@", " ").replace(".", " "))
        score = len(words & name_words) * 3 + len(words & email_words)
        scored.append((pid, score))
    scored.sort(key=lambda p: -p[1])
    kb_scored = []
    for art in kb:
        tags = set(t.lower() for t in art["tags"])
        body_words = tokenize(art["title"] + " " + art["body"])
        kb_scored.append((art, len(words & tags) * 2 + len(words & body_words)))
    kb_scored.sort(key=lambda p: -p[1])
    return scored[:top_n], kb_scored[:top_n]


def answer(query, profiles, kb):
    """Node 4b: draft a grounded answer from the retrieved profile."""
    ranked, kb_top = retrieve(query, profiles, kb)
    pid, score = ranked[0] if ranked else (None, 0)
    intent = llm_seam(query)
    if pid is None or score == 0:
        return None, 0.30, None, intent
    prof = profiles[pid]
    name_words = tokenize(prof["name"])
    full_name_match = bool(tokenize(query) & name_words) and \
        len(tokenize(query) & name_words) >= min(2, len(name_words))
    confidence = 0.90 if full_name_match else 0.60
    if intent == "channel":
        text = ("%s's preferred contact channel is %s (latest update %s, "
                "source record %s)." % (prof["name"], prof["channel"] or "not recorded",
                                        prof.get("channel_updated", "unknown"),
                                        prof["provenance"].get("channel", "—")))
    elif intent == "plan":
        text = ("%s is on the %s plan." % (prof["name"], prof["plan"] or "not recorded"))
    elif intent == "email":
        text = ("%s's email is %s." % (prof["name"], sorted(prof["emails"])[0]))
        if prof.get("conflict_note"):
            text += " Note: %s" % prof["conflict_note"]
    elif intent == "city":
        text = ("%s is based in %s." % (prof["name"], prof["city"] or "not recorded"))
    elif intent == "conflict":
        rule = kb_top[0][0] if kb_top and kb_top[0][1] > 0 else None
        text = ("%s: %s" % (rule["title"], rule["body"]) if rule else
                "Conflicting records are held for human review, never auto-merged.")
    else:
        text = ("%s — unified profile from %d source record(s) (%s); "
                "email %s; city %s." % (prof["name"], len(prof["source_ids"]),
                                        ", ".join(prof["sources"]),
                                        sorted(prof["emails"])[0] if prof["emails"] else "—",
                                        prof["city"] or "—"))
    return text, confidence, pid, intent


def gate(answer_text, confidence):
    """Node 5: confidence gate. Low confidence -> human review queue;
    nothing is served without a grounded, confident answer."""
    if answer_text is not None and confidence >= GATE_THRESHOLD:
        return {"status": "answered", "answer": answer_text,
                "approved_by": "agent (high confidence)"}
    return {"status": "queued-for-review", "answer": answer_text,
            "approved_by": None}


def run_pipeline(records, kb):
    """Run ingest -> resolve -> unify over every source record.
    Returns (profiles, review_queue, audit_log)."""
    profiles = {}
    review_queue = []
    audit_log = []
    counter = 0
    for raw in records:
        rec = ingest(raw)
        audit_log.append("ingest: %s from %s" % (rec["id"], rec["source"]))
        pid, match, score, conflict = resolve(rec, profiles)
        audit_log.append("resolve: %s match=%s score=%.2f conflict=%s"
                         % (rec["id"], match, score, conflict))
        if conflict:
            review_queue.append({"record": rec["id"], "reason":
                                 "phone matches profile %s but email differs "
                                 "— possible second identity, needs a human" % pid})
            profiles[pid]["conflict_note"] = (
                "a conflicting record (%s) with a different email for the "
                "same phone is held for human review" % rec["id"])
            audit_log.append("unify: %s NOT merged (conflict) -> review queue" % rec["id"])
        elif match == "unresolvable":
            review_queue.append({"record": rec["id"], "reason":
                                 "no email or phone — cannot resolve identity"})
            audit_log.append("unify: %s NOT merged (unresolvable) -> review queue" % rec["id"])
        elif pid is None:
            counter += 1
            pid = "P-%02d" % counter
            profiles[pid] = new_profile(rec)
            audit_log.append("unify: %s -> new profile %s" % (rec["id"], pid))
        else:
            unify(profiles[pid], rec)
            audit_log.append("unify: %s merged into %s" % (rec["id"], pid))
    return profiles, review_queue, audit_log


def run_qa(query, profiles, kb):
    """Answer one question over the unified profiles, with gating."""
    text, confidence, pid, intent = answer(query, profiles, kb)
    outcome = gate(text, confidence)
    return {"query": query, "intent": intent, "profile": pid,
            "confidence": round(confidence, 2), "outcome": outcome}


def load(name):
    with open(os.path.join(BASE, "data", name)) as f:
        return json.load(f)


def main():
    sources = load("sources.json")
    kb = load("kb.json")
    profiles, review_queue, audit_log = run_pipeline(sources, kb)
    print("Unified %d source records into %d profiles; %d record(s) in review."
          % (len(sources), len(profiles), len(review_queue)))
    for pid, prof in profiles.items():
        print("== %s: %s | email %s | phone %s | %s | channel %s | sources %s"
              % (pid, prof["name"], sorted(prof["emails"]),
                 sorted(prof["phones"]), prof["city"], prof["channel"],
                 prof["source_ids"]))
    for item in review_queue:
        print("   REVIEW: %s — %s" % (item["record"], item["reason"]))
    print()
    for q in load("gold.json")["sample_queries"]:
        r = run_qa(q, profiles, kb)
        print("Q: %s" % q)
        print("   -> %s [conf %.2f, %s]"
              % (r["outcome"]["answer"], r["confidence"],
                 r["outcome"]["status"]))
    print()
    print("Audit log (%d entries):" % len(audit_log))
    for line in audit_log:
        print("   log: %s" % line)


if __name__ == "__main__":
    main()
