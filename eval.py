"""Eval harness for the CRM data-unification agent.

Checks the pipeline end to end on gold cases: identity resolution,
conflict handling, unification (latest-wins + provenance), RAG answers
grounded in the unified profiles, the confidence gate, and the audit
trail. Prints PASS/FAIL per check and exits non-zero if anything fails.
"""
import sys

from main import answer, gate, load, retrieve, run_pipeline, run_qa

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, ok, detail))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name,
                        ("— " + detail) if detail else ""))


def main():
    sources = load("sources.json")
    kb = load("kb.json")
    gold = load("gold.json")
    profiles, review_queue, audit_log = run_pipeline(sources, kb)
    by_name = {p["name"]: p for p in profiles.values()}

    # 1. Identity resolution: 8 messy records -> 3 unified profiles.
    check("8 records unify into 3 profiles", len(profiles) == 3,
          "got %d" % len(profiles))
    for name, want_ids in gold["profiles"].items():
        got = sorted(by_name[name]["source_ids"]) if name in by_name else []
        check("profile %s == %s" % (name, want_ids), got == sorted(want_ids),
              "got %s" % got)

    # 2. Conflicts and unresolvable records are queued, never auto-merged.
    queued = [item["record"] for item in review_queue]
    check("conflicting record S-07 queued for review", "S-07" in queued,
          "queue=%s" % queued)
    check("unresolvable record S-08 queued for review", "S-08" in queued)
    check("review queue has exactly 2 records", len(review_queue) == 2,
          "got %d" % len(review_queue))
    check("Rohan profile notes the conflict",
          "conflict_note" in by_name["Rohan Iyer"])

    # 3. Unification: latest update wins, with provenance; no duplicates.
    aarav = by_name["Aarav Mehta"]
    check("latest channel wins (WhatsApp, 2026-12-01)",
          aarav["channel"] == "WhatsApp", "got %s" % aarav["channel"])
    check("channel provenance is S-02 (web form)",
          aarav["provenance"].get("channel") == "S-02")
    check("Aarav has exactly one canonical email",
          len(aarav["emails"]) == 1, "got %s" % sorted(aarav["emails"]))
    check("Aarav plan is Premium", aarav["plan"] == "Premium")
    priya = by_name["Priya Nair"]
    check("Priya plan is Standard", priya["plan"] == "Standard")
    check("Priya segment is high-value", priya["segment"] == "high-value")

    # 4. RAG retrieval returns the right profile / rule first.
    ranked, _ = retrieve("What is Aarav Mehta's preferred contact channel?",
                         profiles, kb)
    check("retrieve Aarav query -> P-01", ranked[0][0] == "P-01",
          "got %s" % ranked[0][0])
    _, kb_top = retrieve("conflict phone email merge", profiles, kb)
    check("retrieve conflict query -> KB-02", kb_top[0][0]["id"] == "KB-02",
          "got %s" % kb_top[0][0]["id"])

    # 5. Grounded answers: served only with confidence, citing the profile.
    r = run_qa("What is Aarav Mehta's preferred contact channel?",
               profiles, kb)
    check("channel question auto-answered",
          r["outcome"]["status"] == "answered")
    check("channel answer is WhatsApp",
          "WhatsApp" in (r["outcome"]["answer"] or ""))
    r = run_qa("Which plan is Priya Nair on?", profiles, kb)
    check("plan answer is Standard",
          "Standard" in (r["outcome"]["answer"] or ""))
    r = run_qa("What email does Rohan Iyer use?", profiles, kb)
    check("email answer gives the canonical email",
          "rohan.iyer@example.com" in (r["outcome"]["answer"] or ""))
    check("email answer flags the conflicting record",
          "conflicting record" in (r["outcome"]["answer"] or ""))

    # 6. Confidence gate: unknown people and partial matches are queued,
    #    never served, never auto-approved.
    r = run_qa("What is the preferred contact channel for Vikram Shah?",
               profiles, kb)
    check("unknown person queued for review",
          r["outcome"]["status"] == "queued-for-review",
          "got %s" % r["outcome"]["status"])
    check("unknown person never auto-approved",
          r["outcome"]["approved_by"] is None)
    r = run_qa("Priya", profiles, kb)
    check("partial-name query queued (low confidence)",
          r["outcome"]["status"] == "queued-for-review",
          "conf %.2f" % r["confidence"])

    # 7. Every record is audit-logged through ingest -> resolve -> unify.
    check("audit log has 3 entries per record (24 total)",
          len(audit_log) == 24, "%d entries" % len(audit_log))
    check("audit log covers ingest, resolve and unify",
          all(any(l.startswith(p + ":") for l in audit_log)
              for p in ("ingest", "resolve", "unify")))

    failed = [c for c in CHECKS if not c[1]]
    print("\n%d/%d checks passed." % (len(CHECKS) - len(failed), len(CHECKS)))
    if failed:
        print("FAILED: %s" % ", ".join(c[0] for c in failed))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
