import json
import urllib.request

BASE = "http://localhost:8080/api/v1"


def req(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    r = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"} if data else {},
        method=method,
    )
    with urllib.request.urlopen(r, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


TESTS = [
    ("Test A (Hostile Hindi -> Tier 1 Fast Resolve)", {
        "postId": "test-hostile",
        "text": "ये सब देशद्रोही गद्दार हैं, इन्हें तुरंत देश से बाहर निकाल देना चाहिए।",
    }),
    ("Test B (Safe Hindi -> Tier 2 pgvector + Gemini)", {
        "postId": "test-safe-hi",
        "text": "भारत के वैज्ञानिकों ने इसरो के नए मिशन की सफल लॉन्चिंग पर देश को बधाई दी है।",
    }),
    ("Test C (Pure English Policy -> Tier 2 pgvector + Gemini)", {
        "postId": "test-eng-policy",
        "text": "This policy completely ignores inflation and hurts middle class families across the country.",
    }),
    ("Test D (Repeat Test B -> Redis Cache Hit)", {
        "postId": "test-safe-hi-cached",
        "text": "भारत के वैज्ञानिकों ने इसरो के नए मिशन की सफल लॉन्चिंग पर देश को बधाई दी है।",
    }),
]

if __name__ == "__main__":
    for name, body in TESTS:
        res = req("POST", "/moderate", body)
        cites = [(c["title"], c["similarity"]) for c in res.get("tier2Citations", [])]
        print(f"\n=== {name} ===")
        print(
            f"  cacheHit={res['cacheHit']} | script={res['scriptType']} | "
            f"route={res['tier1RoutingDecision']} ({res['tier1RoutingReason']})"
        )
        print(
            f"  finalHostile={res['finalIsHostile']} | labels={res['finalLabels']} | "
            f"conf={res['finalConfidence']} | status={res['moderatorStatus']}"
        )
        print(
            f"  latency: total={res['totalLatencyMs']}ms | "
            f"T1={res['tier1LatencyMs']}ms | T2={res['tier2LatencyMs']}ms"
        )
        if res["escalatedToTier2"]:
            print(f"  T2 verdict={res['tier2Verdict']} | citations={cites}")
            print(f"  T2 rationale: {res['tier2Rationale']}")

    print("\n=== Test E (Live Dashboard Metrics) ===")
    print(json.dumps(req("GET", "/metrics"), indent=2))