import json
import time
import urllib.request

BASE = "http://localhost:8080/api/v1"


def stream_test(label: str, payload: dict) -> None:
    print(f"\n=== {label} ===")
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/moderate/stream",
        data=data,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    event_name = "message"
    with urllib.request.urlopen(req, timeout=45) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                dt = (time.perf_counter() - t0) * 1000.0
                obj = json.loads(line.split(":", 1)[1].strip())
                if event_name == "stage":
                    print(f"  [+{dt:7.1f} ms] STAGE          -> {obj['stage']} | {obj['label']}")
                elif event_name == "tier1_complete":
                    top = [(a["token"], a["weight"]) for a in obj.get("attributions", [])[:4]]
                    print(
                        f"  [+{dt:7.1f} ms] TIER1_COMPLETE -> score={obj['coarse_score']} | "
                        f"route={obj['routing_decision']} | top_tokens={top}"
                    )
                elif event_name == "rag_retrieved":
                    docs = [(d["title"], d["similarity"]) for d in obj["retrievedDocs"]]
                    print(
                        f"  [+{dt:7.1f} ms] RAG_RETRIEVED  -> emb={obj['embeddingMs']}ms, "
                        f"pgvector={obj['retrievalMs']}ms | docs={docs}"
                    )
                elif event_name in ("cache_hit", "final_verdict"):
                    print(
                        f"  [+{dt:7.1f} ms] {event_name.upper():<14} -> hostile={obj['finalIsHostile']} | "
                        f"labels={obj['finalLabels']} | conf={obj['finalConfidence']} | "
                        f"cacheHit={obj['cacheHit']} | logId={obj['logId']}"
                    )
                else:
                    print(f"  [+{dt:7.1f} ms] {event_name} -> {obj}")


if __name__ == "__main__":
    with urllib.request.urlopen(f"{BASE}/health/stack", timeout=10) as r:
        print("=== STACK HEALTH ===")
        print(json.dumps(json.loads(r.read().decode("utf-8")), indent=2))

    # 1. Bypass cache on ISRO post to watch full 4-stage live SSE escalation
    stream_test(
        "SSE 1: Live Tier 1 -> pgvector -> Gemini Stream (bypassCache=True)",
        {
            "postId": "sse-isro-live",
            "text": "भारत के वैज्ञानिकों ने इसरो के नए मिशन की सफल लॉन्चिंग पर देश को बधाई दी है।",
            "bypassCache": True,
        },
    )

    # 2. Immediate replay to watch 10ms Redis cache_hit SSE arc
    stream_test(
        "SSE 2: Instant Redis Cache Hit Stream",
        {
            "postId": "sse-isro-cache",
            "text": "भारत के वैज्ञानिकों ने इसरो के नए मिशन की सफल लॉन्चिंग पर देश को बधाई दी है।",
            "bypassCache": False,
        },
    )