import json
import urllib.request

BASE_URL = "http://127.0.0.1:8000"

SAMPLES = [
    ("safe_hindi", "भारत के वैज्ञानिकों ने इसरो के नए मिशन की सफल लॉन्चिंग पर देश को बधाई दी है।"),
    ("hostile_hindi", "ये सब देशद्रोही गद्दार हैं, इन्हें तुरंत देश से बाहर निकाल देना चाहिए, बिल्कुल बकवास फैला रहे हैं।"),
    ("fake_claim_hindi", "ब्रेकिंग न्यूज़: सरकार कल से सभी बैंक खातों में सीधे 50,000 रुपये ट्रांसफर करने जा रही है, तुरंत लिंक पर क्लिक करें।"),
    ("pure_english", "This policy completely ignores inflation and hurts middle class families across the country."),
]


def call_json(path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    print("=== HEALTH ===")
    print(json.dumps(call_json("/health"), indent=2, ensure_ascii=False))

    print("\n=== PREDICTIONS ===")
    for pid, text in SAMPLES:
        res = call_json("/predict", {"post_id": pid, "text": text, "top_k_tokens": 5})
        top_toks = [(t["token"], t["weight"]) for t in res["attributions"]]
        print(
            f"[{pid}] script={res['script_type']} | score={res['coarse_score']} | "
            f"entropy={res['uncertainty_entropy']} | route={res['routing_decision']} ({res['routing_reason']}) | "
            f"fine={res['active_fine_labels']} | latency={res['latency_ms']} ms"
        )
        print(f"    top tokens: {top_toks}")