import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.preprocess import preprocess_post
from app.schemas import PredictRequest, PredictResponse, TokenAttribution

import re  # add to top imports if not present

PUNCT_STRIP_RE = re.compile(r"^[\s।,.;:!?'\"()\[\]\-–—]+|[\s।,.;:!?'\"()\[\]\-–—]+$")
STOPWORDS_HI_EN = {
    "है", "हैं", "था", "थे", "थी", "हो", "को", "का", "की", "के", "में", "से",
    "पर", "ने", "और", "या", "यह", "वह", "ये", "वे", "इस", "उस", "तो", "भी",
    "एक", "ही", "कर", "रहा", "रही", "रहे", "दी", "दिया", "गया", "गई", "जा",
    "the", "is", "are", "was", "were", "and", "or", "to", "of", "in", "on", "a", "an", "this", "that",
}

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _binary_entropy(prob: float) -> float:
    """Normalized binary Shannon entropy in [0.0, 1.0] (1.0 at p=0.5)."""
    p = min(max(prob, 1e-6), 1.0 - 1e-6)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


class Tier1OnnxEngine:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        cfg_path = artifacts_dir / "inference_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing inference_config.json in {artifacts_dir}")

        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.model_version: str = self.config["model_name"]
        self.quantization: str = self.config["quantization"]
        self.max_length: int = int(self.config["max_length"])
        self.temp_coarse: float = float(self.config["temperature_coarse"])
        self.coarse_th: float = float(self.config["coarse_threshold"])
        self.fine_labels: list[str] = list(self.config["fine_labels"])
        self.fine_ths: dict[str, float] = {k: float(v) for k, v in self.config["fine_thresholds"].items()}
        self.band_low: float = float(self.config["tier2_escalation_band"]["low"])
        self.band_high: float = float(self.config["tier2_escalation_band"]["high"])

        # Load Rust fast tokenizer once with fixed truncation/padding config (thread-safe)
        tok_dir = artifacts_dir / "tokenizer"
        tok_file = tok_dir / "tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"Missing tokenizer.json in {tok_dir}")

        pad_token = "[PAD]"
        pad_id = 0
        tok_cfg_path = tok_dir / "tokenizer_config.json"
        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            pad_token = tok_cfg.get("pad_token", pad_token)

        self.tokenizer = Tokenizer.from_file(str(tok_file))
        resolved_pad = self.tokenizer.token_to_id(pad_token)
        if resolved_pad is not None:
            pad_id = int(resolved_pad)

        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        self.special_tokens = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}

        # Load ONNX Runtime INT8 session
        onnx_path = artifacts_dir / self.config["onnx_file"]
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", str(os.cpu_count() or 4)))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.providers = self.session.get_providers()

        # Warmup pass so the first real HTTP request hits full INT8 speed
        self.predict_batch([PredictRequest(text="यह एक परीक्षण संदेश है", top_k_tokens=3)])

    def _extract_word_attributions(
        self,
        cleaned_text: str,
        tokens: list[str],
        offsets: list[tuple[int, int]],
        weights: np.ndarray,
        attn_mask: list[int],
        top_k: int,
    ) -> list[TokenAttribution]:
        if top_k <= 0 or not cleaned_text:
            return []

        merged: list[dict] = []
        for tok, (start, end), w, m in zip(tokens, offsets, weights.tolist(), attn_mask):
            if m == 0 or tok in self.special_tokens or start == end:
                continue
            is_subword = tok.startswith("##") or (merged and start == merged[-1]["end"])
            if is_subword and merged:
                merged[-1]["end"] = end
                merged[-1]["weight"] += float(w)
            else:
                merged.append({"start": int(start), "end": int(end), "weight": float(w)})

        # Filter pure punctuation and stopword attention sinks before normalizing
        filtered: list[dict] = []
        for item in merged:
            raw_span = cleaned_text[item["start"] : item["end"]]
            norm_tok = PUNCT_STRIP_RE.sub("", raw_span)
            if not norm_tok or norm_tok.lower() in STOPWORDS_HI_EN:
                continue
            filtered.append({
                "token": norm_tok,
                "start": item["start"],
                "end": item["end"],
                "weight": item["weight"],
            })

        if not filtered:
            return []

        max_w = max(item["weight"] for item in filtered)
        if max_w <= 0.0:
            return []

        spans = [
            TokenAttribution(
                token=item["token"],
                weight=round(min(item["weight"] / max_w, 1.0), 4),
                start=item["start"],
                end=item["end"],
            )
            for item in filtered
        ]
        spans.sort(key=lambda s: s.weight, reverse=True)
        return spans[:top_k]

    def predict_batch(self, items: list[PredictRequest]) -> list[PredictResponse]:
        t0 = time.perf_counter()
        prepped = [preprocess_post(req.text) for req in items]
        texts_for_tok = [p.cleaned if p.cleaned else " " for p in prepped]

        encodings = self.tokenizer.encode_batch(texts_for_tok)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        c_logits, f_logits, tok_weights = self.session.run(
            ["coarse_logit", "fine_logits", "token_weights"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        c_probs = _sigmoid(np.asarray(c_logits, dtype=np.float32) / self.temp_coarse)
        f_probs = _sigmoid(np.asarray(f_logits, dtype=np.float32))
        per_item_ms = round(((time.perf_counter() - t0) * 1000.0) / max(len(items), 1), 2)

        responses: list[PredictResponse] = []
        for idx, (req, prep, enc) in enumerate(zip(items, prepped, encodings)):
            c_score = float(c_probs[idx])
            entropy = _binary_entropy(c_score)
            is_hostile = c_score >= self.coarse_th

            fine_map = {label: round(float(f_probs[idx, i]), 4) for i, label in enumerate(self.fine_labels)}
            active_fine: list[str] = []
            if is_hostile:
                active_fine = [label for label in self.fine_labels if fine_map[label] >= self.fine_ths[label]]
                if not active_fine:
                    # Orphan safeguard matching Stage 4 evaluation
                    best_label = max(self.fine_labels, key=lambda lbl: fine_map[lbl])
                    active_fine = [best_label]

            # Tier 1 -> Tier 2 routing logic
            if prep.script_type == "pure_english":
                decision = "ESCALATE_TIER2"
                reason = "PURE_ENGLISH_TO_TIER2_RAG"
            elif prep.script_type == "other":
                decision = "ESCALATE_TIER2"
                reason = "EMPTY_OR_NON_TEXT_INPUT"
            elif self.band_low <= c_score <= self.band_high:
                decision = "ESCALATE_TIER2"
                reason = "UNCERTAIN_CONFIDENCE_BAND"
            elif is_hostile:
                decision = "RESOLVE_HOSTILE"
                reason = "HIGH_CONFIDENCE_HOSTILE"
            else:
                decision = "RESOLVE_SAFE"
                reason = "HIGH_CONFIDENCE_SAFE"

            attributions = self._extract_word_attributions(
                cleaned_text=prep.cleaned,
                tokens=enc.tokens,
                offsets=enc.offsets,
                weights=tok_weights[idx],
                attn_mask=enc.attention_mask,
                top_k=req.top_k_tokens,
            )

            responses.append(
                PredictResponse(
                    post_id=req.post_id,
                    cleaned_text=prep.cleaned,
                    script_type=prep.script_type,
                    is_hostile=is_hostile,
                    coarse_score=round(c_score, 4),
                    uncertainty_entropy=round(entropy, 4),
                    routing_decision=decision,
                    routing_reason=reason,
                    active_fine_labels=active_fine,
                    fine_scores=fine_map,
                    attributions=attributions,
                    latency_ms=per_item_ms,
                    model_version=self.model_version,
                )
            )
        return responses