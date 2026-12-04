package com.contextguard.backend.service;

import com.contextguard.backend.client.GeminiApiClient;
import com.contextguard.backend.client.MlServiceClient;
import com.contextguard.backend.dto.ModerationDtos.*;
import com.contextguard.backend.repository.ModerationRepository;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.data.redis.core.RedisCallback;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.*;
import java.util.function.BiConsumer;

@Service
public class ModerationOrchestrationService {

    private static final Logger log = LoggerFactory.getLogger(ModerationOrchestrationService.class);

    private final MlServiceClient mlClient;
    private final GeminiApiClient geminiClient;
    private final ModerationRepository repo;
    private final StringRedisTemplate redis;
    private final ObjectMapper objectMapper;

    private final long cacheTtlMinutes;
    private final int ragTopK;
    private final double ragMinSimilarity;
    private final double reviewConfThreshold;

    public ModerationOrchestrationService(
            MlServiceClient mlClient,
            GeminiApiClient geminiClient,
            ModerationRepository repo,
            StringRedisTemplate redis,
            ObjectMapper objectMapper,
            @Value("${contextguard.cache.ttl-minutes}") long cacheTtlMinutes,
            @Value("${contextguard.rag.top-k}") int ragTopK,
            @Value("${contextguard.rag.min-similarity}") double ragMinSimilarity,
            @Value("${contextguard.rag.review-confidence-threshold}") double reviewConfThreshold) {
        this.mlClient = mlClient;
        this.geminiClient = geminiClient;
        this.repo = repo;
        this.redis = redis;
        this.objectMapper = objectMapper;
        this.cacheTtlMinutes = cacheTtlMinutes;
        this.ragTopK = ragTopK;
        this.ragMinSimilarity = ragMinSimilarity;
        this.reviewConfThreshold = reviewConfThreshold;
    }

    public ModerateResponse moderate(ModerateRequest req) {
        return moderateInternal(req, (event, payload) -> {});
    }

    public ModerateResponse moderateWithStream(ModerateRequest req, BiConsumer<String, Object> emit) {
        return moderateInternal(req, emit);
    }

    private ModerateResponse moderateInternal(ModerateRequest req, BiConsumer<String, Object> emit) {
        long startNs = System.nanoTime();
        String textHash = sha256(req.text().trim());
        String cacheKey = "cg:mod:" + textHash;
        boolean bypass = Boolean.TRUE.equals(req.bypassCache());

        emit.accept("stage", new SseStageEvent("CACHE_CHECK", "Checking SHA-256 Redis cache & script prism...", elapsedMs(startNs)));

        if (!bypass) {
            ModerateResponse cached = readCache(cacheKey);
            if (cached != null) {
                ModerateResponse hit = withCacheHit(cached, elapsedMs(startNs));
                emit.accept("cache_hit", hit);
                return hit;
            }
        }

        // 1. Tier 1 Fast ONNX INT8 Inference (~25-45 ms)
        emit.accept("stage", new SseStageEvent("TIER1_RUNNING", "Executing distilled IndicBERTv2 ONNX INT8 inference...", elapsedMs(startNs)));
        Tier1Response t1 = mlClient.predict(req.text(), req.postId(), 10);
        emit.accept("tier1_complete", t1);

        boolean escalate = "ESCALATE_TIER2".equalsIgnoreCase(t1.routingDecision());

        String t2Verdict = null;
        String t2Rationale = null;
        Double t2LatencyMs = null;
        List<RagCitation> citations = List.of();
        List<UUID> citedIds = List.of();

        boolean finalIsHostile = t1.isHostile();
        List<String> finalLabels = t1.activeFineLabels() != null ? t1.activeFineLabels() : List.of();
        double finalConfidence = t1.isHostile() ? t1.coarseScore() : (1.0 - t1.coarseScore());
        String moderatorStatus = "AUTO_RESOLVED";

        // 2. Conditional Tier 2 RAG + Gemini Reasoning
        if (escalate) {
            long t2StartNs = System.nanoTime();
            try {
                if (!geminiClient.isConfigured()) {
                    throw new IllegalStateException("GEMINI_API_KEY missing; falling back to PENDING_REVIEW.");
                }

                emit.accept("stage", new SseStageEvent("TIER2_EMBEDDING", "Projecting 768-dim embedding & scanning pgvector HNSW manifold...", elapsedMs(startNs)));
                long embStart = System.nanoTime();
                float[] queryVec = geminiClient.embedText(req.text(), "RETRIEVAL_QUERY");
                double embMs = elapsedMs(embStart);

                long retStart = System.nanoTime();
                List<RagDocRecord> ragDocs = repo.searchSimilarRagDocs(queryVec, ragTopK, ragMinSimilarity);
                double retMs = elapsedMs(retStart);

                List<RagCitation> retrievedPreview = ragDocs.stream()
                        .map(d -> new RagCitation(
                                d.id(), d.title(), d.category(), d.sourceName(),
                                round3(d.similarity() != null ? d.similarity() : 0.0)
                        ))
                        .toList();
                emit.accept("rag_retrieved", new SseRagEvent(retrievedPreview, embMs, retMs, elapsedMs(startNs)));

                emit.accept("stage", new SseStageEvent("TIER2_REASONING", "Synthesizing grounded verdict with Gemini 3.5 Flash Lite...", elapsedMs(startNs)));
                Tier2GeminiJudgment judgment = geminiClient.evaluateWithRag(req.text(), t1, ragDocs);

                t2LatencyMs = elapsedMs(t2StartNs);
                t2Verdict = judgment.verdict();
                t2Rationale = judgment.rationale();
                finalIsHostile = judgment.isHostile();
                finalLabels = finalIsHostile && judgment.fineLabels() != null ? judgment.fineLabels() : List.of();
                finalConfidence = Math.max(0.0, Math.min(1.0, judgment.confidence()));

                List<RagCitation> matched = new ArrayList<>();
                List<UUID> ids = new ArrayList<>();
                if (judgment.citedDocIndices() != null) {
                    for (Integer idx : judgment.citedDocIndices()) {
                        if (idx != null && idx >= 1 && idx <= ragDocs.size()) {
                            RagDocRecord d = ragDocs.get(idx - 1);
                            if (!ids.contains(d.id())) {
                                ids.add(d.id());
                                matched.add(new RagCitation(
                                        d.id(), d.title(), d.category(), d.sourceName(),
                                        round3(d.similarity() != null ? d.similarity() : 0.0)
                                ));
                            }
                        }
                    }
                }
                citations = matched;
                citedIds = ids;

                if ("UNCERTAIN".equalsIgnoreCase(t2Verdict) || finalConfidence < reviewConfThreshold) {
                    moderatorStatus = "PENDING_REVIEW";
                }
            } catch (Exception ex) {
                t2LatencyMs = elapsedMs(t2StartNs);
                log.warn("[Tier 2 Fallback] Escalation error: {}", ex.getMessage());
                t2Verdict = "FALLBACK_PENDING";
                t2Rationale = "Tier 2 RAG unavailable (" + ex.getMessage() + "); queued for human moderator review.";
                moderatorStatus = "PENDING_REVIEW";
            }
        }

        // 3. Persist Audit Record in PostgreSQL
        UUID logId = repo.insertModerationLog(
                req.postId(), textHash, req.text(), t1,
                escalate, t2Verdict, t2Rationale, citedIds, t2LatencyMs,
                finalIsHostile, finalLabels, round4(finalConfidence), moderatorStatus
        );

        double totalMs = elapsedMs(startNs);
        ModerateResponse response = new ModerateResponse(
                logId, req.postId(), false,
                t1.cleanedText(), t1.scriptType(),
                finalIsHostile, finalLabels, round4(finalConfidence), moderatorStatus,
                t1.modelVersion(), t1.coarseScore(), t1.uncertaintyEntropy(),
                t1.routingDecision(), t1.routingReason(),
                t1.fineScores(), t1.attributions(), t1.latencyMs(),
                escalate, t2Verdict, t2Rationale, citations, t2LatencyMs, totalMs
        );

        if (!"FALLBACK_PENDING".equals(t2Verdict)) {
            writeCache(cacheKey, response);
        }

        emit.accept("final_verdict", response);
        return response;
    }

    public StackHealthResponse checkStackHealth() {
        String pgStatus = "DOWN";
        try {
            if (repo.ping()) pgStatus = "UP";
        } catch (Exception ignored) {}

        String redisStatus = "DOWN";
        try {
            String pong = redis.execute((RedisCallback<String>) conn -> conn.ping());
            if ("PONG".equalsIgnoreCase(pong)) redisStatus = "UP";
        } catch (Exception ignored) {}

        String mlStatus = "DOWN";
        String mlVersion = "unknown";
        try {
            JsonNode h = mlClient.health();
            if (h != null && "ok".equalsIgnoreCase(h.path("status").asText())) {
                mlStatus = "UP";
                mlVersion = h.path("model_version").asText("unknown");
            }
        } catch (Exception ignored) {}

        return new StackHealthResponse("UP", pgStatus, redisStatus, mlStatus, geminiClient.isConfigured(), mlVersion);
    }

    public UUID createRagDocument(CreateRagDocRequest req) {
        float[] vec = null;
        if (geminiClient.isConfigured()) {
            String textToEmbed = req.title() + " | " + req.category() + ": " + req.content();
            vec = geminiClient.embedText(textToEmbed, "RETRIEVAL_DOCUMENT");
        }
        return repo.insertRagDoc(req, vec, Map.of("created_via", "api"));
    }

    public void submitModeratorReview(UUID logId, ModeratorReviewRequest req) {
        List<String> labels = Boolean.TRUE.equals(req.overrideIsHostile()) && req.overrideLabels() != null
                ? req.overrideLabels()
                : List.of();
        boolean promote = Boolean.TRUE.equals(req.promoteToRag());

        repo.recordModeratorReview(logId, req.reviewerId(), req.overrideIsHostile(), labels, req.notes(), promote);

        if (promote) {
            repo.findRawTextByLogId(logId).ifPresent(rawText -> {
                String verdictTag = req.overrideIsHostile()
                        ? "Hostile -> " + String.join(", ", labels)
                        : "Safe (Non-Hostile)";
                String content = "Verified moderator precedent for post: \"" + rawText
                        + "\". Confirmed verdict: " + verdictTag
                        + (req.notes() != null && !req.notes().isBlank() ? ". Notes: " + req.notes() : "");
                CreateRagDocRequest ragReq = new CreateRagDocRequest(
                        "Moderator Precedent (" + verdictTag + ")",
                        "CASE_PRECEDENT",
                        "hi-en",
                        content,
                        "Moderator:" + req.reviewerId(),
                        null
                );
                createRagDocument(ragReq);
            });
        }
    }

    // --- Cache & Math Helpers ---

    private ModerateResponse readCache(String key) {
        try {
            String raw = redis.opsForValue().get(key);
            return raw != null ? objectMapper.readValue(raw, ModerateResponse.class) : null;
        } catch (Exception e) {
            log.debug("Redis cache read skipped: {}", e.getMessage());
            return null;
        }
    }

    private void writeCache(String key, ModerateResponse resp) {
        try {
            redis.opsForValue().set(key, objectMapper.writeValueAsString(resp), Duration.ofMinutes(cacheTtlMinutes));
        } catch (Exception e) {
            log.debug("Redis cache write skipped: {}", e.getMessage());
        }
    }

    private ModerateResponse withCacheHit(ModerateResponse c, double totalMs) {
        return new ModerateResponse(
                c.logId(), c.postId(), true,
                c.cleanedText(), c.scriptType(),
                c.finalIsHostile(), c.finalLabels(), c.finalConfidence(), c.moderatorStatus(),
                c.tier1ModelVersion(), c.tier1CoarseScore(), c.tier1Entropy(),
                c.tier1RoutingDecision(), c.tier1RoutingReason(),
                c.tier1FineScores(), c.attributions(), c.tier1LatencyMs(),
                c.escalatedToTier2(), c.tier2Verdict(), c.tier2Rationale(),
                c.tier2Citations(), c.tier2LatencyMs(), totalMs
        );
    }

    private static String sha256(String input) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256").digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(64);
            for (byte b : digest) hex.append(String.format("%02x", b));
            return hex.toString();
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private static double elapsedMs(long startNs) { return round2((System.nanoTime() - startNs) / 1_000_000.0); }
    private static double round2(double v) { return Math.round(v * 100.0) / 100.0; }
    private static double round3(double v) { return Math.round(v * 1000.0) / 1000.0; }
    private static double round4(double v) { return Math.round(v * 10000.0) / 10000.0; }
}