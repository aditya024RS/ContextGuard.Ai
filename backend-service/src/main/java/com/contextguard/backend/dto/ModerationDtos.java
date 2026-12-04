package com.contextguard.backend.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;
import java.util.UUID;

public final class ModerationDtos {

    private ModerationDtos() {}

    // --- Public Moderation Request / Response ---
    public record ModerateRequest(
            @NotBlank @Size(max = 4000) String text,
            String postId,
            Boolean bypassCache
    ) {}

    public record TokenAttribution(
            String token,
            double weight,
            int start,
            int end
    ) {}

    public record RagCitation(
            UUID id,
            String title,
            String category,
            String sourceName,
            double similarity
    ) {}

    public record ModerateResponse(
            UUID logId,
            String postId,
            boolean cacheHit,
            String cleanedText,
            String scriptType,
            boolean finalIsHostile,
            List<String> finalLabels,
            double finalConfidence,
            String moderatorStatus,
            // Tier 1 telemetry
            String tier1ModelVersion,
            double tier1CoarseScore,
            double tier1Entropy,
            String tier1RoutingDecision,
            String tier1RoutingReason,
            Map<String, Double> tier1FineScores,
            List<TokenAttribution> attributions,
            double tier1LatencyMs,
            // Tier 2 telemetry
            boolean escalatedToTier2,
            String tier2Verdict,
            String tier2Rationale,
            List<RagCitation> tier2Citations,
            Double tier2LatencyMs,
            double totalLatencyMs
    ) {}

    // --- Real-Time SSE Event Payloads ---
    public record SseStageEvent(
            String stage,
            String label,
            double elapsedMs
    ) {}

    public record SseRagEvent(
            List<RagCitation> retrievedDocs,
            double embeddingMs,
            double retrievalMs,
            double elapsedMs
    ) {}

    // --- Tier 1 FastAPI Contracts (snake_case) ---
    public record Tier1Request(
            String text,
            @JsonProperty("post_id") String postId,
            @JsonProperty("top_k_tokens") int topKTokens
    ) {}

    public record Tier1Response(
            @JsonProperty("post_id") String postId,
            @JsonProperty("cleaned_text") String cleanedText,
            @JsonProperty("script_type") String scriptType,
            @JsonProperty("is_hostile") boolean isHostile,
            @JsonProperty("coarse_score") double coarseScore,
            @JsonProperty("uncertainty_entropy") double uncertaintyEntropy,
            @JsonProperty("routing_decision") String routingDecision,
            @JsonProperty("routing_reason") String routingReason,
            @JsonProperty("active_fine_labels") List<String> activeFineLabels,
            @JsonProperty("fine_scores") Map<String, Double> fineScores,
            List<TokenAttribution> attributions,
            @JsonProperty("latency_ms") double latencyMs,
            @JsonProperty("model_version") String modelVersion
    ) {}

    // --- Tier 2 Gemini Structured Output ---
    public record Tier2GeminiJudgment(
            @JsonProperty("is_hostile") boolean isHostile,
            String verdict,
            @JsonProperty("fine_labels") List<String> fineLabels,
            double confidence,
            String rationale,
            @JsonProperty("cited_doc_indices") List<Integer> citedDocIndices
    ) {}

    // --- RAG Knowledge Documents ---
    public record RagDocRecord(
            UUID id,
            String title,
            String category,
            String language,
            String content,
            String sourceName,
            String sourceUrl,
            boolean hasEmbedding,
            Double similarity,
            OffsetDateTime createdAt
    ) {}

    public record CreateRagDocRequest(
            @NotBlank @Size(max = 255) String title,
            @NotBlank String category,
            String language,
            @NotBlank String content,
            String sourceName,
            String sourceUrl
    ) {}

    // --- Moderator Human-in-the-Loop Review ---
    public record ModeratorReviewRequest(
            @NotBlank String reviewerId,
            @NotNull Boolean overrideIsHostile,
            List<String> overrideLabels,
            String notes,
            Boolean promoteToRag
    ) {}

    public record ModerationLogSummary(
            UUID id,
            String externalPostId,
            String rawText,
            String scriptType,
            double tier1CoarseScore,
            String tier1RoutingDecision,
            boolean escalatedToTier2,
            String tier2Verdict,
            String tier2Rationale,
            boolean finalIsHostile,
            List<String> finalLabels,
            double finalConfidence,
            String moderatorStatus,
            double tier1LatencyMs,
            Double tier2LatencyMs,
            OffsetDateTime createdAt
    ) {}

    public record ModerationLogDetail(
            UUID id,
            String externalPostId,
            String rawText,
            String cleanedText,
            String scriptType,
            String tier1ModelVersion,
            double tier1CoarseScore,
            double tier1Entropy,
            String tier1RoutingDecision,
            String tier1RoutingReason,
            Map<String, Double> tier1FineScores,
            List<TokenAttribution> attributions,
            double tier1LatencyMs,
            boolean escalatedToTier2,
            String tier2Verdict,
            String tier2Rationale,
            List<RagCitation> tier2Citations,
            Double tier2LatencyMs,
            boolean finalIsHostile,
            List<String> finalLabels,
            double finalConfidence,
            String moderatorStatus,
            OffsetDateTime createdAt
    ) {}

    public record DashboardMetrics(
            long totalModerated,
            long totalHostile,
            long totalSafe,
            long tier1ResolvedCount,
            long tier2EscalatedCount,
            long pendingReviewCount,
            double avgTier1LatencyMs,
            double avgTier2LatencyMs,
            long ragDocsTotal,
            long ragDocsEmbedded
    ) {}

    public record StackHealthResponse(
            String backend,
            String postgres,
            String redis,
            String mlService,
            boolean geminiConfigured,
            String mlModelVersion
    ) {}
}