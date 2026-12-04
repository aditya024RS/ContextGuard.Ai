package com.contextguard.backend.repository;

import com.contextguard.backend.dto.ModerationDtos.*;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

import java.sql.Array;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.time.OffsetDateTime;
import java.util.*;

@Repository
public class ModerationRepository {

    private final JdbcTemplate jdbc;
    private final ObjectMapper objectMapper;

        private static final TypeReference<Map<String, Double>> FINE_SCORES_TYPE =
            new TypeReference<Map<String, Double>>() {};
    private static final TypeReference<List<TokenAttribution>> ATTRIBUTIONS_TYPE =
            new TypeReference<List<TokenAttribution>>() {};

    public ModerationRepository(JdbcTemplate jdbc, ObjectMapper objectMapper) {
        this.jdbc = jdbc;
        this.objectMapper = objectMapper;
    }

    public static String toPgVectorLiteral(float[] vec) {
        StringBuilder sb = new StringBuilder(vec.length * 10);
        sb.append('[');
        for (int i = 0; i < vec.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(vec[i]);
        }
        sb.append(']');
        return sb.toString();
    }

    public boolean ping() {
        Integer one = jdbc.queryForObject("SELECT 1", Integer.class);
        return one != null && one == 1;
    }

    // --- RAG Knowledge Base ---

    public List<RagDocRecord> findUnembeddedRagDocs() {
        String sql = """
                SELECT id, title, category, language, content, source_name, source_url,
                       (embedding IS NOT NULL) AS has_embedding, created_at
                FROM rag_knowledge_docs
                WHERE embedding IS NULL
                ORDER BY created_at ASC
                """;
        return jdbc.query(sql, (rs, i) -> mapRagDoc(rs, null));
    }

    public void updateRagEmbedding(UUID docId, float[] embedding) {
        jdbc.update(
                "UPDATE rag_knowledge_docs SET embedding = CAST(? AS vector), updated_at = NOW() WHERE id = ?",
                toPgVectorLiteral(embedding), docId
        );
    }

    public List<RagDocRecord> searchSimilarRagDocs(float[] queryEmbedding, int topK, double minSimilarity) {
        String vec = toPgVectorLiteral(queryEmbedding);
        String sql = """
                SELECT id, title, category, language, content, source_name, source_url,
                       TRUE AS has_embedding,
                       (1.0 - (embedding <=> CAST(? AS vector))) AS similarity,
                       created_at
                FROM rag_knowledge_docs
                WHERE embedding IS NOT NULL
                  AND (1.0 - (embedding <=> CAST(? AS vector))) >= ?
                ORDER BY embedding <=> CAST(? AS vector) ASC
                LIMIT ?
                """;
        return jdbc.query(sql, (rs, i) -> mapRagDoc(rs, rs.getDouble("similarity")),
                vec, vec, minSimilarity, vec, topK);
    }

    public List<RagDocRecord> listAllRagDocs() {
        String sql = """
                SELECT id, title, category, language, content, source_name, source_url,
                       (embedding IS NOT NULL) AS has_embedding, created_at
                FROM rag_knowledge_docs
                ORDER BY created_at DESC
                """;
        return jdbc.query(sql, (rs, i) -> mapRagDoc(rs, null));
    }

    public List<RagCitation> findCitationsByIds(List<UUID> ids) {
        if (ids == null || ids.isEmpty()) return List.of();
        String sql = "SELECT id, title, category, source_name FROM rag_knowledge_docs WHERE id = ANY(?)";
        return jdbc.query(
                sql,
                ps -> ps.setArray(1, ps.getConnection().createArrayOf("uuid", ids.toArray(new UUID[0]))),
                (rs, i) -> new RagCitation(
                        rs.getObject("id", UUID.class),
                        rs.getString("title"),
                        rs.getString("category"),
                        rs.getString("source_name"),
                        0.0
                )
        );
    }

    public UUID insertRagDoc(CreateRagDocRequest req, float[] embeddingOrNull, Map<String, Object> metadata) {
        String sql = """
                INSERT INTO rag_knowledge_docs
                    (title, category, language, content, source_name, source_url, embedding, metadata)
                VALUES (?, ?, ?, ?, ?, ?, CAST(? AS vector), CAST(? AS jsonb))
                RETURNING id
                """;
        String vecLiteral = embeddingOrNull != null ? toPgVectorLiteral(embeddingOrNull) : null;
        return jdbc.queryForObject(sql, UUID.class,
                req.title(),
                req.category(),
                (req.language() == null || req.language().isBlank()) ? "hi-en" : req.language(),
                req.content(),
                req.sourceName(),
                req.sourceUrl(),
                vecLiteral,
                toJson(metadata != null ? metadata : Map.of())
        );
    }

    // --- Moderation Audit Logs ---

    public UUID insertModerationLog(
            String externalPostId,
            String textHash,
            String rawText,
            Tier1Response t1,
            boolean escalated,
            String t2Verdict,
            String t2Rationale,
            List<UUID> t2CitedIds,
            Double t2LatencyMs,
            boolean finalIsHostile,
            List<String> finalLabels,
            double finalConfidence,
            String moderatorStatus) {

        String sql = """
                INSERT INTO moderation_logs (
                    external_post_id, text_hash, raw_text, cleaned_text, script_type,
                    tier1_model_version, tier1_coarse_score, tier1_entropy,
                    tier1_routing_decision, tier1_routing_reason,
                    tier1_fine_scores, tier1_attributions, tier1_latency_ms,
                    escalated_to_tier2, tier2_verdict, tier2_rationale,
                    tier2_cited_doc_ids, tier2_latency_ms,
                    final_is_hostile, final_labels, final_confidence, moderator_status
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    CAST(? AS jsonb), CAST(? AS jsonb), ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?
                ) RETURNING id
                """;

        return jdbc.execute(con -> {
            PreparedStatement ps = con.prepareStatement(sql);
            ps.setString(1, externalPostId);
            ps.setString(2, textHash);
            ps.setString(3, rawText);
            ps.setString(4, t1.cleanedText());
            ps.setString(5, t1.scriptType());
            ps.setString(6, t1.modelVersion());
            ps.setDouble(7, t1.coarseScore());
            ps.setDouble(8, t1.uncertaintyEntropy());
            ps.setString(9, t1.routingDecision());
            ps.setString(10, t1.routingReason());
            ps.setString(11, toJson(t1.fineScores()));
            ps.setString(12, toJson(t1.attributions()));
            ps.setDouble(13, t1.latencyMs());
            ps.setBoolean(14, escalated);
            ps.setString(15, t2Verdict);
            ps.setString(16, t2Rationale);
            ps.setArray(17, con.createArrayOf("uuid", t2CitedIds.toArray(new UUID[0])));
            if (t2LatencyMs != null) ps.setDouble(18, t2LatencyMs); else ps.setNull(18, java.sql.Types.DOUBLE);
            ps.setBoolean(19, finalIsHostile);
            ps.setArray(20, con.createArrayOf("text", finalLabels.toArray(new String[0])));
            ps.setDouble(21, finalConfidence);
            ps.setString(22, moderatorStatus);
            return ps;
        }, (PreparedStatement ps) -> {
            try (ResultSet rs = ps.executeQuery()) {
                rs.next();
                return rs.getObject(1, UUID.class);
            }
        });
    }

    public List<ModerationLogSummary> listLogs(String filter, int limit, int offset) {
        String where = switch (filter == null ? "all" : filter.toLowerCase()) {
            case "escalated" -> "WHERE escalated_to_tier2 = TRUE";
            case "pending"   -> "WHERE moderator_status = 'PENDING_REVIEW'";
            case "hostile"   -> "WHERE final_is_hostile = TRUE";
            default          -> "";
        };
        String sql = """
                SELECT id, external_post_id, raw_text, script_type,
                       tier1_coarse_score, tier1_routing_decision,
                       escalated_to_tier2, tier2_verdict, tier2_rationale,
                       final_is_hostile, final_labels, final_confidence,
                       moderator_status, tier1_latency_ms, tier2_latency_ms, created_at
                FROM moderation_logs
                """ + " " + where + " ORDER BY created_at DESC LIMIT ? OFFSET ?";

        return jdbc.query(sql, (rs, i) -> new ModerationLogSummary(
                rs.getObject("id", UUID.class),
                rs.getString("external_post_id"),
                rs.getString("raw_text"),
                rs.getString("script_type"),
                rs.getDouble("tier1_coarse_score"),
                rs.getString("tier1_routing_decision"),
                rs.getBoolean("escalated_to_tier2"),
                rs.getString("tier2_verdict"),
                rs.getString("tier2_rationale"),
                rs.getBoolean("final_is_hostile"),
                readTextArray(rs, "final_labels"),
                rs.getDouble("final_confidence"),
                rs.getString("moderator_status"),
                rs.getDouble("tier1_latency_ms"),
                rs.getObject("tier2_latency_ms") != null ? rs.getDouble("tier2_latency_ms") : null,
                rs.getObject("created_at", OffsetDateTime.class)
        ), limit, offset);
    }

    public Optional<ModerationLogDetail> findLogDetailById(UUID id) {
        String sql = """
                SELECT id, external_post_id, raw_text, cleaned_text, script_type,
                       tier1_model_version, tier1_coarse_score, tier1_entropy,
                       tier1_routing_decision, tier1_routing_reason,
                       tier1_fine_scores::text AS fine_scores_json,
                       tier1_attributions::text AS attributions_json,
                       tier1_latency_ms,
                       escalated_to_tier2, tier2_verdict, tier2_rationale,
                       tier2_cited_doc_ids, tier2_latency_ms,
                       final_is_hostile, final_labels, final_confidence,
                       moderator_status, created_at
                FROM moderation_logs
                WHERE id = ?
                """;
        List<ModerationLogDetail> rows = jdbc.query(sql, (rs, i) -> {
            List<UUID> citedIds = readUuidArray(rs, "tier2_cited_doc_ids");
            List<RagCitation> citations = findCitationsByIds(citedIds);
            Map<String, Double> fineScores = fromJson(
                    rs.getString("fine_scores_json"),
                    FINE_SCORES_TYPE,
                    Map.<String, Double>of()
            );
            List<TokenAttribution> attrs = fromJson(
                    rs.getString("attributions_json"),
                    ATTRIBUTIONS_TYPE,
                    List.<TokenAttribution>of()
            );
            return new ModerationLogDetail(
                    rs.getObject("id", UUID.class),
                    rs.getString("external_post_id"),
                    rs.getString("raw_text"),
                    rs.getString("cleaned_text"),
                    rs.getString("script_type"),
                    rs.getString("tier1_model_version"),
                    rs.getDouble("tier1_coarse_score"),
                    rs.getDouble("tier1_entropy"),
                    rs.getString("tier1_routing_decision"),
                    rs.getString("tier1_routing_reason"),
                    fineScores,
                    attrs,
                    rs.getDouble("tier1_latency_ms"),
                    rs.getBoolean("escalated_to_tier2"),
                    rs.getString("tier2_verdict"),
                    rs.getString("tier2_rationale"),
                    citations,
                    rs.getObject("tier2_latency_ms") != null ? rs.getDouble("tier2_latency_ms") : null,
                    rs.getBoolean("final_is_hostile"),
                    readTextArray(rs, "final_labels"),
                    rs.getDouble("final_confidence"),
                    rs.getString("moderator_status"),
                    rs.getObject("created_at", OffsetDateTime.class)
            );
        }, id);
        return rows.stream().findFirst();
    }

    public Optional<String> findRawTextByLogId(UUID logId) {
        List<String> rows = jdbc.query("SELECT raw_text FROM moderation_logs WHERE id = ?",
                (rs, i) -> rs.getString(1), logId);
        return rows.stream().findFirst();
    }

    public void recordModeratorReview(
            UUID logId,
            String reviewerId,
            boolean overrideIsHostile,
            List<String> overrideLabels,
            String notes,
            boolean promotedToRag) {

        jdbc.execute(con -> {
            PreparedStatement ps = con.prepareStatement("""
                    INSERT INTO moderator_reviews
                        (moderation_log_id, reviewer_id, override_is_hostile, override_labels, notes, promoted_to_rag)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """);
            ps.setObject(1, logId);
            ps.setString(2, reviewerId);
            ps.setBoolean(3, overrideIsHostile);
            ps.setArray(4, con.createArrayOf("text", overrideLabels.toArray(new String[0])));
            ps.setString(5, notes);
            ps.setBoolean(6, promotedToRag);
            return ps;
        }, (PreparedStatement ps) -> {
            ps.executeUpdate();
            return null;
        });

        String status = overrideIsHostile ? "OVERRIDDEN_HOSTILE" : "OVERRIDDEN_SAFE";
        jdbc.execute(con -> {
            PreparedStatement ps = con.prepareStatement("""
                    UPDATE moderation_logs
                    SET final_is_hostile = ?, final_labels = ?, moderator_status = ?, updated_at = NOW()
                    WHERE id = ?
                    """);
            ps.setBoolean(1, overrideIsHostile);
            ps.setArray(2, con.createArrayOf("text", overrideLabels.toArray(new String[0])));
            ps.setString(3, status);
            ps.setObject(4, logId);
            return ps;
        }, (PreparedStatement ps) -> {
            ps.executeUpdate();
            return null;
        });
    }

    public DashboardMetrics getDashboardMetrics() {
        String sql = """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE final_is_hostile = TRUE) AS hostile,
                    COUNT(*) FILTER (WHERE final_is_hostile = FALSE) AS safe,
                    COUNT(*) FILTER (WHERE escalated_to_tier2 = FALSE) AS t1_resolved,
                    COUNT(*) FILTER (WHERE escalated_to_tier2 = TRUE) AS t2_escalated,
                    COUNT(*) FILTER (WHERE moderator_status = 'PENDING_REVIEW') AS pending,
                    COALESCE(AVG(tier1_latency_ms), 0) AS avg_t1_ms,
                    COALESCE(AVG(tier2_latency_ms) FILTER (WHERE tier2_latency_ms IS NOT NULL), 0) AS avg_t2_ms,
                    (SELECT COUNT(*) FROM rag_knowledge_docs) AS rag_total,
                    (SELECT COUNT(*) FROM rag_knowledge_docs WHERE embedding IS NOT NULL) AS rag_embedded
                FROM moderation_logs
                """;
        return jdbc.queryForObject(sql, (rs, i) -> new DashboardMetrics(
                rs.getLong("total"),
                rs.getLong("hostile"),
                rs.getLong("safe"),
                rs.getLong("t1_resolved"),
                rs.getLong("t2_escalated"),
                rs.getLong("pending"),
                Math.round(rs.getDouble("avg_t1_ms") * 100.0) / 100.0,
                Math.round(rs.getDouble("avg_t2_ms") * 100.0) / 100.0,
                rs.getLong("rag_total"),
                rs.getLong("rag_embedded")
        ));
    }

    // --- Helpers ---

    private RagDocRecord mapRagDoc(ResultSet rs, Double similarity) throws SQLException {
        return new RagDocRecord(
                rs.getObject("id", UUID.class),
                rs.getString("title"),
                rs.getString("category"),
                rs.getString("language"),
                rs.getString("content"),
                rs.getString("source_name"),
                rs.getString("source_url"),
                rs.getBoolean("has_embedding"),
                similarity,
                rs.getObject("created_at", OffsetDateTime.class)
        );
    }

    private List<String> readTextArray(ResultSet rs, String col) throws SQLException {
        Array arr = rs.getArray(col);
        if (arr == null) return List.of();
        Object[] raw = (Object[]) arr.getArray();
        List<String> out = new ArrayList<>(raw.length);
        for (Object o : raw) {
            if (o != null) out.add(o.toString());
        }
        return out;
    }

    private List<UUID> readUuidArray(ResultSet rs, String col) throws SQLException {
        Array arr = rs.getArray(col);
        if (arr == null) return List.of();
        Object[] raw = (Object[]) arr.getArray();
        List<UUID> out = new ArrayList<>(raw.length);
        for (Object o : raw) {
            if (o instanceof UUID u) out.add(u);
            else if (o != null) out.add(UUID.fromString(o.toString()));
        }
        return out;
    }

    private String toJson(Object obj) {
        try {
            return objectMapper.writeValueAsString(obj);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("JSON serialization failed", e);
        }
    }

    private <T> T fromJson(String json, TypeReference<T> ref, T fallback) {
        if (json == null || json.isBlank()) return fallback;
        try {
            return objectMapper.readValue(json, ref);
        } catch (Exception e) {
            return fallback;
        }
    }
}