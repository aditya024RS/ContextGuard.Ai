package com.contextguard.backend.client;

import com.contextguard.backend.dto.ModerationDtos.RagDocRecord;
import com.contextguard.backend.dto.ModerationDtos.Tier1Response;
import com.contextguard.backend.dto.ModerationDtos.Tier2GeminiJudgment;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.List;
import java.util.Map;

@Component
public class GeminiApiClient {

    private final RestClient geminiRestClient;
    private final ObjectMapper objectMapper;
    private final String apiKey;
    private final String embeddingModel;
    private final int embeddingDim;
    private final String generationModel;

    public GeminiApiClient(
            @Qualifier("geminiRestClient") RestClient geminiRestClient,
            ObjectMapper objectMapper,
            @Value("${contextguard.gemini.api-key:}") String apiKey,
            @Value("${contextguard.gemini.embedding-model}") String embeddingModel,
            @Value("${contextguard.gemini.embedding-dim}") int embeddingDim,
            @Value("${contextguard.gemini.generation-model}") String generationModel) {
        this.geminiRestClient = geminiRestClient;
        this.objectMapper = objectMapper;
        this.apiKey = apiKey == null ? "" : apiKey.trim();
        this.embeddingModel = embeddingModel;
        this.embeddingDim = embeddingDim;
        this.generationModel = generationModel;
    }

    public boolean isConfigured() {
        return !apiKey.isBlank() && !apiKey.equalsIgnoreCase("your_gemini_api_key_here");
    }

    /**
     * Generates a 768-dim L2-normalized embedding using gemini-embedding-001.
     * taskType: "RETRIEVAL_DOCUMENT" when indexing RAG docs, "RETRIEVAL_QUERY" when searching.
     */
    public float[] embedText(String text, String taskType) {
        if (!isConfigured()) {
            throw new IllegalStateException("GEMINI_API_KEY is not configured.");
        }

        Map<String, Object> payload = Map.of(
                "model", "models/" + embeddingModel,
                "content", Map.of("parts", List.of(Map.of("text", text))),
                "taskType", taskType,
                "outputDimensionality", embeddingDim
        );

        JsonNode root = geminiRestClient.post()
                .uri("/models/{model}:embedContent", embeddingModel)
                .header("x-goog-api-key", apiKey)
                .contentType(MediaType.APPLICATION_JSON)
                .body(payload)
                .retrieve()
                .body(JsonNode.class);

        JsonNode values = root.path("embedding").path("values");
        if (!values.isArray() || values.isEmpty()) {
            throw new IllegalStateException("Gemini embedContent returned empty vector: " + root);
        }

        float[] vec = new float[values.size()];
        double normSq = 0.0;
        for (int i = 0; i < values.size(); i++) {
            float v = (float) values.get(i).asDouble();
            vec[i] = v;
            normSq += (double) v * v;
        }
        // L2-normalize truncated 768-dim embedding for optimal cosine similarity
        double norm = Math.sqrt(normSq);
        if (norm > 1e-12) {
            for (int i = 0; i < vec.length; i++) {
                vec[i] = (float) (vec[i] / norm);
            }
        }
        return vec;
    }

    /**
     * Tier 2 RAG reasoning via gemini-2.5-flash with strict JSON responseSchema.
     */
    public Tier2GeminiJudgment evaluateWithRag(
            String rawText,
            Tier1Response tier1,
            List<RagDocRecord> retrievedDocs) {
        if (!isConfigured()) {
            throw new IllegalStateException("GEMINI_API_KEY is not configured.");
        }

        String systemPrompt = """
                You are ContextGuard Tier 2, an expert Indian multilingual social media safety analyst \
                specializing in Hindi (Devanagari), Hinglish, and English political/civic discourse.
                Your job is to resolve borderline or non-Hindi posts escalated by Tier 1 ONNX moderation.
                Rules:
                1. Distinguish legitimate policy criticism, factual news, or congratulations (SAFE) from \
                   actual hostility (Defamation, Fake, Hate, Offensive).
                2. Ground your decision in the retrieved RAG Knowledge Context whenever relevant and \
                   return the 1-based indices of any documents you relied on in cited_doc_indices.
                3. If is_hostile is false, fine_labels MUST be an empty array [].
                4. If is_hostile is true, select 1 or more fine_labels strictly from: \
                   ["Defamation", "Fake", "Hate", "Offensive"].
                5. Write a concise 2-3 sentence rationale explaining the cultural/factual nuance.
                """;

        StringBuilder userPrompt = new StringBuilder();
        userPrompt.append("POST TO EVALUATE:\n").append(rawText).append("\n\n");
        userPrompt.append("TIER 1 TELEMETRY:\n")
                .append("- Script: ").append(tier1.scriptType()).append("\n")
                .append("- Routing Reason: ").append(tier1.routingReason()).append("\n")
                .append("- Coarse Hostility Score: ").append(tier1.coarseScore())
                .append(" (Entropy: ").append(tier1.uncertaintyEntropy()).append(")\n")
                .append("- Fine Scores: ").append(tier1.fineScores()).append("\n\n");

        userPrompt.append("RETRIEVED RAG KNOWLEDGE CONTEXT:\n");
        if (retrievedDocs.isEmpty()) {
            userPrompt.append("(No matching knowledge base precedents found.)\n");
        } else {
            for (int i = 0; i < retrievedDocs.size(); i++) {
                RagDocRecord d = retrievedDocs.get(i);
                userPrompt.append(String.format(
                        "[%d] (%s | sim=%.3f | %s) %s: %s%n",
                        i + 1, d.category(), d.similarity() != null ? d.similarity() : 0.0,
                        d.sourceName(), d.title(), d.content()
                ));
            }
        }

        Map<String, Object> responseSchema = Map.of(
                "type", "OBJECT",
                "properties", Map.of(
                        "is_hostile", Map.of("type", "BOOLEAN"),
                        "verdict", Map.of("type", "STRING", "enum", List.of("SAFE", "HOSTILE", "UNCERTAIN")),
                        "fine_labels", Map.of(
                                "type", "ARRAY",
                                "items", Map.of("type", "STRING", "enum", List.of("Defamation", "Fake", "Hate", "Offensive"))
                        ),
                        "confidence", Map.of("type", "NUMBER"),
                        "rationale", Map.of("type", "STRING"),
                        "cited_doc_indices", Map.of("type", "ARRAY", "items", Map.of("type", "INTEGER"))
                ),
                "required", List.of("is_hostile", "verdict", "fine_labels", "confidence", "rationale", "cited_doc_indices")
        );

        // Disable safety blocking so Gemini can analyze hostile/slur text for moderation
        List<Map<String, Object>> safetySettings = List.of(
                Map.of("category", "HARM_CATEGORY_HATE_SPEECH", "threshold", "BLOCK_NONE"),
                Map.of("category", "HARM_CATEGORY_HARASSMENT", "threshold", "BLOCK_NONE"),
                Map.of("category", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold", "BLOCK_NONE"),
                Map.of("category", "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold", "BLOCK_NONE")
        );

        Map<String, Object> payload = Map.of(
                "systemInstruction", Map.of("parts", List.of(Map.of("text", systemPrompt))),
                "contents", List.of(Map.of("role", "user", "parts", List.of(Map.of("text", userPrompt.toString())))),
                "safetySettings", safetySettings,
                "generationConfig", Map.of(
                        "temperature", 0.1,
                        "responseMimeType", "application/json",
                        "responseSchema", responseSchema
                )
        );

        JsonNode root = geminiRestClient.post()
                .uri("/models/{model}:generateContent", generationModel)
                .header("x-goog-api-key", apiKey)
                .contentType(MediaType.APPLICATION_JSON)
                .body(payload)
                .retrieve()
                .body(JsonNode.class);

        String jsonText = root.path("candidates").path(0)
                .path("content").path("parts").path(0).path("text").asText("");
        if (jsonText.isBlank()) {
            throw new IllegalStateException("Gemini returned empty response: " + root);
        }

        try {
            return objectMapper.readValue(jsonText, Tier2GeminiJudgment.class);
        } catch (Exception e) {
            throw new IllegalStateException("Failed to parse Gemini JSON judgment: " + jsonText, e);
        }
    }
}