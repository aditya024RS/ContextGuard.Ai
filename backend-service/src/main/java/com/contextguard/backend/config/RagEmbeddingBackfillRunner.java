package com.contextguard.backend.config;

import com.contextguard.backend.client.GeminiApiClient;
import com.contextguard.backend.dto.ModerationDtos.RagDocRecord;
import com.contextguard.backend.repository.ModerationRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.stereotype.Component;

import java.util.List;

@Component
public class RagEmbeddingBackfillRunner implements ApplicationRunner {

    private static final Logger log = LoggerFactory.getLogger(RagEmbeddingBackfillRunner.class);

    private final ModerationRepository repo;
    private final GeminiApiClient gemini;

    public RagEmbeddingBackfillRunner(ModerationRepository repo, GeminiApiClient gemini) {
        this.repo = repo;
        this.gemini = gemini;
    }

    @Override
    public void run(ApplicationArguments args) {
        List<RagDocRecord> unembedded = repo.findUnembeddedRagDocs();
        if (unembedded.isEmpty()) {
            log.info("[RAG Backfill] All rag_knowledge_docs already have pgvector embeddings.");
            return;
        }
        if (!gemini.isConfigured()) {
            log.warn("[RAG Backfill] GEMINI_API_KEY not configured — {} RAG docs still have NULL embeddings.", unembedded.size());
            return;
        }
        int success = 0;
        for (RagDocRecord doc : unembedded) {
            try {
                String textToEmbed = doc.title() + " | " + doc.category() + ": " + doc.content();
                float[] vec = gemini.embedText(textToEmbed, "RETRIEVAL_DOCUMENT");
                repo.updateRagEmbedding(doc.id(), vec);
                success++;
            } catch (Exception e) {
                log.error("[RAG Backfill] Failed embedding doc {}: {}", doc.title(), e.getMessage());
            }
        }
        log.info("[RAG Backfill] Embedded {}/{} RAG knowledge documents into pgvector (768-dim).", success, unembedded.size());
    }
}