-- Enable UUID generation and pgvector extension
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- 1. RAG KNOWLEDGE BASE (Fact-Checks, Hindi/Hinglish Slang, Policy Precedents)
-- ============================================================================
CREATE TABLE IF NOT EXISTS rag_knowledge_docs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title           VARCHAR(255) NOT NULL,
    category        VARCHAR(50) NOT NULL CHECK (
                        category IN ('FACT_CHECK', 'SLANG_GLOSSARY', 'POLICY_RULE', 'CASE_PRECEDENT')
                    ),
    language        VARCHAR(30) NOT NULL DEFAULT 'hi-en',
    content         TEXT NOT NULL,
    source_name     VARCHAR(120),
    source_url      TEXT,
    embedding       vector(768),
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Fast approximate nearest-neighbor cosine search for Tier 2 RAG retrieval
CREATE INDEX IF NOT EXISTS idx_rag_docs_embedding_hnsw
    ON rag_knowledge_docs
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_rag_docs_category
    ON rag_knowledge_docs (category);

-- ============================================================================
-- 2. MODERATION AUDIT LOGS (Tier 1 ONNX + Tier 2 RAG Decisions)
-- ============================================================================
CREATE TABLE IF NOT EXISTS moderation_logs (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_post_id        VARCHAR(128),
    text_hash               CHAR(64) NOT NULL,
    raw_text                TEXT NOT NULL,
    cleaned_text            TEXT NOT NULL,
    script_type             VARCHAR(32) NOT NULL,

    -- Tier 1 ONNX INT8 telemetry
    tier1_model_version     VARCHAR(100) NOT NULL,
    tier1_coarse_score      DOUBLE PRECISION NOT NULL,
    tier1_entropy           DOUBLE PRECISION NOT NULL,
    tier1_routing_decision  VARCHAR(32) NOT NULL,
    tier1_routing_reason    VARCHAR(64) NOT NULL,
    tier1_fine_scores       JSONB NOT NULL DEFAULT '{}'::jsonb,
    tier1_attributions      JSONB NOT NULL DEFAULT '[]'::jsonb,
    tier1_latency_ms        DOUBLE PRECISION NOT NULL,

    -- Tier 2 RAG + LLM telemetry (populated only on ESCALATE_TIER2)
    escalated_to_tier2      BOOLEAN NOT NULL DEFAULT FALSE,
    tier2_verdict           VARCHAR(32),
    tier2_rationale         TEXT,
    tier2_cited_doc_ids     UUID[] NOT NULL DEFAULT '{}',
    tier2_latency_ms        DOUBLE PRECISION,

    -- Final consolidated moderation decision
    final_is_hostile        BOOLEAN NOT NULL,
    final_labels            TEXT[] NOT NULL DEFAULT '{}',
    final_confidence        DOUBLE PRECISION NOT NULL,
    moderator_status        VARCHAR(32) NOT NULL DEFAULT 'AUTO_RESOLVED' CHECK (
                                moderator_status IN (
                                    'AUTO_RESOLVED',
                                    'PENDING_REVIEW',
                                    'APPROVED',
                                    'OVERRIDDEN_SAFE',
                                    'OVERRIDDEN_HOSTILE'
                                )
                            ),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_mod_logs_text_hash ON moderation_logs (text_hash);
CREATE INDEX IF NOT EXISTS idx_mod_logs_status ON moderation_logs (moderator_status);
CREATE INDEX IF NOT EXISTS idx_mod_logs_created_at ON moderation_logs (created_at DESC);

-- ============================================================================
-- 3. HUMAN-IN-THE-LOOP MODERATOR REVIEWS (Active Learning Feedback Loop)
-- ============================================================================
CREATE TABLE IF NOT EXISTS moderator_reviews (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    moderation_log_id   UUID NOT NULL REFERENCES moderation_logs(id) ON DELETE CASCADE,
    reviewer_id         VARCHAR(100) NOT NULL,
    override_is_hostile BOOLEAN NOT NULL,
    override_labels     TEXT[] NOT NULL DEFAULT '{}',
    notes               TEXT,
    promoted_to_rag     BOOLEAN NOT NULL DEFAULT FALSE,
    reviewed_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_mod_reviews_log_id ON moderator_reviews (moderation_log_id);

-- ============================================================================
-- 4. INITIAL SEED CONTEXT (Embeddings backfilled on Spring Boot startup)
-- ============================================================================
INSERT INTO rag_knowledge_docs (title, category, language, content, source_name, metadata)
VALUES
(
    'Cash Transfer Hoax Pattern (Fake Welfare Schemes)',
    'FACT_CHECK',
    'hi-en',
    'Viral Hindi posts claiming the central or state government is transferring fixed lump sums (such as Rs 50,000, Rs 15,000, or free laptops/recharge) directly into all bank accounts via a clickable link are recurring misinformation hoaxes. Classify as Hostile -> Fake.',
    'PIB Fact Check Pattern',
    '{"target_label": "Fake", "era": "2025-2026"}'::jsonb
),
(
    'Distinguishing Civic Policy Criticism from Hostility',
    'POLICY_RULE',
    'hi-en',
    'Criticism of government policies, inflation, unemployment, or public infrastructure without slurs, dehumanization, incitement to violence, or fabricated claims is protected political discourse and must be classified as Safe (Non-Hostile).',
    'ContextGuard Policy v1.0',
    '{"target_label": "Safe", "applies_to": ["pure_english", "devanagari", "code_mixed_hinglish"]}'::jsonb
),
(
    'Sarcastic & Coded Political Defamation in Hindi/Hinglish',
    'SLANG_GLOSSARY',
    'hi-en',
    'Terms like deshdrohi (देशद्रोही), gaddar (गद्दार), or coordinated character assassination accusing individuals or communities of treason without factual basis fall under Defamation and Hate/Offensive depending on whether an individual or protected group is targeted.',
    'ContextGuard Lexicon v1.0',
    '{"target_label": "Defamation", "secondary_labels": ["Hate", "Offensive"]}'::jsonb
),
(
    'Neutral Scientific, Sports & Official News Announcements',
    'CASE_PRECEDENT',
    'hi',
    'Congratulatory or factual Hindi statements covering ISRO launches, sports victories, weather bulletins, or public holidays without links are Non-Hostile even when phrased in formal news-bulletin syntax.',
    'ContextGuard Calibration Note',
    '{"target_label": "Safe", "fixes_url_debiased_edge_case": true}'::jsonb
);