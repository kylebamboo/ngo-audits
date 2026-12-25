-- Authoritative PostgreSQL 16+ mutable state schema for usaid-audit.
-- Cold bulk ledgers live in immutable ZSTD Parquet under data/parquet/.
-- DuckDB reads this schema via ATTACH ... (TYPE POSTGRES, READ_ONLY).

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------------------
-- 1. Phase 1 Ingestion Checkpoints & Storage Gate Telemetry
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    stage               TEXT NOT NULL CHECK (stage IN ('1A', '1B', 'SEED')),
    dataset_name        TEXT NOT NULL,
    partition_key       TEXT NOT NULL,
    source_url          TEXT,
    output_path         TEXT NOT NULL,
    row_count           BIGINT NOT NULL DEFAULT 0,
    bytes_on_disk       BIGINT NOT NULL DEFAULT 0,
    compression         TEXT NOT NULL DEFAULT 'ZSTD',
    sort_key            TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'FAILED', 'SKIPPED')),
    error_detail        TEXT,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at         TIMESTAMPTZ,
    UNIQUE (dataset_name, partition_key)
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_dataset_status
    ON ingestion_runs (dataset_name, status);

-- ---------------------------------------------------------------------------
-- 2. Phase 2 Entity Resolution (Hard-Edge Crosswalk + Conflict Quarantine)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS entity_crosswalk (
    canonical_entity_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ein                 TEXT,
    duns                TEXT,
    uei                 TEXT,
    canonical_name_norm TEXT NOT NULL,
    entity_class        TEXT NOT NULL CHECK (
                            entity_class IN (
                                'US_501C3',
                                'US_OTHER_NONPROFIT',
                                'FOR_PROFIT',
                                'UNIVERSITY_OR_GOV',
                                'FOREIGN_OR_MULTILATERAL',
                                'REDACTED_AGGREGATE_BUCKET',
                                'UNCLASSIFIED'
                            )
                        ),
    source_evidence     JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_entity_crosswalk_ein
    ON entity_crosswalk (ein) WHERE ein IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_entity_crosswalk_uei
    ON entity_crosswalk (uei) WHERE uei IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_entity_crosswalk_duns
    ON entity_crosswalk (duns) WHERE duns IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_entity_crosswalk_class
    ON entity_crosswalk (entity_class);

-- Cardinality circuit breaker quarantine (EIN -> >3 UEIs or UEI/DUNS -> >1 EIN)
CREATE TABLE IF NOT EXISTS entity_id_conflicts (
    conflict_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conflict_type       TEXT NOT NULL CHECK (
                            conflict_type IN (
                                'EIN_MULTI_UEI',
                                'UEI_MULTI_EIN',
                                'DUNS_MULTI_EIN',
                                'AMBIGUOUS_AWARD_KEY'
                            )
                        ),
    anchor_id_type      TEXT NOT NULL,
    anchor_id_value     TEXT NOT NULL,
    conflicting_ids     JSONB NOT NULL,
    source_tables       TEXT[] NOT NULL DEFAULT '{}',
    resolution_status   TEXT NOT NULL DEFAULT 'QUARANTINED'
                            CHECK (resolution_status IN ('QUARANTINED', 'RESOLVED_SPLIT', 'RESOLVED_MERGED')),
    notes               TEXT,
    detected_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (conflict_type, anchor_id_type, anchor_id_value)
);

-- Non-transitive Tier-2 scored candidate links (name_norm + zip5 + state)
CREATE TABLE IF NOT EXISTS entity_fuzzy_links (
    link_id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    left_id_type        TEXT NOT NULL CHECK (left_id_type IN ('UEI', 'DUNS', 'USASPENDING_RECIPIENT')),
    left_id_value       TEXT NOT NULL,
    right_ein           TEXT NOT NULL,
    matched_name_norm   TEXT NOT NULL,
    matched_zip5        TEXT,
    matched_state       TEXT,
    confidence_score    NUMERIC(5, 4) NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    is_transitive       BOOLEAN NOT NULL DEFAULT FALSE CHECK (is_transitive = FALSE),
    match_features      JSONB NOT NULL DEFAULT '{}'::jsonb,
    verified_status     TEXT NOT NULL DEFAULT 'UNVERIFIED'
                            CHECK (verified_status IN ('UNVERIFIED', 'CONFIRMED', 'REJECTED_HOMONYM')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (left_id_type, left_id_value, right_ein)
);

CREATE INDEX IF NOT EXISTS idx_entity_fuzzy_links_ein
    ON entity_fuzzy_links (right_ein);

-- ---------------------------------------------------------------------------
-- 3. Phase 4 Content-Addressed Artifacts, Dark-Edge Queue & Budget Circuit Breaker
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS artifact_store (
    sha256              TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    source_url          TEXT NOT NULL,
    final_url           TEXT,
    media_type          TEXT,
    byte_size           BIGINT NOT NULL CHECK (byte_size >= 0),
    local_rel_path      TEXT NOT NULL,
    transport_used      TEXT NOT NULL CHECK (transport_used IN ('httpx', 'browser_use_cdp')),
    extracted_meta      JSONB NOT NULL DEFAULT '{}'::jsonb,
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dark_edge_queue (
    task_id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    detector_id             TEXT NOT NULL,
    canonical_entity_id     UUID REFERENCES entity_crosswalk (canonical_entity_id),
    target_url              TEXT NOT NULL,
    target_domain           TEXT NOT NULL,
    artifact_kind           TEXT NOT NULL,
    expected_value_score    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    constant_dollar_exposure NUMERIC(18, 2) NOT NULL DEFAULT 0.0,
    selector_hint           JSONB,
    status                  TEXT NOT NULL DEFAULT 'PENDING' CHECK (
                                status IN (
                                    'PENDING',
                                    'IN_PROGRESS',
                                    'COMPLETED',
                                    'UNSCREENED_ARTIFACT_GAP'
                                )
                            ),
    gap_reason              TEXT CHECK (
                                gap_reason IS NULL OR gap_reason IN (
                                    'CAPTCHA_BLOCKED',
                                    'WAF_OR_403_BLOCKED',
                                    'UNMAPPED_DOM',
                                    'HTTP_NOT_FOUND',
                                    'BUDGET_CIRCUIT_OPEN',
                                    'PARSE_ERROR'
                                )
                            ),
    artifact_sha256         TEXT REFERENCES artifact_store (sha256),
    attempts                INTEGER NOT NULL DEFAULT 0,
    last_error              TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_dark_edge_queue_pending_ev
    ON dark_edge_queue (status, expected_value_score DESC);

-- Strictly zero LLM spend in Phase 4 harvester (llm_cost_usd = 0 enforced by CHECK).
CREATE TABLE IF NOT EXISTS harvester_budget_ledger (
    entry_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id              UUID NOT NULL,
    task_id             UUID REFERENCES dark_edge_queue (task_id),
    transport           TEXT NOT NULL CHECK (transport IN ('httpx', 'browser_use_cdp')),
    browser_session_id  UUID,
    proxy_mode          TEXT NOT NULL DEFAULT 'direct' CHECK (proxy_mode IN ('direct', 'managed', 'custom')),
    proxy_used_mb       DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (proxy_used_mb >= 0.0),
    browser_minutes     DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (browser_minutes >= 0.0),
    proxy_cost_usd      NUMERIC(10, 4) NOT NULL DEFAULT 0.0000 CHECK (proxy_cost_usd >= 0.0),
    browser_cost_usd    NUMERIC(10, 4) NOT NULL DEFAULT 0.0000 CHECK (browser_cost_usd >= 0.0),
    llm_cost_usd        NUMERIC(10, 4) NOT NULL DEFAULT 0.0000 CHECK (llm_cost_usd = 0.0000),
    recorded_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_harvester_budget_run
    ON harvester_budget_ledger (run_id, recorded_at DESC);

-- ---------------------------------------------------------------------------
-- 4. Phase 5 Suspect Packets & 3-Lab Blind Adjudication Verdicts
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS suspect_packets (
    packet_id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    detector_id         TEXT NOT NULL,
    canonical_entity_id UUID REFERENCES entity_crosswalk (canonical_entity_id),
    award_identifier    TEXT,
    constant_dollars    NUMERIC(18, 2),
    manifest_json       JSONB NOT NULL,
    artifact_sha256s    TEXT[] NOT NULL DEFAULT '{}',
    status              TEXT NOT NULL DEFAULT 'QUEUED' CHECK (
                            status IN (
                                'QUEUED',
                                'IN_BLIND_REVIEW',
                                'CROSS_EXAM',
                                'PROMOTED_DOSSIER',
                                'VERIFIED_DRIFT_PENDING_PBC',
                                'ROUTED_DETECTOR_PR',
                                'CLOSED_GAP'
                            )
                        ),
    dossier_category    TEXT CHECK (
                            dossier_category IS NULL OR dossier_category IN (
                                'CLAIM_BEARING_DISCREPANCY',
                                'MINOR_LEDGER_MISMATCH',
                                'UNDISCLOSED_PASS_THROUGH_OVERLAP',
                                'UNSCREENED_ARTIFACT_GAP',
                                'VERIFIED_DRIFT_PENDING_PBC'
                            )
                        ),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_verdicts (
    verdict_id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    packet_id                   UUID NOT NULL REFERENCES suspect_packets (packet_id),
    lab_channel                 TEXT NOT NULL CHECK (lab_channel IN ('#ngo-usaid-codex', '#ngo-usaid-neon', '#ngo-usaid-deepseek')),
    round_number                INTEGER NOT NULL DEFAULT 1 CHECK (round_number >= 1),
    verdict_label               TEXT NOT NULL CHECK (
                                    verdict_label IN (
                                        'DISCREPANCY_CONFIRMED',
                                        'BENIGN_ACCOUNTING',
                                        'ENTITY_HOMONYM_MISMATCH',
                                        'INSUFFICIENT_EVIDENCE'
                                    )
                                ),
    recomputed_math_json        JSONB NOT NULL,
    citations_json              JSONB NOT NULL,
    harmless_checklist_json     JSONB NOT NULL,
    llm_cost_usd                NUMERIC(10, 4) NOT NULL DEFAULT 0.0000 CHECK (llm_cost_usd >= 0.0),
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (packet_id, lab_channel, round_number)
);

COMMIT;
