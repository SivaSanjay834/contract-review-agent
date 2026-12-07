-- =====================================================================
-- Contract Review & Obligation Management Agent - database script (SQLite)
-- Mirrors backend/app/db/models.py (13 BRD entities + matter_access).
-- Run with:  python scripts/init_db.py --use-sql
--        or: sqlite3 data/contract_review.db < backend/app/db/schema.sql
-- JSON columns are stored as TEXT; timestamps are ISO-8601 UTC.
-- =====================================================================

PRAGMA foreign_keys = ON;

-- 1. User ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id          VARCHAR(36)  PRIMARY KEY,
    username    VARCHAR(64)  NOT NULL UNIQUE,
    full_name   VARCHAR(120) NOT NULL,
    email       VARCHAR(160) UNIQUE,
    role        VARCHAR(32)  NOT NULL DEFAULT 'REVIEWER'
                CHECK (role IN ('REVIEWER','COUNSEL','DOMAIN_EXPERT','ADMIN','COMPLIANCE')),
    is_active   BOOLEAN      NOT NULL DEFAULT 1,
    created_at  DATETIME     NOT NULL
);

-- 2. Matter ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS matters (
    id           VARCHAR(40)  PRIMARY KEY,
    name         VARCHAR(200) NOT NULL,
    client_name  VARCHAR(200),
    description  TEXT,
    status       VARCHAR(32)  NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','CLOSED')),
    created_by   VARCHAR(36)  REFERENCES users(id) ON DELETE SET NULL,
    created_at   DATETIME     NOT NULL
);

-- Matter access (least privilege / isolation) -------------------------
CREATE TABLE IF NOT EXISTS matter_access (
    id          INTEGER     PRIMARY KEY AUTOINCREMENT,
    user_id     VARCHAR(36) NOT NULL REFERENCES users(id)   ON DELETE CASCADE,
    matter_id   VARCHAR(40) NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    granted_at  DATETIME    NOT NULL,
    CONSTRAINT uq_matter_access_user_matter UNIQUE (user_id, matter_id)
);

-- 3. Contract --------------------------------------------------------
CREATE TABLE IF NOT EXISTS contracts (
    id                   VARCHAR(36)  PRIMARY KEY,
    contract_ref         VARCHAR(60)  NOT NULL,
    matter_id            VARCHAR(40)  NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    title                VARCHAR(250) NOT NULL,
    source_file          VARCHAR(300) NOT NULL,
    file_type            VARCHAR(10)  NOT NULL CHECK (file_type IN ('pdf','csv','json')),
    file_sha256          VARCHAR(64)  NOT NULL,
    file_size_bytes      INTEGER      NOT NULL,
    page_count           INTEGER,
    parties              JSON         NOT NULL DEFAULT '[]',
    effective_date       DATE,
    effective_date_text  VARCHAR(100),
    raw_text             TEXT         NOT NULL DEFAULT '',
    parse_status         VARCHAR(32)  NOT NULL DEFAULT 'PARSED'
                         CHECK (parse_status IN ('PARSED','FAILED','MANUAL_REVIEW')),
    parse_warnings       JSON         NOT NULL DEFAULT '[]',
    injection_flagged    BOOLEAN      NOT NULL DEFAULT 0,
    injection_risk       VARCHAR(10)  NOT NULL DEFAULT 'NONE',
    injection_findings   JSON         NOT NULL DEFAULT '[]',
    uploaded_by          VARCHAR(36)  REFERENCES users(id) ON DELETE SET NULL,
    uploaded_at          DATETIME     NOT NULL,
    CONSTRAINT uq_contract_matter_file UNIQUE (matter_id, file_sha256)
);
CREATE INDEX IF NOT EXISTS ix_contracts_matter ON contracts (matter_id);

-- 7. WorkflowRun (created before tables that reference it) ------------
CREATE TABLE IF NOT EXISTS workflow_runs (
    id                   VARCHAR(36) PRIMARY KEY,
    matter_id            VARCHAR(40) NOT NULL REFERENCES matters(id)   ON DELETE CASCADE,
    contract_id          VARCHAR(36) NOT NULL REFERENCES contracts(id) ON DELETE CASCADE,
    status               VARCHAR(32) NOT NULL DEFAULT 'PENDING'
                         CHECK (status IN ('PENDING','RUNNING','AWAITING_REVIEW','APPROVED','REJECTED',
                                           'COMPLETED','MANUAL_REVIEW','FAILED')),
    current_node         VARCHAR(60),
    node_status          JSON        NOT NULL DEFAULT '{}',
    config_snapshot      JSON        NOT NULL DEFAULT '{}',
    error_message        TEXT,
    final_report         JSON,
    started_by           VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL,
    started_at           DATETIME    NOT NULL,
    updated_at           DATETIME    NOT NULL,
    completed_at         DATETIME,
    report_generated_at  DATETIME
);
CREATE INDEX IF NOT EXISTS ix_runs_matter ON workflow_runs (matter_id);

-- 4. Clause ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS clauses (
    id                         VARCHAR(36)  PRIMARY KEY,
    contract_id                VARCHAR(36)  NOT NULL REFERENCES contracts(id)     ON DELETE CASCADE,
    matter_id                  VARCHAR(40)  NOT NULL REFERENCES matters(id)       ON DELETE CASCADE,
    workflow_run_id            VARCHAR(36)  REFERENCES workflow_runs(id)          ON DELETE CASCADE,
    clause_number              VARCHAR(20)  NOT NULL,
    title                      VARCHAR(250) NOT NULL DEFAULT '',
    clause_type                VARCHAR(100),
    clause_key                 VARCHAR(100),
    text                       TEXT         NOT NULL,
    page_start                 INTEGER,
    page_end                   INTEGER,
    char_start                 INTEGER,
    char_end                   INTEGER,
    classification_confidence  FLOAT,
    injection_flagged          BOOLEAN      NOT NULL DEFAULT 0,
    created_at                 DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_clauses_matter_contract ON clauses (matter_id, contract_id);

-- 5. KnowledgeDocument -----------------------------------------------
CREATE TABLE IF NOT EXISTS knowledge_documents (
    id                   VARCHAR(36)  PRIMARY KEY,
    playbook_id          VARCHAR(60)  NOT NULL,
    title                VARCHAR(250) NOT NULL,
    version              VARCHAR(20)  NOT NULL,
    status               VARCHAR(20)  NOT NULL DEFAULT 'APPROVED',
    approved_by          VARCHAR(160),
    effective_date       VARCHAR(20),
    matter_scope         VARCHAR(40)  NOT NULL DEFAULT 'GLOBAL',
    source_file          VARCHAR(300) NOT NULL,
    chunk_count          INTEGER      NOT NULL,
    chunk_ids            JSON         NOT NULL DEFAULT '[]',
    embedding_model      VARCHAR(160) NOT NULL,
    embedding_dimension  INTEGER      NOT NULL,
    chunk_size           INTEGER      NOT NULL,
    chunk_overlap        INTEGER      NOT NULL,
    vector_collection    VARCHAR(100) NOT NULL,
    is_active            BOOLEAN      NOT NULL DEFAULT 1,
    indexed_at           DATETIME     NOT NULL,
    CONSTRAINT uq_knowledge_doc_version UNIQUE (playbook_id, version)
);

-- 6. PlaybookRule ----------------------------------------------------
CREATE TABLE IF NOT EXISTS playbook_rules (
    id                     VARCHAR(36)  PRIMARY KEY,
    knowledge_document_id  VARCHAR(36)  NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
    rule_id                VARCHAR(60)  NOT NULL,
    playbook_id            VARCHAR(60)  NOT NULL,
    version                VARCHAR(20)  NOT NULL,
    clause_type            VARCHAR(100) NOT NULL,
    clause_key             VARCHAR(100) NOT NULL,
    standard_position      TEXT         NOT NULL DEFAULT '',
    acceptable_fallback    TEXT,
    escalation_triggers    TEXT,
    additional_notes       JSON         NOT NULL DEFAULT '{}',
    full_text              TEXT         NOT NULL,
    CONSTRAINT uq_rule_per_doc UNIQUE (knowledge_document_id, rule_id)
);

-- 8. RetrievedEvidence -----------------------------------------------
CREATE TABLE IF NOT EXISTS retrieved_evidence (
    id                  VARCHAR(36)  PRIMARY KEY,
    workflow_run_id     VARCHAR(36)  NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    matter_id           VARCHAR(40)  NOT NULL REFERENCES matters(id)       ON DELETE CASCADE,
    clause_id           VARCHAR(36)  REFERENCES clauses(id)                ON DELETE CASCADE,
    query_text          TEXT         NOT NULL,
    clause_type_filter  VARCHAR(100),
    retrieval_status    VARCHAR(32)  NOT NULL
                        CHECK (retrieval_status IN ('EVIDENCED','INSUFFICIENT_EVIDENCE','ERROR')),
    rank                INTEGER,
    label               VARCHAR(10),
    chunk_id            VARCHAR(120),
    playbook_id         VARCHAR(60),
    playbook_version    VARCHAR(20),
    rule_id             VARCHAR(60),
    chunk_text          TEXT,
    similarity          FLOAT,
    above_threshold     BOOLEAN      NOT NULL DEFAULT 0,
    citation            JSON         NOT NULL DEFAULT '{}',
    retrieved_at        DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_evidence_run ON retrieved_evidence (workflow_run_id);

-- 9. Deviation -------------------------------------------------------
CREATE TABLE IF NOT EXISTS deviations (
    id                  VARCHAR(36)  PRIMARY KEY,
    workflow_run_id     VARCHAR(36)  NOT NULL REFERENCES workflow_runs(id)  ON DELETE CASCADE,
    matter_id           VARCHAR(40)  NOT NULL REFERENCES matters(id)        ON DELETE CASCADE,
    clause_id           VARCHAR(36)  NOT NULL REFERENCES clauses(id)        ON DELETE CASCADE,
    playbook_rule_id    VARCHAR(36)  REFERENCES playbook_rules(id)          ON DELETE SET NULL,
    clause_type         VARCHAR(100) NOT NULL,
    status              VARCHAR(32)  NOT NULL
                        CHECK (status IN ('COMPLIANT','ACCEPTABLE_FALLBACK','DEVIATION','ESCALATION',
                                          'INSUFFICIENT_EVIDENCE')),
    severity            VARCHAR(32)  NOT NULL DEFAULT 'NONE' CHECK (severity IN ('NONE','LOW','MEDIUM','HIGH')),
    summary             TEXT         NOT NULL,
    rationale           TEXT,
    contract_quote      TEXT         NOT NULL,
    playbook_quote      TEXT,
    contract_citation   JSON         NOT NULL DEFAULT '{}',
    playbook_citations  JSON         NOT NULL DEFAULT '[]',
    requires_counsel    BOOLEAN      NOT NULL DEFAULT 1,
    created_at          DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_deviations_run ON deviations (workflow_run_id);

-- 10. Obligation -----------------------------------------------------
CREATE TABLE IF NOT EXISTS obligations (
    id                  VARCHAR(36)  PRIMARY KEY,
    workflow_run_id     VARCHAR(36)  NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    matter_id           VARCHAR(40)  NOT NULL REFERENCES matters(id)       ON DELETE CASCADE,
    contract_id         VARCHAR(36)  NOT NULL REFERENCES contracts(id)     ON DELETE CASCADE,
    clause_id           VARCHAR(36)  REFERENCES clauses(id)                ON DELETE CASCADE,
    description         TEXT         NOT NULL,
    party               VARCHAR(200) NOT NULL,
    owner               VARCHAR(200),
    due_date            DATE,
    due_date_text       VARCHAR(200),
    recurrence          VARCHAR(100),
    renewal_details     TEXT,
    notice_details      TEXT,
    is_uncertain        BOOLEAN      NOT NULL DEFAULT 0,
    uncertainty_reason  TEXT,
    contract_quote      TEXT         NOT NULL,
    contract_citation   JSON         NOT NULL DEFAULT '{}',
    playbook_citations  JSON         NOT NULL DEFAULT '[]',
    created_at          DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_obligations_run ON obligations (workflow_run_id);

-- 11. ValidationResult -----------------------------------------------
CREATE TABLE IF NOT EXISTS validation_results (
    id               VARCHAR(36)  PRIMARY KEY,
    workflow_run_id  VARCHAR(36)  NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
    matter_id        VARCHAR(40)  NOT NULL REFERENCES matters(id)       ON DELETE CASCADE,
    node_name        VARCHAR(60)  NOT NULL,
    check_name       VARCHAR(100) NOT NULL,
    check_type       VARCHAR(32)  NOT NULL CHECK (check_type IN ('SCHEMA','SAFETY','POLICY')),
    passed           BOOLEAN      NOT NULL,
    severity         VARCHAR(32)  NOT NULL DEFAULT 'NONE' CHECK (severity IN ('NONE','LOW','MEDIUM','HIGH')),
    message          TEXT         NOT NULL DEFAULT '',
    details          JSON         NOT NULL DEFAULT '{}',
    created_at       DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_validation_run ON validation_results (workflow_run_id);

-- 12. CounselDecision ------------------------------------------------
CREATE TABLE IF NOT EXISTS counsel_decisions (
    id               VARCHAR(36) PRIMARY KEY,
    workflow_run_id  VARCHAR(36) NOT NULL UNIQUE REFERENCES workflow_runs(id) ON DELETE CASCADE,
    matter_id        VARCHAR(40) NOT NULL REFERENCES matters(id)             ON DELETE CASCADE,
    reviewer_id      VARCHAR(36) NOT NULL REFERENCES users(id)               ON DELETE RESTRICT,
    decision         VARCHAR(32) NOT NULL CHECK (decision IN ('APPROVED','REJECTED')),
    rationale        TEXT        NOT NULL,
    item_notes       JSON        NOT NULL DEFAULT '{}',
    decided_at       DATETIME    NOT NULL
);

-- 13. AuditLog -------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_logs (
    id               INTEGER      PRIMARY KEY AUTOINCREMENT,
    workflow_run_id  VARCHAR(36)  REFERENCES workflow_runs(id) ON DELETE CASCADE,
    matter_id        VARCHAR(40)  REFERENCES matters(id)       ON DELETE CASCADE,
    actor            VARCHAR(100) NOT NULL,
    event_type       VARCHAR(60)  NOT NULL,
    node_name        VARCHAR(60),
    message          TEXT         NOT NULL DEFAULT '',
    details          JSON         NOT NULL DEFAULT '{}',
    created_at       DATETIME     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_audit_run    ON audit_logs (workflow_run_id);
CREATE INDEX IF NOT EXISTS ix_audit_matter ON audit_logs (matter_id);
