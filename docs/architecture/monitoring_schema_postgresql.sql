-- Target schema draft; apply to an empty PostgreSQL database, not the current SQLite file.
BEGIN;
CREATE SCHEMA monitoring;
SET LOCAL search_path = monitoring, pg_catalog;

CREATE TABLE site (
    id uuid PRIMARY KEY, code text NOT NULL UNIQUE, name text NOT NULL,
    timezone text NOT NULL DEFAULT 'Asia/Shanghai', enabled boolean NOT NULL DEFAULT true
);
CREATE TABLE area (
    id uuid PRIMARY KEY, site_id uuid NOT NULL REFERENCES site, code text NOT NULL, name text NOT NULL,
    UNIQUE (site_id, code), UNIQUE (site_id, id)
);
CREATE TABLE asset (
    id uuid PRIMARY KEY, site_id uuid NOT NULL REFERENCES site,
    purpose text NOT NULL CHECK (purpose IN ('source_video','baseline','candidate','alarm_image')),
    state text NOT NULL CHECK (state IN ('pending','ready','missing','expired')),
    media_type text NOT NULL, sha256 text CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    byte_count bigint CHECK (byte_count > 0), object_key text, content bytea,
    created_at timestamptz NOT NULL DEFAULT now(), expires_at timestamptz,
    UNIQUE (site_id, id), UNIQUE (object_key),
    CHECK (purpose NOT IN ('candidate','alarm_image') OR media_type IN ('image/jpeg','image/png')),
    CHECK (object_key IS NULL OR content IS NULL),
    CHECK (state <> 'ready' OR (sha256 IS NOT NULL AND byte_count IS NOT NULL AND
        (CASE WHEN purpose = 'baseline' THEN content IS NOT NULL ELSE object_key IS NOT NULL END))),
    CHECK (content IS NULL OR octet_length(content) = byte_count)
);
CREATE TABLE video_source (
    id uuid PRIMARY KEY, site_id uuid NOT NULL REFERENCES site,
    kind text NOT NULL CHECK (kind IN ('camera','file')), label text NOT NULL,
    identity_key text NOT NULL, main_endpoint text, sub_endpoint text, secret_ref text, file_asset_id uuid,
    enabled boolean NOT NULL DEFAULT true,
    UNIQUE (site_id, kind, identity_key), UNIQUE (site_id, id),
    FOREIGN KEY (site_id, file_asset_id) REFERENCES asset (site_id, id),
    CHECK ((kind = 'file' AND file_asset_id IS NOT NULL AND main_endpoint IS NULL
            AND sub_endpoint IS NULL AND secret_ref IS NULL)
        OR (kind = 'camera' AND main_endpoint IS NOT NULL AND file_asset_id IS NULL))
);
CREATE TABLE source_alias (
    site_id uuid NOT NULL, source_id uuid NOT NULL, alias_kind text NOT NULL, alias_value text NOT NULL,
    PRIMARY KEY (source_id, alias_kind, alias_value),
    FOREIGN KEY (site_id, source_id) REFERENCES video_source (site_id, id)
);
CREATE INDEX source_alias_lookup ON source_alias (site_id, alias_kind, md5(alias_value));

CREATE TABLE video_route (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, area_id uuid NOT NULL, source_id uuid NOT NULL,
    code text NOT NULL, view_key text NOT NULL,
    branch text NOT NULL CHECK (branch IN ('pole','marker')), enabled boolean NOT NULL DEFAULT true,
    UNIQUE (site_id, id), UNIQUE (site_id, code), UNIQUE (source_id, view_key, branch),
    FOREIGN KEY (site_id, area_id) REFERENCES area (site_id, id),
    FOREIGN KEY (site_id, source_id) REFERENCES video_source (site_id, id)
);
CREATE TABLE calibration_version (
    route_id uuid NOT NULL REFERENCES video_route, version integer NOT NULL CHECK (version > 0),
    image_width integer NOT NULL CHECK (image_width > 0), image_height integer NOT NULL CHECK (image_height > 0),
    params jsonb NOT NULL CHECK (jsonb_typeof(params) = 'object'),
    created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (route_id, version)
);
CREATE TABLE physical_span (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, area_id uuid NOT NULL, code text NOT NULL,
    UNIQUE (area_id, code), UNIQUE (site_id, id),
    FOREIGN KEY (site_id, area_id) REFERENCES area (site_id, id)
);
CREATE TABLE construction_record (
    span_id uuid NOT NULL REFERENCES physical_span, version integer NOT NULL CHECK (version > 0),
    measured_at timestamptz, temperature_c numeric, span_length_m numeric CHECK (span_length_m > 0),
    pretension_kn numeric CHECK (pretension_kn >= 0), source_reference text NOT NULL,
    recorded_by text NOT NULL, recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (span_id, version)
);
CREATE TABLE engineering_version (
    span_id uuid NOT NULL, version integer NOT NULL CHECK (version > 0), construction_version integer NOT NULL,
    params jsonb NOT NULL CHECK (jsonb_typeof(params) = 'object'), approved_by text NOT NULL,
    approved_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (span_id, version),
    FOREIGN KEY (span_id, construction_version) REFERENCES construction_record (span_id, version)
);
CREATE TABLE config_version (
    route_id uuid NOT NULL, version integer NOT NULL CHECK (version > 0), calibration_version_no integer NOT NULL,
    state text NOT NULL CHECK (state IN ('draft','published','superseded')),
    params jsonb NOT NULL CHECK (jsonb_typeof(params) = 'object'),
    edited_by text NOT NULL, edited_at timestamptz NOT NULL DEFAULT now(),
    published_by text, published_at timestamptz,
    PRIMARY KEY (route_id, version),
    FOREIGN KEY (route_id, calibration_version_no) REFERENCES calibration_version (route_id, version),
    CHECK ((state = 'draft' AND published_at IS NULL AND published_by IS NULL)
        OR (state <> 'draft' AND published_at IS NOT NULL AND published_by IS NOT NULL))
);
CREATE UNIQUE INDEX config_single_current ON config_version (route_id) WHERE state = 'published';
CREATE TABLE route_subject (
    route_id uuid NOT NULL, site_id uuid NOT NULL, subject_key text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('pole','marker','span','source')), span_id uuid,
    PRIMARY KEY (route_id, subject_key), UNIQUE (route_id, subject_key, span_id),
    FOREIGN KEY (site_id, route_id) REFERENCES video_route (site_id, id),
    FOREIGN KEY (site_id, span_id) REFERENCES physical_span (site_id, id),
    CHECK (kind <> 'span' OR span_id IS NOT NULL)
);
CREATE TABLE route_target_map (
    route_id uuid NOT NULL, config_no integer NOT NULL, subject_key text NOT NULL,
    expected_pid text, span_id uuid, engineering_no integer,
    side text CHECK (side IN ('low','high')), params jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (route_id, config_no, subject_key), UNIQUE (route_id, config_no, expected_pid),
    FOREIGN KEY (route_id, config_no) REFERENCES config_version,
    FOREIGN KEY (route_id, subject_key) REFERENCES route_subject,
    FOREIGN KEY (route_id, subject_key, span_id) REFERENCES route_subject (route_id, subject_key, span_id),
    FOREIGN KEY (span_id, engineering_no) REFERENCES engineering_version MATCH FULL,
    CHECK (side IS NULL OR span_id IS NOT NULL), CHECK (jsonb_typeof(params) = 'object')
);
CREATE UNIQUE INDEX route_unique_span_side ON route_target_map (route_id, config_no, span_id, side)
    WHERE side IS NOT NULL;

CREATE TABLE baseline (
    id uuid PRIMARY KEY, route_id uuid NOT NULL, config_no integer NOT NULL,
    state text NOT NULL CHECK (state IN ('draft','active','retired','rejected')),
    compatibility_sha256 text NOT NULL CHECK (compatibility_sha256 ~ '^[0-9a-f]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now(), created_by text NOT NULL,
    UNIQUE (route_id, id), UNIQUE (id, route_id, config_no),
    FOREIGN KEY (route_id, config_no) REFERENCES config_version
);
CREATE UNIQUE INDEX baseline_single_active ON baseline (route_id) WHERE state = 'active';
CREATE TABLE baseline_target (
    baseline_id uuid NOT NULL, route_id uuid NOT NULL, config_no integer NOT NULL, subject_key text NOT NULL,
    reference jsonb NOT NULL CHECK (jsonb_typeof(reference) = 'object'),
    PRIMARY KEY (baseline_id, subject_key),
    FOREIGN KEY (baseline_id, route_id, config_no) REFERENCES baseline (id, route_id, config_no),
    FOREIGN KEY (route_id, config_no, subject_key) REFERENCES route_target_map
);
CREATE TABLE baseline_asset (
    baseline_id uuid NOT NULL, site_id uuid NOT NULL, route_id uuid NOT NULL,
    asset_key text NOT NULL, role text NOT NULL CHECK (role IN ('original','annotated','template','manifest')),
    asset_id uuid NOT NULL, PRIMARY KEY (baseline_id, asset_key),
    FOREIGN KEY (route_id, baseline_id) REFERENCES baseline (route_id, id),
    FOREIGN KEY (site_id, route_id) REFERENCES video_route (site_id, id),
    FOREIGN KEY (site_id, asset_id) REFERENCES asset (site_id, id)
);
CREATE TABLE analysis_run (
    id uuid PRIMARY KEY, site_id uuid NOT NULL REFERENCES site, request_key text NOT NULL,
    request_hash text NOT NULL, requested_by text NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT now(), UNIQUE (site_id, request_key), UNIQUE (site_id, id)
);
CREATE TABLE run_route (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, run_id uuid NOT NULL, route_id uuid NOT NULL, config_no integer NOT NULL,
    state text NOT NULL CHECK (state IN ('queued','starting','running','stopping','succeeded','failed','cancelled')),
    worker_ref text, heartbeat_at timestamptz, started_at timestamptz, ended_at timestamptz, stop_reason text,
    UNIQUE (run_id, route_id), UNIQUE (site_id, id, route_id, config_no),
    FOREIGN KEY (site_id, run_id) REFERENCES analysis_run (site_id, id),
    FOREIGN KEY (site_id, route_id) REFERENCES video_route (site_id, id),
    FOREIGN KEY (route_id, config_no) REFERENCES config_version,
    CHECK (ended_at IS NULL OR started_at IS NULL OR ended_at >= started_at)
);
CREATE UNIQUE INDEX one_live_run_per_route ON run_route (route_id)
    WHERE state IN ('queued','starting','running','stopping');
CREATE TABLE run_source (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, run_route_id uuid NOT NULL,
    route_id uuid NOT NULL, config_no integer NOT NULL, session_no integer NOT NULL CHECK (session_no > 0),
    baseline_id uuid, opened_at timestamptz NOT NULL, closed_at timestamptz,
    time_basis text NOT NULL CHECK (time_basis IN ('live_capture','file_relative','legacy_unknown')),
    media_origin_at timestamptz, close_reason text,
    UNIQUE (run_route_id, session_no), UNIQUE (site_id, id), UNIQUE (id, route_id),
    UNIQUE (id, route_id, config_no),
    FOREIGN KEY (site_id, run_route_id, route_id, config_no) REFERENCES run_route (site_id, id, route_id, config_no),
    FOREIGN KEY (route_id, baseline_id) REFERENCES baseline (route_id, id),
    CHECK (closed_at IS NULL OR closed_at >= opened_at)
);
CREATE UNIQUE INDEX one_open_session ON run_source (run_route_id) WHERE closed_at IS NULL;
CREATE TABLE baseline_match_log (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, session_id uuid NOT NULL, route_id uuid NOT NULL,
    candidate_baseline_id uuid, outcome text NOT NULL CHECK (outcome IN ('matched','created','review','failed')),
    reason text NOT NULL, details jsonb NOT NULL DEFAULT '{}', checked_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (session_id, route_id) REFERENCES run_source (id, route_id),
    FOREIGN KEY (route_id, candidate_baseline_id) REFERENCES baseline (route_id, id)
);

CREATE TABLE runtime_event (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, site_id uuid NOT NULL REFERENCES site,
    session_id uuid, event_code text NOT NULL, level text NOT NULL CHECK (level IN ('info','warning','error')),
    occurred_at timestamptz NOT NULL, ingested_at timestamptz NOT NULL DEFAULT now(),
    dedupe_key text NOT NULL, details jsonb NOT NULL DEFAULT '{}', UNIQUE (site_id, dedupe_key),
    FOREIGN KEY (site_id, session_id) REFERENCES run_source (site_id, id)
);
CREATE INDEX runtime_site_time ON runtime_event (site_id, occurred_at DESC);

-- UTC storage bucket. Use the same immutable event_at / seq on every retry.
CREATE TABLE analysis_result (
    bucket_day date NOT NULL, id uuid NOT NULL, session_id uuid NOT NULL,
    route_id uuid NOT NULL, config_no integer NOT NULL, subject_key text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('pole_measurement','marker_sample','marker_window',
        'spectrum_result','span_result','environment_sample','engineering_estimate')),
    seq bigint NOT NULL CHECK (seq >= 0), axis text NOT NULL DEFAULT 'none', variant text NOT NULL DEFAULT 'base',
    event_at timestamptz NOT NULL, captured_at timestamptz, pts_us bigint CHECK (pts_us >= 0),
    window_start_us bigint, window_end_us bigint,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    quality text NOT NULL CHECK (quality IN ('valid','invalid','missing','partial','unknown')),
    reason_code text, version_no integer NOT NULL DEFAULT 1 CHECK (version_no > 0),
    metrics jsonb NOT NULL DEFAULT '{}', details jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (bucket_day, id),
    UNIQUE (bucket_day, session_id, kind, seq, subject_key, axis, variant),
    UNIQUE (bucket_day, id, session_id, subject_key),
    FOREIGN KEY (session_id, route_id, config_no) REFERENCES run_source (id, route_id, config_no),
    FOREIGN KEY (route_id, config_no, subject_key) REFERENCES route_target_map,
    CHECK (bucket_day = (event_at AT TIME ZONE 'UTC')::date),
    CHECK (jsonb_typeof(metrics) = 'object' AND jsonb_typeof(details) = 'object'),
    CHECK (quality = 'valid' OR reason_code IS NOT NULL),
    CHECK ((window_start_us IS NULL AND window_end_us IS NULL) OR
           (window_start_us IS NOT NULL AND window_end_us IS NOT NULL AND window_start_us >= 0 AND
            window_end_us >= window_start_us))
) PARTITION BY RANGE (bucket_day);
CREATE INDEX result_trend ON analysis_result (route_id, kind, subject_key, event_at DESC);
CREATE INDEX result_session ON analysis_result (session_id, kind, seq);

CREATE TABLE rule_version (
    id uuid PRIMARY KEY, route_id uuid NOT NULL, config_no integer NOT NULL, subject_key text NOT NULL,
    rule_key text NOT NULL, event_type text NOT NULL, result_kind text NOT NULL,
    metric_key text NOT NULL, unit text NOT NULL, severity text NOT NULL,
    comparison text NOT NULL CHECK (comparison IN ('abs_gte','gte','lte')),
    trip_threshold numeric NOT NULL, clear_threshold numeric NOT NULL,
    consecutive_trip integer NOT NULL DEFAULT 1 CHECK (consecutive_trip > 0),
    consecutive_clear integer NOT NULL DEFAULT 1 CHECK (consecutive_clear > 0),
    cooldown_s integer NOT NULL DEFAULT 0 CHECK (cooldown_s >= 0), enabled boolean NOT NULL DEFAULT true,
    UNIQUE (route_id, config_no, rule_key), UNIQUE (id, route_id, config_no, subject_key),
    FOREIGN KEY (route_id, config_no, subject_key) REFERENCES route_target_map,
    CHECK ((comparison = 'lte' AND clear_threshold > trip_threshold)
        OR (comparison = 'gte' AND clear_threshold < trip_threshold)
        OR (comparison = 'abs_gte' AND clear_threshold >= 0 AND clear_threshold < trip_threshold))
);
CREATE TABLE evaluation_job (
    bucket_day date NOT NULL, result_id uuid NOT NULL, session_id uuid NOT NULL, subject_key text NOT NULL,
    site_id uuid NOT NULL, candidate_asset_id uuid, enqueue_no bigint GENERATED ALWAYS AS IDENTITY,
    state text NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','done','retry','dead')),
    available_at timestamptz NOT NULL DEFAULT now(), attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    last_error text, evaluated_at timestamptz, PRIMARY KEY (bucket_day, result_id),
    FOREIGN KEY (bucket_day, result_id, session_id, subject_key)
        REFERENCES analysis_result (bucket_day, id, session_id, subject_key),
    FOREIGN KEY (site_id, session_id) REFERENCES run_source (site_id, id),
    FOREIGN KEY (site_id, candidate_asset_id) REFERENCES asset (site_id, id)
);
CREATE INDEX eval_session_queue ON evaluation_job (session_id, enqueue_no) WHERE state IN ('pending','retry','dead');
CREATE TABLE alarm_state (
    session_id uuid NOT NULL, rule_id uuid NOT NULL,
    route_id uuid NOT NULL, config_no integer NOT NULL, subject_key text NOT NULL,
    last_enqueue_no bigint, trip_count integer NOT NULL DEFAULT 0 CHECK (trip_count >= 0),
    clear_count integer NOT NULL DEFAULT 0 CHECK (clear_count >= 0), last_opened_at timestamptz,
    PRIMARY KEY (session_id, rule_id), UNIQUE (session_id, rule_id, subject_key),
    FOREIGN KEY (session_id, route_id, config_no) REFERENCES run_source (id, route_id, config_no),
    FOREIGN KEY (rule_id, route_id, config_no, subject_key) REFERENCES rule_version (id, route_id, config_no, subject_key)
);
CREATE TABLE alarm_event (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, session_id uuid NOT NULL, rule_id uuid NOT NULL, subject_key text NOT NULL,
    trigger_day date NOT NULL, trigger_result_id uuid NOT NULL,
    state text NOT NULL CHECK (state IN ('open','recovered','session_ended')),
    opened_at timestamptz NOT NULL, closed_at timestamptz, measured_value numeric NOT NULL,
    threshold_snapshot numeric NOT NULL, description text NOT NULL,
    acknowledged_at timestamptz, acknowledged_by text,
    UNIQUE (site_id, id), UNIQUE (rule_id, trigger_day, trigger_result_id),
    FOREIGN KEY (session_id, rule_id, subject_key) REFERENCES alarm_state (session_id, rule_id, subject_key),
    FOREIGN KEY (site_id, session_id) REFERENCES run_source (site_id, id),
    FOREIGN KEY (trigger_day, trigger_result_id, session_id, subject_key)
        REFERENCES analysis_result (bucket_day, id, session_id, subject_key),
    CHECK ((state = 'open') = (closed_at IS NULL)),
    CHECK ((acknowledged_at IS NULL) = (acknowledged_by IS NULL))
);
CREATE UNIQUE INDEX alarm_one_episode ON alarm_event (session_id, rule_id) WHERE state = 'open';
CREATE INDEX alarm_list ON alarm_event (site_id, opened_at DESC);
CREATE TABLE alarm_evidence (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, alarm_id uuid NOT NULL,
    role text NOT NULL CHECK (role IN ('raw','annotated')), asset_id uuid,
    state text NOT NULL CHECK (state IN ('pending','ready','missing','expired')), reason text,
    UNIQUE (alarm_id, role), UNIQUE (site_id, alarm_id, id),
    FOREIGN KEY (site_id, alarm_id) REFERENCES alarm_event (site_id, id),
    FOREIGN KEY (site_id, asset_id) REFERENCES asset (site_id, id),
    CHECK (state <> 'ready' OR asset_id IS NOT NULL)
);
CREATE TABLE contact_binding (
    id uuid PRIMARY KEY, site_id uuid NOT NULL REFERENCES site, label text NOT NULL,
    channel text NOT NULL CHECK (channel IN ('wechat','sms','email')),
    destination_ref text NOT NULL, verified_at timestamptz, revoked_at timestamptz,
    UNIQUE (site_id, channel, destination_ref), UNIQUE (site_id, id)
);
CREATE TABLE delivery (
    id uuid PRIMARY KEY, site_id uuid NOT NULL, alarm_id uuid NOT NULL, evidence_id uuid NOT NULL, binding_id uuid NOT NULL,
    request_key text NOT NULL, request_hash text NOT NULL, payload_snapshot jsonb NOT NULL,
    approved_by text NOT NULL, approved_at timestamptz NOT NULL DEFAULT now(),
    state text NOT NULL CHECK (state IN ('pending','sending','accepted','confirmed','retry','unknown','failed','cancelled')),
    next_attempt_at timestamptz NOT NULL DEFAULT now(), lease_until timestamptz,
    UNIQUE (site_id, binding_id, request_key),
    FOREIGN KEY (site_id, alarm_id, evidence_id) REFERENCES alarm_evidence (site_id, alarm_id, id),
    FOREIGN KEY (site_id, binding_id) REFERENCES contact_binding (site_id, id),
    CHECK (jsonb_typeof(payload_snapshot) = 'object')
);
CREATE INDEX delivery_pending ON delivery (next_attempt_at) WHERE state IN ('pending','retry');
CREATE TABLE delivery_attempt (
    delivery_id uuid NOT NULL REFERENCES delivery, attempt_no integer NOT NULL CHECK (attempt_no > 0),
    started_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
    outcome text CHECK (outcome IN ('accepted','confirmed','failed','unknown')),
    provider_message_id text, sanitized_error text,
    PRIMARY KEY (delivery_id, attempt_no)
);
CREATE TABLE audit_log (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, site_id uuid NOT NULL REFERENCES site,
    actor_ref text NOT NULL, action text NOT NULL, entity_type text NOT NULL, entity_ref text NOT NULL,
    occurred_at timestamptz NOT NULL DEFAULT now(), request_ref text, details jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX audit_site_time ON audit_log (site_id, occurred_at DESC);
COMMIT;

-- Provision time partitions before starting capture or importing historical results.
-- Example (UTC, exclusive upper bound; replace dates as needed):
-- CREATE TABLE monitoring.analysis_result_2026_12 PARTITION OF monitoring.analysis_result
-- FOR VALUES FROM ('2026-12-01') TO ('2027-01-01');
