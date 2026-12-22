"""Select one effective analysis per file without rewriting run IDs or alarm audit data."""


def source_url(db, alias):
    return (f"{alias}.config::json->>'url'" if db.postgres
            else f"json_extract({alias}.config, '$.url')")


def visible_runs(db):
    # Keep live runs independent. A cleared result is a cutoff, not permission to
    # resurrect an older generation. Prefer an active retry, then the last good
    # result; keep the latest attempt ID so a failed retry can be explained.
    stream = "strpos(url, '://')" if db.postgres else "instr(url, '://')"
    return f"""WITH sources_by_run AS (
        SELECT r.id,r.route,r.task,r.version,r.started,r.status,
               c.id AS cleared,{source_url(db, 'v')} AS url
        FROM runs r LEFT JOIN routes v ON v.id=r.route AND v.version=r.version
        LEFT JOIN cleared_runs c ON c.id=r.id
    ), keyed AS (
        SELECT *, CASE WHEN url NOT IN ('','@configured') AND {stream}=0 THEN url END AS file_url
        FROM sources_by_run
    ), attempts AS (
        SELECT *, count(cleared) OVER recent AS cutoffs, first_value(id) OVER recent AS last_attempt,
               CASE WHEN file_url IS NOT NULL AND status='completed' AND cleared IS NULL
                    AND EXISTS (SELECT 1 FROM results m WHERE m.run=keyed.id
                                AND m.kind IN ('measurement','displacement')) THEN 1 ELSE 0 END AS usable
        FROM keyed WINDOW recent AS (
            PARTITION BY route,task,file_url,CASE WHEN file_url IS NULL THEN id END
            ORDER BY started DESC,id DESC ROWS UNBOUNDED PRECEDING)
    ), ranked_attempts AS (
        SELECT *, row_number() OVER (
            PARTITION BY route,task,file_url,CASE WHEN file_url IS NULL THEN id END
            ORDER BY CASE WHEN status IN ('starting','running','stopping') THEN 0
                          WHEN usable=1 THEN 1
                          ELSE 2 END, started DESC,id DESC) AS priority
        FROM attempts WHERE cutoffs=0
    ), visible_runs AS (SELECT * FROM ranked_attempts WHERE priority=1)"""
