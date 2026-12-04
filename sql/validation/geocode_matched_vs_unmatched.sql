WITH outbreak_status AS (
    SELECT
        cdcid,
        SUM(
            CASE
                WHEN geography_match_status = 'matched'
                THEN 1
                ELSE 0
            END
        ) AS matched_rows,
        SUM(
            CASE
                WHEN geography_match_status = 'unmatched'
                THEN 1
                ELSE 0
            END
        ) AS unmatched_rows
    FROM public_health_processed.outbreak_exposure_county_geocoded
    GROUP BY cdcid
)
SELECT
    CASE
        WHEN matched_rows > 0
         AND unmatched_rows = 0
            THEN 'fully_matched'
        WHEN matched_rows > 0
         AND unmatched_rows > 0
            THEN 'partially_matched'
        WHEN matched_rows = 0
         AND unmatched_rows > 0
            THEN 'fully_unmatched'
    END AS outbreak_geography_status,
    COUNT(*) AS outbreaks
FROM outbreak_status
GROUP BY 1
ORDER BY 1;