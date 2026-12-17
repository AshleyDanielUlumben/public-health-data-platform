-- unmatched_county_profile.sql
SELECT
    reference_period,
    state_abbr,
    source_state,
    source_county,
    county_match_name,

    COUNT(*) AS association_count,
    COUNT(DISTINCT cdcid) AS outbreak_count,

    MIN(yearfirstill) AS earliest_year,
    MAX(yearfirstill) AS latest_year

FROM public_health_processed.outbreak_exposure_county_geocoded

WHERE geography_match_status = 'unmatched'

GROUP BY
    reference_period,
    state_abbr,
    source_state,
    source_county,
    county_match_name

ORDER BY
    reference_period,
    state_abbr,
    source_county;