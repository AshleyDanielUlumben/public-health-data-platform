CREATE EXTERNAL TABLE public_health_curated.county_modeling_dataset_partition_lab (
    county_geoid string,
    feature_cutoff_date date,
    reference_period string,
    population bigint,
    svi_rpl_themes double,
    has_prior_observed_outbreak boolean,
    prior_3yr_outbreak_count int,
    prior_5yr_outbreak_count int,
    years_since_last_observed_outbreak int,
    target_outbreak_next_3yr boolean,
    target_outbreak_count_next_3yr int,
    target_window_start_date date,
    target_window_end_date date,
    population_missing boolean,
    svi_missing boolean,
    model_a_feature_complete boolean,
    model_v1_eligible boolean,
    development_split_role string,
    final_split_role string,
    `_processed_at` timestamp
)
PARTITIONED BY (
    feature_cutoff_year int
)
STORED AS PARQUET
LOCATION
    's3://ulumben-public-health-de-lab-2026/sandbox/partitioning/county_modeling_dataset_v1/'
TBLPROPERTIES (
    'classification' = 'parquet'
);