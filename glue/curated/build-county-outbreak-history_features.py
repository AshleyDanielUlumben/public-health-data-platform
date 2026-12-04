import sys

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F


# ============================================================
# 1. JOB SETUP
# ============================================================

args = getResolvedOptions(sys.argv, ["JOB_NAME"])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

spark.conf.set("spark.sql.session.timeZone", "UTC")

job = Job(glueContext)
job.init(args["JOB_NAME"], args)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SPINE_DATABASE = "public_health_curated"
SPINE_TABLE = "county_time_spine"

RESOLVED_DATABASE = "public_health_processed"
RESOLVED_TABLE = "outbreak_exposure_county_resolved"

CORE_DATABASE = "public_health_processed"
CORE_TABLE = "outbreak_core"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "curated/public_health/"
    "county_outbreak_history_features/"
)


# ============================================================
# 3. HELPERS
# ============================================================

def resolve_column(df, expected_name, required=True):
    normalized = {
        c.strip().lower(): c
        for c in df.columns
    }

    actual = normalized.get(
        expected_name.strip().lower()
    )

    if actual is None and required:
        raise ValueError(
            f"Required column '{expected_name}' is missing. "
            f"Available columns: {df.columns}"
        )

    return actual


def read_catalog(database, table):
    print(
        f"===== READING {database}.{table} ====="
    )

    df = (
        glueContext
        .create_dynamic_frame
        .from_catalog(
            database=database,
            table_name=table,
        )
        .toDF()
    )

    print("Columns:")
    print(df.columns)

    return df


# ============================================================
# 4. READ INPUT TABLES
# ============================================================

spine_raw = read_catalog(
    SPINE_DATABASE,
    SPINE_TABLE,
)

resolved_raw = read_catalog(
    RESOLVED_DATABASE,
    RESOLVED_TABLE,
)

core_raw = read_catalog(
    CORE_DATABASE,
    CORE_TABLE,
)


# ============================================================
# 5. RESOLVE SOURCE COLUMN NAMES
# ============================================================

spine_geoid_col = resolve_column(
    spine_raw,
    "county_geoid",
)

spine_cutoff_year_col = resolve_column(
    spine_raw,
    "feature_cutoff_year",
)

spine_cutoff_date_col = resolve_column(
    spine_raw,
    "feature_cutoff_date",
)

spine_reference_period_col = resolve_column(
    spine_raw,
    "reference_period",
)


resolved_cdcid_col = resolve_column(
    resolved_raw,
    "cdcid",
)

resolved_geoid_col = resolve_column(
    resolved_raw,
    "county_geoid",
)

resolved_eligible_col = resolve_column(
    resolved_raw,
    "county_model_eligible",
)


core_cdcid_col = resolve_column(
    core_raw,
    "cdcid",
)

core_start_date_col = resolve_column(
    core_raw,
    "outbreak_start_date",
)

core_year_col = resolve_column(
    core_raw,
    "outbreak_year",
)


# ============================================================
# 6. STANDARDIZE / PROJECT INPUTS
# ============================================================

spine_df = (
    spine_raw
    .select(
        F.col(spine_geoid_col)
        .cast("string")
        .alias("county_geoid"),

        F.col(spine_cutoff_year_col)
        .cast("int")
        .alias("feature_cutoff_year"),

        F.col(spine_cutoff_date_col)
        .cast("date")
        .alias("feature_cutoff_date"),

        F.col(spine_reference_period_col)
        .cast("string")
        .alias("reference_period"),
    )
)


resolved_df = (
    resolved_raw
    .filter(
        F.col(resolved_eligible_col)
        == F.lit(True)
    )
    .select(
        F.col(resolved_cdcid_col)
        .cast("bigint")
        .alias("cdcid"),

        F.col(resolved_geoid_col)
        .cast("string")
        .alias("county_geoid"),
    )
)


core_df = (
    core_raw
    .select(
        F.col(core_cdcid_col)
        .cast("bigint")
        .alias("cdcid"),

        F.col(core_start_date_col)
        .cast("date")
        .alias("outbreak_start_date"),

        F.col(core_year_col)
        .cast("int")
        .alias("outbreak_year"),
    )
)


# ============================================================
# 7. VALIDATE COUNTY_TIME_SPINE CONTRACT
# ============================================================

spine_stats = (
    spine_df
    .agg(
        F.count("*")
        .alias("spine_rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "feature_cutoff_year",
            )
        ).alias(
            "distinct_county_year_pairs"
        ),

        F.sum(
            F.when(
                F.col("county_geoid").isNull()
                | F.col("feature_cutoff_year").isNull()
                | F.col("feature_cutoff_date").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "null_contract_rows"
        ),
    )
    .first()
)

spine_rows = int(
    spine_stats["spine_rows"]
)

spine_distinct_pairs = int(
    spine_stats[
        "distinct_county_year_pairs"
    ]
)

spine_null_contract_rows = int(
    spine_stats[
        "null_contract_rows"
    ] or 0
)

print("===== SPINE CONTRACT =====")
print("Spine rows:", spine_rows)
print(
    "Distinct county-year pairs:",
    spine_distinct_pairs,
)
print(
    "Rows with NULL contract fields:",
    spine_null_contract_rows,
)

if spine_rows == 0:
    raise ValueError(
        "county_time_spine is empty."
    )

if spine_rows != spine_distinct_pairs:
    raise ValueError(
        "county_time_spine is not unique by "
        "county_geoid + feature_cutoff_year."
    )

if spine_null_contract_rows > 0:
    raise ValueError(
        "county_time_spine contains NULL contract fields."
    )


# ============================================================
# 8. VALIDATE ELIGIBLE OUTBREAK-COUNTY ASSOCIATIONS
#
# county_model_eligible=true should already be unique by
# CDCID + county_geoid. Recheck before feature engineering.
# ============================================================

resolved_stats = (
    resolved_df
    .agg(
        F.count("*")
        .alias("eligible_rows"),

        F.countDistinct(
            F.struct(
                "cdcid",
                "county_geoid",
            )
        ).alias(
            "distinct_outbreak_county_pairs"
        ),

        F.sum(
            F.when(
                F.col("cdcid").isNull()
                | F.col("county_geoid").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "null_key_rows"
        ),
    )
    .first()
)

eligible_rows = int(
    resolved_stats["eligible_rows"]
)

distinct_outbreak_county_pairs = int(
    resolved_stats[
        "distinct_outbreak_county_pairs"
    ]
)

resolved_null_key_rows = int(
    resolved_stats[
        "null_key_rows"
    ] or 0
)

print("===== ELIGIBLE OUTBREAK-COUNTY CONTRACT =====")
print("Eligible rows:", eligible_rows)
print(
    "Distinct outbreak-county pairs:",
    distinct_outbreak_county_pairs,
)
print(
    "Rows with NULL CDCID/GEOID:",
    resolved_null_key_rows,
)

if eligible_rows == 0:
    raise ValueError(
        "No county_model_eligible outbreak rows found."
    )

if (
    eligible_rows
    != distinct_outbreak_county_pairs
):
    raise ValueError(
        "Eligible outbreak geography contains duplicate "
        "CDCID + county_geoid pairs."
    )

if resolved_null_key_rows > 0:
    raise ValueError(
        "Eligible outbreak geography contains NULL keys."
    )


# ============================================================
# 9. ATTACH OUTBREAK DATE TO ELIGIBLE COUNTY ASSOCIATIONS
# ============================================================

outbreak_history_df = (
    resolved_df
    .join(
        core_df,
        on="cdcid",
        how="left",
    )
)


missing_core_rows = (
    outbreak_history_df
    .filter(
        F.col("outbreak_start_date").isNull()
        | F.col("outbreak_year").isNull()
    )
    .count()
)

print(
    "Eligible outbreak-county rows missing outbreak_core time:",
    missing_core_rows,
)

if missing_core_rows > 0:
    raise ValueError(
        "Some county_model_eligible outbreak associations "
        "do not have outbreak timing in outbreak_core."
    )


# ============================================================
# 10. BUILD HISTORY WINDOW BOUNDARIES
#
# cutoff 2015:
#   3-year window = 2013-01-01 through 2015-12-31
#   5-year window = 2011-01-01 through 2015-12-31
#
# These helper columns are NOT persisted in v1.
# ============================================================

spine_window_df = (
    spine_df

    .withColumn(
        "_history_3yr_start_date",
        F.add_months(
            F.trunc(
                F.col("feature_cutoff_date"),
                "year",
            ),
            -24,
        ),
    )

    .withColumn(
        "_history_5yr_start_date",
        F.add_months(
            F.trunc(
                F.col("feature_cutoff_date"),
                "year",
            ),
            -48,
        ),
    )
)


# ============================================================
# 11. POINT-IN-TIME JOIN
#
# CRITICAL ANTI-LEAKAGE RULE:
#
# An outbreak can contribute only when:
# outbreak_start_date <= feature_cutoff_date
#
# Future outbreaks never enter the feature aggregation.
# ============================================================

s = spine_window_df.alias("s")
o = outbreak_history_df.alias("o")

point_in_time_joined = (
    s
    .join(
        o,
        (
            F.col("s.county_geoid")
            == F.col("o.county_geoid")
        )
        & (
            F.col("o.outbreak_start_date")
            <= F.col("s.feature_cutoff_date")
        ),
        how="left",
    )
)


# ============================================================
# 12. AGGREGATE HISTORICAL FEATURES
#
# Count DISTINCT CDCID, not raw rows.
# ============================================================

aggregated_df = (
    point_in_time_joined

    .groupBy(
        F.col("s.county_geoid")
        .alias("county_geoid"),

        F.col("s.feature_cutoff_year")
        .alias("feature_cutoff_year"),

        F.col("s.feature_cutoff_date")
        .alias("feature_cutoff_date"),

        F.col("s.reference_period")
        .alias("reference_period"),
    )

    .agg(
        F.countDistinct(
            F.col("o.cdcid")
        ).alias(
            "_prior_observed_outbreak_count"
        ),

        F.countDistinct(
            F.when(
                (
                    F.col("o.outbreak_start_date")
                    >= F.col(
                        "s._history_3yr_start_date"
                    )
                )
                & (
                    F.col("o.outbreak_start_date")
                    <= F.col(
                        "s.feature_cutoff_date"
                    )
                ),
                F.col("o.cdcid"),
            )
        ).alias(
            "prior_3yr_outbreak_count"
        ),

        F.countDistinct(
            F.when(
                (
                    F.col("o.outbreak_start_date")
                    >= F.col(
                        "s._history_5yr_start_date"
                    )
                )
                & (
                    F.col("o.outbreak_start_date")
                    <= F.col(
                        "s.feature_cutoff_date"
                    )
                ),
                F.col("o.cdcid"),
            )
        ).alias(
            "prior_5yr_outbreak_count"
        ),

        F.max(
            F.col("o.outbreak_start_date")
        ).alias(
            "_last_observed_outbreak_date"
        ),
    )
)


# ============================================================
# 13. DERIVE FINAL V1 FEATURES
# ============================================================

final_df = (
    aggregated_df

    .withColumn(
        "has_prior_observed_outbreak",
        F.col(
            "_prior_observed_outbreak_count"
        ) > F.lit(0),
    )

    .withColumn(
        "years_since_last_observed_outbreak",
        F.when(
            F.col(
                "_last_observed_outbreak_date"
            ).isNull(),
            F.lit(None).cast("int"),
        ).otherwise(
            F.col("feature_cutoff_year")
            - F.year(
                F.col(
                    "_last_observed_outbreak_date"
                )
            )
        ),
    )

    .select(
        F.col("county_geoid"),

        F.col("feature_cutoff_year"),

        F.col("feature_cutoff_date"),

        F.col("reference_period"),

        F.col(
            "has_prior_observed_outbreak"
        ),

        F.col(
            "prior_3yr_outbreak_count"
        ).cast("int"),

        F.col(
            "prior_5yr_outbreak_count"
        ).cast("int"),

        F.col(
            "years_since_last_observed_outbreak"
        ).cast("int"),

        F.current_timestamp()
        .alias("_processed_at"),
    )
)


# ============================================================
# 14. FEATURE CONTRACT VALIDATION
# ============================================================

feature_stats = (
    final_df
    .agg(
        F.count("*")
        .alias("output_rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "feature_cutoff_year",
            )
        ).alias(
            "distinct_county_year_pairs"
        ),

        F.sum(
            F.when(
                F.col(
                    "prior_3yr_outbreak_count"
                ) < 0,
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "negative_3yr_counts"
        ),

        F.sum(
            F.when(
                F.col(
                    "prior_5yr_outbreak_count"
                ) < 0,
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "negative_5yr_counts"
        ),

        F.sum(
            F.when(
                F.col(
                    "prior_3yr_outbreak_count"
                )
                > F.col(
                    "prior_5yr_outbreak_count"
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "three_year_exceeds_five_year"
        ),

        F.sum(
            F.when(
                F.col(
                    "years_since_last_observed_outbreak"
                ) < 0,
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "negative_years_since"
        ),

        F.sum(
            F.when(
                (
                    F.col(
                        "has_prior_observed_outbreak"
                    )
                    == F.lit(False)
                )
                & (
                    (
                        F.col(
                            "prior_3yr_outbreak_count"
                        ) != 0
                    )
                    | (
                        F.col(
                            "prior_5yr_outbreak_count"
                        ) != 0
                    )
                    | F.col(
                        "years_since_last_observed_outbreak"
                    ).isNotNull()
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_no_history_rows"
        ),

        F.sum(
            F.when(
                (
                    F.col(
                        "has_prior_observed_outbreak"
                    )
                    == F.lit(True)
                )
                & F.col(
                    "years_since_last_observed_outbreak"
                ).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "history_missing_recency"
        ),
    )
    .first()
)


output_rows = int(
    feature_stats["output_rows"]
)

distinct_feature_pairs = int(
    feature_stats[
        "distinct_county_year_pairs"
    ]
)

negative_3yr_counts = int(
    feature_stats[
        "negative_3yr_counts"
    ] or 0
)

negative_5yr_counts = int(
    feature_stats[
        "negative_5yr_counts"
    ] or 0
)

three_year_exceeds_five_year = int(
    feature_stats[
        "three_year_exceeds_five_year"
    ] or 0
)

negative_years_since = int(
    feature_stats[
        "negative_years_since"
    ] or 0
)

invalid_no_history_rows = int(
    feature_stats[
        "invalid_no_history_rows"
    ] or 0
)

history_missing_recency = int(
    feature_stats[
        "history_missing_recency"
    ] or 0
)


print(
    "===== COUNTY OUTBREAK HISTORY FEATURES V1 VALIDATION ====="
)
print("Output rows:", output_rows)
print(
    "Distinct county-year pairs:",
    distinct_feature_pairs,
)
print(
    "Negative 3-year counts:",
    negative_3yr_counts,
)
print(
    "Negative 5-year counts:",
    negative_5yr_counts,
)
print(
    "3-year count > 5-year count rows:",
    three_year_exceeds_five_year,
)
print(
    "Negative years-since rows:",
    negative_years_since,
)
print(
    "Invalid no-history rows:",
    invalid_no_history_rows,
)
print(
    "Prior-history rows missing recency:",
    history_missing_recency,
)


if output_rows != spine_rows:
    raise ValueError(
        "History feature output row count does not "
        "reconcile to county_time_spine."
    )

if distinct_feature_pairs != output_rows:
    raise ValueError(
        "History features are not unique by "
        "county_geoid + feature_cutoff_year."
    )

if negative_3yr_counts > 0:
    raise ValueError(
        "Negative prior_3yr_outbreak_count detected."
    )

if negative_5yr_counts > 0:
    raise ValueError(
        "Negative prior_5yr_outbreak_count detected."
    )

if three_year_exceeds_five_year > 0:
    raise ValueError(
        "A 3-year outbreak count exceeds its "
        "corresponding 5-year count."
    )

if negative_years_since > 0:
    raise ValueError(
        "Negative years_since_last_observed_outbreak detected."
    )

if invalid_no_history_rows > 0:
    raise ValueError(
        "No-history feature semantics are inconsistent."
    )

if history_missing_recency > 0:
    raise ValueError(
        "A prior-history row is missing years-since recency."
    )


# ============================================================
# 15. QA SUMMARIES
# ============================================================

print(
    "===== HISTORY FEATURE SUMMARY BY CUTOFF YEAR ====="
)

final_df.groupBy(
    "feature_cutoff_year"
).agg(
    F.count("*")
    .alias("counties"),

    F.sum(
        F.when(
            F.col(
                "has_prior_observed_outbreak"
            ),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "counties_with_prior_outbreak"
    ),

    F.sum(
        "prior_3yr_outbreak_count"
    ).alias(
        "total_prior_3yr_outbreaks"
    ),

    F.sum(
        "prior_5yr_outbreak_count"
    ).alias(
        "total_prior_5yr_outbreaks"
    ),
).orderBy(
    "feature_cutoff_year"
).show(
    100,
    truncate=False,
)


print(
    "===== SAMPLE COUNTY HISTORY FEATURES ====="
)

final_df.orderBy(
    "feature_cutoff_year",
    F.desc(
        "prior_5yr_outbreak_count"
    ),
    "county_geoid",
).show(
    100,
    truncate=False,
)


# ============================================================
# 16. WRITE CURATED V1
#
# ~43,979 rows. Keep unpartitioned for now.
# ============================================================

print(
    "===== WRITING COUNTY_OUTBREAK_HISTORY_FEATURES V1 ====="
)

(
    final_df
    .write
    .mode("overwrite")
    .parquet(
        OUTPUT_PATH
    )
)

print(
    "Successfully wrote county_outbreak_history_features v1 to:"
)
print(
    OUTPUT_PATH
)

job.commit()