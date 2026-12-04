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
    "county_outbreak_labels_3yr/"
)


# ============================================================
# 3. HELPERS
# ============================================================

def resolve_column(df, expected_name):
    normalized = {
        c.strip().lower(): c
        for c in df.columns
    }

    actual = normalized.get(
        expected_name.strip().lower()
    )

    if actual is None:
        raise ValueError(
            f"Required column '{expected_name}' is missing. "
            f"Available columns: {df.columns}"
        )

    return actual


def read_catalog(database, table):
    print(f"===== READING {database}.{table} =====")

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
# 4. READ INPUTS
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
# 5. RESOLVE SOURCE COLUMNS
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


# ============================================================
# 6. STANDARDIZE INPUTS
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
    )
)


# ============================================================
# 7. VALIDATE SPINE GRAIN
# ============================================================

spine_stats = (
    spine_df
    .agg(
        F.count("*").alias("spine_rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "feature_cutoff_year",
            )
        ).alias("distinct_county_year_pairs"),

        F.sum(
            F.when(
                F.col("county_geoid").isNull()
                | F.col("feature_cutoff_year").isNull()
                | F.col("feature_cutoff_date").isNull(),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("null_contract_rows"),
    )
    .first()
)

spine_rows = int(spine_stats["spine_rows"])
spine_distinct_pairs = int(
    spine_stats["distinct_county_year_pairs"]
)
spine_null_contract_rows = int(
    spine_stats["null_contract_rows"] or 0
)

print("===== SPINE CONTRACT =====")
print("Spine rows:", spine_rows)
print("Distinct county-year pairs:", spine_distinct_pairs)
print("Rows with NULL contract fields:", spine_null_contract_rows)

if spine_rows == 0:
    raise ValueError("county_time_spine is empty.")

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
# ============================================================

resolved_stats = (
    resolved_df
    .agg(
        F.count("*").alias("eligible_rows"),

        F.countDistinct(
            F.struct(
                "cdcid",
                "county_geoid",
            )
        ).alias("distinct_outbreak_county_pairs"),

        F.sum(
            F.when(
                F.col("cdcid").isNull()
                | F.col("county_geoid").isNull(),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("null_key_rows"),
    )
    .first()
)

eligible_rows = int(
    resolved_stats["eligible_rows"]
)
distinct_outbreak_county_pairs = int(
    resolved_stats["distinct_outbreak_county_pairs"]
)
resolved_null_key_rows = int(
    resolved_stats["null_key_rows"] or 0
)

print("===== ELIGIBLE OUTBREAK-COUNTY CONTRACT =====")
print("Eligible rows:", eligible_rows)
print(
    "Distinct outbreak-county pairs:",
    distinct_outbreak_county_pairs,
)
print("Rows with NULL CDCID/GEOID:", resolved_null_key_rows)

if eligible_rows == 0:
    raise ValueError(
        "No county_model_eligible outbreak rows found."
    )

if eligible_rows != distinct_outbreak_county_pairs:
    raise ValueError(
        "Eligible outbreak geography contains duplicate "
        "CDCID + county_geoid pairs."
    )

if resolved_null_key_rows > 0:
    raise ValueError(
        "Eligible outbreak geography contains NULL keys."
    )


# ============================================================
# 9. ATTACH OUTBREAK DATES
# ============================================================

eligible_outbreaks_df = (
    resolved_df
    .join(
        core_df,
        on="cdcid",
        how="left",
    )
)

missing_core_dates = (
    eligible_outbreaks_df
    .filter(
        F.col("outbreak_start_date").isNull()
    )
    .count()
)

print(
    "Eligible outbreak-county rows missing outbreak_start_date:",
    missing_core_dates,
)

if missing_core_dates > 0:
    raise ValueError(
        "Some county_model_eligible outbreak associations "
        "do not have outbreak_start_date in outbreak_core."
    )


# ============================================================
# 10. BUILD 3-YEAR FUTURE TARGET WINDOWS
#
# cutoff 2015-12-31 -> 2016-01-01 through 2018-12-31
# ============================================================

label_spine_df = (
    spine_df
    .withColumn(
        "target_window_start_date",
        F.date_add(
            F.col("feature_cutoff_date"),
            1,
        ),
    )
    .withColumn(
        "target_window_end_date",
        F.add_months(
            F.col("feature_cutoff_date"),
            36,
        ),
    )
)


# ============================================================
# 11. FUTURE-ONLY LABEL JOIN
# ============================================================

s = label_spine_df.alias("s")
o = eligible_outbreaks_df.alias("o")

future_joined_df = (
    s
    .join(
        o,
        (
            F.col("s.county_geoid")
            == F.col("o.county_geoid")
        )
        & (
            F.col("o.outbreak_start_date")
            >= F.col("s.target_window_start_date")
        )
        & (
            F.col("o.outbreak_start_date")
            <= F.col("s.target_window_end_date")
        ),
        how="left",
    )
)


# ============================================================
# 12. AGGREGATE LABELS
# ============================================================

aggregated_df = (
    future_joined_df
    .groupBy(
        F.col("s.county_geoid")
        .alias("county_geoid"),

        F.col("s.feature_cutoff_year")
        .alias("feature_cutoff_year"),

        F.col("s.feature_cutoff_date")
        .alias("feature_cutoff_date"),

        F.col("s.target_window_start_date")
        .alias("target_window_start_date"),

        F.col("s.target_window_end_date")
        .alias("target_window_end_date"),
    )
    .agg(
        F.countDistinct(
            F.col("o.cdcid")
        ).alias("target_outbreak_count_next_3yr")
    )
)

final_df = (
    aggregated_df
    .withColumn(
        "target_outbreak_next_3yr",
        F.col("target_outbreak_count_next_3yr") > F.lit(0),
    )
    .select(
        F.col("county_geoid"),
        F.col("feature_cutoff_year"),
        F.col("feature_cutoff_date"),
        F.col("target_window_start_date"),
        F.col("target_window_end_date"),
        F.col("target_outbreak_next_3yr"),
        F.col("target_outbreak_count_next_3yr").cast("int"),
        F.current_timestamp().alias("_processed_at"),
    )
)


# ============================================================
# 13. LABEL CONTRACT VALIDATION
# ============================================================

label_stats = (
    final_df
    .agg(
        F.count("*").alias("output_rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "feature_cutoff_year",
            )
        ).alias("distinct_county_year_pairs"),

        F.sum(
            F.when(
                F.col("target_outbreak_count_next_3yr") < 0,
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("negative_target_counts"),

        F.sum(
            F.when(
                (F.col("target_outbreak_next_3yr") == F.lit(True))
                & (F.col("target_outbreak_count_next_3yr") == 0),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("true_with_zero_count"),

        F.sum(
            F.when(
                (F.col("target_outbreak_next_3yr") == F.lit(False))
                & (F.col("target_outbreak_count_next_3yr") > 0),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("false_with_positive_count"),

        F.sum(
            F.when(
                F.col("target_window_start_date")
                <= F.col("feature_cutoff_date"),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("invalid_target_start"),

        F.sum(
            F.when(
                F.col("target_window_end_date")
                <= F.col("target_window_start_date"),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("invalid_target_end"),
    )
    .first()
)

output_rows = int(label_stats["output_rows"])
distinct_label_pairs = int(
    label_stats["distinct_county_year_pairs"]
)
negative_target_counts = int(
    label_stats["negative_target_counts"] or 0
)
true_with_zero_count = int(
    label_stats["true_with_zero_count"] or 0
)
false_with_positive_count = int(
    label_stats["false_with_positive_count"] or 0
)
invalid_target_start = int(
    label_stats["invalid_target_start"] or 0
)
invalid_target_end = int(
    label_stats["invalid_target_end"] or 0
)

print("===== COUNTY_OUTBREAK_LABELS_3YR V1 VALIDATION =====")
print("Output rows:", output_rows)
print("Distinct county-year pairs:", distinct_label_pairs)
print("Negative target counts:", negative_target_counts)
print("TRUE label with zero count:", true_with_zero_count)
print("FALSE label with positive count:", false_with_positive_count)
print("Invalid target start rows:", invalid_target_start)
print("Invalid target end rows:", invalid_target_end)

if output_rows != spine_rows:
    raise ValueError(
        "Label output row count does not reconcile "
        "to county_time_spine."
    )

if distinct_label_pairs != output_rows:
    raise ValueError(
        "Labels are not unique by "
        "county_geoid + feature_cutoff_year."
    )

if negative_target_counts > 0:
    raise ValueError(
        "Negative target outbreak counts detected."
    )

if true_with_zero_count > 0:
    raise ValueError(
        "TRUE target label exists with zero target count."
    )

if false_with_positive_count > 0:
    raise ValueError(
        "FALSE target label exists with positive target count."
    )

if invalid_target_start > 0:
    raise ValueError(
        "A target window starts on/before its feature cutoff."
    )

if invalid_target_end > 0:
    raise ValueError(
        "A target window end is not after its start."
    )


# ============================================================
# 14. QA: TARGET DISTRIBUTION BY CUTOFF YEAR
# ============================================================

print("===== 3-YEAR TARGET DISTRIBUTION BY CUTOFF YEAR =====")

final_df.groupBy(
    "feature_cutoff_year"
).agg(
    F.count("*").alias("counties"),

    F.sum(
        F.when(
            F.col("target_outbreak_next_3yr"),
            F.lit(1),
        ).otherwise(F.lit(0))
    ).alias("positive_counties"),

    F.sum(
        "target_outbreak_count_next_3yr"
    ).alias("target_outbreaks"),

    F.round(
        F.avg(
            F.when(
                F.col("target_outbreak_next_3yr"),
                F.lit(1.0),
            ).otherwise(F.lit(0.0))
        ) * F.lit(100.0),
        2,
    ).alias("positive_rate_pct"),
).orderBy(
    "feature_cutoff_year"
).show(
    100,
    truncate=False,
)


# ============================================================
# 15. WRITE CURATED V1
# ============================================================

print("===== WRITING COUNTY_OUTBREAK_LABELS_3YR V1 =====")

(
    final_df
    .write
    .mode("overwrite")
    .parquet(OUTPUT_PATH)
)

print(
    "Successfully wrote county_outbreak_labels_3yr v1 to:"
)
print(OUTPUT_PATH)

job.commit()