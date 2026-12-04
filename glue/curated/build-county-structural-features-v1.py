import sys

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql import types as T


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

POP_DATABASE = "public_health_processed"
POP_TABLE = "county_population_annual"

SVI_DATABASE = "public_health_processed"
SVI_TABLE = "county_svi_vintage"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "curated/public_health/"
    "county_structural_features_v1/"
)


# ============================================================
# 3. HELPERS
# ============================================================

def resolve_column(df, expected_name):
    mapping = {
        c.strip().lower(): c
        for c in df.columns
    }

    actual = mapping.get(
        expected_name.strip().lower()
    )

    if actual is None:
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
# 4. READ INPUTS
# ============================================================

spine_raw = read_catalog(
    SPINE_DATABASE,
    SPINE_TABLE,
)

population_raw = read_catalog(
    POP_DATABASE,
    POP_TABLE,
)

svi_raw = read_catalog(
    SVI_DATABASE,
    SVI_TABLE,
)


# ============================================================
# 5. STANDARDIZE SPINE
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


# ============================================================
# 6. STANDARDIZE POPULATION
# ============================================================

pop_geoid_col = resolve_column(
    population_raw,
    "county_geoid",
)

pop_year_col = resolve_column(
    population_raw,
    "population_year",
)

population_col = resolve_column(
    population_raw,
    "population",
)

pop_source_vintage_col = resolve_column(
    population_raw,
    "population_source_vintage",
)


population_df = (
    population_raw
    .select(
        F.col(pop_geoid_col)
        .cast("string")
        .alias("county_geoid"),

        F.col(pop_year_col)
        .cast("int")
        .alias("population_year"),

        F.col(population_col)
        .cast("long")
        .alias("population"),

        F.col(pop_source_vintage_col)
        .cast("string")
        .alias("population_source_vintage"),
    )
)


# ============================================================
# 7. STANDARDIZE SVI
# ============================================================

svi_geoid_col = resolve_column(
    svi_raw,
    "county_geoid",
)

svi_vintage_col = resolve_column(
    svi_raw,
    "svi_vintage_year",
)

svi_value_col = resolve_column(
    svi_raw,
    "svi_rpl_themes",
)


svi_df = (
    svi_raw
    .select(
        F.col(svi_geoid_col)
        .cast("string")
        .alias("county_geoid"),

        F.col(svi_vintage_col)
        .cast("int")
        .alias("svi_vintage_year"),

        F.col(svi_value_col)
        .cast("double")
        .alias("svi_rpl_themes"),
    )
)


# ============================================================
# 8. INPUT CONTRACT VALIDATION
# ============================================================

spine_stats = (
    spine_df
    .agg(
        F.count("*")
        .alias("rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "feature_cutoff_year",
            )
        ).alias(
            "distinct_pairs"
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
    spine_stats["rows"]
)

spine_distinct_pairs = int(
    spine_stats["distinct_pairs"]
)

spine_null_contract_rows = int(
    spine_stats["null_contract_rows"] or 0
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


population_duplicate_count = (
    population_df
    .groupBy(
        "county_geoid",
        "population_year",
    )
    .count()
    .filter(
        F.col("count") > 1
    )
    .count()
)

if population_duplicate_count > 0:
    raise ValueError(
        "county_population_annual contains duplicate "
        "county_geoid + population_year rows."
    )


svi_duplicate_count = (
    svi_df
    .groupBy(
        "county_geoid",
        "svi_vintage_year",
    )
    .count()
    .filter(
        F.col("count") > 1
    )
    .count()
)

if svi_duplicate_count > 0:
    raise ValueError(
        "county_svi_vintage contains duplicate "
        "county_geoid + svi_vintage_year rows."
    )


# ============================================================
# 9. ASSIGN SVI VINTAGE TO EACH FEATURE CUTOFF
#
# Retrospective v1 mapping:
#
# 2005-2009 -> SVI 2000
# 2010-2013 -> SVI 2010
# 2014-2015 -> SVI 2014
# 2016-2017 -> SVI 2016
# 2018      -> SVI 2018
#
# The SVI vintage is lineage metadata, NOT an ML predictor.
# ============================================================

spine_with_svi_vintage_df = (
    spine_df

    .withColumn(
        "svi_vintage_year",
        F.when(
            F.col("feature_cutoff_year")
            .between(2005, 2009),
            F.lit(2000),
        )
        .when(
            F.col("feature_cutoff_year")
            .between(2010, 2013),
            F.lit(2010),
        )
        .when(
            F.col("feature_cutoff_year")
            .between(2014, 2015),
            F.lit(2014),
        )
        .when(
            F.col("feature_cutoff_year")
            .between(2016, 2017),
            F.lit(2016),
        )
        .when(
            F.col("feature_cutoff_year")
            == F.lit(2018),
            F.lit(2018),
        )
        .otherwise(
            F.lit(None).cast("int")
        ),
    )
)


unmapped_svi_year_count = (
    spine_with_svi_vintage_df
    .filter(
        F.col("svi_vintage_year").isNull()
    )
    .count()
)

if unmapped_svi_year_count > 0:
    raise ValueError(
        "One or more cutoff years do not have an "
        "SVI vintage mapping."
    )


# ============================================================
# 10. LEFT JOIN POPULATION
#
# Exact point-in-time rule:
#
# population_year = feature_cutoff_year
# ============================================================

s = spine_with_svi_vintage_df.alias("s")
p = population_df.alias("p")

with_population_df = (
    s
    .join(
        F.broadcast(p),
        (
            F.col("s.county_geoid")
            == F.col("p.county_geoid")
        )
        & (
            F.col("s.feature_cutoff_year")
            == F.col("p.population_year")
        ),
        how="left",
    )

    .select(
        F.col("s.county_geoid")
        .alias("county_geoid"),

        F.col("s.feature_cutoff_year")
        .alias("feature_cutoff_year"),

        F.col("s.feature_cutoff_date")
        .alias("feature_cutoff_date"),

        F.col("s.reference_period")
        .alias("reference_period"),

        F.col("p.population_year")
        .alias("population_year"),

        F.col("p.population")
        .alias("population"),

        F.col("p.population_source_vintage")
        .alias("population_source_vintage"),

        F.col("s.svi_vintage_year")
        .alias("svi_vintage_year"),
    )
)


# ============================================================
# 11. LEFT JOIN SVI
#
# county_geoid + assigned svi_vintage_year
# ============================================================

w = with_population_df.alias("w")
v = svi_df.alias("v")

joined_df = (
    w
    .join(
        F.broadcast(v),
        (
            F.col("w.county_geoid")
            == F.col("v.county_geoid")
        )
        & (
            F.col("w.svi_vintage_year")
            == F.col("v.svi_vintage_year")
        ),
        how="left",
    )

    .select(
        F.col("w.county_geoid")
        .alias("county_geoid"),

        F.col("w.feature_cutoff_year")
        .alias("feature_cutoff_year"),

        F.col("w.feature_cutoff_date")
        .alias("feature_cutoff_date"),

        F.col("w.reference_period")
        .alias("reference_period"),

        F.col("w.population_year")
        .alias("population_year"),

        F.col("w.population")
        .alias("population"),

        F.col("w.population_source_vintage")
        .alias("population_source_vintage"),

        F.col("w.svi_vintage_year")
        .alias("svi_vintage_year"),

        F.col("v.svi_rpl_themes")
        .alias("svi_rpl_themes"),
    )
)


# ============================================================
# 12. DERIVE MISSINGNESS / AUDIT FLAGS
#
# These are QA fields. For Model A v1, do NOT automatically
# use these missingness flags as predictors.
# ============================================================

final_df = (
    joined_df

    .withColumn(
        "population_missing",
        F.col("population").isNull(),
    )

    .withColumn(
        "svi_missing",
        F.col("svi_rpl_themes").isNull(),
    )

    .withColumn(
        "model_a_feature_complete",
        F.col("population").isNotNull()
        & F.col("svi_rpl_themes").isNotNull(),
    )

    .withColumn(
        "_processed_at",
        F.current_timestamp(),
    )
)


# ============================================================
# 13. FINAL CONTRACT VALIDATION
# ============================================================

stats = (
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
                F.col("population_missing"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "population_missing_rows"
        ),

        F.sum(
            F.when(
                F.col("svi_missing"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "svi_missing_rows"
        ),

        F.sum(
            F.when(
                F.col("model_a_feature_complete"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "complete_rows"
        ),

        F.sum(
            F.when(
                F.col("population").isNotNull()
                & (
                    F.col("population_year")
                    != F.col("feature_cutoff_year")
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "population_year_mismatch"
        ),

        F.sum(
            F.when(
                F.col("population").isNotNull()
                & (
                    F.col("population") <= 0
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_population_values"
        ),

        F.sum(
            F.when(
                F.col("svi_rpl_themes").isNotNull()
                & (
                    (
                        F.col("svi_rpl_themes")
                        < F.lit(0.0)
                    )
                    | (
                        F.col("svi_rpl_themes")
                        > F.lit(1.0)
                    )
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_svi_values"
        ),
    )
    .first()
)


output_rows = int(
    stats["output_rows"]
)

distinct_pairs = int(
    stats[
        "distinct_county_year_pairs"
    ]
)

population_missing_rows = int(
    stats[
        "population_missing_rows"
    ] or 0
)

svi_missing_rows = int(
    stats[
        "svi_missing_rows"
    ] or 0
)

complete_rows = int(
    stats[
        "complete_rows"
    ] or 0
)

population_year_mismatch = int(
    stats[
        "population_year_mismatch"
    ] or 0
)

invalid_population_values = int(
    stats[
        "invalid_population_values"
    ] or 0
)

invalid_svi_values = int(
    stats[
        "invalid_svi_values"
    ] or 0
)


print(
    "===== COUNTY_STRUCTURAL_FEATURES_V1 VALIDATION ====="
)
print("Spine rows:", spine_rows)
print("Output rows:", output_rows)
print(
    "Distinct county-year pairs:",
    distinct_pairs,
)
print(
    "Population missing rows:",
    population_missing_rows,
)
print(
    "SVI missing rows:",
    svi_missing_rows,
)
print(
    "Complete Model A rows:",
    complete_rows,
)
print(
    "Population year mismatches:",
    population_year_mismatch,
)
print(
    "Invalid population values:",
    invalid_population_values,
)
print(
    "Invalid SVI values:",
    invalid_svi_values,
)


if output_rows != spine_rows:
    raise ValueError(
        "Structural feature output row count does not "
        "reconcile to county_time_spine."
    )

if distinct_pairs != output_rows:
    raise ValueError(
        "county_structural_features_v1 is not unique by "
        "county_geoid + feature_cutoff_year."
    )

if population_year_mismatch > 0:
    raise ValueError(
        "Population was joined from a year other than "
        "feature_cutoff_year."
    )

if invalid_population_values > 0:
    raise ValueError(
        "Non-positive population values detected."
    )

if invalid_svi_values > 0:
    raise ValueError(
        "SVI value outside [0, 1] detected."
    )


# ============================================================
# 14. QA COVERAGE BY CUTOFF YEAR
# ============================================================

print(
    "===== MODEL A FEATURE COVERAGE BY CUTOFF YEAR ====="
)

coverage_by_year_df = (
    final_df
    .groupBy(
        "feature_cutoff_year",
        "svi_vintage_year",
    )
    .agg(
        F.count("*")
        .alias("counties"),

        F.sum(
            F.when(
                F.col("population").isNotNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "population_matched"
        ),

        F.sum(
            F.when(
                F.col("population").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "population_missing"
        ),

        F.sum(
            F.when(
                F.col("svi_rpl_themes").isNotNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "svi_matched"
        ),

        F.sum(
            F.when(
                F.col("svi_rpl_themes").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "svi_missing"
        ),

        F.sum(
            F.when(
                F.col("model_a_feature_complete"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "complete_rows"
        ),
    )

    .withColumn(
        "complete_rate_pct",
        F.round(
            (
                F.col("complete_rows")
                / F.col("counties")
            ) * F.lit(100.0),
            2,
        ),
    )

    .orderBy(
        "feature_cutoff_year"
    )
)

coverage_by_year_df.show(
    100,
    truncate=False,
)


# ============================================================
# 15. QA: SHOW UNMATCHED / MISSING ROWS
# ============================================================

print(
    "===== SAMPLE ROWS WITH MISSING MODEL A FEATURES ====="
)

final_df.filter(
    F.col("population_missing")
    | F.col("svi_missing")
).select(
    "county_geoid",
    "feature_cutoff_year",
    "reference_period",
    "population",
    "population_missing",
    "svi_vintage_year",
    "svi_rpl_themes",
    "svi_missing",
).orderBy(
    "feature_cutoff_year",
    "county_geoid",
).show(
    200,
    truncate=False,
)


# ============================================================
# 16. FINAL V1 SCHEMA
#
# Predictors for Random Forest Model A v1:
#   population
#   svi_rpl_themes
#
# NOT predictors:
#   county_geoid
#   feature_cutoff_year
#   feature_cutoff_date
#   reference_period
#   population_year
#   population_source_vintage
#   svi_vintage_year
#   missingness/audit flags
# ============================================================

final_df = final_df.select(
    "county_geoid",
    "feature_cutoff_year",
    "feature_cutoff_date",
    "reference_period",
    "population_year",
    "population",
    "population_source_vintage",
    "svi_vintage_year",
    "svi_rpl_themes",
    "population_missing",
    "svi_missing",
    "model_a_feature_complete",
    "_processed_at",
)


# ============================================================
# 17. WRITE CURATED TABLE
#
# Small dataset (~43,979 rows); keep unpartitioned.
# ============================================================

print(
    "===== WRITING COUNTY_STRUCTURAL_FEATURES_V1 ====="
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
    "Successfully wrote:"
)
print(
    OUTPUT_PATH
)

job.commit()