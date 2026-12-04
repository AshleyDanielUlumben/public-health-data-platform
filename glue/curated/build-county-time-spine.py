import sys
from datetime import date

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

job = Job(glueContext)
job.init(args["JOB_NAME"], args)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SOURCE_DATABASE = "public_health_reference"
SOURCE_TABLE = "dim_county_geography"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "curated/public_health/"
    "county_time_spine/"
)

MIN_CUTOFF_YEAR = 2005
MAX_CUTOFF_YEAR = 2018

ELIGIBLE_GEOGRAPHY_TYPES = [
    "county_or_equivalent",
    "borough",
    "census_area",
    "independent_city",
    "parish",
    "district",
    "municipality",
]

EXCLUDED_STATE_ABBRS = [
    "PR",
    "GU",
    "VI",
    "AS",
    "MP",
]


# ============================================================
# 3. HELPER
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


# ============================================================
# 4. READ HISTORICAL COUNTY DIMENSION
# ============================================================

print("===== READING DIM_COUNTY_GEOGRAPHY =====")

geo_df = (
    glueContext
    .create_dynamic_frame
    .from_catalog(
        database=SOURCE_DATABASE,
        table_name=SOURCE_TABLE,
    )
    .toDF()
)

print("Source columns:")
print(geo_df.columns)

reference_period_col = resolve_column(
    geo_df,
    "reference_period",
)

state_abbr_col = resolve_column(
    geo_df,
    "state_abbr",
)

county_geoid_col = resolve_column(
    geo_df,
    "county_geoid",
)

county_name_col = resolve_column(
    geo_df,
    "county_name_official",
)

geography_type_col = resolve_column(
    geo_df,
    "geography_type",
)


# ============================================================
# 5. FILTER TO V1 MODELING COUNTY UNIVERSE
#
# 50 states + DC county/county-equivalent geographies.
# Excludes territories and statewide pseudo records.
# ============================================================

eligible_geo_df = (
    geo_df

    .filter(
        F.col(geography_type_col)
        .isin(ELIGIBLE_GEOGRAPHY_TYPES)
    )

    .filter(
        ~F.upper(
            F.trim(
                F.col(state_abbr_col)
            )
        ).isin(EXCLUDED_STATE_ABBRS)
    )

    .select(
        F.col(reference_period_col)
        .cast("string")
        .alias("reference_period"),

        F.upper(
            F.trim(
                F.col(state_abbr_col)
            )
        ).alias("state_abbr"),

        F.col(county_geoid_col)
        .cast("string")
        .alias("county_geoid"),

        F.col(county_name_col)
        .cast("string")
        .alias("county_name_official"),

        F.col(geography_type_col)
        .cast("string")
        .alias("geography_type"),
    )
)


# ============================================================
# 6. VALIDATE ELIGIBLE GEOGRAPHY DIMENSION
# ============================================================

eligible_geo_stats = (
    eligible_geo_df
    .agg(
        F.count("*")
        .alias("eligible_rows"),

        F.sum(
            F.when(
                F.col("county_geoid").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias("null_geoids"),

        F.sum(
            F.when(
                F.col("reference_period").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias("null_reference_periods"),
    )
    .first()
)

eligible_rows = int(
    eligible_geo_stats["eligible_rows"]
)

null_geoids = int(
    eligible_geo_stats["null_geoids"] or 0
)

null_reference_periods = int(
    eligible_geo_stats["null_reference_periods"] or 0
)

duplicate_geo_period_count = (
    eligible_geo_df
    .groupBy(
        "reference_period",
        "county_geoid",
    )
    .count()
    .filter(
        F.col("count") > 1
    )
    .count()
)

print("===== ELIGIBLE GEOGRAPHY VALIDATION =====")
print("Eligible historical geography rows:", eligible_rows)
print("NULL county GEOIDs:", null_geoids)
print("NULL reference periods:", null_reference_periods)
print(
    "Duplicate reference_period + county_geoid pairs:",
    duplicate_geo_period_count,
)

if eligible_rows == 0:
    raise ValueError(
        "No eligible county-equivalent geography rows found."
    )

if null_geoids > 0:
    raise ValueError(
        "Eligible geography contains NULL county_geoid."
    )

if null_reference_periods > 0:
    raise ValueError(
        "Eligible geography contains NULL reference_period."
    )

if duplicate_geo_period_count > 0:
    raise ValueError(
        "dim_county_geography is not unique by "
        "reference_period + county_geoid."
    )


# ============================================================
# 7. BUILD CUTOFF-YEAR CONTRACT
#
# 2005-2011 -> 2002_2011
# 2012-2016 -> 2012_2016
# 2017-2018 -> 2017_2021
# ============================================================

cutoff_rows = []

for year in range(
    MIN_CUTOFF_YEAR,
    MAX_CUTOFF_YEAR + 1,
):

    if 2005 <= year <= 2011:
        reference_period = "2002_2011"

    elif 2012 <= year <= 2016:
        reference_period = "2012_2016"

    elif 2017 <= year <= 2018:
        reference_period = "2017_2021"

    else:
        raise ValueError(
            f"No reference-period mapping defined "
            f"for cutoff year {year}."
        )

    cutoff_rows.append(
        (
            year,
            date(year, 12, 31),
            reference_period,
        )
    )


cutoff_schema = T.StructType([
    T.StructField(
        "feature_cutoff_year",
        T.IntegerType(),
        False,
    ),
    T.StructField(
        "feature_cutoff_date",
        T.DateType(),
        False,
    ),
    T.StructField(
        "reference_period",
        T.StringType(),
        False,
    ),
])


cutoff_df = spark.createDataFrame(
    cutoff_rows,
    schema=cutoff_schema,
)


print("===== CUTOFF-YEAR CONTRACT =====")

cutoff_df.orderBy(
    "feature_cutoff_year"
).show(
    100,
    truncate=False,
)


# ============================================================
# 8. VALIDATE CUTOFF-YEAR CONTRACT
# ============================================================

cutoff_stats = (
    cutoff_df
    .agg(
        F.count("*")
        .alias("cutoff_rows"),

        F.countDistinct(
            "feature_cutoff_year"
        ).alias("distinct_cutoff_years"),

        F.min(
            "feature_cutoff_year"
        ).alias("min_cutoff_year"),

        F.max(
            "feature_cutoff_year"
        ).alias("max_cutoff_year"),
    )
    .first()
)

expected_cutoff_count = (
    MAX_CUTOFF_YEAR
    - MIN_CUTOFF_YEAR
    + 1
)

if (
    int(cutoff_stats["cutoff_rows"])
    != expected_cutoff_count
):
    raise ValueError(
        "Unexpected number of cutoff-year rows."
    )

if (
    int(cutoff_stats["distinct_cutoff_years"])
    != expected_cutoff_count
):
    raise ValueError(
        "Cutoff years are not unique."
    )

if (
    int(cutoff_stats["min_cutoff_year"])
    != MIN_CUTOFF_YEAR
    or int(cutoff_stats["max_cutoff_year"])
    != MAX_CUTOFF_YEAR
):
    raise ValueError(
        "Cutoff-year range does not match v1 contract."
    )


# ============================================================
# 9. BUILD COUNTY x CUTOFF-YEAR SPINE
#
# Joining on reference_period assigns each cutoff year the
# county universe valid for that historical geography period.
# ============================================================

spine_with_metadata_df = (
    cutoff_df
    .join(
        eligible_geo_df,
        on="reference_period",
        how="inner",
    )
)


# ============================================================
# 10. RECONCILE EACH CUTOFF YEAR TO ITS COUNTY UNIVERSE
# ============================================================

expected_period_counts_df = (
    eligible_geo_df
    .groupBy(
        "reference_period"
    )
    .agg(
        F.count("*")
        .alias("expected_counties")
    )
)

actual_year_counts_df = (
    spine_with_metadata_df
    .groupBy(
        "feature_cutoff_year",
        "reference_period",
    )
    .agg(
        F.count("*")
        .alias("actual_counties"),

        F.countDistinct(
            "county_geoid"
        ).alias("distinct_counties"),
    )
)

reconciliation_df = (
    actual_year_counts_df
    .join(
        expected_period_counts_df,
        on="reference_period",
        how="left",
    )
    .withColumn(
        "row_count_match",
        F.col("actual_counties")
        == F.col("expected_counties"),
    )
    .withColumn(
        "unique_count_match",
        F.col("actual_counties")
        == F.col("distinct_counties"),
    )
)


print("===== COUNTY-TIME RECONCILIATION BY YEAR =====")

reconciliation_df.select(
    "feature_cutoff_year",
    "reference_period",
    "actual_counties",
    "distinct_counties",
    "expected_counties",
    "row_count_match",
    "unique_count_match",
).orderBy(
    "feature_cutoff_year"
).show(
    100,
    truncate=False,
)


failed_reconciliation_count = (
    reconciliation_df
    .filter(
        ~F.col("row_count_match")
        | ~F.col("unique_count_match")
    )
    .count()
)

if failed_reconciliation_count > 0:
    raise ValueError(
        "One or more cutoff years do not reconcile "
        "to the eligible county universe for their "
        "historical reference period."
    )


# ============================================================
# 11. FINAL COUNTY_TIME_SPINE V1 SCHEMA
# ============================================================

final_df = (
    spine_with_metadata_df
    .select(
        F.col("county_geoid"),

        F.col("feature_cutoff_year"),

        F.col("feature_cutoff_date"),

        F.col("reference_period"),

        F.current_timestamp()
        .alias("_processed_at"),
    )
)


# ============================================================
# 12. FINAL GRAIN / CONTRACT VALIDATION
# ============================================================

final_stats = (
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

        F.countDistinct(
            "feature_cutoff_year"
        ).alias(
            "distinct_cutoff_years"
        ),

        F.sum(
            F.when(
                F.col("county_geoid").isNull()
                | F.col(
                    "feature_cutoff_year"
                ).isNull()
                | F.col(
                    "feature_cutoff_date"
                ).isNull()
                | F.col(
                    "reference_period"
                ).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "rows_with_null_keys"
        ),
    )
    .first()
)

output_rows = int(
    final_stats["output_rows"]
)

distinct_county_year_pairs = int(
    final_stats[
        "distinct_county_year_pairs"
    ]
)

distinct_cutoff_years = int(
    final_stats[
        "distinct_cutoff_years"
    ]
)

rows_with_null_keys = int(
    final_stats[
        "rows_with_null_keys"
    ] or 0
)


print("===== COUNTY_TIME_SPINE V1 VALIDATION =====")
print("Output rows:", output_rows)
print(
    "Distinct county-year pairs:",
    distinct_county_year_pairs,
)
print(
    "Distinct cutoff years:",
    distinct_cutoff_years,
)
print(
    "Rows with NULL contract fields:",
    rows_with_null_keys,
)


if output_rows != distinct_county_year_pairs:
    raise ValueError(
        "county_time_spine is not unique by "
        "county_geoid + feature_cutoff_year."
    )

if (
    distinct_cutoff_years
    != expected_cutoff_count
):
    raise ValueError(
        "county_time_spine does not contain all "
        "v1 cutoff years."
    )

if rows_with_null_keys > 0:
    raise ValueError(
        "county_time_spine contains NULL contract fields."
    )


# ============================================================
# 13. QA SUMMARIES
# ============================================================

print("===== SAMPLE COUNTY_TIME_SPINE ROWS =====")

final_df.orderBy(
    "feature_cutoff_year",
    "county_geoid",
).show(
    50,
    truncate=False,
)


print("===== SPINE ROWS BY REFERENCE PERIOD =====")

final_df.groupBy(
    "reference_period"
).agg(
    F.count("*")
    .alias("rows"),

    F.countDistinct(
        "county_geoid"
    ).alias(
        "distinct_geoids"
    ),

    F.countDistinct(
        "feature_cutoff_year"
    ).alias(
        "cutoff_years"
    ),
).orderBy(
    "reference_period"
).show(
    100,
    truncate=False,
)


# ============================================================
# 14. WRITE CURATED V1
#
# Small dataset (~tens of thousands of rows), so keep it
# unpartitioned to avoid tiny files / metadata overhead.
# ============================================================

print("===== WRITING COUNTY_TIME_SPINE V1 =====")

(
    final_df
    .write
    .mode("overwrite")
    .parquet(
        OUTPUT_PATH
    )
)

print(
    "Successfully wrote county_time_spine v1 to:"
)
print(
    OUTPUT_PATH
)

job.commit()
