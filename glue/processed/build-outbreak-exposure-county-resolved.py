import sys

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F


# ============================================================
# 1. JOB SETUP
# ============================================================

args = getResolvedOptions(
    sys.argv,
    ["JOB_NAME"],
)

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args["JOB_NAME"], args)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BRIDGE_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_bridge/"
)

SINGLE_STATE_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_geocoded/"
)

MULTISTATE_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_multistate_geocoded/"
)

NORS_DATABASE = "public_health_staged"
NORS_TABLE = "nors_main_outbreaks"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_resolved/"
)


# ============================================================
# 3. READ INPUTS
# ============================================================

print("===== READING ORIGINAL OUTBREAK-COUNTY BRIDGE =====")

bridge_df = (
    spark.read
    .parquet(BRIDGE_PATH)
)

bridge_count = bridge_df.count()

bridge_source_record_count = (
    bridge_df
    .agg(
        F.sum(
            F.col("source_county_record_count")
        ).alias("source_record_count")
    )
    .first()["source_record_count"]
)

print("Bridge rows:", bridge_count)
print(
    "Original source county records represented:",
    bridge_source_record_count,
)


print("===== READING SINGLE-STATE GEOCODED OUTPUT =====")

single_df = (
    spark.read
    .parquet(SINGLE_STATE_PATH)
)

single_count = single_df.count()
print("Single-state geocoded rows:", single_count)


print("===== READING MULTISTATE GEOCODED OUTPUT =====")

multistate_df = (
    spark.read
    .parquet(MULTISTATE_PATH)
)

multistate_count = multistate_df.count()
print("Multistate geocoded rows:", multistate_count)


print("===== READING NORSMAIN =====")

nors_df = (
    glueContext
    .create_dynamic_frame
    .from_catalog(
        database=NORS_DATABASE,
        table_name=NORS_TABLE,
    )
    .toDF()
)

nors_year = (
    nors_df
    .select(
        F.col("cdcid"),
        F.col("yearfirstill")
        .cast("int")
        .alias("yearfirstill"),
    )
)


# ============================================================
# 4. VALIDATE BRIDGE STATUS COVERAGE
#
# The final resolved table must account for every bridge row.
# ============================================================

expected_bridge_statuses = [
    "single_state_resolved",
    "multistate_candidate",
    "unknown_county",
]

unexpected_status_rows = (
    bridge_df
    .filter(
        ~F.col("resolution_status")
        .isin(expected_bridge_statuses)
    )
)

unexpected_status_count = (
    unexpected_status_rows.count()
)

print(
    "Bridge rows with unexpected resolution_status:",
    unexpected_status_count,
)

if unexpected_status_count > 0:
    unexpected_status_rows.groupBy(
        "resolution_status"
    ).count().show(
        100,
        truncate=False,
    )

    raise ValueError(
        "The bridge contains resolution_status values "
        "that are not handled by this canonical-table job."
    )


# ============================================================
# 5. VALIDATE BRANCH COUNTS AGAINST BRIDGE
# ============================================================

bridge_single_count = (
    bridge_df
    .filter(
        F.col("resolution_status")
        == "single_state_resolved"
    )
    .count()
)

bridge_multistate_count = (
    bridge_df
    .filter(
        F.col("resolution_status")
        == "multistate_candidate"
    )
    .count()
)

bridge_unknown_count = (
    bridge_df
    .filter(
        F.col("resolution_status")
        == "unknown_county"
    )
    .count()
)

print(
    "Bridge single_state_resolved rows:",
    bridge_single_count,
)
print(
    "Bridge multistate_candidate rows:",
    bridge_multistate_count,
)
print(
    "Bridge unknown_county rows:",
    bridge_unknown_count,
)

if single_count != bridge_single_count:
    raise ValueError(
        "Single-state geocoded row count does not match "
        "single_state_resolved rows in the bridge."
    )

if multistate_count != bridge_multistate_count:
    raise ValueError(
        "Multistate geocoded row count does not match "
        "multistate_candidate rows in the bridge."
    )


# ============================================================
# 6. STANDARDIZE SINGLE-STATE BRANCH
# ============================================================

single_standardized = (
    single_df
    .select(
        F.col("cdcid"),
        F.col("yearfirstill"),
        F.col("location_role"),

        F.col("source_state"),
        F.col("source_county"),

        F.lit(None)
        .cast("string")
        .alias("county_source_value"),

        # A single-state resolved row has one exposure state.
        F.array(
            F.col("source_state")
        ).alias("candidate_states"),

        F.array(
            F.col("state_abbr")
        ).alias("candidate_state_abbrs"),

        F.lit(1)
        .cast("int")
        .alias("exposure_state_count"),

        F.col("reference_source"),
        F.col("reference_period"),

        F.col("state_abbr"),
        F.col("state_fips"),
        F.col("county_fips"),
        F.col("county_geoid"),
        F.col("county_name_official"),
        F.col("geography_type"),

        F.col("county_match_name"),
        F.col("county_compact_name"),

        F.when(
            F.col("county_geoid").isNotNull(),
            F.array(
                F.col("state_abbr")
            ),
        )
        .otherwise(
            F.lit(None).cast("array<string>")
        )
        .alias("matched_candidate_states"),

        F.when(
            F.col("county_geoid").isNotNull(),
            F.array(
                F.col("county_geoid")
            ),
        )
        .otherwise(
            F.lit(None).cast("array<string>")
        )
        .alias("candidate_geoids"),

        F.when(
            F.col("county_geoid").isNotNull(),
            F.lit(1),
        )
        .otherwise(
            F.lit(0),
        )
        .cast("int")
        .alias("candidate_match_count"),

        F.col("geography_match_status"),
        F.col("geography_match_method"),
        F.col("geography_resolution_note"),

        F.col("source_resolution_status"),
        F.col("source_county_record_count"),

        F.lit("single_state")
        .alias("resolution_branch"),
    )
)


# ============================================================
# 7. STANDARDIZE MULTISTATE BRANCH
# ============================================================

multistate_standardized = (
    multistate_df
    .select(
        F.col("cdcid"),
        F.col("yearfirstill"),
        F.col("location_role"),

        F.col("source_state"),
        F.col("source_county"),

        F.lit(None)
        .cast("string")
        .alias("county_source_value"),

        F.col("candidate_states"),
        F.col("candidate_state_abbrs"),
        F.col("exposure_state_count"),

        F.col("reference_source"),
        F.col("reference_period"),

        F.col("state_abbr"),
        F.col("state_fips"),
        F.col("county_fips"),
        F.col("county_geoid"),
        F.col("county_name_official"),
        F.col("geography_type"),

        F.col("county_match_name"),
        F.col("county_compact_name"),

        F.col("matched_candidate_states"),
        F.col("candidate_geoids"),
        F.col("candidate_match_count"),

        F.col("geography_match_status"),
        F.col("geography_match_method"),
        F.col("geography_resolution_note"),

        F.col("source_resolution_status"),
        F.col("source_county_record_count"),

        F.lit("multistate")
        .alias("resolution_branch"),
    )
)


# ============================================================
# 8. BUILD UNKNOWN-COUNTY BRANCH
#
# These rows are intentionally retained for lineage and
# outbreak-level completeness, but they are not eligible for
# county-level ML feature aggregation because no county GEOID
# can be assigned defensibly.
# ============================================================

unknown_bridge = (
    bridge_df
    .filter(
        F.col("resolution_status")
        == "unknown_county"
    )
)

unknown_with_year = (
    unknown_bridge
    .join(
        nors_year,
        on="cdcid",
        how="left",
    )
)

unknown_missing_year_count = (
    unknown_with_year
    .filter(
        F.col("yearfirstill").isNull()
    )
    .count()
)

print(
    "Unknown-county rows missing yearfirstill:",
    unknown_missing_year_count,
)

if unknown_missing_year_count > 0:
    raise ValueError(
        "One or more unknown-county bridge rows "
        "do not have yearfirstill."
    )


unknown_standardized = (
    unknown_with_year
    .select(
        F.col("cdcid"),
        F.col("yearfirstill"),
        F.col("location_role"),

        F.col("state")
        .alias("source_state"),

        F.col("county")
        .alias("source_county"),

        F.col("county_source_value"),

        F.col("candidate_states"),

        F.lit(None)
        .cast("array<string>")
        .alias("candidate_state_abbrs"),

        F.col("exposure_state_count"),

        F.lit(None)
        .cast("string")
        .alias("reference_source"),

        F.lit(None)
        .cast("string")
        .alias("reference_period"),

        F.lit(None)
        .cast("string")
        .alias("state_abbr"),

        F.lit(None)
        .cast("string")
        .alias("state_fips"),

        F.lit(None)
        .cast("string")
        .alias("county_fips"),

        F.lit(None)
        .cast("string")
        .alias("county_geoid"),

        F.lit(None)
        .cast("string")
        .alias("county_name_official"),

        F.lit(None)
        .cast("string")
        .alias("geography_type"),

        F.lit(None)
        .cast("string")
        .alias("county_match_name"),

        F.lit(None)
        .cast("string")
        .alias("county_compact_name"),

        F.lit(None)
        .cast("array<string>")
        .alias("matched_candidate_states"),

        F.lit(None)
        .cast("array<string>")
        .alias("candidate_geoids"),

        F.lit(0)
        .cast("int")
        .alias("candidate_match_count"),

        F.lit("unknown_county")
        .alias("geography_match_status"),

        F.lit(None)
        .cast("string")
        .alias("geography_match_method"),

        F.lit(
            "Source exposure-county record could not be assigned "
            "to a named county/county-equivalent; retained for "
            "lineage and completeness but excluded from county-level modeling."
        )
        .alias("geography_resolution_note"),

        F.col("resolution_status")
        .alias("source_resolution_status"),

        F.col("source_county_record_count"),

        F.lit("unknown_county")
        .alias("resolution_branch"),
    )
)


# ============================================================
# 9. UNION ALL THREE BRANCHES
# ============================================================

resolved = (
    single_standardized
    .unionByName(
        multistate_standardized
    )
    .unionByName(
        unknown_standardized
    )
)


# ============================================================
# 10. ADD CANONICAL ASSOCIATION ID
#
# This ID is created consistently across all branches rather
# than reusing branch-specific temporary IDs.
# ============================================================

resolved = (
    resolved
    .withColumn(
        "resolved_association_id",
        F.sha2(
            F.concat_ws(
                "||",
                F.col("cdcid").cast("string"),
                F.coalesce(
                    F.col("location_role"),
                    F.lit(""),
                ),
                F.coalesce(
                    F.col("source_resolution_status"),
                    F.lit(""),
                ),
                F.coalesce(
                    F.col("source_state"),
                    F.lit(""),
                ),
                F.coalesce(
                    F.col("source_county"),
                    F.lit(""),
                ),
                F.coalesce(
                    F.col("county_source_value"),
                    F.lit(""),
                ),
            ),
            256,
        ),
    )
)


# ============================================================
# 11. ADD COUNTY-MODEL ELIGIBILITY
#
# Only rows with a defensible county GEOID are eligible for
# county-level feature engineering / ML aggregation.
# ============================================================

resolved = (
    resolved
    .withColumn(
        "county_model_eligible",
        (
            F.col("geography_match_status")
            == F.lit("matched")
        )
        & F.col("county_geoid").isNotNull(),
    )
    .withColumn(
        "county_model_exclusion_reason",
        F.when(
            F.col("county_model_eligible"),
            F.lit(None).cast("string"),
        )
        .otherwise(
            F.col("geography_match_status")
        ),
    )
    .withColumn(
        "_resolved_at",
        F.current_timestamp(),
    )
)


# ============================================================
# 12. FINAL COLUMN ORDER
# ============================================================

final_df = (
    resolved
    .select(
        "resolved_association_id",
        "cdcid",
        "yearfirstill",
        "location_role",

        "resolution_branch",
        "source_resolution_status",

        "source_state",
        "source_county",
        "county_source_value",

        "candidate_states",
        "candidate_state_abbrs",
        "exposure_state_count",
        "matched_candidate_states",
        "candidate_geoids",
        "candidate_match_count",

        "reference_source",
        "reference_period",

        "state_abbr",
        "state_fips",
        "county_fips",
        "county_geoid",
        "county_name_official",
        "geography_type",

        "county_match_name",
        "county_compact_name",

        "geography_match_status",
        "geography_match_method",
        "geography_resolution_note",

        "county_model_eligible",
        "county_model_exclusion_reason",

        "source_county_record_count",
        "_resolved_at",
    )
)


# ============================================================
# 13. VALIDATE FINAL ROW COUNT
# ============================================================

final_count = final_df.count()

expected_final_count = (
    single_count
    + multistate_count
    + bridge_unknown_count
)

print("Expected final rows:", expected_final_count)
print("Actual final rows:", final_count)
print("Original bridge rows:", bridge_count)

if final_count != expected_final_count:
    raise ValueError(
        "Final resolved row count does not equal the sum "
        "of the three geography branches."
    )

if final_count != bridge_count:
    raise ValueError(
        "Final resolved table does not reconcile to the "
        "original outbreak_exposure_county_bridge row count."
    )


# ============================================================
# 14. VALIDATE SOURCE RECORD MULTIPLICITY
# ============================================================

final_source_record_count = (
    final_df
    .agg(
        F.sum(
            F.col("source_county_record_count")
        ).alias("source_record_count")
    )
    .first()["source_record_count"]
)

print(
    "Bridge source records represented:",
    bridge_source_record_count,
)

print(
    "Final source records represented:",
    final_source_record_count,
)

if (
    final_source_record_count
    != bridge_source_record_count
):
    raise ValueError(
        "Final table does not preserve source_county_record_count "
        "reconciliation with the original bridge."
    )


# ============================================================
# 15. VALIDATE CANONICAL ASSOCIATION ID UNIQUENESS
# ============================================================

duplicate_association_ids = (
    final_df
    .groupBy(
        "resolved_association_id"
    )
    .count()
    .filter(
        F.col("count") > 1
    )
    .count()
)

print(
    "Duplicate resolved_association_id values:",
    duplicate_association_ids,
)

if duplicate_association_ids > 0:
    raise ValueError(
        "resolved_association_id is not unique."
    )


# ============================================================
# 16. VALIDATE MATCHED ROWS
# ============================================================

invalid_matched_rows = (
    final_df
    .filter(
        F.col("geography_match_status")
        == "matched"
    )
    .filter(
        F.col("county_geoid").isNull()
        | F.col("state_fips").isNull()
        | F.col("county_fips").isNull()
        | (F.length("county_geoid") != 5)
        | (
            F.col("county_geoid")
            != F.concat(
                F.col("state_fips"),
                F.col("county_fips"),
            )
        )
    )
    .count()
)

print(
    "Invalid matched geography rows:",
    invalid_matched_rows,
)

if invalid_matched_rows > 0:
    raise ValueError(
        "One or more matched rows contain invalid county GEOIDs."
    )


# ============================================================
# 17. VALIDATE MODEL ELIGIBILITY
# ============================================================

invalid_model_eligibility = (
    final_df
    .filter(
        (
            F.col("county_model_eligible")
            & (
                (
                    F.col("geography_match_status")
                    != "matched"
                )
                | F.col("county_geoid").isNull()
            )
        )
        |
        (
            (~F.col("county_model_eligible"))
            & (
                F.col("geography_match_status")
                == "matched"
            )
            & F.col("county_geoid").isNotNull()
        )
    )
    .count()
)

print(
    "Rows with inconsistent county_model_eligible flag:",
    invalid_model_eligibility,
)

if invalid_model_eligibility > 0:
    raise ValueError(
        "county_model_eligible is inconsistent with geography resolution."
    )


# ============================================================
# 18. FINAL SUMMARIES
# ============================================================

print("===== FINAL GEOGRAPHY STATUS SUMMARY =====")

final_df.groupBy(
    "geography_match_status"
).agg(
    F.count("*")
    .alias("county_associations"),

    F.countDistinct("cdcid")
    .alias("outbreaks"),

    F.countDistinct("county_geoid")
    .alias("unique_geoids"),
).orderBy(
    "geography_match_status"
).show(
    100,
    truncate=False,
)


print("===== RESOLUTION BRANCH SUMMARY =====")

final_df.groupBy(
    "resolution_branch",
    "geography_match_status",
).agg(
    F.count("*")
    .alias("county_associations"),

    F.sum("source_county_record_count")
    .alias("source_records_represented"),
).orderBy(
    "resolution_branch",
    "geography_match_status",
).show(
    100,
    truncate=False,
)


print("===== COUNTY MODEL ELIGIBILITY =====")

final_df.groupBy(
    "county_model_eligible",
    "county_model_exclusion_reason",
).count().orderBy(
    F.desc("county_model_eligible"),
    "county_model_exclusion_reason",
).show(
    100,
    truncate=False,
)


# ============================================================
# 19. WRITE CANONICAL RESOLVED TABLE
# ============================================================

(
    final_df
    .write
    .mode("overwrite")
    .partitionBy(
        "geography_match_status"
    )
    .parquet(
        OUTPUT_PATH
    )
)

print(
    "Successfully wrote canonical resolved geography table to:"
)
print(OUTPUT_PATH)

job.commit()
