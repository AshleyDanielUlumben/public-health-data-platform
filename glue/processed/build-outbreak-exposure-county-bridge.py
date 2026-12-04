import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from awsglue.context import GlueContext
from awsglue.job import Job

# ============================================================
# JOB SETUP
# ============================================================

args = getResolvedOptions(
    sys.argv,
    ["JOB_NAME"]
)

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args["JOB_NAME"], args)


# ============================================================
# CONFIGURATION
# ============================================================

DATABASE = "public_health_staged"

STATE_TABLE = "nors_states_information"
COUNTY_TABLE = "nors_county_information"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_bridge/"
)


# ============================================================
# READ CATALOG TABLES
# ============================================================

states_df = (
    glueContext
    .create_dynamic_frame
    .from_catalog(
        database=DATABASE,
        table_name=STATE_TABLE
    )
    .toDF()
)

counties_df = (
    glueContext
    .create_dynamic_frame
    .from_catalog(
        database=DATABASE,
        table_name=COUNTY_TABLE
    )
    .toDF()
)


print("===== INPUT COUNTS =====")

print(
    "State rows:",
    states_df.count()
)

print(
    "County rows:",
    counties_df.count()
)


# ============================================================
# STEP 1
# BUILD EXPOSURE STATE SUMMARY
#
# Grain after this step:
# ONE ROW PER CDCID
#
# Example:
#
# CDCID   candidate_states    exposure_state_count
# 1001    [TN]                1
# 1002    [AL, GA]            2
# ============================================================

exposure_states = (
    states_df

    # We only want exposure geography.
    .filter(
        F.col("exposurestateflag") == 1
    )

    # Normalize whitespace.
    .withColumn(
        "state_clean",
        F.trim(F.col("state"))
    )

    # Remove unusable state values.
    .filter(
        F.col("state_clean").isNotNull()
        & (F.col("state_clean") != "")
    )
)


state_summary = (
    exposure_states

    .groupBy("cdcid")

    .agg(

        # Keep every legitimate exposure state.
        F.sort_array(
            F.collect_set("state_clean")
        ).alias("candidate_states"),

        # Number of distinct exposure states.
        F.countDistinct(
            "state_clean"
        ).alias("exposure_state_count")

    )
)


print("===== STATE SUMMARY =====")

state_summary.groupBy(
    "exposure_state_count"
).count().orderBy(
    "exposure_state_count"
).show(
    100,
    truncate=False
)


# ============================================================
# STEP 2
# FILTER TO EXPOSURE COUNTY RECORDS
#
# Residence counties are NOT outbreak exposure locations.
#
# Rows whose exposure/residence role is unknown are not
# included in this exposure bridge.
# ============================================================

exposure_counties = (
    counties_df

    .filter(
        F.col("exposurecountyflag") == 1
    )

    .withColumn(
        "county_clean",
        F.trim(F.col("county"))
    )
)


# ============================================================
# STEP 3
# SEPARATE NAMED COUNTIES FROM UNKNOWN COUNTIES
# ============================================================

named_counties = (
    exposure_counties

    .filter(
        F.col("county_clean").isNotNull()
        & (F.col("county_clean") != "")
        & (F.col("county_clean") != "***")
    )
)


unknown_counties = (
    exposure_counties

    .filter(
        F.col("county_clean").isNull()
        | (F.col("county_clean") == "")
        | (F.col("county_clean") == "***")
    )
)


# ============================================================
# STEP 4
# COLLAPSE NAMED COUNTY DUPLICATES
#
# Grain:
# CDCID + COUNTY
#
# We preserve the number of source records so that if a
# duplicate unexpectedly appears later, we don't hide it.
# ============================================================

named_counties_distinct = (
    named_counties

    .groupBy(
        "cdcid",
        "county_clean"
    )

    .agg(
        F.count("*").alias(
            "source_county_record_count"
        )
    )
)


# ============================================================
# STEP 5
# JOIN NAMED COUNTIES TO THE STATE SUMMARY
# ============================================================

named_bridge = (
    named_counties_distinct

    .join(
        state_summary,
        on="cdcid",
        how="left"
    )

    # A county can inherit State ONLY when there is exactly
    # one exposure state for that CDCID.
    .withColumn(
        "state",

        F.when(
            F.col("exposure_state_count") == 1,

            # Spark arrays are 1-indexed for element_at().
            F.element_at(
                F.col("candidate_states"),
                1
            )
        )

        .otherwise(
            F.lit(None).cast("string")
        )
    )

    .withColumn(
        "resolution_status",

        F.when(
            F.col("exposure_state_count") == 1,
            F.lit("single_state_resolved")
        )

        .otherwise(
            F.lit("multistate_candidate")
        )
    )

    .withColumn(
        "location_role",
        F.lit("exposure")
    )

    .withColumnRenamed(
        "county_clean",
        "county"
    )

    .withColumn(
        "county_source_value",
        F.col("county")
    )
)


# ============================================================
# STEP 6
# BUILD UNKNOWN COUNTY RECORDS
#
# Multiple *** rows for the same CDCID are collapsed into
# ONE unknown-county record, while preserving how many
# source records were present.
# ============================================================

unknown_county_summary = (
    unknown_counties

    .withColumn(
        "normalized_unknown_value",

        F.when(
            F.col("county_clean").isNull(),
            F.lit("<NULL>")
        )

        .when(
            F.col("county_clean") == "",
            F.lit("<BLANK>")
        )

        .otherwise(
            F.col("county_clean")
        )
    )

    .groupBy("cdcid")

    .agg(

        F.count("*").alias(
            "source_county_record_count"
        ),

        F.sort_array(
            F.collect_set(
                "normalized_unknown_value"
            )
        ).alias(
            "unknown_source_values"
        )
    )
)


unknown_bridge = (
    unknown_county_summary

    .join(
        state_summary,
        on="cdcid",
        how="left"
    )

    # We can retain a State for context if there was exactly
    # one exposure state, even though County itself is unknown.
    .withColumn(
        "state",

        F.when(
            F.col("exposure_state_count") == 1,

            F.element_at(
                F.col("candidate_states"),
                1
            )
        )

        .otherwise(
            F.lit(None).cast("string")
        )
    )

    .withColumn(
        "county",
        F.lit(None).cast("string")
    )

    .withColumn(
        "county_source_value",
        F.concat_ws(
            ",",
            F.col("unknown_source_values")
        )
    )

    .withColumn(
        "resolution_status",
        F.lit("unknown_county")
    )

    .withColumn(
        "location_role",
        F.lit("exposure")
    )

    .drop(
        "unknown_source_values"
    )
)


# ============================================================
# STEP 7
# SELECT A COMMON OUTPUT SCHEMA
# ============================================================

output_columns = [

    "cdcid",

    "location_role",

    "state",

    "county",

    "candidate_states",

    "exposure_state_count",

    "resolution_status",

    "county_source_value",

    "source_county_record_count"
]


named_bridge = (
    named_bridge
    .select(*output_columns)
)


unknown_bridge = (
    unknown_bridge
    .select(*output_columns)
)


# ============================================================
# STEP 8
# UNION ALL THREE LOGICAL CATEGORIES
# ============================================================

bridge = (
    named_bridge

    .unionByName(
        unknown_bridge
    )

    .withColumn(
        "_processed_at",
        F.current_timestamp()
    )
)


# ============================================================
# STEP 9
# VALIDATION / OBSERVABILITY
# ============================================================

print("===== BRIDGE SUMMARY =====")

bridge.groupBy(
    "resolution_status"
).agg(

    F.count("*").alias(
        "bridge_rows"
    ),

    F.countDistinct(
        "cdcid"
    ).alias(
        "unique_outbreaks"
    )

).orderBy(
    "resolution_status"
).show(
    100,
    truncate=False
)


print("===== EXAMPLE RESOLVED ROWS =====")

bridge.filter(
    F.col("resolution_status")
    == "single_state_resolved"
).show(
    20,
    truncate=False
)


print("===== EXAMPLE MULTISTATE ROWS =====")

bridge.filter(
    F.col("resolution_status")
    == "multistate_candidate"
).show(
    20,
    truncate=False
)


print("===== EXAMPLE UNKNOWN COUNTY ROWS =====")

bridge.filter(
    F.col("resolution_status")
    == "unknown_county"
).show(
    20,
    truncate=False
)


# ============================================================
# STEP 10
# WRITE PARQUET
#
# resolution_status becomes the S3 partition.
# ============================================================

(
    bridge
    .write
    .mode("overwrite")
    .partitionBy(
        "resolution_status"
    )
    .parquet(
        OUTPUT_PATH
    )
)


job.commit()