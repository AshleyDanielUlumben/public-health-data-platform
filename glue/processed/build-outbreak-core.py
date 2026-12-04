import sys
from datetime import datetime, timezone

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

SOURCE_DATABASE = "public_health_staged"
SOURCE_TABLE = "nors_main_outbreaks"

SOURCE_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "staged/public_health/"
    "nors_main_outbreaks/"
)

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_core/"
)

MIN_STUDY_YEAR = 1998
CURRENT_UTC_YEAR = datetime.now(timezone.utc).year
MICROSECONDS_PER_SECOND = 1_000_000


# ============================================================
# 3. HELPERS
# ============================================================

def resolve_column(df, expected_name, required=True):
    """
    Resolve a Spark column name case-insensitively and after trimming
    whitespace. Returns the actual column name present in the DataFrame.

    This protects the ETL from minor Glue Catalog / Parquet schema naming
    differences without silently guessing unrelated fields.
    """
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


def load_source():
    """
    Prefer the Glue Catalog so the job exercises the cataloged data asset.
    If required columns are unexpectedly missing from the catalog-backed
    DataFrame, retry by reading the staged Parquet directly from S3.
    """

    print("===== READING NORSMAIN FROM GLUE CATALOG =====")

    catalog_df = (
        glueContext
        .create_dynamic_frame
        .from_catalog(
            database=SOURCE_DATABASE,
            table_name=SOURCE_TABLE,
        )
        .toDF()
    )

    print("Catalog DataFrame columns:")
    print(catalog_df.columns)

    required = [
        "cdcid",
        "yearfirstill",
        "monthfirstill",
        "primarymode",
        "multistateexposure",
        "multicountyexposure",
    ]

    missing_required = [
        c
        for c in required
        if resolve_column(
            catalog_df,
            c,
            required=False,
        ) is None
    ]

    if not missing_required:
        print(
            "Glue Catalog read contains all required "
            "outbreak_core columns."
        )
        return catalog_df

    print(
        "WARNING: Catalog-backed DataFrame is missing "
        f"required columns: {missing_required}"
    )

    print(
        "Retrying staged source directly from S3:"
    )
    print(SOURCE_PATH)

    direct_df = (
        spark.read
        .parquet(SOURCE_PATH)
    )

    print("Direct S3 DataFrame columns:")
    print(direct_df.columns)

    missing_direct = [
        c
        for c in required
        if resolve_column(
            direct_df,
            c,
            required=False,
        ) is None
    ]

    if missing_direct:
        raise ValueError(
            "Required outbreak_core source columns are "
            "missing from both the Glue Catalog read and "
            f"the staged Parquet read: {missing_direct}"
        )

    return direct_df


# ============================================================
# 4. LOAD SOURCE + RESOLVE ACTUAL COLUMN NAMES
# ============================================================

source_df = load_source()

cdcid_col = resolve_column(
    source_df,
    "cdcid",
)

year_col = resolve_column(
    source_df,
    "yearfirstill",
)

month_col = resolve_column(
    source_df,
    "monthfirstill",
)

primary_mode_col = resolve_column(
    source_df,
    "primarymode",
)

multistate_col = resolve_column(
    source_df,
    "multistateexposure",
)

multicounty_col = resolve_column(
    source_df,
    "multicountyexposure",
)

# datefirstill is intentionally OPTIONAL.
# yearfirstill + monthfirstill remain the required temporal anchors.
datefirstill_col = resolve_column(
    source_df,
    "datefirstill",
    required=False,
)

print("Resolved source columns:")
print("cdcid:", cdcid_col)
print("yearfirstill:", year_col)
print("monthfirstill:", month_col)
print("primarymode:", primary_mode_col)
print("multistateexposure:", multistate_col)
print("multicountyexposure:", multicounty_col)
print("datefirstill:", datefirstill_col)


# ============================================================
# 5. SOURCE CONTRACT VALIDATION
# ============================================================

source_stats = (
    source_df
    .agg(
        F.count("*")
        .alias("input_rows"),

        F.countDistinct(
            F.col(cdcid_col)
        )
        .alias("distinct_cdcids"),

        F.sum(
            F.when(
                F.col(cdcid_col).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias("null_cdcids"),

        F.sum(
            F.when(
                F.col(multistate_col).isNotNull()
                & ~F.col(multistate_col)
                    .cast("double")
                    .isin(0.0, 1.0),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_multistate_flags"
        ),

        F.sum(
            F.when(
                F.col(multicounty_col).isNotNull()
                & ~F.col(multicounty_col)
                    .cast("double")
                    .isin(0.0, 1.0),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_multicounty_flags"
        ),
    )
    .first()
)

input_rows = int(
    source_stats["input_rows"]
)

distinct_cdcids = int(
    source_stats["distinct_cdcids"]
)

null_cdcids = int(
    source_stats["null_cdcids"] or 0
)

invalid_multistate_flags = int(
    source_stats["invalid_multistate_flags"] or 0
)

invalid_multicounty_flags = int(
    source_stats["invalid_multicounty_flags"] or 0
)

print("===== SOURCE CONTRACT =====")
print("Input rows:", input_rows)
print(
    "Distinct CDCIDs:",
    distinct_cdcids,
)
print(
    "Null CDCIDs:",
    null_cdcids,
)
print(
    "Invalid multistate flags:",
    invalid_multistate_flags,
)
print(
    "Invalid multicounty flags:",
    invalid_multicounty_flags,
)

if input_rows == 0:
    raise ValueError(
        "NORSMain is empty."
    )

if null_cdcids > 0:
    raise ValueError(
        "NORSMain contains NULL CDCID values."
    )

if distinct_cdcids != input_rows:
    raise ValueError(
        "NORSMain is no longer one row per CDCID. "
        f"Rows={input_rows}, "
        f"distinct CDCIDs={distinct_cdcids}."
    )

if invalid_multistate_flags > 0:
    raise ValueError(
        "multistateexposure contains values other "
        "than 0, 1, or NULL."
    )

if invalid_multicounty_flags > 0:
    raise ValueError(
        "multicountyexposure contains values other "
        "than 0, 1, or NULL."
    )


# ============================================================
# 6. BUILD SAFE outbreak_start_date EXPRESSION
# ============================================================

if datefirstill_col is None:

    print(
        "WARNING: datefirstill is unavailable in the "
        "runtime DataFrame."
    )

    print(
        "outbreak_start_date will be NULL. "
        "outbreak_year and outbreak_month remain "
        "the canonical point-in-time anchors."
    )

    outbreak_start_date_expr = (
        F.lit(None).cast("date")
    )

else:

    date_field = (
        source_df
        .select(
            F.col(datefirstill_col)
            .alias("_datefirstill")
        )
        .schema["_datefirstill"]
    )

    datefirstill_type = (
        date_field
        .dataType
        .simpleString()
    )

    print(
        "datefirstill Spark datatype:",
        datefirstill_type,
    )

    timestamp_like_types = {
        "timestamp",
        "timestamp_ntz",
        "date",
    }

    numeric_exact_types = {
        "bigint",
        "long",
        "int",
        "integer",
        "double",
        "float",
    }

    if datefirstill_type in timestamp_like_types:

        print(
            "Using direct timestamp/date -> DATE "
            "conversion for datefirstill."
        )

        outbreak_start_date_expr = (
            F.to_date(
                F.col(datefirstill_col)
            )
        )

    elif (
        datefirstill_type in numeric_exact_types
        or datefirstill_type.startswith("decimal")
    ):

        print(
            "Using Unix epoch microseconds -> DATE "
            "conversion for numeric datefirstill."
        )

        outbreak_start_date_expr = (
            F.to_date(
                F.to_timestamp(
                    F.from_unixtime(
                        (
                            F.col(datefirstill_col)
                            / F.lit(
                                MICROSECONDS_PER_SECOND
                            )
                        ).cast("long")
                    )
                )
            )
        )

    else:

        raise ValueError(
            "Unsupported datefirstill datatype: "
            f"{datefirstill_type}"
        )


# ============================================================
# 7. BUILD OUTBREAK_CORE V1
# ============================================================

final_df = (
    source_df
    .select(
        F.col(cdcid_col)
        .cast("bigint")
        .alias("cdcid"),

        outbreak_start_date_expr
        .alias("outbreak_start_date"),

        F.col(year_col)
        .cast("int")
        .alias("outbreak_year"),

        F.col(month_col)
        .cast("int")
        .alias("outbreak_month"),

        F.when(
            F.col(primary_mode_col).isNull()
            | (
                F.trim(
                    F.col(primary_mode_col)
                )
                == ""
            ),
            F.lit(None).cast("string"),
        )
        .otherwise(
            F.trim(
                F.col(primary_mode_col)
            )
        )
        .alias("primary_mode"),

        F.when(
            F.col(multistate_col).isNull(),
            F.lit(None).cast("boolean"),
        )
        .otherwise(
            F.col(multistate_col)
            .cast("double")
            == F.lit(1.0)
        )
        .alias(
            "is_multistate_exposure"
        ),

        F.when(
            F.col(multicounty_col).isNull(),
            F.lit(None).cast("boolean"),
        )
        .otherwise(
            F.col(multicounty_col)
            .cast("double")
            == F.lit(1.0)
        )
        .alias(
            "is_multicounty_exposure"
        ),

        F.current_timestamp()
        .alias("_processed_at"),
    )
)


# ============================================================
# 8. OUTPUT / TEMPORAL VALIDATION
# ============================================================

validation = (
    final_df
    .agg(
        F.count("*")
        .alias("output_rows"),

        F.countDistinct("cdcid")
        .alias(
            "output_distinct_cdcids"
        ),

        F.sum(
            F.when(
                F.col("outbreak_year").isNull()
                | (
                    F.col("outbreak_year")
                    < F.lit(MIN_STUDY_YEAR)
                )
                | (
                    F.col("outbreak_year")
                    > F.lit(
                        CURRENT_UTC_YEAR
                    )
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias("invalid_year_rows"),

        F.sum(
            F.when(
                F.col("outbreak_month").isNull()
                | ~F.col("outbreak_month")
                    .between(1, 12),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_month_rows"
        ),

        F.sum(
            F.when(
                F.col(
                    "outbreak_start_date"
                ).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "null_start_dates"
        ),

        F.sum(
            F.when(
                F.col(
                    "outbreak_start_date"
                ).isNotNull()
                & (
                    F.year(
                        F.col(
                            "outbreak_start_date"
                        )
                    )
                    != F.col(
                        "outbreak_year"
                    )
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "date_year_mismatches"
        ),

        F.sum(
            F.when(
                F.col(
                    "outbreak_start_date"
                ).isNotNull()
                & (
                    F.month(
                        F.col(
                            "outbreak_start_date"
                        )
                    )
                    != F.col(
                        "outbreak_month"
                    )
                ),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "date_month_mismatches"
        ),
    )
    .first()
)

output_rows = int(
    validation["output_rows"]
)

output_distinct_cdcids = int(
    validation[
        "output_distinct_cdcids"
    ]
)

invalid_year_rows = int(
    validation[
        "invalid_year_rows"
    ] or 0
)

invalid_month_rows = int(
    validation[
        "invalid_month_rows"
    ] or 0
)

null_start_dates = int(
    validation[
        "null_start_dates"
    ] or 0
)

date_year_mismatches = int(
    validation[
        "date_year_mismatches"
    ] or 0
)

date_month_mismatches = int(
    validation[
        "date_month_mismatches"
    ] or 0
)

print(
    "===== OUTBREAK_CORE V1 VALIDATION ====="
)

print("Output rows:", output_rows)

print(
    "Output distinct CDCIDs:",
    output_distinct_cdcids,
)

print(
    "Invalid year rows:",
    invalid_year_rows,
)

print(
    "Invalid month rows:",
    invalid_month_rows,
)

print(
    "NULL outbreak_start_date rows:",
    null_start_dates,
)

print(
    "Date/year mismatches:",
    date_year_mismatches,
)

print(
    "Date/month mismatches:",
    date_month_mismatches,
)

if output_rows != input_rows:
    raise ValueError(
        "outbreak_core row count does not "
        "reconcile to NORSMain."
    )

if output_distinct_cdcids != output_rows:
    raise ValueError(
        "outbreak_core is not one row "
        "per CDCID."
    )

if invalid_year_rows > 0:
    raise ValueError(
        "Invalid outbreak_year values "
        "detected."
    )

if invalid_month_rows > 0:
    raise ValueError(
        "Invalid outbreak_month values "
        "detected."
    )

if date_year_mismatches > 0:
    raise ValueError(
        "outbreak_start_date disagrees "
        "with yearfirstill."
    )

if date_month_mismatches > 0:
    raise ValueError(
        "outbreak_start_date disagrees "
        "with monthfirstill."
    )


# ============================================================
# 9. WRITE OUTBREAK_CORE V1
# ============================================================

print(
    "===== WRITING OUTBREAK_CORE V1 ====="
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
    "Successfully wrote outbreak_core v1:"
)

print(
    OUTPUT_PATH
)

job.commit()