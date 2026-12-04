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

BUCKET = "ulumben-public-health-de-lab-2026"

SVI_SOURCES = [
    (
        2000,
        f"s3://{BUCKET}/raw/external/svi/"
        "svi_2000/SVI_2000_US_county.csv",
    ),
    (
        2010,
        f"s3://{BUCKET}/raw/external/svi/"
        "svi_2010/SVI_2010_US_county.csv",
    ),
    (
        2014,
        f"s3://{BUCKET}/raw/external/svi/"
        "svi_2014/SVI_2014_US_county.csv",
    ),
    (
        2016,
        f"s3://{BUCKET}/raw/external/svi/"
        "svi_2016/SVI_2016_US_county.csv",
    ),
    (
        2018,
        f"s3://{BUCKET}/raw/external/svi/"
        "svi_2018/SVI_2018_US_county.csv",
    ),
]

OUTPUT_PATH = (
    f"s3://{BUCKET}/processed/public_health/"
    "county_svi_vintage/"
)


# ============================================================
# 3. HELPERS
# ============================================================

def column_map(df):
    return {
        c.strip().upper(): c
        for c in df.columns
    }


def resolve_required_alias(df, aliases):
    """
    Return the first matching column among aliases,
    case-insensitively.
    """
    mapping = column_map(df)

    for alias in aliases:
        actual = mapping.get(
            alias.strip().upper()
        )

        if actual is not None:
            return actual

    raise ValueError(
        f"None of the required SVI columns "
        f"{aliases} were found. "
        f"Available columns: {df.columns}"
    )


def resolve_optional_alias(df, aliases):
    """
    Return the first matching column among aliases,
    or None when no alias exists in this vintage.
    """
    mapping = column_map(df)

    for alias in aliases:
        actual = mapping.get(
            alias.strip().upper()
        )

        if actual is not None:
            return actual

    return None


def normalize_geoid(col_expr):
    """
    Handle:
      01001
      1001
      1001.0
    and return five-character county GEOID.
    """
    cleaned = F.regexp_replace(
        F.trim(
            col_expr.cast("string")
        ),
        r"\.0$",
        "",
    )

    return F.lpad(
        cleaned,
        5,
        "0",
    )


def optional_string_column(
    df,
    aliases,
    output_name,
    transform=None,
):
    actual = resolve_optional_alias(
        df,
        aliases,
    )

    if actual is None:
        return (
            F.lit(None)
            .cast("string")
            .alias(output_name)
        )

    expr = F.trim(
        F.col(actual).cast("string")
    )

    if transform == "upper":
        expr = F.upper(expr)

    return expr.alias(output_name)


# ============================================================
# 4. READ + NORMALIZE EACH VINTAGE
#
# Important:
# SVI historical releases have different schemas.
# We require only:
#   - FIPS
#   - overall SVI rank
#
# Overall rank has appeared as:
#   RPL_THEMES
#   R_PL_THEMES
#
# Other descriptive fields are optional.
# ============================================================

normalized_frames = []

for vintage_year, source_path in SVI_SOURCES:

    print(
        f"===== READING SVI {vintage_year} ====="
    )
    print(source_path)

    source_df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("mode", "PERMISSIVE")
        .csv(source_path)
    )

    print(
        f"SVI {vintage_year} columns:"
    )
    print(source_df.columns)

    fips_col = resolve_required_alias(
        source_df,
        ["FIPS"],
    )

    rpl_themes_col = resolve_required_alias(
        source_df,
        [
            "RPL_THEMES",
            "R_PL_THEMES",
        ],
    )

    normalized = (
        source_df
        .select(
            normalize_geoid(
                F.col(fips_col)
            ).alias(
                "county_geoid"
            ),

            F.lit(
                int(vintage_year)
            ).cast("int").alias(
                "svi_vintage_year"
            ),

            F.col(
                rpl_themes_col
            ).cast("double").alias(
                "_svi_raw"
            ),

            # Historical SVI vintages differ here.
            # Keep these when available; otherwise NULL.
            optional_string_column(
                source_df,
                ["ST_ABBR", "ST"],
                "state_abbr",
                transform="upper",
            ),

            optional_string_column(
                source_df,
                ["STATE"],
                "state_name",
            ),

            optional_string_column(
                source_df,
                ["COUNTY", "LOCATION"],
                "county_name",
            ),

            F.lit(
                source_path
            ).alias(
                "_source_file"
            ),
        )

        # Derive FIPS components from canonical GEOID rather
        # than depending on vintage-specific ST / COU columns.
        .withColumn(
            "state_fips",
            F.substring(
                F.col("county_geoid"),
                1,
                2,
            ),
        )

        .withColumn(
            "county_fips",
            F.substring(
                F.col("county_geoid"),
                3,
                3,
            ),
        )

        # Historical SVI missing-value sentinel.
        .withColumn(
            "svi_rpl_themes",
            F.when(
                F.col("_svi_raw")
                == F.lit(-999.0),
                F.lit(None).cast("double"),
            ).otherwise(
                F.col("_svi_raw")
            ),
        )

        .drop(
            "_svi_raw"
        )

        .select(
            "county_geoid",
            "svi_vintage_year",
            "svi_rpl_themes",
            "state_fips",
            "county_fips",
            "state_abbr",
            "state_name",
            "county_name",
            "_source_file",
        )
    )

    normalized_frames.append(
        normalized
    )


# ============================================================
# 5. UNION ALL VINTAGES
# ============================================================

final_df = normalized_frames[0]

for next_df in normalized_frames[1:]:
    final_df = final_df.unionByName(
        next_df,
        allowMissingColumns=True,
    )


final_df = (
    final_df
    .withColumn(
        "_processed_at",
        F.current_timestamp(),
    )
)


# ============================================================
# 6. DATA CONTRACT VALIDATION
# ============================================================

stats = (
    final_df
    .agg(
        F.count("*")
        .alias("rows"),

        F.countDistinct(
            F.struct(
                "county_geoid",
                "svi_vintage_year",
            )
        ).alias(
            "distinct_county_vintage_pairs"
        ),

        F.countDistinct(
            "svi_vintage_year"
        ).alias(
            "distinct_vintages"
        ),

        F.sum(
            F.when(
                F.col("county_geoid").isNull()
                | (
                    F.length(
                        F.col("county_geoid")
                    ) != 5
                )
                | ~F.col(
                    "county_geoid"
                ).rlike(r"^[0-9]{5}$"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "invalid_geoids"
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

        F.sum(
            F.when(
                F.col("svi_rpl_themes").isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "null_svi_values"
        ),
    )
    .first()
)

rows = int(stats["rows"])
distinct_pairs = int(
    stats[
        "distinct_county_vintage_pairs"
    ]
)
distinct_vintages = int(
    stats["distinct_vintages"]
)
invalid_geoids = int(
    stats["invalid_geoids"] or 0
)
invalid_svi_values = int(
    stats["invalid_svi_values"] or 0
)
null_svi_values = int(
    stats["null_svi_values"] or 0
)


print(
    "===== COUNTY_SVI_VINTAGE V1 ====="
)
print("Rows:", rows)
print(
    "Distinct county-vintage pairs:",
    distinct_pairs,
)
print(
    "Distinct SVI vintages:",
    distinct_vintages,
)
print(
    "Invalid GEOIDs:",
    invalid_geoids,
)
print(
    "Invalid non-null SVI values:",
    invalid_svi_values,
)
print(
    "NULL SVI values:",
    null_svi_values,
)


if rows == 0:
    raise ValueError(
        "county_svi_vintage is empty."
    )

if rows != distinct_pairs:
    raise ValueError(
        "county_svi_vintage is not unique by "
        "county_geoid + svi_vintage_year."
    )

if distinct_vintages != len(
    SVI_SOURCES
):
    raise ValueError(
        "Unexpected number of SVI vintages."
    )

if invalid_geoids > 0:
    raise ValueError(
        "Invalid SVI county GEOIDs detected."
    )

if invalid_svi_values > 0:
    raise ValueError(
        "SVI percentile rank outside [0, 1] detected."
    )


# ============================================================
# 7. QA SUMMARY BY VINTAGE
# ============================================================

print(
    "===== SVI COVERAGE BY VINTAGE ====="
)

final_df.groupBy(
    "svi_vintage_year"
).agg(
    F.count("*")
    .alias("rows"),

    F.countDistinct(
        "county_geoid"
    ).alias(
        "distinct_counties"
    ),

    F.sum(
        F.when(
            F.col(
                "svi_rpl_themes"
            ).isNull(),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "null_svi_values"
    ),

    F.min(
        "svi_rpl_themes"
    ).alias(
        "min_svi"
    ),

    F.max(
        "svi_rpl_themes"
    ).alias(
        "max_svi"
    ),
).orderBy(
    "svi_vintage_year"
).show(
    100,
    truncate=False,
)


# ============================================================
# 8. WRITE PROCESSED TABLE
# ============================================================

print(
    "===== WRITING COUNTY_SVI_VINTAGE ====="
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