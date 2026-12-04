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

STRUCTURAL_DATABASE = "public_health_curated"
STRUCTURAL_TABLE = "county_structural_features_v1"

HISTORY_DATABASE = "public_health_curated"
HISTORY_TABLE = "county_outbreak_history_features"

LABEL_DATABASE = "public_health_curated"
LABEL_TABLE = "county_outbreak_labels_3yr"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "curated/public_health/"
    "county_modeling_dataset_v1/"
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


def validate_unique_grain(
    df,
    table_name,
):
    duplicate_count = (
        df
        .groupBy(
            "county_geoid",
            "feature_cutoff_year",
        )
        .count()
        .filter(
            F.col("count") > 1
        )
        .count()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"{table_name} contains duplicate "
            "county_geoid + feature_cutoff_year rows."
        )


# ============================================================
# 4. READ INPUTS
# ============================================================

structural_raw = read_catalog(
    STRUCTURAL_DATABASE,
    STRUCTURAL_TABLE,
)

history_raw = read_catalog(
    HISTORY_DATABASE,
    HISTORY_TABLE,
)

labels_raw = read_catalog(
    LABEL_DATABASE,
    LABEL_TABLE,
)


# ============================================================
# 5. STANDARDIZE STRUCTURAL FEATURES
# ============================================================

structural_df = (
    structural_raw
    .select(
        F.col(
            resolve_column(
                structural_raw,
                "county_geoid",
            )
        ).cast("string").alias(
            "county_geoid"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "feature_cutoff_year",
            )
        ).cast("int").alias(
            "feature_cutoff_year"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "feature_cutoff_date",
            )
        ).cast("date").alias(
            "feature_cutoff_date"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "reference_period",
            )
        ).cast("string").alias(
            "reference_period"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "population",
            )
        ).cast("long").alias(
            "population"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "svi_rpl_themes",
            )
        ).cast("double").alias(
            "svi_rpl_themes"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "population_missing",
            )
        ).cast("boolean").alias(
            "population_missing"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "svi_missing",
            )
        ).cast("boolean").alias(
            "svi_missing"
        ),

        F.col(
            resolve_column(
                structural_raw,
                "model_a_feature_complete",
            )
        ).cast("boolean").alias(
            "model_a_feature_complete"
        ),
    )
)


# ============================================================
# 6. STANDARDIZE HISTORY FEATURES
# ============================================================

history_df = (
    history_raw
    .select(
        F.col(
            resolve_column(
                history_raw,
                "county_geoid",
            )
        ).cast("string").alias(
            "county_geoid"
        ),

        F.col(
            resolve_column(
                history_raw,
                "feature_cutoff_year",
            )
        ).cast("int").alias(
            "feature_cutoff_year"
        ),

        F.col(
            resolve_column(
                history_raw,
                "has_prior_observed_outbreak",
            )
        ).cast("boolean").alias(
            "has_prior_observed_outbreak"
        ),

        F.col(
            resolve_column(
                history_raw,
                "prior_3yr_outbreak_count",
            )
        ).cast("int").alias(
            "prior_3yr_outbreak_count"
        ),

        F.col(
            resolve_column(
                history_raw,
                "prior_5yr_outbreak_count",
            )
        ).cast("int").alias(
            "prior_5yr_outbreak_count"
        ),

        F.col(
            resolve_column(
                history_raw,
                "years_since_last_observed_outbreak",
            )
        ).cast("int").alias(
            "years_since_last_observed_outbreak"
        ),
    )
)


# ============================================================
# 7. STANDARDIZE LABELS
# ============================================================

labels_df = (
    labels_raw
    .select(
        F.col(
            resolve_column(
                labels_raw,
                "county_geoid",
            )
        ).cast("string").alias(
            "county_geoid"
        ),

        F.col(
            resolve_column(
                labels_raw,
                "feature_cutoff_year",
            )
        ).cast("int").alias(
            "feature_cutoff_year"
        ),

        F.col(
            resolve_column(
                labels_raw,
                "target_window_start_date",
            )
        ).cast("date").alias(
            "target_window_start_date"
        ),

        F.col(
            resolve_column(
                labels_raw,
                "target_window_end_date",
            )
        ).cast("date").alias(
            "target_window_end_date"
        ),

        F.col(
            resolve_column(
                labels_raw,
                "target_outbreak_next_3yr",
            )
        ).cast("boolean").alias(
            "target_outbreak_next_3yr"
        ),

        F.col(
            resolve_column(
                labels_raw,
                "target_outbreak_count_next_3yr",
            )
        ).cast("int").alias(
            "target_outbreak_count_next_3yr"
        ),
    )
)


# ============================================================
# 8. VALIDATE INPUT GRAINS
# ============================================================

validate_unique_grain(
    structural_df,
    "county_structural_features_v1",
)

validate_unique_grain(
    history_df,
    "county_outbreak_history_features",
)

validate_unique_grain(
    labels_df,
    "county_outbreak_labels_3yr",
)


structural_rows = structural_df.count()
history_rows = history_df.count()
label_rows = labels_df.count()

print("===== INPUT ROW COUNTS =====")
print("Structural rows:", structural_rows)
print("History rows:", history_rows)
print("Label rows:", label_rows)

if structural_rows == 0:
    raise ValueError(
        "Structural feature table is empty."
    )

if history_rows != structural_rows:
    raise ValueError(
        "History feature row count does not match "
        "structural feature row count."
    )

if label_rows != structural_rows:
    raise ValueError(
        "Label row count does not match "
        "structural feature row count."
    )


# ============================================================
# 9. JOIN MODEL INPUTS
#
# Structural table is the left side so its full county-time
# universe is preserved.
# ============================================================

s = structural_df.alias("s")
h = history_df.alias("h")
l = labels_df.alias("l")

joined_df = (
    s
    .join(
        h,
        (
            F.col("s.county_geoid")
            == F.col("h.county_geoid")
        )
        & (
            F.col("s.feature_cutoff_year")
            == F.col("h.feature_cutoff_year")
        ),
        how="left",
    )
    .join(
        l,
        (
            F.col("s.county_geoid")
            == F.col("l.county_geoid")
        )
        & (
            F.col("s.feature_cutoff_year")
            == F.col("l.feature_cutoff_year")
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

        F.col("s.population")
        .alias("population"),

        F.col("s.svi_rpl_themes")
        .alias("svi_rpl_themes"),

        F.col("s.population_missing")
        .alias("population_missing"),

        F.col("s.svi_missing")
        .alias("svi_missing"),

        F.col("s.model_a_feature_complete")
        .alias("model_a_feature_complete"),

        F.col("h.has_prior_observed_outbreak")
        .alias("has_prior_observed_outbreak"),

        F.col("h.prior_3yr_outbreak_count")
        .alias("prior_3yr_outbreak_count"),

        F.col("h.prior_5yr_outbreak_count")
        .alias("prior_5yr_outbreak_count"),

        F.col("h.years_since_last_observed_outbreak")
        .alias("years_since_last_observed_outbreak"),

        F.col("l.target_window_start_date")
        .alias("target_window_start_date"),

        F.col("l.target_window_end_date")
        .alias("target_window_end_date"),

        F.col("l.target_outbreak_next_3yr")
        .alias("target_outbreak_next_3yr"),

        F.col("l.target_outbreak_count_next_3yr")
        .alias("target_outbreak_count_next_3yr"),
    )
)


# ============================================================
# 10. MODEL ELIGIBILITY
#
# For v1:
# - Model A requires population + SVI.
# - Model B uses the exact same row universe, plus history.
#
# years_since_last_observed_outbreak is intentionally NULL
# when no prior outbreak exists, so it is NOT considered a
# missing-data failure here.
# ============================================================

with_eligibility_df = (
    joined_df

    .withColumn(
        "_history_join_present",
        F.col(
            "has_prior_observed_outbreak"
        ).isNotNull()
        & F.col(
            "prior_3yr_outbreak_count"
        ).isNotNull()
        & F.col(
            "prior_5yr_outbreak_count"
        ).isNotNull(),
    )

    .withColumn(
        "_label_join_present",
        F.col(
            "target_outbreak_next_3yr"
        ).isNotNull()
        & F.col(
            "target_outbreak_count_next_3yr"
        ).isNotNull()
        & F.col(
            "target_window_start_date"
        ).isNotNull()
        & F.col(
            "target_window_end_date"
        ).isNotNull(),
    )

    .withColumn(
        "model_v1_eligible",
        F.col(
            "model_a_feature_complete"
        )
        & F.col(
            "_history_join_present"
        )
        & F.col(
            "_label_join_present"
        ),
    )
)


# ============================================================
# 11. ASSIGN FINAL MODEL SPLIT ROLES
#
# Final evaluation design:
#
# 2005-2015 = development_pool
# 2016-2017 = final_embargo
# 2018      = final_test
#
# The 2016-2017 rows remain in the modeling table for lineage
# but are not used to fit or evaluate the final model.
# ============================================================

with_final_split_df = (
    with_eligibility_df
    .withColumn(
        "final_split_role",
        F.when(
            F.col("feature_cutoff_year")
            .between(2005, 2015),
            F.lit("development_pool"),
        )
        .when(
            F.col("feature_cutoff_year")
            .between(2016, 2017),
            F.lit("final_embargo"),
        )
        .when(
            F.col("feature_cutoff_year")
            == F.lit(2018),
            F.lit("final_test"),
        )
        .otherwise(
            F.lit("out_of_scope"),
        ),
    )
)


# ============================================================
# 12. ASSIGN INTERNAL DEVELOPMENT VALIDATION ROLES
#
# Used to select/tune Random Forest without touching 2018:
#
# 2005-2012 = internal_train
# 2013-2014 = internal_embargo
# 2015      = internal_validation
#
# 2016-2018 are outside the internal development split.
# ============================================================

with_internal_split_df = (
    with_final_split_df
    .withColumn(
        "development_split_role",
        F.when(
            F.col("feature_cutoff_year")
            .between(2005, 2012),
            F.lit("internal_train"),
        )
        .when(
            F.col("feature_cutoff_year")
            .between(2013, 2014),
            F.lit("internal_embargo"),
        )
        .when(
            F.col("feature_cutoff_year")
            == F.lit(2015),
            F.lit("internal_validation"),
        )
        .otherwise(
            F.lit("not_in_internal_split"),
        ),
    )
)


# ============================================================
# 13. FINAL MODELING DATASET
# ============================================================

final_df = (
    with_internal_split_df
    .select(
        "county_geoid",
        "feature_cutoff_year",
        "feature_cutoff_date",
        "reference_period",

        # Model A predictors
        "population",
        "svi_rpl_themes",

        # Model B additional predictors
        "has_prior_observed_outbreak",
        "prior_3yr_outbreak_count",
        "prior_5yr_outbreak_count",
        "years_since_last_observed_outbreak",

        # Target
        "target_outbreak_next_3yr",
        "target_outbreak_count_next_3yr",
        "target_window_start_date",
        "target_window_end_date",

        # Eligibility / audit
        "population_missing",
        "svi_missing",
        "model_a_feature_complete",
        "model_v1_eligible",

        # Temporal split metadata
        "development_split_role",
        "final_split_role",

        F.current_timestamp()
        .alias("_processed_at"),
    )
)


# ============================================================
# 14. FINAL CONTRACT VALIDATION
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
            "distinct_pairs"
        ),

        F.sum(
            F.when(
                F.col("model_v1_eligible"),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "eligible_rows"
        ),

        F.sum(
            F.when(
                F.col(
                    "target_outbreak_next_3yr"
                ).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "missing_labels"
        ),

        F.sum(
            F.when(
                F.col(
                    "has_prior_observed_outbreak"
                ).isNull(),
                F.lit(1),
            ).otherwise(
                F.lit(0)
            )
        ).alias(
            "missing_history_rows"
        ),
    )
    .first()
)

output_rows = int(
    stats["output_rows"]
)

distinct_pairs = int(
    stats["distinct_pairs"]
)

eligible_rows = int(
    stats["eligible_rows"] or 0
)

missing_labels = int(
    stats["missing_labels"] or 0
)

missing_history_rows = int(
    stats["missing_history_rows"] or 0
)


print("===== COUNTY_MODELING_DATASET_V1 VALIDATION =====")
print("Output rows:", output_rows)
print(
    "Distinct county-year pairs:",
    distinct_pairs,
)
print(
    "Model-v1 eligible rows:",
    eligible_rows,
)
print(
    "Missing labels:",
    missing_labels,
)
print(
    "Missing history rows:",
    missing_history_rows,
)


if output_rows != structural_rows:
    raise ValueError(
        "Modeling dataset output does not reconcile "
        "to structural feature rows."
    )

if distinct_pairs != output_rows:
    raise ValueError(
        "Modeling dataset is not unique by "
        "county_geoid + feature_cutoff_year."
    )

if missing_labels > 0:
    raise ValueError(
        "One or more modeling rows are missing labels."
    )

if missing_history_rows > 0:
    raise ValueError(
        "One or more modeling rows are missing "
        "history features."
    )


# ============================================================
# 15. QA: ELIGIBILITY + TARGET BALANCE BY YEAR
# ============================================================

print(
    "===== ELIGIBLE TARGET DISTRIBUTION BY CUTOFF YEAR ====="
)

final_df.groupBy(
    "feature_cutoff_year",
    "development_split_role",
    "final_split_role",
).agg(
    F.count("*")
    .alias("all_rows"),

    F.sum(
        F.when(
            F.col("model_v1_eligible"),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_rows"
    ),

    F.sum(
        F.when(
            F.col("model_v1_eligible")
            & F.col(
                "target_outbreak_next_3yr"
            ),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_positive_rows"
    ),
).withColumn(
    "eligible_positive_rate_pct",
    F.when(
        F.col("eligible_rows") > 0,
        F.round(
            (
                F.col(
                    "eligible_positive_rows"
                )
                / F.col(
                    "eligible_rows"
                )
            ) * F.lit(100.0),
            2,
        ),
    ),
).orderBy(
    "feature_cutoff_year"
).show(
    100,
    truncate=False,
)


# ============================================================
# 16. QA: SPLIT COUNTS
# ============================================================

print(
    "===== FINAL SPLIT COUNTS ====="
)

final_df.groupBy(
    "final_split_role"
).agg(
    F.count("*")
    .alias("all_rows"),

    F.sum(
        F.when(
            F.col("model_v1_eligible"),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_rows"
    ),

    F.sum(
        F.when(
            F.col("model_v1_eligible")
            & F.col(
                "target_outbreak_next_3yr"
            ),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_positives"
    ),
).orderBy(
    "final_split_role"
).show(
    100,
    truncate=False,
)


print(
    "===== INTERNAL DEVELOPMENT SPLIT COUNTS ====="
)

final_df.groupBy(
    "development_split_role"
).agg(
    F.count("*")
    .alias("all_rows"),

    F.sum(
        F.when(
            F.col("model_v1_eligible"),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_rows"
    ),

    F.sum(
        F.when(
            F.col("model_v1_eligible")
            & F.col(
                "target_outbreak_next_3yr"
            ),
            F.lit(1),
        ).otherwise(
            F.lit(0)
        )
    ).alias(
        "eligible_positives"
    ),
).orderBy(
    "development_split_role"
).show(
    100,
    truncate=False,
)


# ============================================================
# 17. WRITE CURATED MODELING TABLE
# ============================================================

print(
    "===== WRITING COUNTY_MODELING_DATASET_V1 ====="
)

(
    final_df
    .write
    .mode("overwrite")
    .parquet(
        OUTPUT_PATH
    )
)

print("Successfully wrote:")
print(OUTPUT_PATH)

job.commit()