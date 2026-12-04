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

job = Job(glueContext)
job.init(args["JOB_NAME"], args)


# ============================================================
# 2. CONFIGURATION
# ============================================================

GENETIOLOGY_DATABASE = "public_health_staged"
GENETIOLOGY_TABLE = "nors_genetiology_information"

NORS_DATABASE = "public_health_staged"
NORS_TABLE = "nors_main_outbreaks"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_etiology_summary/"
)

EXPECTED_INPUT_ROWS = 4249
EXPECTED_DISTINCT_CDCIDS = 3950


# ============================================================
# 3. READ SOURCE TABLES
# ============================================================

print("===== READING GENETIOLOGY =====")

etiology_df = (
    glueContext
    .create_dynamic_frame
    .from_catalog(
        database=GENETIOLOGY_DATABASE,
        table_name=GENETIOLOGY_TABLE,
    )
    .toDF()
)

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


# ============================================================
# 4. SOURCE-LEVEL VALIDATIONS
# ============================================================

input_row_count = etiology_df.count()

distinct_cdcid_count = (
    etiology_df
    .select("cdcid")
    .distinct()
    .count()
)

null_cdcid_count = (
    etiology_df
    .filter(F.col("cdcid").isNull())
    .count()
)

print("GenEtiology input rows:", input_row_count)
print("GenEtiology distinct CDCIDs:", distinct_cdcid_count)
print("GenEtiology null CDCIDs:", null_cdcid_count)

if input_row_count != EXPECTED_INPUT_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_INPUT_ROWS} GenEtiology rows "
        f"but found {input_row_count}."
    )

if distinct_cdcid_count != EXPECTED_DISTINCT_CDCIDS:
    raise ValueError(
        f"Expected {EXPECTED_DISTINCT_CDCIDS} distinct CDCIDs "
        f"but found {distinct_cdcid_count}."
    )

if null_cdcid_count > 0:
    raise ValueError("GenEtiology contains rows with NULL CDCID.")


# ============================================================
# 5. REFERENTIAL-INTEGRITY CHECK AGAINST NORSMAIN
#
# This validates that GenEtiology belongs to the same outbreak
# universe. It does NOT filter the etiology summary by county.
# ============================================================

etiology_cdcids = etiology_df.select("cdcid").distinct()
nors_cdcids = nors_df.select("cdcid").distinct()

etiology_not_in_nors = (
    etiology_cdcids
    .join(nors_cdcids, on="cdcid", how="left_anti")
)

nors_not_in_etiology = (
    nors_cdcids
    .join(etiology_cdcids, on="cdcid", how="left_anti")
)

etiology_not_in_nors_count = etiology_not_in_nors.count()
nors_not_in_etiology_count = nors_not_in_etiology.count()

print(
    "GenEtiology CDCIDs missing from NORSMain:",
    etiology_not_in_nors_count,
)

print(
    "NORSMain CDCIDs missing from GenEtiology:",
    nors_not_in_etiology_count,
)

if etiology_not_in_nors_count > 0:
    etiology_not_in_nors.show(50, truncate=False)
    raise ValueError(
        "Some GenEtiology CDCIDs do not exist in NORSMain."
    )

if nors_not_in_etiology_count > 0:
    nors_not_in_etiology.show(50, truncate=False)
    raise ValueError(
        "Some NORSMain CDCIDs do not exist in GenEtiology."
    )


# ============================================================
# 6. NORMALIZE SOURCE FIELDS FOR AGGREGATION
#
# Raw values stay unchanged in the staged layer. These helper
# columns are only for building the processed summary.
# ============================================================

prepared = (
    etiology_df

    # -------------------- genus ------------------------------
    .withColumn(
        "_genus_trimmed",
        F.when(
            F.col("genusname").isNull(),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(F.col("genusname"))),
    )
    .withColumn(
        "_genus_normalized",
        F.when(
            F.col("_genus_trimmed").isNull()
            | (F.col("_genus_trimmed") == ""),
            F.lit(None).cast("string"),
        ).otherwise(F.lower(F.col("_genus_trimmed"))),
    )

    # -------------------- species ----------------------------
    .withColumn(
        "_species_trimmed",
        F.when(
            F.col("speciesname").isNull(),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(F.col("speciesname"))),
    )
    .withColumn(
        "_species_normalized",
        F.when(
            F.col("_species_trimmed").isNull()
            | (F.col("_species_trimmed") == ""),
            F.lit(None).cast("string"),
        ).otherwise(F.lower(F.col("_species_trimmed"))),
    )

    # -------------------- serotype ---------------------------
    # Preserve biological source text apart from trimming.
    .withColumn(
        "_serotype_trimmed",
        F.when(
            F.col("serotypename").isNull(),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(F.col("serotypename"))),
    )
    .withColumn(
        "_serotype_is_missing",
        F.col("_serotype_trimmed").isNull()
        | (F.col("_serotype_trimmed") == ""),
    )
    .withColumn(
        "_serotype_is_unknown_label",
        (~F.col("_serotype_is_missing"))
        & (F.lower(F.col("_serotype_trimmed")) == "unknown"),
    )
    .withColumn(
        "_serotype_is_known",
        (~F.col("_serotype_is_missing"))
        & (~F.col("_serotype_is_unknown_label")),
    )

    # -------------------- confirmation -----------------------
    .withColumn(
        "_confirmed_trimmed",
        F.when(
            F.col("confirmed").isNull(),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(F.col("confirmed"))),
    )
    .withColumn(
        "_confirmed_normalized",
        F.when(
            F.col("_confirmed_trimmed").isNull()
            | (F.col("_confirmed_trimmed") == ""),
            F.lit(None).cast("string"),
        ).otherwise(F.lower(F.col("_confirmed_trimmed"))),
    )

    # -------------------- source system ----------------------
    .withColumn(
        "_source_system_trimmed",
        F.when(
            F.col("etiologysourcesystem").isNull(),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(F.col("etiologysourcesystem"))),
    )
    .withColumn(
        "_source_system_clean",
        F.when(
            F.col("_source_system_trimmed").isNull()
            | (F.col("_source_system_trimmed") == ""),
            F.lit(None).cast("string"),
        ).otherwise(F.col("_source_system_trimmed")),
    )

    # -------------------- Salmonella indicator ---------------
    .withColumn(
        "_is_salmonella",
        F.col("_genus_normalized") == "salmonella",
    )

    # -------------------- specimen presence ------------------
    # Presence flags are safer than sums because multiple
    # etiology rows may not represent mutually exclusive samples.
    .withColumn(
        "_has_patient_specimen_row",
        F.coalesce(F.col("patientspecimen"), F.lit(0.0)) > 0.0,
    )
    .withColumn(
        "_has_food_specimen_row",
        F.coalesce(F.col("foodspecimen"), F.lit(0.0)) > 0.0,
    )
    .withColumn(
        "_has_environment_specimen_row",
        F.coalesce(F.col("environmentspecimen"), F.lit(0.0)) > 0.0,
    )
    .withColumn(
        "_has_foodworker_specimen_row",
        F.coalesce(F.col("foodworkerspecimen"), F.lit(0.0)) > 0.0,
    )
    .withColumn(
        "_has_water_sample_row",
        F.coalesce(F.col("watersample"), F.lit(0.0)) > 0.0,
    )
    .withColumn(
        "_has_animal_specimen_row",
        F.coalesce(F.col("animalspecimen"), F.lit(0.0)) > 0.0,
    )
)


# ============================================================
# 7. AGGREGATE TO ONE ROW PER CDCID
# ============================================================

summary = (
    prepared
    .groupBy("cdcid")
    .agg(
        F.count(F.lit(1))
        .cast("int")
        .alias("etiology_row_count"),

        F.sum(
            F.when(F.col("_is_salmonella"), 1).otherwise(0)
        )
        .cast("int")
        .alias("salmonella_etiology_row_count"),

        F.sum(
            F.when(~F.col("_is_salmonella"), 1).otherwise(0)
        )
        .cast("int")
        .alias("non_salmonella_etiology_row_count"),

        F.array_sort(
            F.collect_set(
                F.when(
                    (~F.col("_is_salmonella"))
                    & F.col("_genus_trimmed").isNotNull()
                    & (F.col("_genus_trimmed") != ""),
                    F.col("_genus_trimmed"),
                )
            )
        ).alias("non_salmonella_genera"),

        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("_is_salmonella")
                    & F.col("_species_normalized").isNotNull(),
                    F.col("_species_normalized"),
                )
            )
        ).alias("salmonella_species_names"),

        # Includes explicit "unknown", excludes null/blank.
        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("_is_salmonella")
                    & (~F.col("_serotype_is_missing")),
                    F.col("_serotype_trimmed"),
                )
            )
        ).alias("salmonella_serotype_names"),

        # Temporary known-serotype array excludes explicit unknown.
        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("_is_salmonella")
                    & F.col("_serotype_is_known"),
                    F.col("_serotype_trimmed"),
                )
            )
        ).alias("_salmonella_known_serotypes"),

        F.sum(
            F.when(
                F.col("_is_salmonella")
                & F.col("_serotype_is_missing"),
                1,
            ).otherwise(0)
        )
        .cast("int")
        .alias("salmonella_serotype_missing_row_count"),

        F.max(
            F.when(
                F.col("_is_salmonella")
                & F.col("_serotype_is_unknown_label"),
                1,
            ).otherwise(0)
        )
        .cast("boolean")
        .alias("has_unknown_serotype_label"),

        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("_confirmed_trimmed").isNotNull()
                    & (F.col("_confirmed_trimmed") != ""),
                    F.col("_confirmed_trimmed"),
                )
            )
        ).alias("confirmation_statuses"),

        F.max(
            F.when(
                F.col("_confirmed_normalized") == "confirmed",
                1,
            ).otherwise(0)
        )
        .cast("boolean")
        .alias("has_confirmed_etiology"),

        F.max(F.col("_has_patient_specimen_row").cast("int"))
        .cast("boolean")
        .alias("has_patient_specimen"),

        F.max(F.col("_has_food_specimen_row").cast("int"))
        .cast("boolean")
        .alias("has_food_specimen"),

        F.max(F.col("_has_environment_specimen_row").cast("int"))
        .cast("boolean")
        .alias("has_environment_specimen"),

        F.max(F.col("_has_foodworker_specimen_row").cast("int"))
        .cast("boolean")
        .alias("has_foodworker_specimen"),

        F.max(F.col("_has_water_sample_row").cast("int"))
        .cast("boolean")
        .alias("has_water_sample"),

        F.max(F.col("_has_animal_specimen_row").cast("int"))
        .cast("boolean")
        .alias("has_animal_specimen"),

        F.array_sort(
            F.collect_set(F.col("_source_system_clean"))
        ).alias("etiology_source_systems"),
    )
)


# ============================================================
# 8. DERIVE OUTBREAK-LEVEL COUNTS + FLAGS
# ============================================================

summary = (
    summary
    .withColumn(
        "has_non_salmonella_coetiology",
        F.col("non_salmonella_etiology_row_count") > 0,
    )
    .withColumn(
        "non_salmonella_genus_count",
        F.size(F.col("non_salmonella_genera")).cast("int"),
    )
    .withColumn(
        "salmonella_species_count",
        F.size(F.col("salmonella_species_names")).cast("int"),
    )
    .withColumn(
        "salmonella_serotype_count",
        F.size(F.col("salmonella_serotype_names")).cast("int"),
    )
    .withColumn(
        "salmonella_known_serotype_count",
        F.size(F.col("_salmonella_known_serotypes")).cast("int"),
    )
    .withColumn(
        "has_serotype_information",
        F.col("salmonella_known_serotype_count") > 0,
    )
    .withColumn(
        "has_multiple_salmonella_serotypes",
        F.col("salmonella_known_serotype_count") > 1,
    )
    .withColumn(
        "_processed_at",
        F.current_timestamp(),
    )
)


# ============================================================
# 9. FINAL SCHEMA
# ============================================================

final_df = summary.select(
    "cdcid",
    "etiology_row_count",
    "salmonella_etiology_row_count",
    "non_salmonella_etiology_row_count",
    "has_non_salmonella_coetiology",
    "non_salmonella_genera",
    "non_salmonella_genus_count",
    "salmonella_species_names",
    "salmonella_species_count",
    "salmonella_serotype_names",
    "salmonella_serotype_count",
    "salmonella_known_serotype_count",
    "has_serotype_information",
    "has_multiple_salmonella_serotypes",
    "has_unknown_serotype_label",
    "salmonella_serotype_missing_row_count",
    "confirmation_statuses",
    "has_confirmed_etiology",
    "has_patient_specimen",
    "has_food_specimen",
    "has_environment_specimen",
    "has_foodworker_specimen",
    "has_water_sample",
    "has_animal_specimen",
    "etiology_source_systems",
    "_processed_at",
)


# ============================================================
# 10. OUTPUT VALIDATIONS
# ============================================================

output_row_count = final_df.count()

output_distinct_cdcid_count = (
    final_df
    .select("cdcid")
    .distinct()
    .count()
)

duplicate_output_cdcids = (
    final_df
    .groupBy("cdcid")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

outbreaks_without_salmonella = (
    final_df
    .filter(F.col("salmonella_etiology_row_count") == 0)
    .count()
)

represented_source_rows = (
    final_df
    .agg(
        F.sum("etiology_row_count").alias("represented_rows")
    )
    .first()["represented_rows"]
)

print("===== OUTPUT VALIDATION =====")
print("Output rows:", output_row_count)
print("Output distinct CDCIDs:", output_distinct_cdcid_count)
print("Duplicate output CDCIDs:", duplicate_output_cdcids)
print("Outbreaks without Salmonella rows:", outbreaks_without_salmonella)
print("Source GenEtiology rows represented:", represented_source_rows)

if output_row_count != EXPECTED_DISTINCT_CDCIDS:
    raise ValueError(
        f"Expected {EXPECTED_DISTINCT_CDCIDS} output rows "
        f"but found {output_row_count}."
    )

if output_distinct_cdcid_count != output_row_count:
    raise ValueError("Output is not one row per CDCID.")

if duplicate_output_cdcids > 0:
    raise ValueError(
        "Duplicate CDCIDs detected in outbreak_etiology_summary."
    )

if outbreaks_without_salmonella > 0:
    raise ValueError(
        "One or more outbreaks do not contain a Salmonella "
        "GenEtiology row, contrary to the validated source profile."
    )

if represented_source_rows != input_row_count:
    raise ValueError(
        "Aggregated etiology_row_count does not reconcile "
        "to the GenEtiology source row count."
    )


# ============================================================
# 11. QUALITY SUMMARIES
# ============================================================

print("===== SEROTYPE COUNT DISTRIBUTION =====")

final_df.groupBy(
    "salmonella_serotype_count"
).agg(
    F.count("*").alias("outbreaks")
).orderBy(
    "salmonella_serotype_count"
).show(
    100,
    truncate=False,
)

print("===== KNOWN SEROTYPE COUNT DISTRIBUTION =====")

final_df.groupBy(
    "salmonella_known_serotype_count"
).agg(
    F.count("*").alias("outbreaks")
).orderBy(
    "salmonella_known_serotype_count"
).show(
    100,
    truncate=False,
)

print("===== CO-ETIOLOGY SUMMARY =====")

final_df.groupBy(
    "has_non_salmonella_coetiology"
).agg(
    F.count("*").alias("outbreaks")
).orderBy(
    "has_non_salmonella_coetiology"
).show(
    10,
    truncate=False,
)

print("===== SAMPLE MULTI-SEROTYPE OUTBREAKS =====")

final_df.filter(
    F.col("has_multiple_salmonella_serotypes") == F.lit(True)
).select(
    "cdcid",
    "salmonella_serotype_names",
    "salmonella_serotype_count",
    "salmonella_known_serotype_count",
    "has_non_salmonella_coetiology",
    "non_salmonella_genera",
).orderBy(
    F.desc("salmonella_known_serotype_count"),
    "cdcid",
).show(
    50,
    truncate=False,
)


# ============================================================
# 12. WRITE OUTPUT
# ============================================================

print("===== WRITING OUTBREAK ETIOLOGY SUMMARY =====")

(
    final_df
    .write
    .mode("overwrite")
    .parquet(OUTPUT_PATH)
)

print("Successfully wrote outbreak_etiology_summary to:")
print(OUTPUT_PATH)

job.commit()
