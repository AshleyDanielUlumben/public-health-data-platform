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

BRIDGE_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_bridge/"
)

NORS_DATABASE = "public_health_staged"
NORS_TABLE = "nors_main_outbreaks"

REFERENCE_DATABASE = "public_health_reference"
REFERENCE_TABLE = "dim_county_geography"

OUTPUT_PATH = (
    "s3://ulumben-public-health-de-lab-2026/"
    "processed/public_health/"
    "outbreak_exposure_county_multistate_geocoded/"
)


# ============================================================
# 3. STATE / TERRITORY NORMALIZATION MAP
# ============================================================

STATE_NAME_TO_ABBR = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "district of columbia": "DC",
    "washington dc": "DC",
    "washington, dc": "DC",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
    "puerto rico": "PR",
    "guam": "GU",
    "american samoa": "AS",
    "northern mariana islands": "MP",
    "commonwealth of the northern mariana islands": "MP",
    "u.s. virgin islands": "VI",
    "us virgin islands": "VI",
    "virgin islands": "VI",
}

mapping_entries = []
for full_name, abbreviation in STATE_NAME_TO_ABBR.items():
    mapping_entries.extend([F.lit(full_name), F.lit(abbreviation)])

state_map = F.create_map(*mapping_entries)


# ============================================================
# 4. READ INPUTS
# ============================================================

print("===== READING OUTBREAK-COUNTY BRIDGE =====")
bridge_df = spark.read.parquet(BRIDGE_PATH)
print("All bridge rows:", bridge_df.count())

print("===== READING NORSMAIN =====")
nors_df = (
    glueContext.create_dynamic_frame
    .from_catalog(
        database=NORS_DATABASE,
        table_name=NORS_TABLE,
    )
    .toDF()
)
print("NORSMain rows:", nors_df.count())

print("===== READING COUNTY GEOGRAPHY DIMENSION =====")
geo_df = (
    glueContext.create_dynamic_frame
    .from_catalog(
        database=REFERENCE_DATABASE,
        table_name=REFERENCE_TABLE,
    )
    .toDF()
)
print("Geography dimension rows:", geo_df.count())


# ============================================================
# 5. KEEP ONLY MULTISTATE CANDIDATE ASSOCIATIONS
# ============================================================

multistate_bridge = bridge_df.filter(
    F.col("resolution_status") == F.lit("multistate_candidate")
)

input_count = multistate_bridge.count()
input_outbreak_count = multistate_bridge.select("cdcid").distinct().count()

print("Multistate candidate input rows:", input_count)
print("Multistate candidate outbreaks:", input_outbreak_count)


# ============================================================
# 6. VALIDATE CANDIDATE STATE ARRAYS
# ============================================================

candidate_array_problems = multistate_bridge.filter(
    F.col("candidate_states").isNull()
    | (F.size(F.col("candidate_states")) == 0)
    | (
        F.size(F.col("candidate_states"))
        != F.col("exposure_state_count")
    )
)

candidate_array_problem_count = candidate_array_problems.count()
print("Rows with invalid candidate state arrays:", candidate_array_problem_count)

if candidate_array_problem_count > 0:
    candidate_array_problems.select(
        "cdcid",
        "county",
        "candidate_states",
        "exposure_state_count",
    ).show(100, truncate=False)

    raise ValueError(
        "candidate_states does not agree with exposure_state_count "
        "for one or more rows."
    )


# ============================================================
# 7. ATTACH OUTBREAK YEAR
# ============================================================

nors_year = nors_df.select(
    F.col("cdcid"),
    F.col("yearfirstill").cast("int").alias("yearfirstill"),
)

base = multistate_bridge.join(
    nors_year,
    on="cdcid",
    how="left",
)

missing_year_count = base.filter(F.col("yearfirstill").isNull()).count()
print("Rows missing yearfirstill:", missing_year_count)

if missing_year_count > 0:
    raise ValueError(
        "Some multistate outbreak-county rows do not have yearfirstill."
    )


# ============================================================
# 8. NORMALIZE COUNTY NAME
# ============================================================

base = (
    base
    .withColumn(
        "county_match_name",
        F.lower(F.trim(F.col("county"))),
    )
    .withColumn(
        "county_match_name",
        F.translate(
            F.col("county_match_name"),
            "áéíóúüñÁÉÍÓÚÜÑ",
            "aeiouunAEIOUUN",
        ),
    )
    .withColumn(
        "county_match_name",
        F.regexp_replace(F.col("county_match_name"), r"[.'’]", ""),
    )
    .withColumn(
        "county_match_name",
        F.regexp_replace(F.col("county_match_name"), r"\s+", " "),
    )
    .withColumn(
        "county_match_name",
        F.regexp_replace(
            F.col("county_match_name"),
            (
                r" (city and borough"
                r"|census area"
                r"|municipality"
                r"|municipio"
                r"|borough"
                r"|parish"
                r"|county)$"
            ),
            "",
        ),
    )
    .withColumn(
        "county_match_name",
        F.trim(F.col("county_match_name")),
    )
    .withColumn(
        "county_compact_name",
        F.regexp_replace(F.col("county_match_name"), r"[^a-z0-9]", ""),
    )
)


# ============================================================
# 9. CREATE STABLE ASSOCIATION ID
# ============================================================

base = base.withColumn(
    "association_id",
    F.sha2(
        F.concat_ws(
            "||",
            F.col("cdcid").cast("string"),
            F.coalesce(F.col("location_role"), F.lit("")),
            F.coalesce(F.col("county"), F.lit("")),
            F.coalesce(F.col("resolution_status"), F.lit("")),
        ),
        256,
    ),
)

duplicate_association_ids = (
    base.groupBy("association_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print("Duplicate association IDs before explode:", duplicate_association_ids)

if duplicate_association_ids > 0:
    raise ValueError(
        "Duplicate association_id values detected before multistate matching."
    )


# ============================================================
# 10. TEMPORARILY EXPLODE CANDIDATE STATES
# ============================================================

candidate_rows = base.select(
    "*",
    F.explode(F.col("candidate_states")).alias("candidate_state_name"),
)

candidate_row_count = candidate_rows.count()
expected_candidate_row_count = (
    base.select(
        F.sum(F.size(F.col("candidate_states"))).alias("expected_rows")
    )
    .first()["expected_rows"]
)

print("Exploded candidate rows:", candidate_row_count)
print("Expected exploded candidate rows:", expected_candidate_row_count)

if candidate_row_count != expected_candidate_row_count:
    raise ValueError(
        "Candidate-state explode changed the expected row count."
    )


# ============================================================
# 11. NORMALIZE EACH CANDIDATE STATE
# ============================================================

candidate_rows = (
    candidate_rows
    .withColumn(
        "candidate_state_normalized",
        F.lower(F.trim(F.col("candidate_state_name"))),
    )
    .withColumn(
        "candidate_state_abbr",
        F.when(
            F.length(F.trim(F.col("candidate_state_name"))) == 2,
            F.upper(F.trim(F.col("candidate_state_name"))),
        ).otherwise(
            F.element_at(state_map, F.col("candidate_state_normalized"))
        ),
    )
)

missing_candidate_state_abbr = candidate_rows.filter(
    F.col("candidate_state_abbr").isNull()
)
missing_candidate_state_abbr_count = missing_candidate_state_abbr.count()

print(
    "Exploded rows missing candidate_state_abbr:",
    missing_candidate_state_abbr_count,
)

if missing_candidate_state_abbr_count > 0:
    missing_candidate_state_abbr.select(
        "cdcid",
        "county",
        "candidate_state_name",
    ).distinct().show(100, truncate=False)

    raise ValueError(
        "One or more candidate state names could not be normalized."
    )


# ============================================================
# 12. ASSIGN REFERENCE SOURCE + HISTORICAL PERIOD
# ============================================================

is_island_area = F.col("candidate_state_abbr").isin(
    "PR",
    "GU",
    "AS",
    "MP",
    "VI",
)

candidate_rows = (
    candidate_rows
    .withColumn(
        "candidate_reference_source",
        F.when(
            is_island_area,
            F.lit("puerto_rico_island_areas"),
        ).otherwise(
            F.lit("state_county")
        ),
    )
    .withColumn(
        "candidate_reference_period",
        F.when(
            is_island_area
            & F.col("yearfirstill").between(2008, 2016),
            F.lit("2008_2016"),
        )
        .when(
            is_island_area
            & F.col("yearfirstill").between(2017, 2021),
            F.lit("2017_2021"),
        )
        .when(
            (~is_island_area)
            & F.col("yearfirstill").between(1998, 2001),
            F.lit("1996_2001"),
        )
        .when(
            (~is_island_area)
            & F.col("yearfirstill").between(2002, 2011),
            F.lit("2002_2011"),
        )
        .when(
            (~is_island_area)
            & F.col("yearfirstill").between(2012, 2016),
            F.lit("2012_2016"),
        )
        .when(
            (~is_island_area)
            & F.col("yearfirstill").between(2017, 2021),
            F.lit("2017_2021"),
        )
        .otherwise(F.lit(None).cast("string")),
    )
)

missing_reference_period_count = candidate_rows.filter(
    F.col("candidate_reference_period").isNull()
).count()

print(
    "Exploded rows missing reference period:",
    missing_reference_period_count,
)


# ============================================================
# 13. PREPARE GEOGRAPHY DIMENSION
# ============================================================

geo_lookup = (
    geo_df
    .filter(F.col("is_statewide_record") == F.lit(False))
    .select(
        F.col("reference_source"),
        F.col("reference_period"),
        F.upper(F.trim(F.col("state_abbr"))).alias("lookup_state_abbr"),
        F.lower(F.trim(F.col("county_base_name"))).alias(
            "lookup_county_name"
        ),
        F.regexp_replace(
            F.lower(F.trim(F.col("county_base_name"))),
            r"[^a-z0-9]",
            "",
        ).alias("lookup_compact_name"),
        F.col("state_fips"),
        F.col("county_fips"),
        F.col("county_geoid"),
        F.col("county_name_official"),
        F.col("geography_type"),
    )
)


# ============================================================
# 14. SAFE EXACT LOOKUP
# ============================================================

exact_key_counts = (
    geo_lookup
    .groupBy(
        "reference_source",
        "reference_period",
        "lookup_state_abbr",
        "lookup_county_name",
    )
    .agg(
        F.countDistinct("county_geoid").alias("possible_geoid_count")
    )
)

ambiguous_exact_key_count = exact_key_counts.filter(
    F.col("possible_geoid_count") > 1
).count()

print("Ambiguous exact geography keys:", ambiguous_exact_key_count)

safe_exact_keys = (
    exact_key_counts
    .filter(F.col("possible_geoid_count") == 1)
    .drop("possible_geoid_count")
)

safe_exact_lookup = geo_lookup.join(
    safe_exact_keys,
    on=[
        "reference_source",
        "reference_period",
        "lookup_state_abbr",
        "lookup_county_name",
    ],
    how="inner",
)


# ============================================================
# 15. PASS 1 - EXACT NORMALIZED COUNTY MATCH
# ============================================================

pass1 = (
    candidate_rows.alias("c")
    .join(
        safe_exact_lookup.alias("g"),
        (
            (
                F.col("c.candidate_reference_source")
                == F.col("g.reference_source")
            )
            & (
                F.col("c.candidate_reference_period")
                == F.col("g.reference_period")
            )
            & (
                F.col("c.candidate_state_abbr")
                == F.col("g.lookup_state_abbr")
            )
            & (
                F.col("c.county_match_name")
                == F.col("g.lookup_county_name")
            )
        ),
        how="left",
    )
    .select(
        "c.*",
        F.col("g.state_fips").alias("p1_state_fips"),
        F.col("g.county_fips").alias("p1_county_fips"),
        F.col("g.county_geoid").alias("p1_county_geoid"),
        F.col("g.county_name_official").alias(
            "p1_county_name_official"
        ),
        F.col("g.geography_type").alias("p1_geography_type"),
    )
)


# ============================================================
# 16. PASS 2 - VIRGINIA INDEPENDENT CITY MATCH
# ============================================================

pass1 = pass1.withColumn(
    "va_lookup_name",
    F.when(
        F.col("p1_county_geoid").isNull()
        & (F.col("candidate_state_abbr") == F.lit("VA")),
        F.concat(
            F.col("county_match_name"),
            F.lit(" city"),
        ),
    ),
)

pass2 = (
    pass1.alias("c")
    .join(
        safe_exact_lookup.alias("v"),
        (
            F.col("c.p1_county_geoid").isNull()
            & (F.col("c.candidate_state_abbr") == F.lit("VA"))
            & (
                F.col("c.candidate_reference_source")
                == F.col("v.reference_source")
            )
            & (
                F.col("c.candidate_reference_period")
                == F.col("v.reference_period")
            )
            & (
                F.col("c.candidate_state_abbr")
                == F.col("v.lookup_state_abbr")
            )
            & (
                F.col("c.va_lookup_name")
                == F.col("v.lookup_county_name")
            )
        ),
        how="left",
    )
    .select(
        "c.*",
        F.col("v.state_fips").alias("p2_state_fips"),
        F.col("v.county_fips").alias("p2_county_fips"),
        F.col("v.county_geoid").alias("p2_county_geoid"),
        F.col("v.county_name_official").alias(
            "p2_county_name_official"
        ),
        F.col("v.geography_type").alias("p2_geography_type"),
    )
)


# ============================================================
# 17. SAFE COMPACT-NAME LOOKUP
# ============================================================

compact_key_counts = (
    geo_lookup
    .groupBy(
        "reference_source",
        "reference_period",
        "lookup_state_abbr",
        "lookup_compact_name",
    )
    .agg(
        F.countDistinct("county_geoid").alias("possible_geoid_count")
    )
)

ambiguous_compact_key_count = compact_key_counts.filter(
    F.col("possible_geoid_count") > 1
).count()

print("Ambiguous compact geography keys:", ambiguous_compact_key_count)

safe_compact_keys = (
    compact_key_counts
    .filter(F.col("possible_geoid_count") == 1)
    .drop("possible_geoid_count")
)

safe_compact_lookup = geo_lookup.join(
    safe_compact_keys,
    on=[
        "reference_source",
        "reference_period",
        "lookup_state_abbr",
        "lookup_compact_name",
    ],
    how="inner",
)


# ============================================================
# 18. PASS 3 - UNIQUE COMPACT-NAME MATCH
# ============================================================

pass3 = (
    pass2.alias("c")
    .join(
        safe_compact_lookup.alias("g"),
        (
            F.col("c.p1_county_geoid").isNull()
            & F.col("c.p2_county_geoid").isNull()
            & (
                F.col("c.candidate_reference_source")
                == F.col("g.reference_source")
            )
            & (
                F.col("c.candidate_reference_period")
                == F.col("g.reference_period")
            )
            & (
                F.col("c.candidate_state_abbr")
                == F.col("g.lookup_state_abbr")
            )
            & (
                F.col("c.county_compact_name")
                == F.col("g.lookup_compact_name")
            )
        ),
        how="left",
    )
    .select(
        "c.*",
        F.col("g.state_fips").alias("p3_state_fips"),
        F.col("g.county_fips").alias("p3_county_fips"),
        F.col("g.county_geoid").alias("p3_county_geoid"),
        F.col("g.county_name_official").alias(
            "p3_county_name_official"
        ),
        F.col("g.geography_type").alias("p3_geography_type"),
    )
)


# ============================================================
# 19. COLLAPSE MATCH PASSES PER CANDIDATE STATE
# ============================================================

candidate_matches = (
    pass3
    .withColumn(
        "candidate_state_fips",
        F.coalesce(
            F.col("p1_state_fips"),
            F.col("p2_state_fips"),
            F.col("p3_state_fips"),
        ),
    )
    .withColumn(
        "candidate_county_fips",
        F.coalesce(
            F.col("p1_county_fips"),
            F.col("p2_county_fips"),
            F.col("p3_county_fips"),
        ),
    )
    .withColumn(
        "candidate_county_geoid",
        F.coalesce(
            F.col("p1_county_geoid"),
            F.col("p2_county_geoid"),
            F.col("p3_county_geoid"),
        ),
    )
    .withColumn(
        "candidate_county_name_official",
        F.coalesce(
            F.col("p1_county_name_official"),
            F.col("p2_county_name_official"),
            F.col("p3_county_name_official"),
        ),
    )
    .withColumn(
        "candidate_geography_type",
        F.coalesce(
            F.col("p1_geography_type"),
            F.col("p2_geography_type"),
            F.col("p3_geography_type"),
        ),
    )
    .withColumn(
        "candidate_name_match_method",
        F.when(
            F.col("p1_county_geoid").isNotNull(),
            F.lit("historical_period_state_county_name"),
        )
        .when(
            F.col("p2_county_geoid").isNotNull(),
            F.lit("independent_city_county_equivalent_match"),
        )
        .when(
            F.col("p3_county_geoid").isNotNull(),
            F.lit("unique_compact_name_match"),
        )
        .otherwise(F.lit(None).cast("string")),
    )
)

candidate_match_row_count = candidate_matches.count()
print("Candidate rows after geography lookup:", candidate_match_row_count)

if candidate_match_row_count != candidate_row_count:
    raise ValueError(
        "Geography lookup changed the exploded candidate-state row count."
    )


# ============================================================
# 20. COLLAPSE BACK TO ONE ROW PER ORIGINAL ASSOCIATION
# ============================================================

candidate_summary = (
    candidate_matches
    .groupBy("association_id")
    .agg(
        F.array_sort(
            F.collect_set(F.col("candidate_state_abbr"))
        ).alias("candidate_state_abbrs"),
        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("candidate_county_geoid").isNotNull(),
                    F.col("candidate_state_abbr"),
                )
            )
        ).alias("matched_candidate_states"),
        F.array_sort(
            F.collect_set(
                F.when(
                    F.col("candidate_county_geoid").isNotNull(),
                    F.col("candidate_county_geoid"),
                )
            )
        ).alias("candidate_geoids"),
    )
    .withColumn(
        "candidate_match_count",
        F.size(F.col("candidate_geoids")),
    )
    .withColumn(
        "unique_candidate_geoid",
        F.when(
            F.col("candidate_match_count") == 1,
            F.element_at(F.col("candidate_geoids"), 1),
        ),
    )
)


# ============================================================
# 21. UNIQUE MATCH DETAILS
# ============================================================

match_detail = (
    candidate_matches
    .filter(F.col("candidate_county_geoid").isNotNull())
    .select(
        F.col("association_id"),
        F.col("candidate_state_abbr").alias("resolved_state_abbr"),
        F.col("candidate_reference_source").alias(
            "resolved_reference_source"
        ),
        F.col("candidate_reference_period").alias(
            "resolved_reference_period"
        ),
        F.col("candidate_state_fips").alias("resolved_state_fips"),
        F.col("candidate_county_fips").alias("resolved_county_fips"),
        F.col("candidate_county_geoid").alias("resolved_county_geoid"),
        F.col("candidate_county_name_official").alias(
            "resolved_county_name_official"
        ),
        F.col("candidate_geography_type").alias(
            "resolved_geography_type"
        ),
        F.col("candidate_name_match_method").alias(
            "resolved_name_match_method"
        ),
    )
)


# ============================================================
# 22. JOIN SUMMARY BACK TO ORIGINAL ASSOCIATIONS
# ============================================================

resolved = (
    base.alias("b")
    .join(
        candidate_summary.alias("s"),
        F.col("b.association_id") == F.col("s.association_id"),
        how="left",
    )
    .join(
        match_detail.alias("m"),
        (
            (F.col("b.association_id") == F.col("m.association_id"))
            & (F.col("s.candidate_match_count") == 1)
            & (
                F.col("s.unique_candidate_geoid")
                == F.col("m.resolved_county_geoid")
            )
        ),
        how="left",
    )
)


# ============================================================
# 23. ASSIGN FINAL STATUS + METHOD
# ============================================================

resolved = (
    resolved
    .withColumn(
        "geography_match_status",
        F.when(
            F.col("s.candidate_match_count") == 1,
            F.lit("matched"),
        )
        .when(
            F.col("s.candidate_match_count") > 1,
            F.lit("multistate_ambiguous"),
        )
        .otherwise(F.lit("unmatched")),
    )
    .withColumn(
        "geography_match_method",
        F.when(
            F.col("s.candidate_match_count") == 1,
            F.lit("unique_candidate_state_county_match"),
        ).otherwise(F.lit(None).cast("string")),
    )
    .withColumn(
        "geography_resolution_note",
        F.when(
            F.col("s.candidate_match_count") == 1,
            F.lit(
                "County matched an authoritative geography "
                "in exactly one of the outbreak candidate states."
            ),
        )
        .when(
            F.col("s.candidate_match_count") > 1,
            F.lit(
                "County name matched authoritative geographies "
                "in more than one outbreak candidate state; "
                "no single state/GEOID was assigned."
            ),
        )
        .otherwise(
            F.lit(
                "County name did not match an authoritative "
                "geography in any outbreak candidate state."
            )
        ),
    )
)


# ============================================================
# 24. FINAL OUTPUT SCHEMA
# ============================================================

final_df = resolved.select(
    F.col("b.association_id").alias("association_id"),
    F.col("b.cdcid").alias("cdcid"),
    F.col("b.yearfirstill").alias("yearfirstill"),
    F.col("b.location_role").alias("location_role"),
    F.col("b.state").alias("source_state"),
    F.col("b.county").alias("source_county"),
    F.col("b.candidate_states").alias("candidate_states"),
    F.col("s.candidate_state_abbrs").alias("candidate_state_abbrs"),
    F.col("b.exposure_state_count").alias("exposure_state_count"),
    F.col("m.resolved_reference_source").alias("reference_source"),
    F.col("m.resolved_reference_period").alias("reference_period"),
    F.col("m.resolved_state_abbr").alias("state_abbr"),
    F.col("m.resolved_state_fips").alias("state_fips"),
    F.col("m.resolved_county_fips").alias("county_fips"),
    F.col("m.resolved_county_geoid").alias("county_geoid"),
    F.col("m.resolved_county_name_official").alias(
        "county_name_official"
    ),
    F.col("m.resolved_geography_type").alias("geography_type"),
    F.col("b.county_match_name").alias("county_match_name"),
    F.col("b.county_compact_name").alias("county_compact_name"),
    F.col("s.matched_candidate_states").alias(
        "matched_candidate_states"
    ),
    F.col("s.candidate_geoids").alias("candidate_geoids"),
    F.col("s.candidate_match_count").alias("candidate_match_count"),
    F.col("m.resolved_name_match_method").alias(
        "candidate_name_match_method"
    ),
    F.col("geography_match_status"),
    F.col("geography_match_method"),
    F.col("geography_resolution_note"),
    F.col("b.resolution_status").alias("source_resolution_status"),
    F.col("b.source_county_record_count").alias(
        "source_county_record_count"
    ),
    F.current_timestamp().alias("_geocoded_at"),
)


# ============================================================
# 25. FINAL VALIDATIONS
# ============================================================

output_count = final_df.count()

print("Input multistate bridge rows:", input_count)
print("Output multistate geocoded rows:", output_count)

if output_count != input_count:
    raise ValueError(
        "Multistate geography resolution changed the logical association row count."
    )


duplicate_output_associations = (
    final_df
    .groupBy("association_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print(
    "Duplicate association IDs after resolution:",
    duplicate_output_associations,
)

if duplicate_output_associations > 0:
    raise ValueError(
        "Duplicate association_id values detected after multistate geography resolution."
    )


invalid_matched_rows = (
    final_df
    .filter(F.col("geography_match_status") == F.lit("matched"))
    .filter(
        F.col("state_fips").isNull()
        | F.col("county_fips").isNull()
        | F.col("county_geoid").isNull()
        | (F.length(F.col("state_fips")) != 2)
        | (F.length(F.col("county_fips")) != 3)
        | (F.length(F.col("county_geoid")) != 5)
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

print("Invalid matched GEOID rows:", invalid_matched_rows)

if invalid_matched_rows > 0:
    raise ValueError(
        "Matched multistate geography records contain invalid FIPS/GEOID values."
    )


invalid_status_assignment = (
    final_df
    .filter(
        (
            (F.col("geography_match_status") == F.lit("matched"))
            & (F.col("candidate_match_count") != 1)
        )
        | (
            (
                F.col("geography_match_status")
                == F.lit("multistate_ambiguous")
            )
            & (F.col("candidate_match_count") <= 1)
        )
        | (
            (F.col("geography_match_status") == F.lit("unmatched"))
            & (F.col("candidate_match_count") != 0)
        )
    )
    .count()
)

print("Rows with inconsistent match status:", invalid_status_assignment)

if invalid_status_assignment > 0:
    raise ValueError(
        "Multistate geography status is inconsistent with candidate_match_count."
    )


# ============================================================
# 26. MATCH SUMMARIES
# ============================================================

print("===== MULTISTATE GEOGRAPHY MATCH SUMMARY =====")

final_df.groupBy(
    "geography_match_status"
).agg(
    F.count("*").alias("county_associations"),
    F.countDistinct("cdcid").alias("outbreaks"),
    F.countDistinct("county_geoid").alias("unique_geoids"),
).orderBy(
    "geography_match_status"
).show(
    100,
    truncate=False,
)


print("===== CANDIDATE MATCH COUNT DISTRIBUTION =====")

final_df.groupBy(
    "candidate_match_count"
).agg(
    F.count("*").alias("county_associations"),
    F.countDistinct("cdcid").alias("outbreaks"),
).orderBy(
    "candidate_match_count"
).show(
    100,
    truncate=False,
)


print("===== AMBIGUOUS / UNMATCHED MULTISTATE ASSOCIATIONS =====")

final_df.filter(
    F.col("geography_match_status") != F.lit("matched")
).select(
    "cdcid",
    "yearfirstill",
    "source_county",
    "candidate_states",
    "matched_candidate_states",
    "candidate_geoids",
    "candidate_match_count",
    "geography_match_status",
    "geography_resolution_note",
).orderBy(
    "cdcid",
    "source_county",
).show(
    200,
    truncate=False,
)


# ============================================================
# 27. WRITE OUTPUT
# ============================================================

(
    final_df
    .write
    .mode("overwrite")
    .partitionBy("geography_match_status")
    .parquet(OUTPUT_PATH)
)

print("Successfully wrote multistate geocoded output to:")
print(OUTPUT_PATH)

job.commit()
