import sys

from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job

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
    "outbreak_exposure_county_geocoded/"
)


# ============================================================
# 3. STATE NORMALIZATION MAP
# ============================================================

state_name_to_abbr = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "washington dc": "DC",
    "washington, dc": "DC",
    "district of columbia": "DC",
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
for full_name, abbreviation in state_name_to_abbr.items():
    mapping_entries.extend([F.lit(full_name), F.lit(abbreviation)])

state_map = F.create_map(*mapping_entries)


# ============================================================
# 4. READ INPUTS
# ============================================================

print("===== READING BRIDGE =====")

bridge_df = spark.read.parquet(BRIDGE_PATH)

print("Bridge rows:", bridge_df.count())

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
# 5. KEEP SINGLE-STATE RESOLVED ASSOCIATIONS
# ============================================================

resolved_bridge = (
    bridge_df
    .filter(F.col("resolution_status") == "single_state_resolved")
)

resolved_bridge_count = resolved_bridge.count()

print(
    "Single-state resolved input rows:",
    resolved_bridge_count,
)


# ============================================================
# 6. ATTACH OUTBREAK YEAR
# ============================================================

nors_year = (
    nors_df
    .select(
        F.col("cdcid"),
        F.col("yearfirstill")
        .cast("int")
        .alias("yearfirstill"),
    )
)

outbreak_geo = (
    resolved_bridge
    .join(
        nors_year,
        on="cdcid",
        how="left",
    )
)

missing_year_count = (
    outbreak_geo
    .filter(F.col("yearfirstill").isNull())
    .count()
)

print("Rows missing yearfirstill:", missing_year_count)

if missing_year_count > 0:
    raise ValueError(
        "Some resolved outbreak-county rows do not have yearfirstill."
    )


# ============================================================
# 7. NORMALIZE STATE FIRST
# ============================================================

outbreak_geo = (
    outbreak_geo
    .withColumn(
        "state_normalized",
        F.lower(F.trim(F.col("state"))),
    )
    .withColumn(
        "state_abbr_match",
        F.when(
            F.length(F.trim(F.col("state"))) == 2,
            F.upper(F.trim(F.col("state"))),
        ).otherwise(
            F.element_at(
                state_map,
                F.col("state_normalized"),
            )
        ),
    )
)

missing_state_count = (
    outbreak_geo
    .filter(F.col("state_abbr_match").isNull())
    .count()
)

print(
    "Rows missing normalized state abbreviation:",
    missing_state_count,
)


# ============================================================
# 8. NORMALIZE COUNTY
# ============================================================

outbreak_geo = (
    outbreak_geo
    .withColumn(
        "county_match_name",
        F.lower(F.trim(F.col("county"))),
    )
    .withColumn(
        "county_match_name",
        F.translate(
            F.col("county_match_name"),
            "áéíóúüñ",
            "aeiouun",
        ),
    )
    .withColumn(
        "county_match_name",
        F.regexp_replace(
            F.col("county_match_name"),
            r"[.'’]",
            "",
        ),
    )
    .withColumn(
        "county_match_name",
        F.regexp_replace(
            F.col("county_match_name"),
            r"\s+",
            " ",
        ),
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
        F.regexp_replace(
            F.col("county_match_name"),
            r"[^a-z0-9]",
            "",
        ),
    )
)


# ============================================================
# 9. ASSIGN REFERENCE SOURCE + HISTORICAL PERIOD
# ============================================================

is_island_area = (
    F.col("state_abbr_match")
    .isin("PR", "GU", "AS", "MP", "VI")
)

outbreak_geo = (
    outbreak_geo
    .withColumn(
        "reference_source",
        F.when(
            is_island_area,
            F.lit("puerto_rico_island_areas"),
        ).otherwise(
            F.lit("state_county")
        ),
    )
    .withColumn(
        "reference_period",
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
        .otherwise(
            F.lit(None).cast("string")
        ),
    )
)

print("===== REFERENCE PERIOD SUMMARY =====")

outbreak_geo.groupBy(
    "reference_source",
    "reference_period",
).count().orderBy(
    "reference_source",
    "reference_period",
).show(
    100,
    truncate=False,
)


# ============================================================
# 10. CREATE STABLE ASSOCIATION ID
# ============================================================

outbreak_geo = (
    outbreak_geo
    .withColumn(
        "association_id",
        F.sha2(
            F.concat_ws(
                "||",
                F.col("cdcid").cast("string"),
                F.coalesce(F.col("state"), F.lit("")),
                F.coalesce(F.col("county"), F.lit("")),
            ),
            256,
        ),
    )
)

duplicate_association_ids = (
    outbreak_geo
    .groupBy("association_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

if duplicate_association_ids > 0:
    raise ValueError(
        "Duplicate association_id values detected before geography matching."
    )


# ============================================================
# 11. PREPARE GEOGRAPHY LOOKUP
# ============================================================

geo_lookup = (
    geo_df
    .filter(F.col("is_statewide_record") == F.lit(False))
    .select(
        F.col("reference_source"),
        F.col("reference_period"),
        F.upper(
            F.trim(F.col("state_abbr"))
        ).alias("lookup_state_abbr"),
        F.lower(
            F.trim(F.col("county_base_name"))
        ).alias("lookup_county_name"),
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
# 12. BUILD SAFE EXACT LOOKUP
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
        F.countDistinct("county_geoid")
        .alias("possible_geoid_count")
    )
)

ambiguous_exact_keys = (
    exact_key_counts
    .filter(F.col("possible_geoid_count") > 1)
)

print(
    "Ambiguous exact geography lookup keys:",
    ambiguous_exact_keys.count(),
)

safe_exact_keys = (
    exact_key_counts
    .filter(F.col("possible_geoid_count") == 1)
    .drop("possible_geoid_count")
)

safe_exact_lookup = (
    geo_lookup
    .join(
        safe_exact_keys,
        on=[
            "reference_source",
            "reference_period",
            "lookup_state_abbr",
            "lookup_county_name",
        ],
        how="inner",
    )
)


# ============================================================
# 13. PASS 1 - STANDARD EXACT NORMALIZED MATCH
# ============================================================

pass1 = (
    outbreak_geo.alias("o")
    .join(
        safe_exact_lookup.alias("g"),
        (
            (F.col("o.reference_source") == F.col("g.reference_source"))
            & (F.col("o.reference_period") == F.col("g.reference_period"))
            & (F.col("o.state_abbr_match") == F.col("g.lookup_state_abbr"))
            & (F.col("o.county_match_name") == F.col("g.lookup_county_name"))
        ),
        how="left",
    )
    .select(
        "o.*",
        F.col("g.state_fips").alias("p1_state_fips"),
        F.col("g.county_fips").alias("p1_county_fips"),
        F.col("g.county_geoid").alias("p1_county_geoid"),
        F.col("g.county_name_official").alias("p1_county_name_official"),
        F.col("g.geography_type").alias("p1_geography_type"),
    )
)


# ============================================================
# 14. PASS 2 - VIRGINIA INDEPENDENT CITY MATCH
# ============================================================

pass1 = pass1.withColumn(
    "va_lookup_name",
    F.when(
        (F.col("p1_county_geoid").isNull())
        & (F.col("state_abbr_match") == "VA"),
        F.concat(
            F.col("county_match_name"),
            F.lit(" city"),
        ),
    ),
)

pass2 = (
    pass1.alias("s")
    .join(
        safe_exact_lookup.alias("v"),
        (
            F.col("s.p1_county_geoid").isNull()
            & (F.col("s.state_abbr_match") == "VA")
            & (F.col("s.reference_source") == F.col("v.reference_source"))
            & (F.col("s.reference_period") == F.col("v.reference_period"))
            & (F.col("s.state_abbr_match") == F.col("v.lookup_state_abbr"))
            & (F.col("s.va_lookup_name") == F.col("v.lookup_county_name"))
        ),
        how="left",
    )
    .select(
        "s.*",
        F.col("v.state_fips").alias("p2_state_fips"),
        F.col("v.county_fips").alias("p2_county_fips"),
        F.col("v.county_geoid").alias("p2_county_geoid"),
        F.col("v.county_name_official").alias("p2_county_name_official"),
        F.col("v.geography_type").alias("p2_geography_type"),
    )
)


# ============================================================
# 15. BUILD SAFE COMPACT-NAME LOOKUP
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
        F.countDistinct("county_geoid")
        .alias("possible_geoid_count")
    )
)

safe_compact_keys = (
    compact_key_counts
    .filter(F.col("possible_geoid_count") == 1)
    .drop("possible_geoid_count")
)

safe_compact_lookup = (
    geo_lookup
    .join(
        safe_compact_keys,
        on=[
            "reference_source",
            "reference_period",
            "lookup_state_abbr",
            "lookup_compact_name",
        ],
        how="inner",
    )
)


# ============================================================
# 16. PASS 3 - UNIQUE COMPACT NAME MATCH
#
# Example:
# La Salle -> lasalle -> LaSalle County
# ============================================================

pass3 = (
    pass2.alias("s")
    .join(
        safe_compact_lookup.alias("c"),
        (
            F.col("s.p1_county_geoid").isNull()
            & F.col("s.p2_county_geoid").isNull()
            & (F.col("s.reference_source") == F.col("c.reference_source"))
            & (F.col("s.reference_period") == F.col("c.reference_period"))
            & (F.col("s.state_abbr_match") == F.col("c.lookup_state_abbr"))
            & (F.col("s.county_compact_name") == F.col("c.lookup_compact_name"))
        ),
        how="left",
    )
    .select(
        "s.*",
        F.col("c.state_fips").alias("p3_state_fips"),
        F.col("c.county_fips").alias("p3_county_fips"),
        F.col("c.county_geoid").alias("p3_county_geoid"),
        F.col("c.county_name_official").alias("p3_county_name_official"),
        F.col("c.geography_type").alias("p3_geography_type"),
    )
)


# ============================================================
# 17. PASS 4 - VERIFIED HISTORICAL EXCEPTION
#
# Miami-Dade County uses GEOID 12086 for the NORS
# 1999-2000 records being resolved here.
# ============================================================

is_miami_dade_exception = (
    F.col("p1_county_geoid").isNull()
    & F.col("p2_county_geoid").isNull()
    & F.col("p3_county_geoid").isNull()
    & (F.col("state_abbr_match") == "FL")
    & (F.col("county_match_name") == "miami-dade")
    & F.col("yearfirstill").between(1997, 2001)
)

resolved = (
    pass3
    .withColumn(
        "exception_state_fips",
        F.when(
            is_miami_dade_exception,
            F.lit("12"),
        ),
    )
    .withColumn(
        "exception_county_fips",
        F.when(
            is_miami_dade_exception,
            F.lit("086"),
        ),
    )
    .withColumn(
        "exception_county_geoid",
        F.when(
            is_miami_dade_exception,
            F.lit("12086"),
        ),
    )
    .withColumn(
        "exception_county_name_official",
        F.when(
            is_miami_dade_exception,
            F.lit("Miami-Dade County"),
        ),
    )
    .withColumn(
        "exception_geography_type",
        F.when(
            is_miami_dade_exception,
            F.lit("county_or_equivalent"),
        ),
    )
)


# ============================================================
# 18. COALESCE MATCH PASSES
# ============================================================

resolved = (
    resolved
    .withColumn(
        "state_fips_final",
        F.coalesce(
            F.col("p1_state_fips"),
            F.col("p2_state_fips"),
            F.col("p3_state_fips"),
            F.col("exception_state_fips"),
        ),
    )
    .withColumn(
        "county_fips_final",
        F.coalesce(
            F.col("p1_county_fips"),
            F.col("p2_county_fips"),
            F.col("p3_county_fips"),
            F.col("exception_county_fips"),
        ),
    )
    .withColumn(
        "county_geoid_final",
        F.coalesce(
            F.col("p1_county_geoid"),
            F.col("p2_county_geoid"),
            F.col("p3_county_geoid"),
            F.col("exception_county_geoid"),
        ),
    )
    .withColumn(
        "county_name_official_final",
        F.coalesce(
            F.col("p1_county_name_official"),
            F.col("p2_county_name_official"),
            F.col("p3_county_name_official"),
            F.col("exception_county_name_official"),
        ),
    )
    .withColumn(
        "geography_type_final",
        F.coalesce(
            F.col("p1_geography_type"),
            F.col("p2_geography_type"),
            F.col("p3_geography_type"),
            F.col("exception_geography_type"),
        ),
    )
    .withColumn(
        "geography_match_method",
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
        .when(
            F.col("exception_county_geoid").isNotNull(),
            F.lit("historical_geography_exception"),
        )
        .otherwise(
            F.lit(None).cast("string")
        ),
    )
)


# ============================================================
# 19. MATCH STATUS + NOTES
# ============================================================

is_known_guam_noncounty = (
    F.col("county_geoid_final").isNull()
    & (F.col("state_abbr_match") == "GU")
    & (F.col("county_match_name") == "chalan pago-ordot")
)

resolved = (
    resolved
    .withColumn(
        "geography_match_status",
        F.when(
            F.col("county_geoid_final").isNotNull(),
            F.lit("matched"),
        )
        .when(
            is_known_guam_noncounty,
            F.lit("non_county_geography"),
        )
        .otherwise(
            F.lit("unmatched"),
        ),
    )
    .withColumn(
        "geography_resolution_note",
        F.when(
            F.col("p2_county_geoid").isNotNull(),
            F.lit(
                "NORS county value matched to a Virginia "
                "independent city treated as a county equivalent."
            ),
        )
        .when(
            F.col("p3_county_geoid").isNotNull(),
            F.lit(
                "Resolved by unique compact county-name match "
                "within the same historical period and state."
            ),
        )
        .when(
            F.col("exception_county_geoid").isNotNull(),
            F.lit(
                "Verified historical Miami-Dade geography exception."
            ),
        )
        .when(
            is_known_guam_noncounty,
            F.lit(
                "Chalan Pago-Ordot is retained as source geography "
                "but is not assigned a county GEOID in this county-level bridge."
            ),
        )
        .otherwise(
            F.lit(None).cast("string")
        ),
    )
)


# ============================================================
# 20. FINAL OUTPUT
# ============================================================

final_df = (
    resolved
    .select(
        "association_id",
        "cdcid",
        "yearfirstill",
        "location_role",
        F.col("state").alias("source_state"),
        F.col("county").alias("source_county"),
        "reference_source",
        "reference_period",
        F.col("state_abbr_match").alias("state_abbr"),
        F.col("state_fips_final").alias("state_fips"),
        F.col("county_fips_final").alias("county_fips"),
        F.col("county_geoid_final").alias("county_geoid"),
        F.col("county_name_official_final").alias("county_name_official"),
        F.col("geography_type_final").alias("geography_type"),
        "county_match_name",
        "county_compact_name",
        "geography_match_status",
        "geography_match_method",
        "geography_resolution_note",
        F.col("resolution_status").alias("source_resolution_status"),
        "source_county_record_count",
        F.current_timestamp().alias("_geocoded_at"),
    )
)


# ============================================================
# 21. VALIDATIONS
# ============================================================

output_count = final_df.count()

print(
    "Input resolved bridge rows:",
    resolved_bridge_count,
)

print(
    "Output geocoded rows:",
    output_count,
)

if output_count != resolved_bridge_count:
    raise ValueError(
        "Geography resolution changed the row count. "
        "Possible join multiplication detected."
    )

duplicate_output_associations = (
    final_df
    .groupBy("association_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

if duplicate_output_associations > 0:
    raise ValueError(
        "Duplicate association_id values detected after geography resolution."
    )

bad_geoid_count = (
    final_df
    .filter(
        (F.col("geography_match_status") == "matched")
        & (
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
    )
    .count()
)

print("Invalid matched GEOID rows:", bad_geoid_count)

if bad_geoid_count > 0:
    raise ValueError(
        "Matched geography records contain invalid FIPS/GEOID values."
    )

print("===== GEOGRAPHY MATCH SUMMARY =====")

final_df.groupBy(
    "geography_match_status",
).agg(
    F.count("*").alias("rows"),
    F.countDistinct("cdcid").alias("outbreaks"),
    F.countDistinct("county_geoid").alias("unique_geoids"),
).orderBy(
    "geography_match_status",
).show(
    100,
    truncate=False,
)

print("===== MATCH METHOD SUMMARY =====")

final_df.groupBy(
    "geography_match_method",
).count().orderBy(
    F.desc("count"),
).show(
    100,
    truncate=False,
)

print("===== REMAINING UNMATCHED / NON-COUNTY EXAMPLES =====")

final_df.filter(
    F.col("geography_match_status") != "matched"
).select(
    "cdcid",
    "yearfirstill",
    "source_state",
    "source_county",
    "state_abbr",
    "county_match_name",
    "reference_source",
    "reference_period",
    "geography_match_status",
    "geography_resolution_note",
).show(
    100,
    truncate=False,
)


# ============================================================
# 22. WRITE OUTPUT
# ============================================================

(
    final_df
    .write
    .mode("overwrite")
    .partitionBy("geography_match_status")
    .parquet(OUTPUT_PATH)
)

job.commit()
