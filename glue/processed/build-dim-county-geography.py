import boto3
import pandas as pd
import re
import unicodedata

from io import BytesIO
from datetime import datetime, timezone


# ============================================================
# STATE / TERRITORY FIPS -> POSTAL ABBREVIATION
# ============================================================

STATE_FIPS_TO_ABBR = {
    "01": "AL",
    "02": "AK",
    "04": "AZ",
    "05": "AR",
    "06": "CA",
    "08": "CO",
    "09": "CT",
    "10": "DE",
    "11": "DC",
    "12": "FL",
    "13": "GA",
    "15": "HI",
    "16": "ID",
    "17": "IL",
    "18": "IN",
    "19": "IA",
    "20": "KS",
    "21": "KY",
    "22": "LA",
    "23": "ME",
    "24": "MD",
    "25": "MA",
    "26": "MI",
    "27": "MN",
    "28": "MS",
    "29": "MO",
    "30": "MT",
    "31": "NE",
    "32": "NV",
    "33": "NH",
    "34": "NJ",
    "35": "NM",
    "36": "NY",
    "37": "NC",
    "38": "ND",
    "39": "OH",
    "40": "OK",
    "41": "OR",
    "42": "PA",
    "44": "RI",
    "45": "SC",
    "46": "SD",
    "47": "TN",
    "48": "TX",
    "49": "UT",
    "50": "VT",
    "51": "VA",
    "53": "WA",
    "54": "WV",
    "55": "WI",
    "56": "WY",

    # U.S. territories / island areas.
    "60": "AS",   # American Samoa
    "66": "GU",   # Guam
    "69": "MP",   # Northern Mariana Islands
    "72": "PR",   # Puerto Rico
    "74": "UM",   # U.S. Minor Outlying Islands
    "78": "VI",   # U.S. Virgin Islands
}


# ============================================================
# 1. CONFIGURATION
# ============================================================

BUCKET = "ulumben-public-health-de-lab-2026"

REFERENCE_FILES = [
    {
        "reference_source": "state_county",
        "reference_period": "1996_2001",
        "valid_from_year": 1996,
        "valid_to_year": 2001,
        "key": (
            "raw/references/census_counties/state_county/"
            "1996_2001/1996_2001.txt"
        ),
    },
    {
        "reference_source": "state_county",
        "reference_period": "2002_2011",
        "valid_from_year": 2002,
        "valid_to_year": 2011,
        "key": (
            "raw/references/census_counties/state_county/"
            "2002_2011/2002_2011.txt"
        ),
    },
    {
        "reference_source": "state_county",
        "reference_period": "2012_2016",
        "valid_from_year": 2012,
        "valid_to_year": 2016,
        "key": (
            "raw/references/census_counties/state_county/"
            "2012_2016/2012_2016.txt"
        ),
    },
    {
        "reference_source": "state_county",
        "reference_period": "2017_2021",
        "valid_from_year": 2017,
        "valid_to_year": 2021,
        "key": (
            "raw/references/census_counties/state_county/"
            "2017_2021/2017_2021.txt"
        ),
    },
    {
        "reference_source": "puerto_rico_island_areas",
        "reference_period": "2008_2016",
        "valid_from_year": 2008,
        "valid_to_year": 2016,
        "key": (
            "raw/references/census_counties/puerto_rico_island_areas/"
            "2008_2016/2008_2016.txt"
        ),
    },
    {
        "reference_source": "puerto_rico_island_areas",
        "reference_period": "2017_2021",
        "valid_from_year": 2017,
        "valid_to_year": 2021,
        "key": (
            "raw/references/census_counties/puerto_rico_island_areas/"
            "2017_2021/2017_2021.txt"
        ),
    },
]

OUTPUT_KEY = (
    "processed/reference/"
    "dim_county_geography/"
    "dim_county_geography.parquet"
)


# ============================================================
# 2. AWS CLIENT
# ============================================================

s3 = boto3.client("s3")


# ============================================================
# 3. TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    """
    Normalize a geography name for matching while preserving
    the original official name in a separate column.

    Examples:
        "St. Louis County" -> "st louis county"
        "Mayagüez Municipio" -> "mayaguez municipio"
        "Bayamón Municipio" -> "bayamon municipio"
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    # Remove diacritical marks while retaining letters.
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        char
        for char in value
        if not unicodedata.combining(char)
    )

    value = value.lower()

    # Normalize punctuation that is inconsistently represented.
    value = value.replace(".", "")
    value = value.replace("'", "")
    value = value.replace("’", "")

    # Collapse repeated whitespace.
    value = re.sub(r"\s+", " ", value)

    return value


def create_base_county_name(value):
    """
    Build a normalized matching key by removing common
    county-equivalent suffixes.

    IMPORTANT:
    This field is only a matching key. The official Census
    geography name is retained separately.

    Examples:
        "Knox County" -> "knox"
        "Orleans Parish" -> "orleans"
        "Aguadilla Municipio" -> "aguadilla"

    "city" alone is deliberately NOT removed because Virginia
    independent cities need separate controlled matching logic.
    """

    value = normalize_text(value)

    if value is None:
        return None

    suffixes = [
        " city and borough",
        " census area",
        " municipality",
        " municipio",
        " borough",
        " parish",
        " county",
    ]

    for suffix in suffixes:
        if value.endswith(suffix):
            value = value[:-len(suffix)].strip()
            break

    return value


def get_geography_type(row):
    """
    Create a descriptive geography type for documentation and
    downstream matching/auditing.
    """

    state_fips = row["state_fips"]
    county_fips = row["county_fips"]

    name = normalize_text(
        row["county_name_official"]
    ) or ""

    if county_fips == "999":
        return "statewide_pseudo_record"

    if state_fips == "72":
        return "municipio"

    if state_fips == "11":
        return "district"

    if name.endswith(" city"):
        return "independent_city"

    if name.endswith(" parish"):
        return "parish"

    if name.endswith(" census area"):
        return "census_area"

    if name.endswith(" borough"):
        return "borough"

    if name.endswith(" municipality"):
        return "municipality"

    return "county_or_equivalent"


# ============================================================
# 4. ROBUST CENSUS TEXT READER
# ============================================================

def read_census_reference(
    raw_bytes,
    reference_source,
    reference_period,
):
    """
    Historical Census reference files are not all encoded the
    same way. Try several common encodings without modifying
    the raw source files.
    """

    encodings_to_try = [
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]

    last_error = None

    for encoding in encodings_to_try:
        try:
            df = pd.read_csv(
                BytesIO(raw_bytes),
                encoding=encoding,
                dtype=str,
            )

            print(
                f"{reference_source} | {reference_period}: "
                f"successfully decoded using {encoding}"
            )

            return df

        except UnicodeDecodeError as error:
            print(
                f"{reference_source} | {reference_period}: "
                f"encoding {encoding} failed."
            )
            print(error)
            last_error = error

    raise last_error


# ============================================================
# 5. SOURCE COLUMN STANDARDIZATION
# ============================================================

def standardize_source_columns(
    df,
    reference_source,
    reference_period,
):
    """
    Standardize the Census name column without changing raw data.

    Historical state/county files may use:
        ctyname
        county_name

    Puerto Rico / Island Areas files may use:
        name

    Everything is standardized internally to:
        ctyname
    """

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    # Only rename a source name column when ctyname does not
    # already exist. This avoids accidental duplicate columns.
    if "ctyname" not in df.columns:
        if "county_name" in df.columns:
            df = df.rename(
                columns={"county_name": "ctyname"}
            )
        elif "name" in df.columns:
            df = df.rename(
                columns={"name": "ctyname"}
            )

    expected_columns = {
        "fipstate",
        "fipscty",
        "ctyname",
    }

    actual_columns = set(df.columns)

    missing_columns = (
        expected_columns - actual_columns
    )

    if missing_columns:
        raise ValueError(
            f"{reference_source} | {reference_period} "
            f"is missing required columns: {missing_columns}. "
            f"Actual columns: {df.columns.tolist()}"
        )

    return df


# ============================================================
# 6. READ + STANDARDIZE EACH REFERENCE FILE
# ============================================================

frames = []

for ref in REFERENCE_FILES:

    reference_source = ref["reference_source"]
    reference_period = ref["reference_period"]

    print("\n")
    print("=" * 70)
    print(
        "Reading reference source: "
        f"{reference_source} | "
        f"period: {reference_period}"
    )
    print("=" * 70)

    print(
        f"Source: s3://{BUCKET}/{ref['key']}"
    )

    # --------------------------------------------------------
    # 6A. READ SOURCE OBJECT
    # --------------------------------------------------------

    obj = s3.get_object(
        Bucket=BUCKET,
        Key=ref["key"],
    )

    raw_bytes = obj["Body"].read()

    # --------------------------------------------------------
    # 6B. DECODE + READ SOURCE FILE
    # --------------------------------------------------------

    df = read_census_reference(
        raw_bytes=raw_bytes,
        reference_source=reference_source,
        reference_period=reference_period,
    )

    print(
        f"{reference_source} | {reference_period} "
        f"source columns:"
    )
    print(df.columns.tolist())

    print(
        f"{reference_source} | {reference_period} "
        f"source rows: {len(df)}"
    )

    # --------------------------------------------------------
    # 6C. STANDARDIZE SOURCE COLUMN NAMES
    # --------------------------------------------------------

    df = standardize_source_columns(
        df=df,
        reference_source=reference_source,
        reference_period=reference_period,
    )

    # --------------------------------------------------------
    # 6D. KEEP REQUIRED SOURCE FIELDS
    # --------------------------------------------------------

    df = df[
        [
            "fipstate",
            "fipscty",
            "ctyname",
        ]
    ].copy()

    # --------------------------------------------------------
    # 6E. CLEAN SOURCE VALUES
    # --------------------------------------------------------

    for column in [
        "fipstate",
        "fipscty",
        "ctyname",
    ]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    # --------------------------------------------------------
    # 6F. CREATE STANDARDIZED FIPS FIELDS
    # --------------------------------------------------------

    # FIPS fields remain strings so leading zeros are preserved.
    df["state_fips"] = (
        df["fipstate"]
        .str.zfill(2)
    )

    df["county_fips"] = (
        df["fipscty"]
        .str.zfill(3)
    )

    df["county_geoid"] = (
        df["state_fips"]
        + df["county_fips"]
    )

    # --------------------------------------------------------
    # 6G. CREATE OFFICIAL GEOGRAPHY NAME
    #
    # We do NOT require a comma in the source geography name.
    # State abbreviation is derived from state_fips.
    #
    # Supported examples:
    #   "Autauga County, AL"
    #   "Autauga County, Alabama"
    #   "Aguadilla Municipio"
    #   "Aguadilla Municipio, Puerto Rico"
    # --------------------------------------------------------

    df["county_name_official"] = (
        df["ctyname"]
        .astype("string")
        .str.strip()
    )

    # If the source appends a state/territory label after a
    # comma, remove that trailing label from the official
    # county/county-equivalent name.
    df["county_name_official"] = (
        df["county_name_official"]
        .str.replace(
            r",\s*[^,]+$",
            "",
            regex=True,
        )
        .str.strip()
    )

    missing_name_count = (
        df["county_name_official"]
        .isna()
        .sum()
    )

    if missing_name_count > 0:
        raise ValueError(
            f"{reference_source} | {reference_period} "
            f"contains {missing_name_count} rows with "
            "missing geography names."
        )

    # --------------------------------------------------------
    # 6H. DERIVE STATE / TERRITORY ABBREVIATION FROM FIPS
    # --------------------------------------------------------

    df["state_abbr"] = (
        df["state_fips"]
        .map(STATE_FIPS_TO_ABBR)
    )

    missing_state_abbr = (
        df["state_abbr"]
        .isna()
        .sum()
    )

    print(
        f"{reference_source} | {reference_period} "
        f"rows missing state_abbr: "
        f"{missing_state_abbr}"
    )

    if missing_state_abbr > 0:
        print(
            df.loc[
                df["state_abbr"].isna(),
                [
                    "state_fips",
                    "county_fips",
                    "county_name_official",
                ],
            ]
            .drop_duplicates()
            .head(20)
            .to_string(index=False)
        )

        raise ValueError(
            f"{reference_source} | {reference_period} "
            "contains unmapped state/territory FIPS values."
        )

    invalid_state_abbr = (
        ~df["state_abbr"]
        .str.match(
            r"^[A-Z]{2}$",
            na=False,
        )
    )

    if invalid_state_abbr.sum() > 0:
        print(
            df.loc[
                invalid_state_abbr,
                [
                    "state_fips",
                    "state_abbr",
                    "county_name_official",
                ],
            ]
            .head(20)
            .to_string(index=False)
        )

        raise ValueError(
            f"{reference_source} | {reference_period} "
            "contains invalid state/territory abbreviations."
        )

    # --------------------------------------------------------
    # 6I. CREATE NORMALIZED MATCHING FIELDS
    # --------------------------------------------------------

    df["county_name_normalized"] = (
        df["county_name_official"]
        .apply(normalize_text)
    )

    df["county_base_name"] = (
        df["county_name_official"]
        .apply(create_base_county_name)
    )

    # --------------------------------------------------------
    # 6J. IDENTIFY STATEWIDE / PSEUDO COUNTY RECORDS
    # --------------------------------------------------------

    df["is_statewide_record"] = (
        df["county_fips"] == "999"
    )

    # --------------------------------------------------------
    # 6K. CREATE DESCRIPTIVE GEOGRAPHY TYPE
    # --------------------------------------------------------

    df["geography_type"] = (
        df.apply(
            get_geography_type,
            axis=1,
        )
    )

    # --------------------------------------------------------
    # 6L. ADD REFERENCE METADATA
    # --------------------------------------------------------

    df["reference_source"] = (
        reference_source
    )

    df["reference_period"] = (
        reference_period
    )

    df["valid_from_year"] = (
        ref["valid_from_year"]
    )

    df["valid_to_year"] = (
        ref["valid_to_year"]
    )

    # --------------------------------------------------------
    # 6M. ADD LINEAGE
    # --------------------------------------------------------

    df["_source_file"] = (
        ref["key"]
    )

    df["_loaded_at"] = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )

    # --------------------------------------------------------
    # 6N. SELECT FINAL STANDARDIZED SCHEMA
    # --------------------------------------------------------

    df = df[
        [
            "reference_source",
            "reference_period",
            "valid_from_year",
            "valid_to_year",

            "state_fips",
            "county_fips",
            "county_geoid",

            "county_name_official",
            "state_abbr",
            "geography_type",

            "county_name_normalized",
            "county_base_name",

            "is_statewide_record",

            "_source_file",
            "_loaded_at",
        ]
    ]

    print(
        f"{reference_source} | {reference_period} "
        f"standardized rows: {len(df)}"
    )

    print(
        df.head(5)
        .to_string(index=False)
    )

    frames.append(df)


# ============================================================
# 7. COMBINE ALL REFERENCE PERIODS
# ============================================================

print("\n")
print("=" * 70)
print("COMBINING HISTORICAL REFERENCE FILES")
print("=" * 70)

dimension = pd.concat(
    frames,
    ignore_index=True,
)

print(
    f"Total rows in dimension: "
    f"{len(dimension)}"
)

print("\nRows by reference source and period:")

print(
    dimension
    .groupby(
        [
            "reference_source",
            "reference_period",
        ],
        dropna=False,
    )
    .size()
    .rename("row_count")
)


# ============================================================
# 8. VALIDATE REQUIRED IDENTIFIERS
# ============================================================

null_geoids = (
    dimension["county_geoid"]
    .isna()
    .sum()
)

print(
    f"\nRows with NULL county_geoid: "
    f"{null_geoids}"
)

if null_geoids > 0:
    raise ValueError(
        "NULL county_geoid values detected."
    )


# ============================================================
# 9. VALIDATE GEOID FORMAT
# ============================================================

invalid_geoid = (
    ~dimension["county_geoid"]
    .str.match(
        r"^\d{5}$",
        na=False,
    )
)

invalid_geoid_count = (
    invalid_geoid.sum()
)

print(
    f"Invalid GEOID formats: "
    f"{invalid_geoid_count}"
)

if invalid_geoid_count > 0:
    print(
        dimension.loc[
            invalid_geoid,
            [
                "reference_source",
                "reference_period",
                "state_fips",
                "county_fips",
                "county_geoid",
                "county_name_official",
            ],
        ]
        .head(20)
        .to_string(index=False)
    )

    raise ValueError(
        "Invalid county/county-equivalent GEOID "
        "values detected."
    )


# ============================================================
# 10. VALIDATE NATURAL DIMENSION KEY
#
# Within one source + historical reference period:
#
# reference_source + reference_period + county_geoid
#
# should be unique.
# ============================================================

duplicates = (
    dimension
    .groupby(
        [
            "reference_source",
            "reference_period",
            "county_geoid",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="row_count"
    )
)

duplicates = (
    duplicates[
        duplicates["row_count"] > 1
    ]
)

print(
    "Duplicate "
    "reference_source + reference_period + "
    f"county_geoid combinations: {len(duplicates)}"
)

if len(duplicates) > 0:
    print(
        duplicates
        .head(20)
        .to_string(index=False)
    )

    raise ValueError(
        "Duplicate reference_source + reference_period + "
        "county_geoid combinations detected."
    )


# ============================================================
# 11. VALIDATE MATCHING-KEY AMBIGUITY
#
# A matching key is not required to be globally unique across
# time, but within one source/period/state it should ideally
# map to one GEOID. Ambiguities are printed for review.
# ============================================================

matching_key_counts = (
    dimension[
        ~dimension["is_statewide_record"]
    ]
    .groupby(
        [
            "reference_source",
            "reference_period",
            "state_abbr",
            "county_base_name",
        ],
        dropna=False,
    )["county_geoid"]
    .nunique()
    .reset_index(
        name="geoid_count"
    )
)

ambiguous_matching_keys = (
    matching_key_counts[
        matching_key_counts["geoid_count"] > 1
    ]
)

print(
    "Ambiguous normalized matching keys: "
    f"{len(ambiguous_matching_keys)}"
)

if len(ambiguous_matching_keys) > 0:
    print(
        ambiguous_matching_keys
        .head(20)
        .to_string(index=False)
    )


# ============================================================
# 12. SUMMARIZE STATEWIDE / PSEUDO RECORDS
# ============================================================

print("\nStatewide pseudo-record counts:")

print(
    dimension
    .groupby(
        [
            "reference_source",
            "reference_period",
        ]
    )["is_statewide_record"]
    .sum()
)


# ============================================================
# 13. PUERTO RICO / ISLAND AREA VALIDATION SUMMARY
# ============================================================

print("\nPuerto Rico / Island Area rows by state_abbr:")

island_summary = (
    dimension[
        dimension["reference_source"]
        == "puerto_rico_island_areas"
    ]
    .groupby(
        [
            "reference_period",
            "state_abbr",
            "geography_type",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="row_count"
    )
)

print(
    island_summary
    .to_string(index=False)
)


# ============================================================
# 14. FINAL SCHEMA + SAMPLE
# ============================================================

print("\n")
print("=" * 70)
print("FINAL DIMENSION SCHEMA")
print("=" * 70)

print(
    dimension.dtypes
)

print("\n")
print("=" * 70)
print("FINAL SAMPLE")
print("=" * 70)

print(
    dimension
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 15. WRITE STANDARDIZED DIMENSION TO PARQUET
# ============================================================

print("\n")
print("=" * 70)
print("WRITING PARQUET")
print("=" * 70)

parquet_buffer = BytesIO()

dimension.to_parquet(
    parquet_buffer,
    engine="pyarrow",
    index=False,
    compression="snappy",
)

parquet_buffer.seek(0)

s3.put_object(
    Bucket=BUCKET,
    Key=OUTPUT_KEY,
    Body=parquet_buffer.getvalue(),
)

print(
    "Successfully wrote county geography "
    "dimension to:"
)

print(
    f"s3://{BUCKET}/{OUTPUT_KEY}"
)

print("\n")
print("=" * 70)
print("JOB COMPLETE")
print("=" * 70)
