import sys
import io
import urllib.request

import boto3
import pandas as pd

from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql import types as T

args = getResolvedOptions(sys.argv, ["JOB_NAME"])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
spark.conf.set("spark.sql.session.timeZone", "UTC")
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

BUCKET = "ulumben-public-health-de-lab-2026"
RAW_PREFIX = "raw/external/census_population"
OUTPUT_PATH = (
    f"s3://{BUCKET}/processed/public_health/"
    "county_population_annual/"
)

SOURCE_FILES = [
    {
        "url": (
            "https://www2.census.gov/programs-surveys/"
            "popest/datasets/2000-2009/counties/totals/"
            "co-est2009-alldata.csv"
        ),
        "raw_key": f"{RAW_PREFIX}/2000_2009/co-est2009-alldata.csv",
        "start_year": 2005,
        "end_year": 2009,
        "source_vintage": "2000_2009",
    },
    {
        "url": (
            "https://www2.census.gov/programs-surveys/"
            "popest/datasets/2010-2019/counties/totals/"
            "co-est2019-alldata.csv"
        ),
        "raw_key": f"{RAW_PREFIX}/2010_2019/co-est2019-alldata.csv",
        "start_year": 2010,
        "end_year": 2018,
        "source_vintage": "2010_2019",
    },
]

MIN_YEAR = 2005
MAX_YEAR = 2018
s3 = boto3.client("s3")


def download_bytes(url):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def raw_object_exists(bucket, key):
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def archive_raw_if_needed(source_bytes, bucket, key):
    if raw_object_exists(bucket, key):
        print(
            "Raw object already exists; preserving immutable copy: "
            f"s3://{bucket}/{key}"
        )
        return

    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=source_bytes,
        ContentType="text/csv",
    )
    print(f"Archived raw source to s3://{bucket}/{key}")


def normalize_population_source(source):
    print(f"===== DOWNLOADING {source['source_vintage']} =====")
    source_bytes = download_bytes(source["url"])
    archive_raw_if_needed(source_bytes, BUCKET, source["raw_key"])

    pdf = pd.read_csv(
        io.BytesIO(source_bytes),
        encoding="latin1",
        dtype=str,
        low_memory=False,
    )
    pdf.columns = [c.strip() for c in pdf.columns]

    required = {"STATE", "COUNTY"}
    missing_required = required - set(pdf.columns)
    if missing_required:
        raise ValueError(
            f"Missing required Census columns {sorted(missing_required)} "
            f"in vintage {source['source_vintage']}. "
            f"Columns: {list(pdf.columns)}"
        )

    if "SUMLEV" in pdf.columns:
        sumlev = pdf["SUMLEV"].astype(str).str.strip().str.zfill(3)
        pdf = pdf[sumlev.eq("050")].copy()
    else:
        county_num = pd.to_numeric(pdf["COUNTY"], errors="coerce")
        pdf = pdf[county_num.ne(0)].copy()

    state_num = pd.to_numeric(pdf["STATE"], errors="coerce")
    county_num = pd.to_numeric(pdf["COUNTY"], errors="coerce")

    valid_keys = state_num.notna() & county_num.notna()
    pdf = pdf[valid_keys].copy()
    state_num = state_num[valid_keys]
    county_num = county_num[valid_keys]

    pdf["county_geoid"] = (
        state_num.astype(int).astype(str).str.zfill(2)
        + county_num.astype(int).astype(str).str.zfill(3)
    )

    output_parts = []
    for year in range(source["start_year"], source["end_year"] + 1):
        pop_col = f"POPESTIMATE{year}"
        if pop_col not in pdf.columns:
            raise ValueError(
                f"Expected population column '{pop_col}' not found in "
                f"vintage {source['source_vintage']}."
            )

        part = pd.DataFrame(
            {
                "county_geoid": pdf["county_geoid"].astype(str).str.zfill(5),
                "population_year": year,
                "population": pd.to_numeric(pdf[pop_col], errors="coerce"),
                "population_source_vintage": source["source_vintage"],
                "population_source_url": source["url"],
            }
        )
        output_parts.append(part)

    return pd.concat(output_parts, ignore_index=True)


population_pdf = pd.concat(
    [normalize_population_source(source) for source in SOURCE_FILES],
    ignore_index=True,
)

schema = T.StructType(
    [
        T.StructField("county_geoid", T.StringType(), False),
        T.StructField("population_year", T.IntegerType(), False),
        T.StructField("population", T.LongType(), True),
        T.StructField("population_source_vintage", T.StringType(), False),
        T.StructField("population_source_url", T.StringType(), False),
    ]
)

records = []
for row in population_pdf.itertuples(index=False):
    population = None if pd.isna(row.population) else int(row.population)
    records.append(
        (
            str(row.county_geoid).zfill(5),
            int(row.population_year),
            population,
            str(row.population_source_vintage),
            str(row.population_source_url),
        )
    )

population_df = spark.createDataFrame(records, schema=schema)

final_df = (
    population_df
    .filter(F.col("population_year").between(MIN_YEAR, MAX_YEAR))
    .withColumn("_processed_at", F.current_timestamp())
)

stats = (
    final_df
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct(F.struct("county_geoid", "population_year")).alias(
            "distinct_county_year_pairs"
        ),
        F.countDistinct("population_year").alias("distinct_years"),
        F.min("population_year").alias("min_year"),
        F.max("population_year").alias("max_year"),
        F.sum(
            F.when(
                F.col("county_geoid").isNull()
                | (F.length(F.col("county_geoid")) != 5),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("invalid_geoids"),
        F.sum(
            F.when(
                F.col("population").isNull() | (F.col("population") <= 0),
                F.lit(1),
            ).otherwise(F.lit(0))
        ).alias("invalid_population_rows"),
    )
    .first()
)

rows = int(stats["rows"])
distinct_pairs = int(stats["distinct_county_year_pairs"])
distinct_years = int(stats["distinct_years"])
invalid_geoids = int(stats["invalid_geoids"] or 0)
invalid_population_rows = int(stats["invalid_population_rows"] or 0)

print("===== COUNTY_POPULATION_ANNUAL V1 =====")
print("Rows:", rows)
print("Distinct county-year pairs:", distinct_pairs)
print("Distinct years:", distinct_years)
print("Year range:", stats["min_year"], "to", stats["max_year"])
print("Invalid GEOIDs:", invalid_geoids)
print("Invalid population rows:", invalid_population_rows)

if rows == 0:
    raise ValueError("county_population_annual is empty.")
if rows != distinct_pairs:
    raise ValueError(
        "county_population_annual is not unique by county_geoid + population_year."
    )
if distinct_years != (MAX_YEAR - MIN_YEAR + 1):
    raise ValueError("Unexpected number of population years.")
if int(stats["min_year"]) != MIN_YEAR or int(stats["max_year"]) != MAX_YEAR:
    raise ValueError("Population year range does not match the v1 contract.")
if invalid_geoids > 0:
    raise ValueError("Invalid county GEOIDs detected.")
if invalid_population_rows > 0:
    raise ValueError("NULL/non-positive population values detected.")

print("===== POPULATION COVERAGE BY YEAR =====")
final_df.groupBy("population_year").agg(
    F.count("*").alias("rows"),
    F.countDistinct("county_geoid").alias("distinct_counties"),
    F.min("population").alias("min_population"),
    F.max("population").alias("max_population"),
).orderBy("population_year").show(100, truncate=False)

print("===== WRITING COUNTY_POPULATION_ANNUAL =====")
(
    final_df.write
    .mode("overwrite")
    .parquet(OUTPUT_PATH)
)
print("Successfully wrote:")
print(OUTPUT_PATH)
job.commit()