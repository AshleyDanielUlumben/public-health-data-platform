import sys
import boto3
import pandas as pd
import json

from io import BytesIO
from datetime import datetime, timezone

s3 = boto3.client("s3")

SOURCE_BUCKET = "ulumben-public-health-de-lab-2026"

SOURCE_KEY = (
    "raw/public_health/source_workbook/"
    "National Outbreak Reporting System.xlsx"
)

CONFIG_KEY = "config/selected_sheets.json"

TARGET_PREFIX = "staged/public_health"


# -------------------------------
# Load configuration
# -------------------------------

config_object = s3.get_object(
    Bucket=SOURCE_BUCKET,
    Key=CONFIG_KEY
)

config = json.loads(
    config_object["Body"].read().decode("utf-8")
)


# -------------------------------
# Load raw Excel workbook
# -------------------------------

excel_object = s3.get_object(
    Bucket=SOURCE_BUCKET,
    Key=SOURCE_KEY
)

excel_bytes = BytesIO(
    excel_object["Body"].read()
)

workbook = pd.ExcelFile(
    excel_bytes,
    engine="openpyxl"
)

print("Workbook sheets:")
print(workbook.sheet_names)

# -----------------------------------
# Diagnose NORSMain
# -----------------------------------

raw_nors = pd.read_excel(
    workbook,
    sheet_name="NORSMain",
    header=None
)

print("===== NORSMain DIAGNOSTICS =====")
print(f"Raw shape: {raw_nors.shape}")
print(f"Rows: {raw_nors.shape[0]}")
print(f"Columns: {raw_nors.shape[1]}")

# Look for CDCID in the first 30 rows
for row_index in range(min(30, len(raw_nors))):
    values = (
        raw_nors.iloc[row_index]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    if any(v.upper() == "CDCID" for v in values):
        print(
            f"CDCID header found at pandas row index: {row_index}"
        )
        print(
            f"Excel row number: {row_index + 1}"
        )

# Count completely empty rows/columns
empty_rows = raw_nors.isna().all(axis=1).sum()
empty_columns = raw_nors.isna().all(axis=0).sum()

print(f"Completely empty rows: {empty_rows}")
print(f"Completely empty columns: {empty_columns}")

text_columns = raw_nors.select_dtypes(include=["object"])

multiline_count = 0

for col in text_columns.columns:
    multiline_count += (
        text_columns[col]
        .astype("string")
        .str.contains(r"[\r\n]", regex=True, na=False)
        .sum()
    )

print(
    f"Cells containing line breaks: {multiline_count}"
)

# -------------------------------
# Extract selected worksheets
# -------------------------------

for item in config["sheets"]:

    source_sheet = item["source_sheet"]
    dataset_name = item["dataset_name"]

    if source_sheet not in workbook.sheet_names:
        raise ValueError(
            f"Expected worksheet '{source_sheet}' "
            "was not found in the workbook."
        )

    print(f"Extracting worksheet: {source_sheet}")

    df = pd.read_excel(
        workbook,
        sheet_name=source_sheet
    )

    # ---------------------------
    # Basic extraction diagnostics
    # ---------------------------

    print(
        f"{source_sheet}: "
        f"{df.shape[0]} rows, "
        f"{df.shape[1]} source columns"
    )

    # ---------------------------
    # Add lineage metadata
    # ---------------------------

    df["_source_file"] = SOURCE_KEY
    df["_source_sheet"] = source_sheet
    df["_ingested_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    # ---------------------------
    # Write Parquet to memory
    # ---------------------------

    parquet_buffer = BytesIO()

    df.to_parquet(
    parquet_buffer,
    engine="pyarrow",
    index=False,
    compression="snappy",

    # Spark-compatible timestamp precision
    coerce_timestamps="us",

    # Safe for this dataset because we do not need
    # nanosecond precision for public-health dates.
    allow_truncated_timestamps=True
    )

    parquet_buffer.seek(0)

    # ---------------------------
    # S3 target
    # ---------------------------

    target_key = (
        f"{TARGET_PREFIX}/"
        f"{dataset_name}/"
        f"{dataset_name}.parquet"
    )

    s3.put_object(
        Bucket=SOURCE_BUCKET,
        Key=target_key,
        Body=parquet_buffer.getvalue()
    )

    print(
        f"{source_sheet}: "
        f"{len(df)} rows written to "
        f"s3://{SOURCE_BUCKET}/{target_key}"
    )

print("Extraction complete.")