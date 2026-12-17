
import sys

from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.context import SparkContext

args = getResolvedOptions(
    sys.argv,
    ["JOB_NAME", "bucket_name"]
)

sc = SparkContext.getOrCreate()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args["JOB_NAME"], args)

bucket = args["bucket_name"]

SOURCE_PATH = (
    f"s3://{bucket}/curated/public_health/"
    "county_modeling_dataset_v1/"
)

TARGET_PATH = (
    f"s3://{bucket}/sandbox/partitioning/"
    "county_modeling_dataset_v1/"
)

# Read the existing, validated dataset
df = spark.read.parquet(SOURCE_PATH)

# Write a new partitioned dataset
(
    df.repartition(14, "feature_cutoff_year")
      .write
      .mode("errorifexists")
      .partitionBy("feature_cutoff_year")
      .parquet(TARGET_PATH)
)

job.commit()
