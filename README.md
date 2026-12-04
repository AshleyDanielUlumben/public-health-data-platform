# Identifying Salmonella Outbreaks at the County Level

## Overview

This project builds a county-level public health data platform to study patterns associated with documented **Salmonella outbreaks in the United States**.

The pipeline integrates outbreak history, population, geography, and social vulnerability data into a reproducible county-year dataset. The final modeling task estimates whether a county will experience at least one documented, county-resolved Salmonella outbreak during the following three years.

The project combines **data engineering, geospatial data integration, temporal feature engineering, machine learning, data quality, orchestration, and cloud observability**.

---

## Research Question

Can historical outbreak activity and structural county characteristics help identify counties with elevated susceptibility to a documented Salmonella outbreak in the next three years?

Each modeling record represents:

> **County + feature cutoff year → outbreak occurrence during the following 3 years**

Feature cutoff years span **2005–2018**, producing 14 temporal snapshots.

---

## Data Sources

- **CDC NORS** — historical outbreak, exposure, etiology, and geography records
- **U.S. Census Bureau** — annual county population estimates
- **CDC/ATSDR Social Vulnerability Index (SVI)** — county-level social vulnerability
- **U.S. county geography reference data** — standardized county identifiers and historical geography mapping

County FIPS/GEOID values are treated as geographic keys rather than predictive features.

---

## Data Architecture

The platform follows a layered data-lake architecture:

```text
RAW → STAGED → PROCESSED → CURATED → MODELING
```

- **Raw** — immutable source files
- **Staged** — source-aligned Parquet datasets
- **Processed** — cleaned, standardized, and resolved domain tables
- **Curated** — point-in-time features, labels, and modeling datasets
- **Modeling** — leakage-safe training, validation, and final test datasets

---

## Modeling Dataset

The curated dataset contains:

- **43,979 county-year records**
- **14 feature cutoff years**
- County population
- Social Vulnerability Index
- Historical outbreak indicators
- 3-year and 5-year prior outbreak counts
- Years since the most recent observed outbreak
- 3-year forward outbreak outcome

Features are restricted to information available at or before each cutoff date to reduce temporal leakage.

---

## Machine Learning Design

Two Random Forest feature sets are compared:

**Model A — Structural Features**
- Population
- Social Vulnerability Index

**Model B — Structural + Outbreak History**
- Population
- Social Vulnerability Index
- Prior outbreak indicator
- Prior 3-year outbreak count
- Prior 5-year outbreak count
- Years since last observed outbreak

Temporal train, embargo, validation, and final-test periods are used instead of random row splitting.

---

## AWS Data Engineering Pipeline

The platform uses:

- **Amazon S3** — layered data storage
- **AWS Glue / PySpark** — ETL and feature engineering
- **AWS Glue Data Catalog** — dataset metadata
- **Amazon Athena** — SQL validation and analysis
- **AWS Step Functions** — workflow orchestration
- **AWS Glue Data Quality** — automated dataset validation
- **Amazon CloudWatch** — pipeline monitoring and operational metrics
- **Amazon EventBridge + SNS** — automated pipeline failure alerts

Independent Glue workloads for outbreak history, labels, population, and SVI are executed in parallel before downstream feature construction.

---

## Parameterized Pipeline Execution

The Step Functions workflow supports runtime parameters such as:

```json
{
  "run_mode": "full",
  "start_cutoff_year": "2005",
  "end_cutoff_year": "2018"
}
```

This design provides the foundation for historical backfills and incremental processing.

---

## Data Quality

Automated checks validate:

- Primary-key uniqueness
- Required fields
- Expected row counts
- Population validity
- SVI range constraints
- Non-negative historical features
- Target completeness
- Allowed reference periods
- Modeling eligibility flags

The pipeline proceeds only after the curated modeling dataset passes its data-quality gate.

---

## Monitoring and Reliability

Operational monitoring includes:

- Pipeline executions started, succeeded, and failed
- End-to-end workflow execution time
- Glue job runtime and data processed
- Data-quality rules passed and failed
- EventBridge delivery status
- SNS email notification for failed executions

CloudWatch dashboards provide pipeline-level health monitoring while detailed Glue metrics support deeper troubleshooting.

---

## Repository Structure

```text
glue/              PySpark ETL organized by staged, processed, and curated layers
step-functions/     Step Functions ASL workflow definitions
data-quality/       Glue Data Quality rules
sql/                Athena validation and analytical SQL
docs/               Architecture, data contracts, monitoring, and runbooks
tests/              Pipeline and transformation tests
infrastructure/     Infrastructure-as-Code resources
```

---

## Current Engineering Focus

The current platform supports full parameterized pipeline execution, parallel orchestration, automated data-quality validation, monitoring, and failure alerting.

Planned improvements include **incremental ingestion, safe historical backfills, idempotent reruns, infrastructure as code, and CI/CD**.

---

## Purpose

This project is designed as both a public-health analytics study and an end-to-end data engineering exercise focused on building **reliable, reproducible, observable, and maintainable scientific data pipelines**.
