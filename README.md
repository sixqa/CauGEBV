# CauGEBV

**Causal-assisted Genomic Estimated Breeding Value**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

CauGEBV is a Python package for calculating Causal-assisted Genomic Estimated Breeding Values from SNP VCF genotype data, phenotype data, and covariates.

### Core Formula

```
CauGEBV_i = Background_GEBV_i + Causal_Marker_Score_i
```

Where:
- **Background_GEBV**: Genome-wide polygenic breeding value
- **Causal_Marker_Score**: DML-prioritized marker contribution with confounder adjustment

> **Note:** The "causal" component represents causal-assisted / causal-prioritized SNP weights from DML (Double Machine Learning) analysis. This does not claim that identified SNPs are true causal variants.

## Features

- **VCF Input**: Direct support for SNP VCF files (.vcf, .vcf.gz)
- **Quality Control**: Comprehensive QC for genotypes, phenotypes, and covariates
- **Traditional Methods**: GBLUP, Ridge regression, phenotype baselines
- **CauGEBV Method**: DML-based causal-assisted SNP weighting
- **Cross-Validation**: Multiple validation schemes (random, family, population, batch)
- **SNP Panels**: Low-density panel evaluation and optimization
- **Automated Reports**: Markdown report generation

## Installation

### From Source

```bash
git clone https://github.com/gdamil/caugebv.git
cd caugebv
pip install -e .
```

### With VCF Support

```bash
pip install -e ".[vcf]"
```

### Development Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

### 1. Quality Control

```bash
caugebv qc \
  --vcf data/raw/genotype.vcf.gz \
  --pheno data/raw/phenotype.csv \
  --covar data/raw/covariates.csv \
  --out results/qc
```

### 2. Generate Simulated Data

```bash
caugebv simulate \
  --config configs/simulation.yaml \
  --out data/simulated/v0_small
```

### 3. Fit CauGEBV Model

```bash
caugebv fit \
  --vcf data/raw/genotype.vcf.gz \
  --pheno data/raw/phenotype.csv \
  --covar data/raw/covariates.csv \
  --trait body_weight \
  --model caugebv \
  --out results/body_weight
```

### 4. Generate Report

```bash
caugebv report \
  --result results/body_weight \
  --out results/reports/body_weight_report.md
```

## Input Data Format

### SNP VCF

- Format: `.vcf` or `.vcf.gz` (with optional `.tbi` index)
- Variants: SNPs only (biallelic by default)
- Genotypes: 0/1/2 dosage encoding
- Missing: Allowed (handled in QC)

### Phenotype CSV

Required columns:
- `sample_id`: Sample identifier
- `trait_name`: Trait name
- `trait_value`: Phenotypic value

Optional columns:
- `unit`: Measurement unit
- `measurement_date`: Date of measurement

### Covariates CSV

Required columns:
- `sample_id`: Sample identifier

Optional columns:
- `family_id`: Family identifier
- `population_id`: Population identifier
- `batch_id`: Batch identifier
- `pond_id`: Pond/tank identifier
- `sex`: Sex
- `age`: Age
- `body_size`: Body size measurement

## Output Files

### individual_caugebv.csv

| Column | Description |
|--------|-------------|
| `sample_id` | Sample identifier |
| `trait_name` | Trait name |
| `model_name` | Model used |
| `EBV` | Estimated Breeding Value |
| `GEBV` | Genomic EBV |
| `background_GEBV` | Background polygenic component |
| `causal_marker_score` | Causal marker contribution |
| `CauGEBV` | Final CauGEBV |
| `rank` | Ranking by CauGEBV |

### snp_effects.csv

| Column | Description |
|--------|-------------|
| `snp_id` | SNP identifier |
| `beta_gwas` | GWAS effect estimate |
| `pvalue_gwas` | GWAS p-value |
| `beta_dml` | DML causal effect estimate |
| `causal_weight` | Causal-assisted weight |

## Documentation

See the `docs/` directory for detailed documentation:

- [01_requirements.md](docs/01_requirements.md) - Project requirements
- [02_system_design.md](docs/02_system_design.md) - System architecture
- [03_data_specification.md](docs/03_data_specification.md) - Data formats
- [04_algorithm_design.md](docs/04_algorithm_design.md) - Algorithm details
- [05_cli_user_guide.md](docs/05_cli_user_guide.md) - CLI usage
- [06_config_guide.md](docs/06_config_guide.md) - Configuration
- [07_testing_validation_report.md](docs/07_testing_validation_report.md) - Testing
- [08_deployment_guide.md](docs/08_deployment_guide.md) - Deployment
- [09_delivery_checklist.md](docs/09_delivery_checklist.md) - Delivery
- [10_collaboration_notes.md](docs/10_collaboration_notes.md) - For collaborators

## Project Structure

```
CauGEBV/
├── caugebv/              # Main Python package
│   ├── io/               # Input/output (VCF reader)
│   ├── qc/               # Quality control
│   ├── simulation/       # Data simulation
│   ├── grm/              # Genomic relationship matrix
│   ├── models/           # Statistical models
│   ├── causal/           # Causal inference (DML)
│   ├── benchmark/        # Cross-validation
│   ├── panel/            # SNP panel evaluation
│   ├── evaluation/       # Metrics
│   └── report/           # Report generation
├── configs/              # Configuration files
├── data/                 # Data directory
├── results/              # Results directory
├── docs/                 # Documentation
├── tests/                # Unit tests
└── examples/             # Example scripts
```

## Development

### Running Tests

```bash
pytest
```

### Code Formatting

```bash
ruff check .
ruff format .
```

## Citation

If you use CauGEBV in your research, please cite:

```
CauGEBV Development Team (2025). CauGEBV: Causal-assisted Genomic 
Estimated Breeding Value. https://github.com/gdamil/caugebv
```

## License

MIT License - see LICENSE file for details.