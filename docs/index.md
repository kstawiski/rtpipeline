<div class="hero-container">
  <div class="hero-title">RTpipeline</div>
  <div class="hero-subtitle">The Big Data Radiotherapy Pipeline<br>From raw clinical exports to research-ready datasets in one command.</div>
  <div class="hero-buttons">
    <a href="getting_started/" class="md-button md-button--primary">Get Started</a>
    <a href="https://github.com/kstawiski/rtpipeline" class="md-button">View on GitHub</a>
  </div>
</div>

<div class="grid cards" markdown>
-   :material-animation: **Automated Workflow**
    From DICOM to Analysis in one step
-   :material-brain: **AI Segmentation**
    Built-in TotalSegmentator & nnU-Net
-   :material-chart-box: **Standardized Data**
    Comparable metrics across cohorts
-   :material-share-variant: **Distributed Aggregate Analysis**
    Validated radiomics reliability packets; imaging stays local
</div>

!!! info "RTpipeline 3.0.12"
    Release 3.0.12 makes inward contour perturbations symmetric with outward perturbations and computes ICC confidence limits at full precision. Release 3.0.11 maps clinician contours onto planning CTs equalized for irregular slice spacing and treats constant planning CTs as unavailable. Release 3.0.10 reduces the memory of the DVH stage, which no longer holds every automatic structure of a course at once, and can skip re-reading unchanged files during repeated validations; measured values are unchanged. Release 3.0.9 keeps MR radiomics tables out of the organize inventory. Release 3.0.8 groups cohort robustness cache entries by scope. Release 3.0.7 counts a dose sample within floating-point rounding of a Vx threshold as reaching the threshold, which 3.0.5 and 3.0.6 did not; see the [3.0.7 release notes](release_notes.md). Release 3.0.6 measures ROIs whose contours on one plane differ in position only by floating round-off, which 3.0.5 refused; see the [3.0.6 release notes](release_notes.md). Release 3.0.5 corrects DVH endpoint conventions, contour slab weighting, dose-grid selection and the binding of radiomics robustness to its CT and baseline parameters, and adds the public DVH validation harnesses; see the [3.0.5 release notes](release_notes.md). Release 3.0.4 selects contours by ROI number, so a structure set with duplicate ROI names no longer gives one ROI's mask to another, and radiomics and robustness refuse such a course with a recorded reason. Release 3.0.3 was the first 3.0 release with a published container image; it pins rt-utils 1.2.7, the RTSTRUCT rasterizer used for every validated measurement. Release 3.0.1 placed exported clinical contour masks on the planning CT by physical voxel coordinates; masks exported by 3.0.0 and earlier could be mirrored front to back and are re-exported automatically. It also added interruption-safe resume for DVH, radiomics and robustness. Release 3.0.0 added manifest-bound course organization, receipt-bound radiomics robustness, fail-closed radiomics extraction, distributed aggregate reliability packets and [RTsegmentator](features/rtsegmentator.md) as a segmentation source. See the [release notes](release_notes.md) and [how to cite](citing.md).

---

## Introduction

Radiation oncology is undergoing a rapid transformation driven by the increasing availability of large-scale, routinely collected clinical and imaging data. Modern radiotherapy departments generate comprehensive digital records for each treated patient, including planning computed tomography (CT) scans, delineated target volumes and organs at risk (OARs), three-dimensional dose distributions, and detailed treatment plans stored in standardized Digital Imaging and Communications in Medicine (DICOM) objects. Together with electronic health records and cancer registries, these data sources constitute a rich substrate for developing normal tissue complication probability (NTCP) models, radiomics-based biomarkers, and data-driven clinical decision support systems.

**However, the realization of this potential hinges critically on the ability to transform heterogeneous, clinically oriented data into reproducible, analysis-ready research datasets.**

### The Technical Gap

Despite substantial efforts in standardization, several technical barriers impede large-scale radiotherapy data analysis:

| Challenge | Impact |
|-----------|--------|
| **Vendor heterogeneity** | DICOM RT objects exhibit non-trivial variability across TPS vendors (Eclipse, RayStation, Monaco), software versions, and local conventions |
| **Structure naming chaos** | Identical anatomical regions named `Heart`, `heart`, `hrt`, `Coeur` across patients and institutions |
| **Bespoke scripts** | Individual researchers re-implement DICOM parsing for each project, creating fragile, undocumented code |
| **Scale limitations** | Manual QC and structure mapping become infeasible beyond a few hundred patients |
| **Reproducibility collapse** | Each student maintains their own version of preprocessing scripts |

### RTpipeline: An ETL Framework for Radiotherapy

Within health informatics, the **Extract-Transform-Load (ETL)** paradigm has emerged as a foundational concept for managing complex data flows. RTpipeline is a dedicated, research-grade ETL framework specifically tailored for radiotherapy DICOM data.

```
┌─────────────────┐     ┌──────────────────────────────────┐     ┌─────────────────┐
│     EXTRACT     │     │           TRANSFORM              │     │      LOAD       │
│                 │     │                                  │     │                 │
│  • DICOM CT     │     │  • Structure harmonization       │     │  • DVH tables   │
│  • RTSTRUCT     │ ──► │  • TotalSegmentator              │ ──► │  • Radiomics    │
│  • RTDOSE       │     │  • Systematic cropping           │     │  • Metadata     │
│  • RTPLAN       │     │  • Robustness analysis           │     │  • QC reports   │
│                 │     │                                  │     │                 │
└─────────────────┘     └──────────────────────────────────┘     └─────────────────┘
```

---

## Key Capabilities

### 1. Automated Data Engineering

**Problem:** Clinical TPS exports produce messy, unstructured DICOM files with scattered series, inconsistent naming, and locked binary data.

**Solution:** RTpipeline's **Organization Engine** automatically:

- Groups thousands of DICOM files into patient courses (e.g., `Patient123/Course_2023-01`)
- Links Plans, Doses, and Images even across different folders using DICOM UIDs
- Reconciles frame-of-reference mismatches and dose grid transformations

### 2. Standardized Anatomy via AI Segmentation

**Problem:** Physicians only contour clinically relevant structures. A toxicity study on splenic dose requires manual re-contouring of hundreds of patients.

**Solution:** RTpipeline integrates **TotalSegmentator** to automatically generate 100+ standardized anatomical structures (version- and task-dependent) for every patient:

| Structure Category | Examples |
|-------------------|----------|
| Cardiovascular | `heart`, `aorta`, `pulmonary_artery` |
| Respiratory | `lung_left`, `lung_right`, `trachea` |
| Gastrointestinal | `esophagus`, `stomach`, `small_bowel`, `colon` |
| Genitourinary | `kidney_left`, `kidney_right`, `urinary_bladder` |
| Musculoskeletal | All vertebrae, ribs, pelvis, femurs |

**Research Impact:** Every patient now has a `heart` contour named exactly `heart`, regardless of what the physician drew.

### 3. Systematic Field-of-View Standardization

**Problem:** Percentage metrics like $V_{20\%}$ are meaningless when total body volume denominators differ due to variable scan lengths.

**Solution:** **Systematic CT Cropping** uses anatomical landmarks (vertebrae, femoral heads) to crop every CT to consistent physical boundaries:

```
Before cropping:
  Patient A (long scan): V20Gy = 500cc / 18,000cc = 2.8%
  Patient B (short scan): V20Gy = 500cc / 15,000cc = 3.3%

After cropping to L1 → Femoral heads:
  Patient A: V20Gy = 500cc / 12,000cc = 4.2%
  Patient B: V20Gy = 500cc / 11,500cc = 4.3%
```

This makes cohort-level comparison statistically defensible.

### 4. Robustness-Aware Radiomics

**Problem:** Radiomics features can be unstable under minor variations in image noise, contour delineation, or scanner settings—leading to non-reproducible signatures.

**Solution:** RTpipeline implements **NTCV perturbation chains** (Zwanenburg et al., 2019):

- **N**oise: Gaussian noise injection simulating scanner variability
- **T**ranslation: Rigid geometric shifts simulating positioning uncertainty
- **C**ontour: Boundary randomization simulating inter-observer variability
- **V**olume: Erosion/dilation simulating segmentation uncertainty

The shipped profile runs the complete standard N/T/C/V chain; every axis and intensity remains explicit and configurable in `config.yaml`.

Features are classified by robustness:

| ICC Threshold | Classification | Recommendation |
|--------------|----------------|----------------|
| ICC ≥ 0.90 | **Robust** | Use for predictive modeling |
| 0.75 ≤ ICC < 0.90 | **Acceptable** | Use with caution |
| ICC < 0.75 | **Poor** | Exclude from analysis |

### 5. Analysis-Ready Outputs

Forget parsing DICOM tags. RTpipeline produces tidy, standardized data tables:

```
_RESULTS/
├── dvh_metrics.xlsx      # Dmean, D95%, V20Gy for every structure
├── radiomics_ct.xlsx     # PyRadiomics features with IBSI-informed reporting
├── radiomics_robustness_summary.xlsx  # ICC/CoV/QCD summary across perturbations
├── case_metadata.xlsx    # Clinical tags, scanner info, kernels
└── qc_reports.xlsx       # Quality control flags and warnings
```

### 6. High-Performance Architecture

**Problem:** Analyzing 1,000 patients with deep learning models usually takes weeks of compute time.

**Solution:** RTpipeline is built for speed:

- **GPU Acceleration:** Uses CUDA for TotalSegmentator and custom models
- **Parallel Optimization:** Automatically saturates available CPU cores for DVH and Radiomics
- **Smart Scaling:** Prevents crashes by adapting to available RAM

[**Technical Details →**](technical/parallelization.md)

---

## Quick Start

### Option 1: Interactive Docker Setup (Recommended)

```bash
curl -sSL https://raw.githubusercontent.com/kstawiski/rtpipeline/main/setup_docker_project.sh | bash
```

Follow the wizard to generate your `docker-compose.yml` and start the Web UI.

### Option 2: Manual Docker Start

```bash
# Create project structure
mkdir -p Input Output Logs

# Start pipeline
docker-compose up -d

# Open Web UI at http://localhost:8080
```

### Option 3: Google Colab

Try RTpipeline in the cloud with free GPU access:

- [Part 1: GPU Segmentation](https://github.com/kstawiski/rtpipeline/blob/main/rtpipeline_colab_part1_gpu.ipynb)
- [Part 2: CPU Analysis](https://github.com/kstawiski/rtpipeline/blob/main/rtpipeline_colab_part2_cpu.ipynb)

---

## Who Is RTpipeline For?

### PhD Students & Postdocs

*"Spend your PhD on science, not on reinventing DICOM parsing."*

- Accelerate from data collection to analysis in days, not months
- Focus thesis time on methods and hypotheses, not infrastructure
- Built-in tools for methodological rigor (ICC, perturbations, and IBSI-informed reporting)

[**PhD Quick Start Guide →**](getting_started/index.md)

### Clinical Researchers

*"A bridge between your TPS and your statistician."*

- Minimal coding required—use prepared configs and the Web UI
- Turn routine clinical plans into analyzable datasets
- Excel/CSV outputs with clinically meaningful variable names

[**Web UI Guide →**](getting_started/webui.md)

### Multi-Center Consortia

Shared configs and versioned artifacts make consistent local processing operationally possible.

- Hash-bound cohort-level packets support distributed aggregate radiomics reliability analysis.
- Current packets do not themselves establish federated model training, secure aggregation, differential privacy, privacy guarantees, or outcome federation.
- External federated learning is a separately implemented downstream setting.
- Publish config bundles as supplementary materials when an appropriate archive is available.

[**Distributed Analysis Guide →**](features/distributed_analysis.md)

---

## Data Flow Architecture

```mermaid
graph LR
    A[TPS Export\nRaw DICOM] --> B(RTpipeline\nOrchestrator);
    B --> C{Organization\nEngine};
    C --> D[AI Segmentation\nTotalSegmentator];
    C --> E[Custom Models\nnnU-Net];
    C --> F[CT Cropping\nFOV Standardization];
    D --> G[Analysis Engine];
    E --> G;
    F --> G;
    G --> H[DVH Calculator];
    G --> I[Radiomics Extractor\n+ NTCV Robustness];
    H --> J[Tidy Tables\n.xlsx / .csv];
    I --> J;
```

---

## Case Studies

Learn how RTpipeline is used in real research scenarios:

| Case Study | Description |
|------------|-------------|
| [NTCP Modeling](case_studies/index.md#case-study-1-ntcp-modeling-for-late-rectal-toxicity) | Build rectal toxicity models from DVH metrics |
| [Radiomics Signatures](case_studies/index.md#case-study-2-radiomics-signature-for-treatment-response) | Develop robust imaging biomarkers with NTCV |
| [Distributed Reliability](case_studies/index.md#case-study-3-distributed-aggregate-radiomics-reliability-analysis) | Distributed aggregate radiomics reliability analysis from validated cohort-level packets |

---

## Technical Innovations

### NTCV Perturbation Chains

Implements an adapted NTCV-style robustness assessment inspired by, but not
identical to, Zwanenburg et al. (2019). [Learn more →](features/radiomics_robustness.md)

### Systematic CT Cropping

Anatomical landmark-based cropping for standardized FOV across cohorts. [Learn more →](features/ct_cropping.md)

### Dual Environment Architecture

Resolves NumPy 1.x vs 2.x incompatibility between PyRadiomics and TotalSegmentator via isolated `rtpipeline` and `rtpipeline-radiomics` conda environments. [Learn more →](technical/architecture.md)

### Custom nnU-Net Models

Plug-and-play support for institution-specific segmentation models. [Learn more →](features/custom_models.md)

---

## Documentation Sections

<div class="grid cards" markdown>

-   **Getting Started**

    ---

    From zero to your first analyzed patient

    [:octicons-arrow-right-24: Introduction](getting_started/index.md)

-   **User Guide**

    ---

    Output formats, interpretation, troubleshooting

    [:octicons-arrow-right-24: Output Reference](user_guide/output_format.md)

-   **Features**

    ---

    CT cropping, radiomics robustness, custom models

    [:octicons-arrow-right-24: Feature Docs](features/ct_cropping.md)

-   **Technical**

    ---

    Architecture, parallelization, security

    [:octicons-arrow-right-24: Technical Docs](technical/architecture.md)

-   **Case Studies**

    ---

    Real-world research applications

    [:octicons-arrow-right-24: Case Studies](case_studies/index.md)

</div>

---

## Limitations & Disclaimers

!!! warning "Research Use Only"
    RTpipeline is a **research tool** and is **not a medical device**. It has not been validated for clinical decision-making and should not be used for patient care without independent validation by qualified professionals.

**Important limitations:**

- **Segmentation accuracy**: TotalSegmentator and custom models may produce errors. Always review AI-generated contours before clinical use.
- **Robustness benchmarks**: The 98-99% sensitivity figures cited in documentation are **literature benchmarks** from Zwanenburg et al. (2019), not performance guarantees for this implementation.
- **IBSI-informed reporting**: Features are extracted via PyRadiomics with documented settings. No claim of IBSI compliance is made without independent digital-phantom validation.
- **Multi-center use**: Site-specific validation is essential before deploying across institutions.

---

## Citation

If you use RTpipeline for research, cite the software itself and the underlying tools:

```bibtex
@software{rtpipeline_2_4_0,
  title = {RTpipeline: Automated Radiotherapy DICOM Processing Pipeline},
  author = {Stawiski, Konrad},
  version = {2.4.0},
  url = {https://github.com/kstawiski/rtpipeline},
  year = {2026}
}
```

The repository also includes `CITATION.cff` for machine-readable citation metadata. Manuscripts using unreleased repository bytes must also cite an immutable git commit or container digest.

Additionally, please cite:

- **TotalSegmentator:** Wasserthal et al., *Radiology: Artificial Intelligence* (2023)
- **PyRadiomics:** van Griethuysen et al., *Cancer Research* (2017)
- **IBSI:** Zwanenburg et al., *Radiology* (2020)

---

## License

This project is licensed under the MIT License. See [LICENSE](https://github.com/kstawiski/rtpipeline/blob/main/LICENSE) for details.
