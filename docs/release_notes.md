# Release notes

## Unreleased

## 3.0.12 — 2026-12-05

- Inward contour perturbations remove voxels whose centres lie within the
  offset radius of a background voxel centre, using the image spacing. The
  robustness stage recomputes measurements produced by earlier versions.
- Radiomics robustness summaries retain full precision for ICC confidence
  limits. Stability classification uses the lower limit when available.
- ICC estimates and confidence limits use stable variance calculations. Exact
  agreement across raters gives an ICC of 1 when ratings vary across subjects.

## 3.0.11 — 2026-12-05

- RTSTRUCT masks on a planning CT equalized by dcm2niix use the nearest acquired
  mask plane. The export records the mapping rule and greatest slice-normal
  distance.
- A planning CT with one rescaled value throughout follows the existing
  no-planning-CT workflow. Organize records the value and number of slices.
- The radiomics robustness stage recomputes historical measurements when the
  course's published planning CT was equalized by dcm2niix.

## 3.0.10 — 2026-12-01

This is the first published release since 3.0.6. It includes the changes of 3.0.7,
3.0.8 and 3.0.9, which have their own sections in the
[release notes](release_notes.md). Measured values are the same as in 3.0.9. DVH
outputs, `RS_custom.dcm` and robustness results are bound to the code that produces
them, and that code changed, so the workflow recomputes them after an upgrade.

### Memory

- The DVH stage measures automatic (NIfTI) structures one at a time. It used to read
  every TotalSegmentator mask of a course at full CT size before measuring any of
  them; with about 120 masks on a 512 × 512 × 300 CT the masks alone took about
  9 GiB, and one study host ran out of memory. Custom structures are now built from
  compact copies of only the source structures their configuration names. On a
  synthetic course of that size with one ROI worker the stage peaks at about 2 GiB.
  Mask memory no longer grows with the number of structures; the DVH curves still
  take about 2 to 5 MiB per structure at clinical doses. DVH rows, their order and every value, the DVH curves,
  the derived masks and `RS_custom.dcm` are byte-identical to 3.0.9.
- The governed `RS_custom.dcm` builder no longer keeps a full-size mask of every
  structure: it keeps only the source structures the configuration names and builds
  one custom structure at a time.
- At the start of each course the DVH stage logs an estimate of its peak memory, from
  the CT and dose grid sizes, the maximum dose, the ROI thread count and the number
  of candidate structures. It assumes contours lie on CT planes and is a guide for
  sizing hosts, not a limit.

### Repeated validation

- An optional cache of file digests lets repeated workflow validations skip reading
  files whose identity (device, inode, size, modification and change time) has not
  changed. It is off unless `RTPIPELINE_DIGEST_CACHE_DIR` is set, caches only files on
  the cache folder's own file system, and only on file systems with a trustworthy
  change time (ext2, ext3, ext4, xfs, btrfs, tmpfs, zfs, nfs, nfs4). A file changed
  less than three seconds before it was hashed is never stored.
  `RTPIPELINE_DIGEST_CACHE=off` forces every read. Digests are the same with the
  cache on or off.

## 3.0.9 — 2026-11-30

- MR radiomics tables and checkpoints no longer make an organized course appear
  stale during aggregation or trigger quarantine on resume. Organize still
  checks for added, removed, or changed files in its own inventory.

## 3.0.8 — 2026-11-29

- Cohort radiomics robustness aggregation caches each structure, segmentation source,
  and extraction arm together. An optional worker pool is available through the Python interface (`workers=`).
  The workflow runs this step serially. Cohort summary values and raw measurements
  are unchanged.

## 3.0.7 — 2026-11-24

Release 3.0.7 was not published separately; its changes are part of 3.0.10 (see
[citing](citing.md)). This release corrects the Vx volumes that 3.0.5 and 3.0.6
report when a dose sample lies within floating-point rounding of a threshold. After
upgrade, the workflow recomputes the DVH outputs, because the code that produces
them has changed. Compared with 3.0.6, values change only for the ROIs described
below.

### DVH

- A Vx volume (V1Gy to V60Gy, V95%Rx and V100%Rx) counts a dose sample, or a
  histogram bin edge, that lies within 1e-9 Gy below the threshold as reaching it.
  Since 3.0.5 the comparison was exact. Interpolating a dose grid in floating point
  returns values a few units in the last place away from the nominal dose: a uniform
  20 Gy field sampled between grid points gives 19.999999999999996 Gy, and 3.0.5 and
  3.0.6 left such samples out of V20Gy. The tolerance is far above that rounding
  error and below the dose step of clinical RTDOSE grids. An ROI with no
  sample or bin edge within 1e-9 Gy below a threshold is measured exactly as in
  3.0.6.

### CT radiomics and robustness

- An RTSTRUCT that contains an ROI numbered 0 keeps its DICOM identities. The ROI
  number was tested for truth, so number 0 counted as missing, and every ROI of
  that structure set received a content-hash mask identity and a name-hash ROI
  identifier in the CT radiomics and robustness tables instead of the structure
  set's SOP Instance UID and its ROI number. Feature values are unchanged. The same
  test in the reading of a plan's target dose references is corrected.
- Known behaviour, unchanged in this release: with the parallel CT radiomics
  backend, which the workflow uses unless `radiomics.sequential` is set, a structure
  set with ambiguous ROI names does not refuse the course. The ROIs with ambiguous
  names are recorded as not extracted and the other ROIs are measured. The
  sequential and Conda backends and the robustness stage refuse the whole course
  (`RTSTRUCT_AMBIGUOUS_ROI_NAME`), as described for 3.0.5.
- `radiomics.roi_class_map_file` names a governed CT ROI class map for a workflow
  run. Until now the workflow always bound the packaged map, so a study with its own
  adjudicated structure classes could not use them without a separate driver. The
  map's version, hash and content are bound into the radiomics and robustness
  configuration as before, each CT row records the map it was classified with, and a
  changed map recomputes CT radiomics and robustness. A configured file that is
  missing stops the workflow, and so does a map whose class windows differ from the
  windows this release applies. Without the key the packaged map is used and results
  are unchanged. A radiomics stage started outside the workflow with the key set is
  refused, because only the workflow binds the map.
- Known behaviour, unchanged in this release: robustness rows written by the
  parallel path carry no class map version or hash of their own; the map is bound
  by the radiomics configuration dependency and recorded on the nominal CT rows of
  the same ROI. The sequential path's condition cache does not bind the map: after
  changing the map, remove a course's `.robustness-progress` before a sequential
  rerun (the course completion refuses stale rows otherwise).
- Target robustness no longer refuses a whole course for an unselected name
  collision in the generated structure set. Where `RS_custom.dcm` holds two
  declarations of one name (a copied clinician contour and the pipeline's derived
  structure of that name, for example `bowel_bag`) and neither is selected for
  robustness, the stage refuses those declarations by ROI number, records the
  refusal with its file, SOP instance UID and both colliding declarations, and
  measures the unambiguous targets as before. A collision that touches a selected
  structure, a collision in the clinician's or a model structure set, and two
  declarations of exactly the same name still refuse the course. Campaign closure
  records an identity refusal only when the failure names that collision in that
  file. Nominal radiomics already refused only the colliding name.
- A course with MR series is no longer dropped after its segmentation. Where
  organize's best-effort conversion left an MR series without a NIfTI, the
  segmentation stage writes one under `MR/<series>/NIFTI/`; organize counted every
  file under `MR/` as its own, so the course's organize publication then looked
  stale, the next launch withdrew the course manifest, reran organize and moved the
  course to technical quarantine. MR NIfTI files are no longer part of the organize
  publication.
- The per-ROI radiomics time limit can no longer end as a missing feature. When
  the limit fired while PyRadiomics was computing a feature, PyRadiomics caught the
  error and recorded that one feature as missing; the row then completed as a
  success, and for `glcm_MCC`, the slowest feature and the one allowed to be
  undefined, it was accepted as `complete_with_undefined`. The limit now ends the
  extraction and the ROI is recorded as timed out. Rows of earlier releases with
  `radiomics_feature_completeness` equal to `complete_with_undefined` may hold
  such a value lost to host load.
- A CT radiomics worker pool that breaks three times in a row without finishing an
  ROI task (a worker killed again and again, typically by the operating system for
  memory) now fails the course with an error. It used to repeat the same round
  without end and without a record. A pool that breaks and then recovers is
  retried as before.
- `radiomics.task_timeout` and `segmentation.timeout` set the per-ROI extraction
  limit and the TotalSegmentator limit from the workflow configuration. Both are
  execution settings and do not invalidate results. The defaults are unchanged.

## 3.0.6 — 2026-11-21

Cite this release by version and by the DOI archived for the `v3.0.6` tag (see
[citing](citing.md)). This release removes a refusal introduced in 3.0.5 for ROIs
whose contours on one plane differ in position only by floating round-off. After
upgrade, the workflow recomputes the DVH and course metadata outputs, because the
code that produces them has changed. Compared with 3.0.5, values change only for
the ROIs described below.

### DVH

- Contours on one axial plane whose mean z positions differ only by floating
  round-off are treated as one plane when dose is interpolated onto contour
  planes. 3.0.5 kept them as separate planes; once the rebuilt frame offsets were
  encoded, neighbouring positions could become equal and the ROI was refused with
  "RTDOSE planes must be strictly monotonic". Positions within 1e-9 mm of each
  other, or of the first or last dose plane, now form one plane, sampled at a dose
  plane when one of them lies on it. An ROI whose contour planes are all more than
  1e-9 mm apart and from the dose boundary planes is measured exactly as in 3.0.5.

## 3.0.5 — 2026-11-20

Cite this release by version and by the DOI archived for the `v3.0.5` tag (see
[citing](citing.md)). This release corrects DVH, dose-selection and radiomics
robustness behaviour found in an independent review of 3.0.4, and adds the public
DVH validation harnesses. Whether a course's values change depends on its data,
for example on contour spacing, dose-grid coverage and dose selection. After
upgrade, the workflow recomputes DVH, radiomics and robustness outputs made by
earlier 3.0 releases, because the code that produces them has changed.

### DVH

- Dx endpoints take the hot end of an exact cumulative-dose plateau, including
  D2cc. Vx counts samples at the threshold; histogram-only Vx includes bins whose
  lower edge meets it.
- Each axial contour plane is weighted by the slab between the midpoints to its
  neighbours, and the two end slabs extend by half their adjacent interval, so
  unequal slice spacing no longer biases ROI volume and DVH.
- RTDOSE frame positions are honoured as declared, including unequal spacing and
  descending offsets. Integer dose samples are interpolated in floating point
  before dose scaling.
- Below one centigray, endpoints and homogeneity come from exact samples,
  including D90 for rotated NIfTI masks. Otherwise the RTSTRUCT histogram uses
  0.01 Gy bins, with mean dose at bin centres, minimum and maximum at populated
  upper bin edges and interpolation between bin centres for Dx.
- For an ROI only partly inside the dose grid, the contour-derived ROI volume and
  the dose-grid-covered volume are reported separately, whole-ROI dose metrics are
  withheld, and the legacy diagnostic Vx counts only the sampled volume at or above
  each threshold.
- Dose metrics are withheld for an ROI whose frame of reference is missing or
  differs from the dose. ROI number 0 is kept, and an ROI with too few contour
  planes is distinguished from one containing no dose-grid point.
- Duplicate measurements are collapsed only when the RTSTRUCT SOP instance and the
  ROI geometry match. A table holding only refusals is recorded as a
  nonmeasurement with its ROI dispositions.
- Prescription-relative metrics are normalised to the nominal total reported in the
  row, and withheld when the target or dose scope is unresolved.
- DVH reuse is bound to the bytes of the authoritative plan, dose, structure set and
  delivery records.

### Dose selection and the course contract

- Equally ranked dose grids are refused when the course evidence cannot break the
  tie, instead of being ordered by file name.
- Beam doses are summed only when beam and fraction-group coverage is complete and
  disjoint, and composite interpolation requires support from every component grid.
- The authoritative RTDOSE and every selected RTDOSE must be physical dose in Gy.
- Re-export of original masks into a contracted course requires the contracted
  RTSTRUCT and planning CT, and binds the NIfTI provenance sidecar the contract
  validated, wherever it is stored.

### ROI identity

- Original segmentation, RTSTRUCT geometry and custom structures share one
  name-collision rule, and custom structures with ambiguous sources are withheld.
- Manual ROI precedence applies within each patient and course.

### Radiomics and robustness

- Robustness measurements are bound to the planning CT bytes, the baseline CT
  radiomics publication and its extraction parameters, at production, reuse and
  aggregation. A robustness run with parameters different from the baseline is
  refused. With no parameter file configured, the packaged YAML is bound directly.
- HU-dependent features and noise perturbations are withheld for CT whose
  intensities are not verified HU, in every extraction arm. Non-HU CT leaves the
  HU range fields empty.
- Translations, contour realisations and volume changes record what was requested
  and what was realised. A shift that cannot be realised, a contour clipped at the
  image edge and an unavailable realisation are recorded as geometric
  nonmeasurements with their evidence, and worker identity mismatches as technical
  failures. Small subvoxel shifts keep their requested vector.
- Undefined ICC, and ICC with fewer than five non-missing values, is reported as
  `not_evaluable` in the exploratory package summary, which also requires the
  configured number of perturbation conditions. Study analyses such as O7 follow
  their own specifications.
- The CT image cache is bound to the requested series UID and its ordered content.
  Sequential resume is bound to extraction parameters, the ROI map, HU status and
  the effective perturbation settings.
- `--stage radiomics` applies the YAML settings (explicit flags take precedence),
  the Snakefile requires the named radiomics interpreter, and ICC errors propagate.
- Optional IBSI preprocessing keeps zero-spacing axes and counts the prepared binary
  mask.
- `radiomics_robustness.segmentation_perturbation.course_specific_seeds` makes noise
  and contour seeds course-specific; the default seed sequence is unchanged.
- The native ROI gate is `radiomics.min_voxels`: the shipped configuration selects
  64, and an omitted setting defaults to 120. PyRadiomics separately requires more
  than 64 resampled voxels under `minimumROISize: 64`.

### Validation

- `validation/dvh_accuracy` and `validation/dvh_extension` hold the synthetic DVH
  benchmarks: analytic accuracy on 120 cases, and the extended design of 1,208
  cases covering small volumes, NIfTI masks and rotated dose grids. Their verifiers
  pass only on complete evidence: every planned case, the full generated input
  inventory with its digests, an exact terminal disposition for each case without a
  measurement, and the recorded benchmark script digests.

## 3.0.4 — 2026-11-17

Cite this release by version and by the DOI archived for the `v3.0.4` tag (see
[citing](citing.md)). This release fixes the duplicate-ROI-name issue listed
under 3.0.3: contours are selected by ROI number wherever ROI identity matters.
Structure sets in which every ROI name is distinct give the same exported masks
and the same DVH, radiomics and robustness values as in 3.0.3.

- When two ROIs in one structure set share a name, `Segmentation_Original`
  exports each from its own contours, and each DVH row takes its cropping flag
  from its own ROI. 3.0.3 and earlier exported the first ROI's mask for both.
  Names that differ only in case or surrounding whitespace, or that become the
  same file name once sanitized, also count as colliding.
- Collision-free `Segmentation_Original` exports keep their released file names
  and stay current after upgrade. Only ROIs in a colliding group get file names
  of the form `<stem>__roi-<number>.nii.gz`, and the manifest records their ROI
  numbers. Custom-model anchors, Dice references, QC and `re-export-original`
  find masks through the manifest.
- Radiomics and robustness are keyed by ROI name, so they refuse a course in
  which any source holds an ambiguous ROI name and write no measurement rows for
  that course, including its unambiguous ROIs. Serial CT radiomics in 3.0.3
  measured only the first ROI of a duplicated name. The CT ROI ledger and the
  robustness failure disposition record the refusal as
  `RTSTRUCT_AMBIGUOUS_ROI_NAME`, with the colliding ROI numbers and source, and
  count it as an identity refusal, not a technical failure. Once the colliding
  ROIs are renamed in the source structure set, the next run measures the course.
- A custom structure is no longer built from the first of several source ROIs
  whose names match once case and punctuation are ignored. The structure is
  withheld and the refusal is recorded as `CUSTOM_SOURCE_AMBIGUOUS_NAME`. An
  exact name match still takes precedence.
- The new command `rtpipeline re-export-original` rebuilds
  `Segmentation_Original` from explicit RTSTRUCT, CT series and reference NIfTI
  paths, for legacy trees that source discovery cannot rebuild (see
  [original-structure re-export](original_segmentation_reexport.md)).
- After upgrade, the workflow recomputes QC, RS_custom, radiomics and robustness
  outputs made by earlier 3.0 releases, because the code that produces them has
  changed. Collision-free original exports are reused.

## 3.0.3 — 2026-11-16

Cite this release by version and by the DOI archived for the `v3.0.3` tag (see
[citing](citing.md)). DVH, radiomics and robustness are computed by the same code
as in 3.0.1 and 3.0.2. This is the first 3.0 release with a published container
image, `kstawiski/rtpipeline:3.0.3`: the tests that run inside the image failed
for 3.0.1 and 3.0.2, so neither published one. Run `organize` again on projects
processed with 3.0.0 or earlier (see 3.0.1).

- The main environment pins rt-utils 1.2.7, the RTSTRUCT rasterizer used for
  every validated measurement. Without the pin, the container build, and any
  environment created from `envs/rtpipeline.yaml` or installed with pip, could
  resolve rt-utils 2.5.0, which rasterizes contours differently: a contour
  written and read back gained boundary voxels. The image build checks the
  installed version, and installs from `pyproject.toml` pin it as well. In an
  existing environment, `python -c "from importlib.metadata import version;
  print(version('rt-utils'))"` should print 1.2.7; if it does not, reinstall and
  rerun the affected courses.
- The workflow validates organize receipts with the main-environment interpreter,
  through the existing workflow delegate, instead of inside the Snakemake
  interpreter, so a Snakemake installation without the scientific packages can
  resume a project. Course expansion also waits when a course that the organize
  ledger lists as validated no longer passes its contract, progress or receipt
  check; organize then runs again for that course.
- An invalid `declared_on` date in a concurrent-dose declaration reports
  `declared_on must be YYYY-MM-DD` on every supported Python. Python 3.10 used to
  stop at its own date error first. Dose selection is unchanged.
- Release testing runs the full suite inside the image, with the repository
  history mounted read-only and the Snakemake and radiomics runtimes declared. The
  Python 3.10 suite runs on the locked dependencies; tests that need conda,
  Snakemake or the radiomics environment report an explicit skip there.

Known issue, fixed in 3.0.4: when an RTSTRUCT holds two ROIs with the
same name, the `Segmentation_Original` export writes the first ROI's mask for
both, serial CT radiomics measures only the first, and a custom structure whose
source name matches several ROIs once case and punctuation are ignored uses the
first of them. DVH dose values are computed per ROI number and are not affected.
Structure sets in which every ROI name is distinct are not affected.

## 3.0.2 — 2026-11-16

Cite this release by version and by the DOI archived for the `v3.0.2` tag (see
[citing](citing.md)). Pipeline behaviour is identical to 3.0.1, including the
placement of clinical contour masks by physical voxel coordinates (see 3.0.1).
Run `organize` again on projects processed with 3.0.0 or earlier.

- `uv.lock` records the package version, so `uv sync --locked` succeeds on a
  release checkout.
- The local-installer check runs on a macOS runner image that GitHub supports.
  The container image still did not publish, because its in-image tests failed
  (fixed in 3.0.3). No container image was published for 3.0.1 either.
- The container label, the Apptainer definition, the setup scripts, the installer
  receipt and the documentation examples name 3.0.2.

## 3.0.1 — 2026-11-16

Run `organize` again on projects processed with 3.0.0 or earlier: clinical
contour masks exported by those versions are refused and re-exported
automatically.

### Clinical contour masks are placed by physical voxel coordinates

- In 3.0.0 and earlier, the NIfTI masks exported from a course's clinical
  RTSTRUCT into `Segmentation_Original/` could be mirrored front to back, along
  the image row axis. The exporter wrote the RTSTRUCT mask in DICOM row order
  under the header of the dcm2niix planning-CT NIfTI, whose rows dcm2niix stores
  in the opposite order. The header described the correct grid while the voxels
  were mirrored, so a mirrored mask lies partly outside the anatomy it outlines.
- 3.0.1 maps every mask onto the planning-CT NIfTI by physical voxel
  coordinates. Only an exact permutation or flip of axes is accepted, and a
  grid that is not equivalent is refused rather than resampled. Each
  successful export records the schema `rtpipeline-original-segmentation-v2`
  and the geometry status `exact_physical_mapping`. A refused grid leaves a
  record with the status `MASK_GRID_NOT_EQUIVALENT` and no masks.
- Every consumer refuses a mask without the `exact_physical_mapping` status,
  and `organize` re-exports legacy exports, so masks written by earlier
  versions cannot be used.
- The clinical DVH, radiomics and robustness paths read contours from the
  RTSTRUCT itself and never read the exported masks, so their results for
  clinical structures were not affected. Custom models were affected where
  they used an exported clinical mask as the anchor that selects which
  predicted component is kept, as the box prompt for MedSAM, or as a Dice
  reference. Their structures, and the DVH, radiomics and robustness results
  computed from them, can differ. After re-exporting the clinical masks,
  regenerate those custom-model outputs and the analyses that depend on them,
  and repeat any analysis outside RTpipeline that read `Segmentation_Original`
  masks produced by 3.0.0 or earlier.

### Other changes

- RTSTRUCT rasterization for radiomics uses one pinned OpenCV provider
  (headless 4.8.1) in the radiomics environment; the main environment keeps its
  own OpenCV pin. Outputs record the rasterizer identity they were built with.
- A durable progress journal and verified result cache let DVH, radiomics and
  robustness resume after an interruption without repeating completed work or
  reusing a result whose inputs changed.
- D2cc is exported on every DVH path. A collapsed DVH keeps its unbinned mean
  and maximum dose and integral dose; dose quantiles keep histogram resolution.
  DVH contour dispositions and outside-grid structures are published
  explicitly. The published DVH table schema is pinned across pandas versions.
- Equal prescriptions without treatment records no longer establish that plans
  are revisions of one another. Such plans keep their plan membership without
  a course dose grid unless revision evidence or strict plan equivalence links
  them. An explicit concurrent-component declaration can authorize a physical
  sum of dose grids, while course fraction totals and summed reference-point
  doses stay withheld.
- Treatment-scope rules 1.1.0 are available, with governed robustness target
  selection, structure exclusions and gap accounting.
- A multi-plan composite course dose can be published for descriptive DVH.
- Planning-CT conversion, conversion provenance and cache reuse are validated
  more strictly, and the parallel CT radiomics backends publish rows in ROI
  enumeration order, including rows reused from a checkpoint.
- Tests use synthetic course keys, and a CI check flags likely patient course
  keys in tracked text.

## 3.0.0 — 2026-10-25

Cite this release by version and by the DOI archived for the `v3.0.0` tag (see
[citing](citing.md)). Projects upgrading from 2.x re-run the stages whose
completion evidence was produced by earlier code; outputs without
configuration-bound completion receipts are invalidated automatically.

### RTsegmentator as a segmentation source

- The `segmentation_custom` stage can send each course's contracted planning CT to
  an [RTsegmentator](features/rtsegmentator.md) portal, configured under the new
  `rtsegmentator` section, and import the returned RTSTRUCTs into
  `Segmentation_CustomModels/rtseg_<model>/`. DVH, radiomics and robustness use
  them through the custom-model contract with the segmentation source
  `CustomModel:rtseg_<model>`.
- `rtpipeline rtsegmentator-import` imports result packages downloaded from a
  portal into an organized course and removes that course's `segmentation_custom`
  receipt, so the next workflow run repeats the stage and re-runs DVH, radiomics and
  robustness on the imported structures.
- Imports this portal produced for models no longer configured are removed; offline
  imports and imports from another portal are kept. DVH output is regenerated when a
  custom-model source it was built from no longer exists.
- A package is imported only when every file matches its manifest checksum, the
  manifest and each RTSTRUCT reference the course's planning CT series, and the ROI
  names agree with the manifest. The custom-model `manifest.json` records the
  portal URL, job ID, RTsegmentator version, model licence and limitations, and
  `metadata/rtsegmentator_imports.json` records every model's outcome, including
  models that found no structure.
- The RTsegmentator client (`rtpipeline/segmenters/rtsegmentator_client.py`) is
  vendored unchanged from RTsegmentator 1.0.0 and uses only the standard library. It
  streams results to disk, compares the packaged manifest with the portal's copy,
  never replays a job submission after an ambiguous failure and refuses redirects to
  another origin, so proxy credentials stay with the portal.

### Course organization and dose classification

- The organized-course manifest is parsed by `rtpipeline.course_manifest`, and it
  is the authoritative list of validated courses. Consumers no longer rediscover
  courses by scanning the output tree, so a directory no manifest entry names is
  not treated as a validated course.
- Delivered-plan selection requires complete record coverage and strict plan
  equivalence from the exported source files before it deduplicates revisions.
  Prescription, fraction count, and shared treatment records are not sufficient
  on their own.
- When independent delivered plans cannot be reconciled into one course, the
  course keeps its plan membership, and course dose and fraction totals are
  withheld as null rather than summed. `course_fraction_totals_basis` and
  `course_fraction_totals_reason` state which case applies. Per-plan counts stay
  in `delivery_plan_details`. See
  [dose classification](features/dose_classification.md).
- Delivered dose stays null when treatment records cannot support an estimate.
  Unknown delivery is never written as 0 Gy or replaced by the prescription.
- Source-plan dispositions distinguish clinical exclusion from technical hold, so
  a plan that failed materialization or validation is not reported as an included
  course member.

### Radiomics robustness

- A per-course robustness step writes a completion receipt bound to the course,
  the run, the outcome, and the artifact bytes it certifies, replacing a sentinel
  file whose contents were the literal text `ok`. Cohort aggregation revalidates
  every manifest course's receipt instead of scanning for sentinel files, and a
  run that reports success without a receipt fails the rule.
- Robustness failures propagate. The workflow no longer converts a failed
  robustness stage into a successful one.
- The standard perturbation grid is 81 states: three noise levels, identity and
  translated geometry, two contour realizations, and three volume levels. Both
  the resegmented primary arm and the raw sensitivity arm are reported, and shape
  features are computed on full morphological masks.

### MR and multimodality

- MR series and MR course acceptance, rejection, and typed helper failures are
  accounted for explicitly, so a rejected MR series is recorded as rejected
  rather than silently absent from the ledger.

### Custom structures

- A manually authored custom structure keeps authority over an auto-harvested one
  of the same name, and generator epochs are recorded so a stale derived
  structure is regenerated rather than reused.

### Packaging and testing

- The package requires Python 3.10 or newer. The locked `test` dependency group
  runs the suite on the minimum supported Python, so the version floor is
  exercised rather than only declared.
- `xlsxwriter` is a declared dependency. Every conda environment already carried
  it, and pandas prefers it for `.xlsx` output, so pip and conda installations now
  write the same workbook bytes.
- Tests that need the separate PyRadiomics environment or the Snakemake executable
  carry `requires_radiomics_env` and `requires_snakemake` markers. They run in the
  container job and report an explicit skip reason in an environment without those
  runtimes. Tests that compare against earlier revisions read full git history.
- Citation metadata for archiving: `CITATION.cff`, `codemeta.json` and
  `.zenodo.json`.

### Distribution scope

Shared configs and versioned artifacts make consistent local processing
operationally possible. Hash-bound cohort-level packets support
distributed aggregate radiomics reliability analysis. Current packets do not themselves
establish federated model training, secure aggregation, differential privacy,
privacy guarantees, or outcome federation. Federated learning requires a
separately implemented downstream system.
