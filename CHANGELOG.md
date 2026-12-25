# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-12-25

### Upgrade notes

2.0.0 changes what MILIA accepts and what it writes. Nothing that worked correctly is removed: each item below
refuses or replaces behaviour that gave wrong results or never ran, and the entries under Added, Changed, Removed
and Fixed give the details. Deprecated features keep working and warn; every deprecation now names 3.0.0 as its
removal release.

- **Re-process datasets** (`milia --process --force-reload`):
  - every dataset: graphs now store their target names (`y_property_names`) and `molecular_charge`, and a
    configured graph property that is missing or malformed for a molecule refuses that molecule;
  - DFT (VQM24): `x` gains `Vesp` (18 → 19 columns); ANI-1x and ANI-1ccx: `x` gains the `atomic_charge` column
    (Hirshfeld charges);
  - QM9, DFT, DMC and any dataset with the `identifier_coordinate_based` strategy: each molecule is now the
    record's molecule (atoms at their own coordinates); a processed file without its `.molecules.json` record is
    rebuilt from the raw files;
  - ANI-2x, rMD17, xxMD and QDπ: per-atom forces are stored in `node_y`; QDπ graphs no longer carry `forces`;
  - a dataset processed with `StandardizeTargets` (enabled by default before): training stops on the mismatch;
  - the atomization energy is stored in Hartree, not eV, and is a target only when listed in
    `scalar_graph_targets_to_include`; with an atomization energy configured, charged molecules are refused;
  - datasets that hold molecular descriptors: graph descriptors are computed on the hydrogen-suppressed molecule;
    loading an older file warns until it is re-processed.
- **Retrain models.** Checkpoints that are refused, or that load with a warning to retrain:
  - graph regression with one target (the loss compared every prediction with every target of its batch);
  - ensembles trained with a `target_selection` (they trained every target);
  - models with an output projection (`GraphLevelModelWrapper` around SchNet or ViSNet, `ParallelEnsemble` with
    members of different widths): the projections kept their initial weights;
  - Polynormer, SGFormer, NeuralFingerprint, and GIN or EdgeCNN without `jk`, trained for regression or link
    prediction: rebuilt without the prediction head they now get, with a warning;
  - a sequential composition with a stage that does not read node features after another stage (GCN → SchNet);
  - `ARLinkPredictor`, and any checkpoint written before call plans recorded their members;
  - node-level models calibrated before calibration became per molecule (`--predict-uncertainty` refuses them);
  - models trained on pre-transformed data (the default `NormalizeFeatures`) before checkpoints recorded the
    input transforms: served with their inputs as featurized, with a warning;
  - SMILES, InChI and structure inputs need what the checkpoint now records (`input_filters`,
    `explicit_hydrogens`, `qm_input_features`, `input_transforms`, `molecule_creation`); an older checkpoint
    predicts from a dataset of the same type only (`milia --predict --test-path <dataset directory>`).
- **Configuration values now refused** (a `ConfigurationError` or another named error before any dataset is
  processed):
  - `target_selection.target_source: x` or `edge_attr`: a target read from a model input stayed in the input.
    Declare per-atom targets with `data_config.property_selection.<dataset>.node_targets_to_include` (`node_y`);
  - the `node_embedding` task type, also in a plugin manifest's `supported_tasks`: it had no data preparation or
    training path. Embedding models train for `link_prediction`;
  - a loss or metric the task cannot use (`null`, shipped, takes the task's defaults); a configured `out_channels`
    that differs from the width the data gives; a readout other than `mean`, `add` or `max`;
  - a key repeated in a YAML mapping, in every configuration and plugin manifest;
  - a property selected both as an input and as a target; an `atomic_charges_property` the dataset does not
    provide;
  - classification with more than one target column, and `target_column` or `attrs` in the discretization
    settings: name the target with `target_selection`;
  - `data_split.train_ratio` or `val_ratio` of 0, and a requested split part that comes out empty;
  - sample weighting outside graph regression with one target and `mse` or `rmse`;
  - a model name that is both a registered model and an ensemble, an unknown name, and `--ensemble-strategy` or
    `--fusion-method` for a single model;
  - GNNFF, ViSNet with `derivative=True`, ARGA and ARGVA for every task, and PyG layers, decoders and embedding
    models for the tasks they cannot serve, each with its reason;
  - resuming an HPO study recorded with another training objective, or one with finished trials but no record:
    start a new study name.
- **Outputs:**
  - `milia --predict` names its columns after the model's targets (`Etot`, `lower_Etot`, `upper_Etot`,
    `std_Etot`) instead of `prediction_0`, `lower_0`, …; a checkpoint without usable target names keeps the old
    names. JSON output records `output_names`, writes an unbounded interval as `null` named in
    `intervals.unbounded`, and refuses non-finite predictions;
  - node-level models write one row per atom;
  - an SDF/MOL input is read only as structures (every atom with its coordinates);
  - deployment packages are `milia-deployment/2` (`milia-deployment/1` packages still load); the `aws`, `gcp`,
    `azure` and `container` targets write a serving image and their `predict()` raises `DeploymentError` naming
    the endpoint route; passing an `nn.Module` to them raises `DeploymentError`;
  - a registered MLflow model's `charge` input is a double.
- **Python API:**
  - `TargetSource.X` and `TargetSource.EDGE_ATTR` are removed;
  - checkpoint loading reads with `torch.load(weights_only=True)` only; pass `weights_only=False` explicitly for a
    file you trust;
  - acceleration, deployment and transform errors are the classes of `milia_pipeline.exceptions` (subclasses of
    `BaseProjectError`); keyword arguments a transform error does not define are kept in `extra_info`, not
    `details`;
  - `ExportRefusedError` (an `ExportError`) is raised before capture for a model whose export is blocked upstream;
  - TorchScript tracing of a graph model raises `OptimizationError` or `ExportError` instead of returning a model
    fixed to the example's sizes;
  - `pydantic-settings` is no longer installed with MILIA.

### Added

- Declared export refusals (`ModelCapabilities.export_refusals`, `ExportRefusal`, `capabilities.export_refusal`):
  `export_onnx` and `export_pt2` raise `ExportRefusedError` (an `ExportError`) before any capture when the model, or a
  network a composition, wrapper or head holds, declares the format blocked upstream, naming the class, the cause and
  its upstream issue. Declared for SchNet, DimeNet, DimeNetPlusPlus and ViSNet (`.pt2` and ONNX: `radius_graph` reads
  the graph count from tensor values, pyg-team/pytorch_geometric#10915, and pyg-lib's radius operator has no fake
  kernel, pyg-team/pyg-lib#740), GraphUNet (`.pt2` and ONNX: `augment_adj`, pyg-team/pytorch_geometric#10914) and
  SGFormer (ONNX only). Each refusal applies only while a small instance of the same PyG class still fails to export
  in the installed libraries (checked once per process when an export is requested), so it lifts by itself with the
  release that removes the limit. The contract tests report a declared refusal as skipped with its reason; their
  known-failure baseline is empty.
- Sequential and hierarchical compositions link their members at build time
  (`models/builders/composition_links.py`), so every composition of registered models builds, runs and trains every
  parameter: a stage whose built input width differs from what the stage before it outputs gets a learned linear
  projection (as ResNet's projection shortcut and Hugging Face's `enc_to_dec_proj`); a stage that does not read node
  features (SchNet, DimeNet, DimeNetPlusPlus, ViSNet) receives the previous output, projected, in its atom embedding
  (`ModelCapabilities.feature_entry`, early fusion as in SchNetFeatures and Transformer-M), else the previous output is
  concatenated with its output and mapped back to its width (Jumping Knowledge); a stage whose output has one row per
  graph and is followed by a per-node stage (or sits in an intermediate level) passes on its per-atom representation
  joined with its output broadcast to the nodes (`u[batch]`, as in PyG `MetaLayer`), else the node features that
  entered it. The links are rebuilt from the members as built, so a checkpoint reloads to the same model.
  `check_model_capabilities` verifies a declared `feature_entry`.
- One name selects a run's model (`models.selection.model_name`, `--model-name`): a registered model or an ensemble
  defined by name under `models.ensembles` (`models.ensembles.<name>: {strategy, fusion, models}`), so several
  ensembles can be kept and selected; `--ensemble-config FILE` adds its ensemble under its `name` and selects it when
  `--model-name` is not given. Training, HPO and the task check resolve it once
  (`milia_pipeline.models.selection.resolve_model_selection`, validated as a tagged union); a name that is both a model
  and an ensemble, an unknown name, or `--ensemble-strategy`/`--fusion-method` for a single model are refused before
  any dataset is processed. The checkpoint format is unchanged; an ensemble's checkpoint also records the selected
  name (`model_info.selected_name`).
- `models.training.data_split.method` is honoured by training and by every HPO trial (`split_dataset`): `random`,
  `stratified`, `temporal` or `scaffold`, or `null` (shipped) for the dataset's recommended split
  (`DatasetSchema.recommended_split`, `random` for every shipped dataset). Each method's needs are checked on every
  graph before splitting and refused with counts: class labels in `y` (stratified, a classification task), a time
  field (temporal, `data_split.temporal.time_field`), a SMILES or InChI (scaffold). A trial trains and validates on
  the configured split's train and validation parts, so the test part stays out of the search.
- Scaffold split: the molecule is read from the graph's `smiles`, else its `inchi` (`data_split.scaffold.identifiers`);
  Bemis–Murcko scaffolds (`include_chirality`, default false); acyclic molecules form one group; allocation
  `largest_first` (default, rarest scaffolds in test: MoleculeNet, OGB) or Chemprop's seeded `balanced`; the achieved
  fractions are logged. An identifier that fails only RDKit's valence check (an InChI holds no bond orders; those RDKit
  rebuilds for an unusual species, e.g. a DFT N-Si-Si ring, exceed its valence table) is read with RDKit's partial
  sanitization, as the dataset converter reads it, and its scaffold taken with `MurckoDecompose` (the scaffold of a
  valid molecule is unchanged); such molecules are counted in a warning, and an unparseable identifier is refused.
- Every split part a run uses holds data. `data_split.train_ratio` and `val_ratio` must be greater than 0 (training
  fits on the train part and selects on the validation part: best checkpoint, early stopping, calibration, the HPO
  objective); `test_ratio` may be 0. `split_dataset` refuses a part requested above 0 that comes out empty, for every
  method, with each part's size and the requested ratios; for a scaffold split also the parts' and the scaffold
  groups' sizes (DFT's first 200 molecules: 187 acyclic, more than the train part, so whole groups leave validation
  empty), and the dataset's recommended split when it is another method. scikit-learn's splitter errors (split and
  cross-validation folds) are `DataError`s, and every cross-validation fold has a training and a validation part. The
  trainer refuses an empty training or validation loader before the first epoch (it trained with `val_loss` inf and
  failed in conformal calibration), and skips the test evaluation when the test part is empty.
- One hyperparameter type vocabulary (`milia_pipeline.models._param_types`), JSON Schema's names (`float` for
  `number`) plus `module`, `callable` and `tensor`, nullable as a list with `null` (`["integer", "null"]`): the PyG
  introspector writes it, the factory checks values against it and plugin manifests are validated with it.

- A network declares what it is trained with besides its task's loss (`milia_pipeline.models.objectives`): its own
  loss terms and its training phases, read by the `Trainer`. PyG `VGAE` adds its KL divergence (`kl_loss()`, one
  over the batch's node count, as PyG's example), so it trains on its evidence lower bound; `val_loss` stays the task's
  loss. PyG `Polynormer` trains its local attention alone for `local_epochs` epochs, then its local and global
  attention (Deng et al., ICLR 2024); `models.hyperparameters.local_epochs` (shipped `1`) is required, recorded with the
  build inputs, and logged with the epoch each phase starts. The phase a network is in is part of its state dict, so a
  checkpoint reloads in the phase it was saved in; early stopping does not stop a warm-up and counts its patience from
  the last phase's start (`Callback.on_phase_start`); the representation follows the phase (`pred_global`'s input).
- A model's call plan records the plans of the networks a wrapper or ensemble calls (`members`), and a checkpoint
  is refused when a member is called otherwise than when it was trained.
- A model declares where its learned representation is, the input of its prediction head or of its last
  layer: `RepresentationSpec` (submodule path, `input` or `output`, node or graph level) in `ModelCapabilities`,
  from a model's own `milia_capabilities`, a `milia_representation(hyperparameters)` classmethod, or a provider
  (`register_representation`). `check_model_capabilities` verifies it on two batches: the submodule runs exactly
  once per forward and gives a finite 2-D tensor with one row per node or per graph, of constant width, that is
  not the input features. Declared for PyG's GCN, GraphSAGE, GIN, GAT, PNA, EdgeCNN and MLP (with two or more
  layers, or `jk`), AttentiveFP, SchNet, ViSNet, GraphUNet, SGFormer, Polynormer and RECT_L, and for the example
  plugin; the plugin template shows how. Models without a single site (DimeNet, DimeNet++, NeuralFingerprint,
  PMLP, GNNFF), the transductive LINKX, and PyG's layers, decoders and embedding models declare none.
  `milia_pipeline.models.representation` takes the representation while a built model predicts
  (`recording_representation`): one block per network (each member of a parallel ensemble; the last stage of a
  sequential or hierarchical one), averaged per molecule (`molecule_blocks`), on the eager module of a compiled
  model; a network without a representation makes the whole model unavailable, with the network named, and a
  forward in which a site did not run exactly once is refused. This is the basis of the applicability domain.

- The best checkpoint records its applicability domain (`models.evaluation.applicability_domain`: `enabled`, `k`
  = 10, `alpha` = 0.05, `max_reference` = 20000; an unknown key or an invalid value stops `milia` before any
  dataset is processed, and `--validate-config` checks it too). After the test pass and the conformal
  calibration, a reference of at most `max_reference` training molecules is drawn on a stream derived from the
  training seed (`SeedSequence` spawn key, independent of the shuffling), and each molecule's representation
  blocks are standardized per dimension with the reference's population statistics (dimensions constant over the
  reference dropped), weighted by 1/√dimensions and concatenated. A molecule's score is its mean Euclidean
  distance to its `k` nearest reference molecules (float64, CPU); the validation molecules calibrate the scores,
  and a molecule whose conformal p-value is at most `alpha` is outside the domain, flagged and still predicted. The
  record (`applicability_domain` in `best.pt`) holds the reference, the block statistics, the sorted calibration
  scores, the seeds, whether any molecule can be flagged (n ≥ 1/alpha − 1), and the test molecules' counts, loss
  and per-target MAE and RMSE, in and out of the domain and over all of them (equal to the test pass's per-target
  errors). A model without a representation, a run without a validation split or a training split that cannot be
  indexed records why the domain is not available; a run without a best checkpoint records nothing and warns.
  HPO trials do not fit it; the final model does.
- Every prediction reports its molecules' applicability domain: a score, a conformal p-value and `in_domain`
  (false: outside the domain, flagged; the prediction is still made), taken in the same forward pass as the
  prediction, or `available: false` with the reason (not recorded, not available, no representation). `--predict`
  writes `ad_score`, `ad_p_value` and `in_domain` csv columns (an atom's or pair's row repeats its molecule's
  values), a `domain` object in json, and a `<file>.domain.json` sidecar with the file's SHA-256 for npy and pt;
  with `--predict-uncertainty`, `intervals.outside_domain` names the flagged molecules, whose intervals carry no
  coverage guarantee. The server's `/predict` response gains a typed `domain` key; the MLflow model gains optional
  `ad_score`, `ad_p_value` and `in_domain` columns. Packages are `milia-deployment/5`: `model.pt` keeps the
  domain record (formats 1–4 still load and report it as not recorded), the manifest holds its summary, and the
  model card has an applicability-domain section. Reference outputs (format 2) record each example's domain score
  and check it with the outputs' tolerances.
- A molecule whose representation is not finite is not scored (its domain values are null, with a reason); a
  reference or validation molecule that is not finite makes the domain not available.

- A model is checked against its own training outputs wherever it is loaded to predict. At the end of training the
  best checkpoint predicts its recorded examples (the training SMILES and structure example, for the input kinds it
  accepts) through the inference path on CPU, and stores the model's outputs (before unscaling) with the library
  versions as `reference_outputs`; the package keeps them in `model.pt` and the manifest, and the model card names
  them. Packaging, the model server, the registered MLflow model and `milia --predict` predict them again: an output
  that differs (rtol 1e-4, atol 1e-5) is refused, naming the library versions that differ from training (a later
  RDKit can move generated conformers) and the remedies (the training environment, or retraining); the same outputs
  under other versions log one warning naming them. A checkpoint written before this release warns when its
  recorded versions differ and is used as before.

- A classifier says what its classes are. The data preparation describes them (`data_preparation.class_record`:
  the classified target — level, attribute, column, name — and, for float targets, the discretization strategy, the
  bin edges fitted on the training split and each class's value range `(lower, upper]`, the first and last
  open-ended, as `DiscretizeTargets` assigns them); the run records it (`run_info.targets.classes`), the package's
  signature carries it (`signature.outputs.classes`), the model card lists each class's range and the server's
  response returns it (`classes`). A classifier's model family names the classified target and how its classes were
  made (not the fitted edges); a regressor's family is unchanged.

- The MLflow registry takes edge-level packages: the registered pyfunc model answers as the server does, per
  instance one value per atom pair in each output column (an array), an `atom_pairs` column (`[i, j]`, `i < j`) and
  `atomic_numbers`, with `<output>_lower`/`_upper` arrays for a package calibrated per molecule; a link-prediction
  model serving structures takes an optional `atom_pairs` input column (array of `[i, j]`), the pairs to score.
  Before, the registry skipped an edge-level package with its reason.

- The model server answers edge-level models (`edge_regression`, `edge_classification`, `link_prediction`): per
  instance, one row per atom pair with `"output_level": "edge"`, the pairs in `atom_pairs` (`[i, j]`, `i < j`) and the
  instance's `atomic_numbers`, a bond's two directions combined as `milia --predict` combines them; intervals of an
  `edge_regression` package calibrated per molecule nested alike. A structure instance of a link-prediction model may
  name its own `atom_pairs` (which may or may not be bonds; PyG's `edge_label_index`), refused with the reason for
  another task type, for pairs that are not two different atoms of the instance, or when the model's dataset builds
  the molecule in another atom order. At startup the server checks an edge-level package's output count per atom
  pair (an edge classifier's row is its class).
  Before, the server refused to start for an edge-level model.

- MLflow model registry for deployment packages (`models.deployment.registry`, the `mlflow` extra; off by default).
  Each published version (after a passing gate, or `milia --deploy`) is logged as a pyfunc model (Models from Code,
  nothing pickled; the package folder as its artifact) and registered under one registered model per model family
  (`milia.<family id>`); the alias (`champion`) moves to it, and the version records its package SHA-256, folder,
  approval (gate or manual) and the training commit. A package already registered is not registered again.
  The pyfunc model takes one row per instance (`smiles`, or a structure's `atomic_numbers` and `coordinates`), as
  the package serves them, and returns one column per output (per-atom arrays for node-level models, conformal
  bounds when calibrated); MLflow checks requests against its signature. A package that serves neither input kind
  is published but not registered (the reason is logged). The store is `registry.tracking_uri`, else
  `MLFLOW_TRACKING_URI`, else `sqlite:///<working_root_dir>/mlflow.db`; artifacts go to
  `<working_root_dir>/mlartifacts`. A failed registration leaves the version published and exits 1.
  `--deploy-register` / `--no-deploy-register` override the setting for `milia --deploy`. Enabling the registry
  without MLflow installed is a configuration error. The test image sets `GIT_PYTHON_REFRESH=quiet` (it has no
  git; MLflow's git probe would print a GitPython notice).
- `models.training.seed` seeds a training run (`training.seeding`): Python's `random`, NumPy and PyTorch before the
  model is built, and the training loader shuffles with its own seeded generator (workers seeded from it). The
  shipped configuration sets 42; `null` draws a seed. `run_info.training_seed` and `lineage.training_seed` record it.
  Before, only the data split was seeded, and two runs of the same code, data and configuration gave different
  models (a calibration quantile of 7.20 in one run, 4.59 in the next).

- `run_info.model_source` and a package's `lineage.model_source` record where the model's classes come from
  (`models.model_source`): `pyg` (`torch-geometric`), `milia` (a plugin shipped with MILIA), `distribution` (a plugin
  from an installed distribution, by its entry point) or `directory` (a plugin directory: its path and a SHA-256 of
  its files), each member of an ensemble, and the `name==version` pins that install them; the model card lists them.
  A checkpoint trained before this records none (the card says so).

- The server serves node-level models: per instance, one row of outputs per atom (`predictions[i][j]`, atom `j` of
  instance `i`), with `"output_level": "node"` and each instance's `atomic_numbers` in that order; conformal
  intervals are nested alike. Graph-level responses carry `"output_level": "graph"`. The start-up check counts a
  node-level model's outputs per atom. Edge-level models, and task types naming no level, are still refused.

- Node-level prediction files: `milia --predict` with a node-level model (`node_*`) writes one CSV row per atom
  (`molecule`, `atom`, `atomic_number`, the outputs and their intervals; `input` repeats the molecule's identifier)
  and one JSON entry per molecule of its atoms' rows, with `output_level` and `atomic_numbers`.
  `capabilities.output_level(task_type)` names what one output row describes (graph, node, edge) and refuses to
  guess an unknown task prefix.

- The server refuses to start for a model whose outputs it does not map to molecules: an edge-level (`edge_*`,
  `link_*`) model, or a task type that names no output level, with the reason (`serving.output_level_refusal`);
  `require_servable` refuses it the same way.

- The server takes structure instances (`{"atomic_numbers", "coordinates", "charge", "identifier", "identifier_type",
  "name"}`, ångström) alongside SMILES in one request, in order, when the model accepts structures and its package
  records a verified structure example; a model that reads atomic positions is now served from structures. The
  server starts when it serves at least one instance kind. A refused instance fails the request with HTTP 422 and a
  `detail.refused` list of `{index, reason}`.
- Training records `run_info.structure_example` (up to five training molecules as structure inputs) and
  `data_info.input_filters` (the structural filters its molecules passed: `max_atoms`, `min_atoms`,
  `heavy_atom_filter`). Packaging (`milia-deployment/4`, `structure_example`) verifies the package reproduces the
  source checkpoint's predictions on the structure example; the model card lists it.
- Inputs outside the training filters, identifiers and structures alike, are refused, each with its index and reason
  (`molecule_filters.input_filter_refusals`, the training filter code; `InputRefusedError`, of which
  `StructureInputError` is now a kind). Identifier graphs carry `z`, as the training graphs do.
- Structure inputs: `milia --predict --test-path <file>.xyz|.sdf|.mol` builds each molecule with its given coordinates
  as the model's training dataset built its molecules (`molecules/structure_inputs.py`: `StructureInput`,
  `read_structures`, `StructureBuilder`; `MoleculeDataConverter.convert_inputs`; `Predictor.prepare_structures`),
  through the training pre-transforms. A molecule taken from the training data gives its training graph (`x`,
  `edge_index`, `edge_attr`, `pos`, `z`), tested for every registered dataset and both creation strategies. The input
  contract accepts `structure` when the checkpoint records `structural_features_config`, `input_transforms`,
  `qm_input_sources` and `molecule_creation` (with `charges` and `featurization`) and no input is a
  `dataset_property`. Coordinate-based creation needs the stated charge; identifier-based creation takes the
  identifier's charge (an InChI or SMILES given with the coordinates, converted to the dataset's identifier kind); a
  charge outside the training charges is refused. Refusals name every refused structure with its reason
  (`StructureInputError`). Coordinates are in ångström and converted to the dataset's units.
- XYZ (multi-frame, extended-XYZ `charge`, `inchi`, `smiles`, `name` comment pairs) and SDF/MOL readers for structure
  inputs; SDF/MOL keep every hydrogen (`removeHs=False`) and a record without 3D coordinates is refused.
- `data_info.molecule_creation.featurization`: the converter switches training read (structural features, passing
  the given coordinates, stereochemistry assignment and its cleanup), which structure inputs are built with.
  Retrain to record them.
- Every processed graph carries `molecular_charge`, the net charge of the molecule as built (the sum of its atoms'
  formal charges), and training records the charges of its training split in `data_info.molecule_creation.charges`
  (`None` when the graphs were processed before the attribute existed: re-process to record them). A structure input
  will state its charge and be checked against this record.
- Input contract: training records how the dataset built each molecule (`data_info.molecule_creation`: creation
  strategy, identifier keys, coordinate units) and where each QM input came from (`data_info.qm_input_sources`:
  `dataset_property` or `coordinates`). The input kinds a model accepts — `identifier`, `structure`, `dataset` — are
  derived from these records and the model's capabilities (`milia_pipeline.models.input_contract`), recorded in the
  package signature (`signature.inputs.kinds`, package format `milia-deployment/3`; formats 1 and 2 still load) and
  the model card, and enforced wherever a model meets raw inputs.

- Per-atom targets from the configuration: `data_config.property_selection.<dataset>.node_targets_to_include` stores
  the listed per-atom properties in `node_y` (a per-atom scalar is one column, a per-atom vector such as `forces`
  is three: `forces[0]` … `forces[2]`, named in `node_y_property_names`), never in `x`. Node tasks read them with
  `target_selection.target_source: node_y` (also the `auto` fallback when `y` is graph-level), and properties can be
  selected by those names. The shipped ANI-2x, rMD17, xxMD and QDπ configurations list `forces` there; their
  graphs gain `node_y` (re-process to use them). A property selected as both an input and a target, directly or as
  the charges `atomic_charge` reads, raises `ConfigurationError` when processing starts.
- Input drift monitoring in serving. Training records a reference of its inputs (`input_reference` in every
  checkpoint and the package manifest): a histogram of each node-feature column of `x`, as the model saw it, and of
  atoms per molecule over the training split (a uniform sample of at most 100000 atoms). The server keeps the same
  histograms over a sliding window of the last `MILIA_DRIFT_WINDOW` molecules (default 1000) and, once it is full,
  scores each feature with the Jensen-Shannon distance to the reference (columns with at most 10 distinct values are
  categorical, with a bucket for unseen values; others are binned at the reference deciles). Features at or above
  `MILIA_DRIFT_THRESHOLD` (default 0.1) drift; `GET /monitoring/drift` returns the report and each change of
  status is logged as one JSON line. The model card states the reference. Packages without one report
  `not_recorded`.
- Prediction intervals (split conformal). After training, the best checkpoint of a regression model is calibrated
  on the validation set and stores, per target, the conformal quantile of its residuals as `calibration` (method,
  `alpha`, `n`, quantiles; `models.evaluation.calibration_alpha`, default 0.1, `null` to turn it off). For a
  `ParallelEnsemble` the residuals are divided by the spread across its members, so intervals widen where the
  members disagree. Each target's interval covers the true value with probability at least 1 − alpha for molecules
  exchangeable with the validation set (marginal, per target). The package manifest and model card carry the
  calibration; `Predictor.predict_with_intervals`, `milia --predict --predict-uncertainty` (which had no effect
  before; CSV columns `lower_<i>`, `upper_<i>`, `std_<i>`) and every serving response (`intervals`) return them. The
  inert `models.prediction.uncertainty_method` and `num_dropout_samples` keys are removed from the shipped
  configuration.
- OSV-Scanner audit of `uv.lock` in GitHub Actions (Google's reusable workflows, v2.7.1): pull requests fail on
  vulnerabilities they introduce; pushes to `main` and a weekly run fail on any known vulnerability, so an
  advisory published after the lock was written is caught. Accepted advisories are listed in `osv-scanner.toml`
  with a reason and a re-triage date (2027-02-15), and a test keeps each one disclosed here.
- `serve` extra: FastAPI, Starlette (floor 1.3.0, the first release without CVE-2026-54282 and CVE-2026-48710)
  and Uvicorn. These are the HTTP server for deployment packages. The Docker images install it, so a package can
  be served by the published image itself.
- `milia_pipeline.models.deployment.serving`: one FastAPI app that serves a deployment package on port 8080.
  - **Routes:** Amazon SageMaker (`GET /ping`, `POST /invocations`, and the `serve` start argument), Vertex AI
    (`AIP_HEALTH_ROUTE`, `AIP_PREDICT_ROUTE`, `AIP_HTTP_PORT`), and `GET /health`, `POST /predict` for Azure ML,
    Kubernetes and Docker.
  - **Requests:** `{"instances": [SMILES, ...]}` returns `{"predictions": [[...], ...]}`, featurized as
    `milia --predict` does. Input is always parsed as SMILES, so a request cannot name a server file.
  - **Limits:** instance count (`MILIA_SERVE_MAX_INSTANCES`, default 1000) and length per SMILES (2000).
  - **Errors:** invalid input returns 422 with the failing index.
  - **Startup:** the package's SHA-256 is checked before the model loads.
- `onnx` extra: onnx, onnxscript and onnxruntime, which ONNX export needs. The test image installs it.
- `mlflow` extra: MLflow 3.18.0, for registering deployment packages in an MLflow model registry. Its packages
  are added to the lock; no locked version moves. The test image installs it; the published image does not.
- `milia_pipeline.models.capabilities`: typed capability tags for model classes (`ModelCapabilities`,
  `OutputSpec`). They record what a model returns (per-node features, one property per graph, a per-node vector
  such as forces, or a node embedding), whether it needs `z` and `pos`, and whether it uses the graph's edges.
  - Resolved for a class and its hyperparameters from the class's own `milia_capabilities` classmethod, a provider
    registered with `register_capabilities` (MILIA registers PyG's AttentiveFP, NeuralFingerprint, SchNet,
    DimeNet, DimeNetPlusPlus, ViSNet, GNNFF, the graph autoencoders, Node2Vec and MetaPath2Vec), or the `forward`
    signature.
  - `supported_tasks(capabilities)` gives the task types that follow from them.
  - `check_model_capabilities(model_class, hyperparameters, graphs)` builds a model and checks its declared
    capabilities against its real outputs; plugin authors can run it on their models.
- `milia_pipeline.models.deployment.pt2_export.export_pt2`: exports a model with `torch.export` to a `.pt2` file,
  PyTorch's replacement for TorchScript, with the capture ONNX export uses (strict mode first; graph models from a
  PyG `Data`/`Batch` with dynamic node and edge counts). By default it writes the `ExportedProgram`
  (`torch.export.load(path).module()` runs it without MILIA's model code), with MILIA's metadata in `milia.json`
  (MILIA and PyTorch versions, input names). With `aot_compile=True` it writes an AOTInductor package compiled
  ahead of time (`torch._inductor.aoti_load_package`; needs a C++ compiler). Each file is loaded back and compared
  with the eager model on the example; a mismatch removes it. The TorchScript deprecation message names it.
- Every checkpoint MILIA's trainer writes records `run_info` (new `milia_pipeline.models.training.run_info`): the
  dataset type and the units its source data declares, the target names (`y_property_names`, or the target
  selection's), the SHA-256 of the resolved configuration, the data split, the git commit when MILIA runs from a
  checkout, the Python, MILIA, PyTorch, PyG and RDKit versions, and up to five training molecules as SMILES.
  Standard training records it; HPO's final training does not yet.
- Deployment package format `milia-deployment/2`. `deployment.json` adds a `signature` (SMILES input, the
  featurization and its node-feature width; output count, names and task type), an `input_example`, the
  checkpoint's `metrics` (epoch, monitored metric, validation metrics at that epoch, test metrics when training
  tested it) and its `lineage` (source checkpoint SHA-256, versions, dataset, split, configuration SHA-256, git
  commit), and a `MODEL_CARD.md` states the same for people. A checkpoint without `run_info` still packages, with
  those fields `null` and "not recorded" in the card; `milia-deployment/1` packages still load. At startup the
  serving app featurizes the input example and refuses to serve when the node-feature width or the output count
  differs from the signature, and every prediction response names its columns (`output_names`).
- `milia --deploy --model-path <checkpoint|package>` publishes a new version `<output_dir>/<model_name>/<N>/` for
  the configured target: the verified package, the serving `Dockerfile` for aws, gcp, azure and container (none for
  local), and `model.onnx` with `onnx.enabled`, all written before the version appears, so a failed step publishes
  nothing (exit 1). Defaults come from `models.deployment`; `--deploy-target`, `--deploy-output-dir`,
  `--deploy-base-image` and `--deploy-onnx`/`--no-deploy-onnx` override them. A package given to `--deploy` is
  verified and copied unchanged. `milia --predict --model-path` also takes a package directory: its `model.pt` is
  checked against the manifest's SHA-256 first (a mismatch exits 1), and the manifest summary is logged.
- A validated `models.deployment` section (`milia_pipeline.models.deployment.settings`): `enabled`, `target`
  (aws, gcp, azure, container, local), `base_image`, `output_dir`, `onnx.enabled`, `predict.input_path` and
  `gate` (`metric`, `mode` min/max, `threshold`, `compare_to_current`). An unknown key or a wrong value is a
  `ConfigurationError`, and training checks the section before it starts. `configs/models.yaml` ships the new
  section, disabled.
- With `models.deployment.enabled: true`, standard training deploys its best checkpoint after the test evaluation:
  the gate checks `gate.metric` against `gate.threshold` and, with `compare_to_current`, against the same metric of
  the newest published version (`mode` min or max); `training_output/gate.json` records the decision either way. A
  failed gate deploys nothing, logs a warning and the run still succeeds; a passing gate publishes the next version
  as `milia --deploy` does, then predicts `predict.input_path` into
  `training_output/predictions_<model>_v<N>.csv`. A failed packaging, export or prediction exits 1 after training.
  HPO's final training does not deploy yet.
- Packages are verified and versioned. `package_checkpoint` reloads the package it wrote as the server loads it and
  predicts the input example (`CCO` when none is recorded); when that differs from the source checkpoint's
  predictions (`rtol=1e-4`, `atol=1e-5`, as ONNX export) it removes its files and raises `DeploymentError`
  (`verify=False` skips the check). New `publish_package(checkpoint, output_dir)` writes
  `<output_dir>/<model_name>/<N>/`: the next integer version, through a temporary sibling that is verified and then
  renamed, so a version is complete and verified or absent and is never overwritten.

### Changed

- Every deprecation now names 3.0.0 as its removal release, those of 1.19.0 and 1.20.0 included (their notes
  named 2.0.0): a deprecation is removed in the first major release after at least one minor release
  that carries it, and the deprecations added in this release ship first in 2.0.0. Every deprecated feature keeps
  its behaviour and its warning until then. One value, `milia_pipeline._deprecation_policy.REMOVAL_VERSION`, gives
  the release to every warning, and a test checks that no warning, help text or document promises a removal in a
  release MILIA has already reached.
- `docs/api/index.md` declares the whole public interface that Semantic Versioning protects: besides the Python
  API, the `milia` command line, every configuration key and accepted value, the files MILIA writes (checkpoints,
  deployment packages, processed datasets, prediction outputs, exported models) and the plugin contracts.
- Energy + force training stays out of MILIA's scope (it predicts molecular properties): GNNFF, a direct force field
  whose only output is per-atom forces (Park et al., npj Comput. Mater. 7, 73 (2021)), is refused for every task
  (before, offered for `node_regression`), and ViSNet built with `derivative=True`, whose forces are the negative
  gradient of its energy and meaningful only under energy + force training, is refused for every task, both with
  the reason and before any dataset is processed (before, ViSNet failed at build, after processing, with a
  gradient-mode message). ViSNet with `derivative=False` (the default), SchNet, DimeNet and DimeNetPlusPlus stay as
  3D property models. A model that declares `differentiates_inputs` is refused for every task through its
  capabilities' refusals (`capabilities.DIFFERENTIATES_INPUTS`, unless it gives its own reason); the factory's
  separate check is removed.
- The dataset configurations no longer offer `forces` "for force-field training" (ANI-1x, ANI-2x, ANI-1ccx, rMD17,
  xxMD, QDπ): they are stored per atom in `node_y`, and MILIA trains no force fields. `configs/models.yaml`'s
  per-atom regression example uses DFT's `Vesp` instead of forces.
- An ensemble's HPO search space is filtered to the parameters its members accept, as a single model's is; a parameter
  both set by a member and searched is refused before any trial runs.
- HPO computes the study's split, or its cross-validation folds, and its task once, before the first trial (as
  scikit-learn's search evaluates every candidate on the same splits); every trial uses them. A `data_split` that
  cannot partition the dataset stops HPO there with its cause (`HPOConfigurationError`, key
  `models.training.data_split`) instead of failing every trial and ending with "No completed trials".

- Hyperparameter types come from a parameter's annotation (structurally: unions, `Optional`, containers, `nn.Module`,
  `Callable`, `Tensor`), else its Google-style docstring type (`out_channels (int, optional)`), else its default's
  type; nothing is guessed from a parameter's name. Every parameter of the 44 discovered PyG models now has a type:
  the 17 that were `"any"` (and accepted any value with an "Unknown type" warning) are checked, and annotations such
  as `Optional[Dict[str, Any]]` (`act_kwargs`, read as a string before) or `Union[str, Callable, None]` (`act`) accept
  what they declare. A schema type outside the vocabulary is refused (`HyperparameterError`); a legacy plugin manifest
  with one has it ignored, with a deprecation warning.
- The shipped `models.training.loss.name` and `models.evaluation.metrics` are `null`: the task's default loss and
  metrics. A configured loss or metric the task cannot use is refused (before any dataset is processed when the task
  is declared), instead of being replaced by the default with a warning; a run whose metrics cannot be created stops
  instead of training without them. The task is no longer inferred from the loss name's default `mse`.
- The shipped ensemble is `models.ensembles.MyEnsemble`, selected by `models.selection.model_name: "MyEnsemble"`;
  `models.ensemble.enabled` and `models.custom_architecture.enabled`, read by nothing, are removed.
- `DataSplitter.random_split` and `k_fold_split` shuffle with their own seeded generator (the same order as before)
  instead of reseeding Python's global `random`.
- Note for library users: under `DDPStrategy` (`find_unused_parameters=False` by default), PyG `Polynormer` needs
  `find_unused_parameters=True`: its global attention is unused in the local phase and its `lin_in` is never called.
  MILIA's CLI training does not use DDP.

- PyG `ARLinkPredictor` scores a pair with its attract inner product minus its repel inner product (its own `decode`;
  Peysakhovich et al.), and its node embedding is both parts concatenated for edge regression and classification;
  before, only the attract embedding was used and the repel layer never trained. A checkpoint scored the old way, or
  written before plans recorded their members, is refused at load (retrain it).
- PyG `ARGA` and `ARGVA` are refused for every task, with the reason: their discriminator and encoder losses oppose
  each other and are minimised in alternate steps with two optimizers (Pan et al., IJCAI 2018, Algorithm 1), which the
  one-optimizer `Trainer` does not do; their discriminator never trained. Their encoder and discriminator construction
  is removed.
- Each task type is declared once, in `milia_pipeline.models.task_spec` (`TaskSpec`, `task_spec`): its level, kind,
  target attributes, preparation, splitting, output width rule and activation, prediction convention, default loss
  and metrics, and whether targets are scaled and conformal intervals apply. Data preparation, the factory, the
  Trainer, HPO, losses, metrics, edge decoding, prediction, serving, MLflow and packaging read it instead of testing
  task names, and an unknown task type is refused, naming the known ones.
- The output width follows the task and the data (`output_width.task_output_width`): one logit for link prediction,
  the class count data preparation made, or the selected target columns (else the target columns the sample graph
  carries at the task's level). HPO trials, cross-validation folds and the final HPO model of node tasks now get it
  (they took the configured `out_channels`, so outputs of width 32 met one target). A configured `out_channels` is
  used only where the data cannot tell, and refused when it differs; `configs/models.yaml` no longer sets it, so an
  edge task's network embeds at `hidden_channels`. A custom architecture whose last layer is not the task's width gets
  a `Linear` output layer, recorded with its layers, and an edge task's custom architecture gets the pair decoder; a
  network whose width is fixed by its construction (PyG `RECT_L`) gets a prediction head to a node task's width.
- Classification of integer-valued targets (any dtype, every value integral) gives one class per distinct value of the
  full dataset, so a value seen only in validation or test has a class; the checkpoint records the values
  (`targets.classes.values`). Real-valued targets keep quantile bins.
- Predictions follow the scikit-learn convention: `predict`, `predict_batch`, `predict_edges`, serving and MLflow
  return regression values, a classifier's class value (the class index of discretized targets) and a binary task's
  label (1 at probability 0.5 or more; before, link prediction returned logits from `predict` and probabilities from
  `predict_edges`). `Predictor.predict_proba` and `predict_proba_batch` return probabilities, and `predict_edges` rows
  of label tasks carry `probabilities`.
- Supported Python: 3.12, 3.13 and 3.14 (`requires-python = ">=3.12,<3.15"`; before, 3.11.5–3.12). 3.11 is dropped:
  NumPy 2.5, SciPy 1.18 and NetworkX 3.7 require 3.12, and 3.11 left SPEC 0's support window in 2025 Q4. 3.12 stays
  (no dependency requires dropping it; Python security fixes until 2028-10). 3.15 is not yet supported: torch
  2.12.1, RDKit 2025.3.6, NumPy, SciPy and ray publish no Linux wheels for it at the locked versions. CI tests
  every supported version; the Docker image and CI's single-version jobs run Python 3.14 (`python:3.14-slim`),
  after the full suite and a training run with DataLoader workers passed on it (3.14 starts worker processes with
  `forkserver` on Linux); the documentation build stays on 3.12, as Read the Docs builds it. Ruff targets 3.12.
- NumPy 2.5.5 (before, 2.4.6), now that MILIA requires Python 3.12. NumPy 2.5 removes APIs deprecated in 2.0
  (`row_stack`, `recfromtxt`/`recfromcsv`, `np.chararray`, the `'a'` dtype alias, two-element vectors in `cross`,
  non-integer input to `bincount`) and `linalg.eig` always returns complex arrays. MILIA uses none of the removed
  APIs, and its one `eig` call (BCUT descriptors) already keeps the real part. Dependabot proposes NumPy minor
  updates again; a major update stays a deliberate change.
- Locked dependency updates (Dependabot): FastAPI 0.165.0 (its new request-body and form-parsing limits apply only
  when configured), PyYAML 6.0.4, SQLAlchemy 2.1.9, kaleido 1.5.2 and Ruff 0.17.6. Ruff's pins in pyproject.toml,
  `.pre-commit-config.yaml` and CI move together, and a test now keeps them equal (Dependabot updates only the
  pyproject.toml pin). The `docs` extra and `docs/requirements.txt` require Sphinx 9.1.1, the version locked since
  Python 3.11 was dropped.
- `milia --predict` reads an SDF/MOL file (or `--predict-format sdf`) only as structures: every atom, hydrogens
  included, with its coordinates, built as the training dataset built its molecules. A model that does not accept
  structures refuses the file, naming the reason and what to do instead (SMILES in a CSV file when the model accepts
  them, retraining, or a dataset of the same type). Before, such a model was given the file without its hydrogens and
  their coordinates, featurized from its SMILES.

- A model trained on values only its dataset holds (a per-atom property in `node_features_to_add`, such as DFT's
  `Vesp`, or the `atomic_charge` feature from the dataset's charges) is refused SMILES and structures with one reason
  that says what to do, wherever it meets requests (server start, `milia --predict` on SMILES or structure files,
  the serving image, the model registry, ONNX export): the values and their dataset, that no request carries them and
  MILIA does not compute them for a new molecule, how to predict with it (`milia --predict --test-path <dataset
  directory>`) and the configuration entries to leave out to train a model that serves SMILES or structures
  (`structural_features.atom`, `data_config.property_selection.<dataset>.node_features_to_add`). Before, the server
  repeated a shorter reason for each request kind and the registry said only "accepted input kinds: dataset; a
  structure needs a verified structure example".

- Deployment versions and the gate are keyed by model family, not by architecture: `<output_dir>/<family>/<N>/`,
  a family being what the model predicts (dataset type, task type, target names and count, source units;
  `<dataset>-<task>-<digest>`, recorded in `family.json`). `gate.compare_to_current` compares only with the newest
  version of the same family scored on the same data split (and, for `val_loss`, the same target scaling); otherwise
  `gate.json` records `not_compared` with the reason and the gate rests on its threshold. Before, a GCN on QM9 and a
  GCN on DFT shared one version sequence and were compared with each other. Versions published before stay in
  `<output_dir>/<model_name>/<N>/` and are not compared with.
- A node-level model is calibrated per molecule: a molecule's conformal score is the largest score among its atoms,
  `n` counts molecules and the calibration records `"scope": "molecule"`, so a new molecule's intervals cover all its
  atoms at once with probability at least 1 − α (per target). Pooling the atoms of a molecule as independent
  calibration points is not covered by the split conformal guarantee. `--predict-uncertainty` refuses a node-level
  checkpoint calibrated before this; retrain it. Edge-level models are not calibrated (their rows are not mapped to
  molecules); they were calibrated on pooled edges before.
- `milia --predict` names its prediction columns by the model's targets (`run_info.targets.names`): `Etot`, `gap`, ...
  instead of `prediction_0`, `prediction_1`, ..., and interval columns `lower_<name>`, `upper_<name>`, `std_<name>`;
  `json` output records `output_names`. A checkpoint without usable names (none recorded, not one per column, or
  duplicated) keeps `prediction_<i>` and `lower_<i>`.
- Identifier and structure inputs need `data_info.input_filters`: a checkpoint trained before this release accepts
  dataset inputs only until it is retrained (fail closed: its training filters are unknown, so its domain is).
- One creation path per molecule-creation strategy: `MoleculeDataConverter` builds every molecule with
  `create_rdkit_mol` and the dataset's charge, and a molecule that cannot be built is refused. A coordinate-built
  molecule that does not carry the charge its bonds were determined for is refused. The atomization-energy refusal of
  ions reads the graph's `molecular_charge`. Processed graphs are unchanged apart from the new attribute; re-process
  datasets and retrain to record the charges.
- Identifier inputs (SMILES, InChI, structure files) are refused, with the reason and the accepted kinds, for a model
  that reads atomic positions (they reached SchNet-type models as float features in place of atomic numbers) and for
  a checkpoint that does not record what identifier featurization must reproduce (`explicit_hydrogens`,
  `qm_input_features`, `input_transforms`): such a checkpoint was served as if the answer were "none" (no hydrogens,
  no QM inputs, no pre-transform). It is predicted from a dataset of the same type; retrain to serve identifiers.
  For a model that refuses identifiers the server does not start, the `aws`, `gcp`, `azure` and `container` targets
  publish nothing (no serving image; use `local`), ONNX export is refused, packaging verifies checksums only, and
  `milia --predict` refuses raw input files before featurizing them.

- Graph-level properties are built by one set of steps for every dataset. `DatasetHandler.enrich_pyg_data` is
  concrete, and a handler that overrides it fails when its class is created; handlers take part through
  `prepare_graph_properties`, `provided_properties` and `add_dataset_extras`. Every processed graph stores the names
  of `y`'s columns (`y_property_names`), so checkpoints record `run_info.targets.names`. A configured graph property
  missing or malformed for one molecule refuses that molecule (graphs without the attribute broke collation or
  silently dropped it for every molecule). When processing starts, every graph-level name must be listed in
  `property_availability.<dataset>` and have one role, or `ConfigurationError` lists the violations. Re-process
  existing datasets.
- Shapes of graph-level properties come from `property_availability.<dataset>.shapes` (`null` for a dimension that
  varies); a property without one takes the first molecule's shape and every molecule must match. The shipped DFT,
  QM9, QM40, ANI-1x, ANI-1ccx and Wavefunction configurations declare them.
- The atomization energy (`atomization_energy_key_name`, e.g. `U0_ATOM`) is stored in the dataset's energy unit,
  Hartree, instead of eV, and is a target only when its name is listed in `scalar_graph_targets_to_include` (the DFT
  handler no longer appends it to `y` as an unnamed column). With an atomization energy configured, a charged molecule
  is refused for every dataset (QDπ: set `calculate_atomization_energy_from: null` to process charged molecules); a
  molecule with an element that has no reference is refused.
- Wavefunction: the scalar targets are the configured ones the file's `feature_tier` extracts, fixed for the run,
  logged once and named (6 of the 20 shipped with `basic`); `mo_energies` and `mo_occupations` are attached only when
  listed in `variable_len_graph_properties_to_include`. `property_availability.Wavefunction.scalar_graph_targets`
  now lists the keys the parser extracts.
- QDπ: `y` comes from `scalar_graph_targets_to_include` (shipped: `[energy]`), and the graph no longer carries a
  `forces` attribute (per-atom forces are in `node_y`); `molecular_charge` is the charge used to build the molecule.
- The atom feature `mulliken_charge` is now `atomic_charge`, and its source is configuration:
  `data_config.property_selection.<dataset>.atomic_charges_property` names the dataset's per-atom charges, which
  must be one of its `property_availability.<dataset>.node_features`. The shipped configuration sets `Qmulliken`
  for DFT, QM9 and QM40 (as before) and `hirshfeld_charges` for ANI-1x and ANI-1ccx; a dataset that sets none has
  no `atomic_charge` column. The converter used to read a fixed `Qmulliken` key, so ANI-1x and ANI-1ccx, whose
  configuration already selected Hirshfeld charges as node features, had no charge column: their `x` gains one
  column (re-process those datasets; models trained on them before need retraining). DFT, QM9, QM40 and the other
  datasets keep the same `x` (DFT checked value by value). The feature is kept or dropped by this setting rather
  than by each handler's supported-feature list, and the property is loaded with the molecule. A
  `atomic_charges_property` that the dataset does not provide raises `ConfigurationError`. Training records the
  feature as `atom.atomic_charge` in `data_info.qm_input_features`, derived from what each structural feature reads
  (charges, coordinates) instead of fixed lists.
- The model registry lists the public models of `torch_geometric.nn.models` (its `__all__`) only. Discovery used to scan
  every module attribute, so classes those modules merely import (`torch.nn` `GRU`, `GRUCell`, `LSTM`, `Linear`,
  `Embedding`) and internal helpers (`TimeEncoder`, `IdentityMessage`, `LastAggregator`, `MeanAggregator`,
  `SignedConv`) were listed as models for every task.
- The task types the model registry lists for a model now follow from its capability tags instead of its name.
  Models that already return one prediction per molecule (AttentiveFP, NeuralFingerprint, SchNet, DimeNet,
  DimeNetPlusPlus, ViSNet) are offered for graph tasks only. GNNFF, which predicts per-atom forces, is offered for
  node regression only. ARGA and ARGVA, like GAE and VGAE, for link prediction and node embedding. Before, these
  models were also offered for node and edge tasks they cannot serve (and GNNFF's forces were averaged into one
  molecular value). A plugin class named like a pooling model is no longer limited to graph tasks by its name; it
  declares graph output with `milia_capabilities` or the manifest's `supported_tasks`.

- The `aws`, `gcp`, `azure` and `container` deployment targets package a MILIA checkpoint and write a `Dockerfile`
  that serves it. The Dockerfile builds `FROM ghcr.io/shahram-boshra/milia:<version>`, or
  `DeploymentConfig.base_image` when set. For `aws` it runs as root, as SageMaker expects. The build checks the
  `serve` extra and the package digest.
  - Before, these targets saved only weights and generated `inference.py`, `serve.py` and `requirements.txt`. Those
    scripts called `torch.load(...).eval()` on the weights and passed raw tensors to a graph model, so they could
    not serve; they are no longer generated.
  - Passing an `nn.Module` to these targets now raises `DeploymentError`, because weights alone cannot rebuild the
    model in another process.
  - `deploy()` checks the package first.
- The `mobile` and `iot` targets (`EdgeDeploymentStrategy`) write a deployment package from a MILIA checkpoint
  and `deploy()` verifies it. Before, they traced the model with an image-shaped placeholder tensor, which a graph
  model rejects, and silently saved bare weights while reporting `ready_for_edge`. `predict()` now raises
  `DeploymentError` instead of returning `None`.
- uv 0.13.7 writes and validates `uv.lock` (Dockerfile, CI and release, and `[tool.uv] required-version =
  ">=0.13.7"`), the uv Dependabot's updater runs: a lock written by a different uv changed its `revision` and
  marker spelling in every dependency PR. uv 0.13.7 accepts the existing lock as it is; the first lock it
  rewrites moves to lockfile revision 5 and respells the CUDA markers, which installs the same packages for every
  extra and supported Python. A test keeps the pins equal.
- `--test-path` and `--model-path` take a relative path as given first, relative to the current directory, then
  under `working_root_dir` (`--model-path` is also looked up by name in `{working_root_dir}/checkpoints/`). Before,
  `--test-path` was resolved only under `working_root_dir`, so the README's `--test-path test_data/molecules.csv`
  failed, and the error listed a location that was never checked. The CLI's validation and prediction share one
  resolver (new `milia_pipeline.path_resolution`), and a missing path lists exactly the locations checked.
  `--preds-path` is unchanged; a relative path is written under `working_root_dir`, as the README and QUICKSTART
  now state.
- Locked dependency updates (Dependabot): kaleido 1.5.0 (with choreographer 1.4.0; orjson is no longer needed),
  optuna-dashboard 0.21.0, PyYAML 6.0.3 and Ray (Tune) 2.60.0; matplotlib 3.11.2, packaging 26.3, plotly 7.1.0
  (bundles Plotly.js 4), pytest 9.2.0 and SciPy 1.17.1 (requires NumPy 1.26.4 or later, the version MILIA locks).
- Documentation tooling: Sphinx 9.0.4 on Python 3.11 and 9.1.1 on Python 3.12 (before, 8.1.3; Sphinx 9.1 needs
  Python 3.12), pydata-sphinx-theme 0.24.0 and myst-parser 5.2.0. `docs/requirements.txt`, which Read the Docs
  installs, now states the same requirements as the `docs` extra, and a test keeps them equal; its comment still
  said MILIA supports Python 3.10.
- The documentation builds without warnings, and warnings now fail the build: CI has a `docs` job that installs
  `docs/requirements.txt` on Python 3.12, as Read the Docs does, and runs `sphinx-build -W`; `.readthedocs.yaml`
  sets `fail_on_warning: true`. The six per-dataset atomic-reference pages (QM40, ANI-1x, ANI-2x, rMD17,
  ANI-1ccx, QDπ) were built but linked from no page; they are now listed on the atomic reference energies page.
  The contributing page's links to the code of conduct, README, changelog and license pointed to files outside
  the documentation and were broken there; they now point to the repository on GitHub.
- The README, `StorageConfig` and `configs/models.yaml` explain how to choose the HPO heartbeat `grace_period` for
  `rdb` storage. It should be `heartbeat_interval` plus the longest stall of a live worker (a suspended process or VM,
  or a slow database), or that worker's trial is failed and the worker stops.
- NumPy 2.4.6 (before, 1.26.4), the last NumPy series that supports Python 3.11; NumPy 2.5 needs Python 3.12. NumPy 2
  changes how Python scalars combine with NumPy values (NEP 50) and breaks the binary interface of packages compiled
  against NumPy 1. Every locked compiled dependency (torch, RDKit, scikit-learn, SciPy, h5py, pandas, matplotlib)
  supports NumPy 2. Ruff's `NPY201` rule now guards against APIs NumPy 2 removed. Dependabot no longer proposes NumPy
  minor updates; NumPy 2.5 comes with the Python-range change.
- pydantic 2.14.3 (pydantic-core 2.50.4), pytest-mock 3.17.0 and Ruff 0.17.4; Ruff's pins in pyproject.toml,
  `.pre-commit-config.yaml` and CI move together. Ruff 0.17 reports a nested `if` that is the last branch of an
  `elif` chain (SIM102); three such blocks are merged into their `elif`, which keeps their behaviour.
- pandas 3.1.1 (before, 2.3.1). pandas 3 infers text columns as the `str` dtype (PyArrow-backed; pyarrow comes with
  `ray[tune]`), makes Copy-on-Write the only mode and parses datetimes at microsecond resolution. MILIA uses pandas to
  read SMILES from CSV files and to write prediction, HPO-analysis and research-API tables, and none of these depends
  on the changed behaviour. pytz and tzdata leave the lock, since pandas 3 no longer requires them on Linux.
- SQLAlchemy 2.1.8 (before, 2.0.51), used by Optuna's `rdb` study storage. SQLAlchemy 2.1 no longer installs
  greenlet, which only its asyncio extension needs, so greenlet leaves the lock. MILIA's storage URLs name their
  driver (`postgresql+psycopg://`), so 2.1's change of the default PostgreSQL driver to psycopg 3 does not apply.
  A seeded study on `rdb` storage records the same trials under 2.0.51 and 2.1.8, and a worker killed mid-trial
  is failed and retried after `grace_period`.
- scikit-learn 1.9.1 (before, 1.5.2; adds narwhals, already locked), kaleido 1.5.1 and tqdm 4.70.1
  (Dependabot). MILIA's stratified split (`train_test_split`) and k-means binning give the same results under
  scikit-learn 1.5.2 and 1.9.1.
- `get_optimal_settings(task_type="inference")`, and so `auto_optimize_model(..., "inference")`, no longer
  enables `jit_compile` (TorchScript); `torch.compile` already does the work there. Before, scripting failed for
  MILIA's graph models and the eager model was kept. `optimize_model_for_deployment(optimize_for_mobile=True)`
  never exported a mobile model; it now only warns.

### Deprecated

- `models.selection.mode` and `--mode` (and `--ensemble`): the selected name says what is selected; a mode that
  contradicts it is refused. The single `models.ensemble` section is read as the ensemble named by its `name`
  (`model_name: "ensemble"` selects the one configured ensemble). Removed in 3.0.0.

- `SDFConverter` (`convert_to_pyg` on an SDF/MOL file) and `convert_sdf_to_pyg_list`: they read the file without its
  hydrogens and their coordinates (RDKit's default `removeHs=True`) and featurize the molecule from its SMILES. Their
  output is kept and they warn with a `DeprecationWarning` (a Python API no configuration or command reaches) naming
  the replacement, `molecules.structure_inputs.read_sdf` and the model's structure path; removed in 3.0.0.

- Uncertainty leftovers superseded by the filter stage (`filter_config.dmc_uncertainty_filter.max_uncertainty`) and
  `models.training.loss.sample_weighting`; each keeps its behaviour, warns with a `FutureWarning` naming its
  replacement, and will be removed in 3.0.0: the transform `FilterByDMCUncertainty` (it reads `dmc_uncertainty`,
  which no dataset sets, so it never acted; the shipped `milia_filtered` setup no longer lists it), and
  `detect_dmc_statistical_outliers()` and `calculate_dmc_uncertainty_weights()` (`milia_pipeline.config`, unused by
  MILIA). The DMC graph attributes `uncertainty_weight`, `relative_uncertainty` and `high_uncertainty` are still stored
  until 3.0.0; nothing in MILIA reads them (training weights come from `uncertainty`), and the relative-uncertainty
  flag compares the error bar with the total energy.

- `uncertainty_handling.use_for_loss_weighting` and `uncertainty_handling.uncertainty_weighting` (the dataset
  configuration): no training path ever read them. They emit a `FutureWarning` (once per run) and will be removed in
  3.0.0; loss weighting is `models.training.loss.sample_weighting`. They are not mapped onto it, so a configuration
  that still says `use_for_loss_weighting: true` keeps training unweighted, as before.

- `dmc_config.uncertainty_handling.max_uncertainty_threshold`: the uncertainty threshold has one home,
  `filter_config.dmc_uncertainty_filter.max_uncertainty` (`--max-uncertainty`). A value set here still applies through
  that filter with a `FutureWarning` (once per run) until 3.0.0; both set to different values is refused.

- `HPOManager.train_final_model()`: a second training path whose checkpoint records no run information, target
  scaling, input reference or featurization. It emits a `FutureWarning` and will be removed in 3.0.0; train the final model with
  `milia --train --hpo`, or apply the best parameters with `apply_best_params` and run `milia --train`.
- A relative transform or descriptor `plugin_paths` entry that exists only under its former base (the working directory
  for transform plugins, the directory holding the package for descriptor plugins) is still used, with a
  `DeprecationWarning` naming the configuration root; from 3.0.0 relative paths resolve against the configuration root
  only (as for model plugins).
- Six command-line flags that were accepted but never read: `--handler-strict-validation`,
  `--handler-compatibility-check` (use `--validate-handlers`), `--debug-handlers`, `--debug-transforms` (use
  `--log-level DEBUG`), `--descriptor-mode` (use `--descriptor-categories` or `molecular_descriptors.categories`) and
  `--descriptor-stats` (use `--list-descriptors` or `--validate-descriptors`). Each still parses, emits a
  `FutureWarning` that says what to use instead, and will be removed in 3.0.0.
- Training settings under `models.hyperparameters` (`epochs`, `batch_size`, `learning_rate`, `weight_decay`): no
  training path reads them. A configuration that has them still loads and warns, naming the key training reads
  (`models.training.epochs`, `models.training.batch_size`, `models.training.optimizer.params.lr`,
  `models.training.optimizer.params.weight_decay`); from 3.0.0 it is refused.

- The `mulliken_charge` atom feature name, `add_structural_features(mulliken_charges=...)`, the
  `structural_feature_integration.pass_mulliken_charges` key and `should_pass_mulliken_charges_to_structural_features`
  emit a `FutureWarning` and will be removed in 3.0.0. Each still works and maps to its replacement:
  `atomic_charge`, `atomic_charges=`, `pass_atomic_charges` and `should_pass_atomic_charges_to_structural_features`.
- The `StandardizeTargets` and `NormalizeTargets` transforms emit a `FutureWarning` and a log line and will be
  removed in 3.0.0. As dataset transforms they run on each molecule alone, so they scaled every molecule's targets
  with that molecule's own mean and std (or min and max): a single-target `y` became 0, several targets became a
  within-molecule z-score, and no prediction could be converted back to units. `StandardizeTargets` is disabled in
  the shipped `configs/transformations.yaml`; use `models.training.target_scaling`.
- The earlier `models.deployment` keys `strategy`, `edge`, `cloud`, `federated`, `optimization` (`quantization`,
  `pruning`, `distillation`) and `monitoring` emit a `FutureWarning` and a log line, one per key, are ignored, and
  will be removed in 3.0.0: no code acted on them. `ModelOptimizer` and `ModelMonitor` stay available as Python API.
  `ModelConfig.deployment` and `get_deployment_config()` (the earlier schema) emit a `DeprecationWarning`, and so
  does setting a `DeploymentConfig` field that only `to_dict()` records (`instance_type`, `num_instances`,
  `auto_scaling`, `min_instances`, `max_instances`, `api_type`, `enable_monitoring`, `enable_logging`,
  `enable_caching`, `timeout_seconds`, `max_batch_size`) to a value other than its default; all removed in 3.0.0.
- The `mobile` and `iot` deployment targets (`EdgeDeploymentStrategy`) emit a `DeprecationWarning` and will be
  removed in 3.0.0. MILIA builds no on-device model: a prediction starts from a SMILES that MILIA featurizes with
  RDKit in Python, so the model alone cannot predict on a device. Serve the package with the `container` target,
  or load it in-process with the `local` target.
- TorchScript in the Python API emits a `DeprecationWarning` and will be removed in 3.0.0:
  `ComputationOptimizer(jit_compile=True)`, its `jit_script_model`, `jit_freeze_model`, `optimize_graph`,
  `enable_fusion` and `disable_fusion` methods, `ModelOptimizer(optimize_for_mobile=True)` and
  `ModelOptimizer.optimize_for_mobile`, and `optimize_model_for_deployment(optimize_for_mobile=True)`. PyTorch
  deprecated `torch.jit` in 2.10 in favour of `torch.compile` and `torch.export`. MILIA's graph models cannot be
  scripted, and a traced graph model keeps the example batch's sizes. Use `compile_model=True`
  (`torch.compile`) for speed, and a deployment package to serve a model. No configuration or CLI option used
  TorchScript.
- `ModelOptimizer.export_to_onnx(dynamic_axes=...)` emits a `DeprecationWarning` and will be removed in 3.0.0:
  `dynamic_axes` belongs to PyTorch's legacy TorchScript-based ONNX exporter. Pass `dynamic_shapes`; graph models
  get dynamic node and edge counts automatically.

### Removed

- `node_embedding` as a task type: it had no data preparation, no training path and no command-line choice. Embedding
  models serve link prediction.
- The task-name fallbacks: the Trainer's edge targets read only the attribute the task's specification names (no
  `edge_value` or `y` taken in its place), and `_edge_regression_target_width` and HPO's `_get_loss_name_for_task`
  are replaced by the specification.
- The converter's second molecule-creation branch (`_create_pyg_data_with_enhanced_utils`,
  `_should_use_enhanced_utils`, `uses_enhanced_utils` in the integration status), which raised a `TypeError` for every
  molecule and fell back to the creation path above, and the branch that built a graph with atomic numbers as `x` when
  RDKit was missing (RDKit is a dependency; its absence is now an error).
- The per-handler copies of the graph-property steps (`_add_scalar_targets_internal`,
  `_add_vector_properties_internal`, `_add_variable_length_properties_internal`,
  `_calculate_atomization_energy_internal`, `_add_orbital_properties_internal`) and the unused shared
  `_process_vibrational_data`, `_process_vibmodes` and `_process_frequencies`; `add_vector_graph_properties` and
  `add_variable_len_graph_properties` take the run's shape table instead of property names written in the code.

- `target_selection.target_source` values that are model inputs (`x`, `edge_attr`, `pos`, `z`, `edge_index`) raise
  `ConfigurationError`, and the `TargetSource.X` and `TargetSource.EDGE_ATTR` members are removed. Targets copied out
  of `x` or `edge_attr` stayed in the input, so the model read its own target. Per-atom targets are declared with
  `node_targets_to_include` (`node_y`); node tasks fall back to `node_y` and edge tasks to `edge_y`, no longer to
  `x` and `edge_attr`.
- `pydantic-settings` (and with it `python-dotenv`): declared but never imported by MILIA (deptry rule DEP002,
  unused dependency).

### Fixed

- Invalid sequential and hierarchical compositions failed only at the first forward pass or trained part of the model
  silently: an explicit `in_channels` different from the previous stage's output ("mat1 and mat2 shapes cannot be
  multiplied"), SchNet before a message-passing stage (index out of bounds), SchNet and GCN in an intermediate level
  (stack size mismatch), and GCN before SchNet (GCN's output was discarded and its parameters never trained). All now
  build and train as described under Added. A checkpoint of the last kind, written by an earlier version, does not
  hold the new link's parameters and must be retrained.
- Every member of a sequential or hierarchical composition was built with the task's output width, so the stages
  before the last passed on that width (one feature for a single-target regression) and their `hidden_channels` was
  ignored. Only the members that produce the output (the last stage, the last level, every member of a parallel
  ensemble) take the task's width; earlier stages output their hidden width, as inside PyG `BasicGNN`, unless they set
  `out_channels`. A hierarchical level's next level reads the level's fused (widest) width, not its last member's.
  Checkpoints keep their recorded member widths. A composition validation error is no longer swallowed by the
  factory (it was logged as a warning before the build refused it).
- After HPO of an ensemble, the final model ignored the best model parameters: they went to `models.hyperparameters`,
  which an ensemble's training does not read. Trials and the final model now apply tuned parameters by one rule
  (`selection.tuned_hyperparameters`): a single model's own hyperparameters, each ensemble member's accepted ones.
- HPO cross-validation folded the whole dataset (test part included) at random with seed 42, whatever the split
  method. Folds now come from the configured split's train and validation parts (`cross_validation_folds`), by its
  method: seeded `KFold`, scaffold `GroupKFold`, `StratifiedKFold`, forward `TimeSeriesSplit` (scikit-learn); the
  test part never informs a trial.
- HPO trials trained with batch size 32 (the configured `batch_size` was read only by the final model) and with the
  configured epochs even when `training.epochs` was searched; trials and folds now read both from their training
  section, as the final model does.
- The stratified split read a graph label of shape `[1]` (PyG's graph label) as class 0 (`argmax` of one value):
  every graph had one class and nothing was stratified.

- `milia --train --model-name X` trained the configured ensemble without a word when `models.selection.mode` was
  `ensemble` (as shipped): `mode` and `model_name` were resolved separately in three places.
- `models.training.data_split.method` was read by nothing: every run and HPO trial split randomly, the trials 80/20
  over the whole dataset with seed 42 (its test part included).
- The scaffold split read a `mol` attribute MILIA's graphs do not carry, and gave a molecule whose scaffold failed a
  scaffold of its own with a warning; it now reads the identifiers and refuses such molecules, counted.
- HPO ensemble trials rebuilt the ensemble from `models.ensemble`, ignoring `--ensemble-config` and the CLI overrides.

- A key repeated in one YAML mapping is refused instead of silently keeping the last value (YAML 1.2.2,
  section 3.2.1.1: the keys of a mapping are unique; PyYAML's `safe_load` does not check). Every YAML read
  (`configs/*.yaml`, `--architecture-config`, `--ensemble-config`, HPO and research configurations, model,
  descriptor and transformation `plugin.yaml` manifests, builder configurations) goes through
  `milia_pipeline._yaml_io`, which names the key and the line and column of both occurrences; keys are compared
  as values (`1` and `0x1` collide) and merge keys (`<<`) still let a mapping override the merged keys. The error
  is a `yaml.YAMLError`, so `load_config` reports it as a `ConfigurationError`. A builder configuration given as
  JSON refuses a repeated name the same way, and a YAML document with a repeated key is no longer re-read as
  JSON. YAML files are read as bytes, so their encoding comes from the file (UTF-16 by its byte order mark,
  otherwise UTF-8), not the platform locale. Ruff's `TID251` bans PyYAML's loaders outside that module.
- Callbacks write no summary of a failed run: `EarlyStopping` and `ProgressBar` read scores and times that do not
  exist and raised over the run's own error, and `ModelCheckpoint` no longer saves `last.pt` of the state an error
  left.
- A checkpoint is rebuilt as it was trained, with no sample graph: every constructor input the factory derived
  from the data is recorded where it was derived (`milia_pipeline.models.build_inputs`) and written to
  `hyperparameters_values`, and the rebuild takes the recorded value instead of deriving or guessing it.
  - PyG `PNA`'s degree histogram (`deg`): PNA checkpoints could not be reloaded (`PNAConv.__init__()
    missing 1 required positional argument: 'deg'`), so they could not predict, be packaged or be fine-tuned.
  - The widths of each member of a sequential or hierarchical ensemble (`member_build_inputs`): the rebuild
    gave later members another input width than the one they were trained with (`size mismatch`).
  - The output width the factory measured for a network that neither declares it nor takes `out_channels`
    (`output_width`, PyG `RECT_L`): its rebuild was refused.
  - A required `edge_dim` (PyG `AttentiveFP`) is now the width of the data's edge features, read from the
    sample graph and recorded; the registry's placeholder (64) built edge layers of another width. Without
    a sample graph or a value it is refused, naming `edge_dim`.
  - `create_training_pipeline` takes the model's record (`model_info=`, `task_type=`,
    `applicability_domain=`): its checkpoints then carry the build record, `run_info` and the reference
    of the training inputs, as the command-line runs' do, so they can be reloaded and packaged. Without it,
    a warning says they cannot be.
- `configs/models.yaml` gives the two arguments PyG requires without a default that it lacked: AttentiveFP's
  `num_timesteps` and GraphUNet's `depth` (2 each). Every `milia` run of these models stopped at the build
  (`Required parameter 'num_timesteps' is missing and has no default value`); a test builds every served model
  from the shipped hyperparameters for each task it serves.

- A model is called the same way in training, at serving and in export: once, by keyword, with the inputs of
  its call plan (`milia_pipeline.models.call_plan`). The plan is resolved when the model is built, from the
  network's capabilities as built: `z` and `pos` for a 3D network, else `x`, `edge_index` when it reads the
  edges, `edge_attr` when it takes edge features, and `batch` when its forward names it; a wrapper or ensemble
  plans each member's inputs and adds the graph count it pools with, an edge decoder the pairs it scores. The
  Trainer, the `Predictor`, the graph and edge wrappers, the parallel, sequential and hierarchical ensembles,
  ONNX and `.pt2` export and fine-tuning all read it; signature reading per call, the chains of calling
  conventions tried in turn, the hard-coded list of models without edge features and the retry on a "same
  number of dimensions" error are gone. Effects:
  - PyG `GAT` and `PNA` built with `edge_dim` train on edge features and are served with them: GAT's edge
    attention (`lin_edge`, `att_edge`) was never trained and its predictions differed from training; PNA
    failed (`mat1 and mat2 shapes cannot be multiplied`). Built without `edge_dim`, neither gets them.
  - A custom architecture passes edge features to each convolution that takes them as built (`GATConv`,
    `GATv2Conv`, `TransformerConv` and `GENConv` with `edge_dim`, `GeneralConv` with `in_edge_channels`, `CGConv`
    with `dim`, and `NNConv`, `GMMConv`, `SplineConv`, `HEATConv`).
  - Data without an input the plan names (`edge_attr`, `z`, `pos`) is refused before the call, naming it.
  - Models whose export failed with "failed to bind arguments" (PyG `MLP`, `PMLP`, `Polynormer`, `RECT_L`,
    `SGFormer` to `.pt2`, plugins) now export, and so do PyG `GCN` and the graph autoencoders (`GAE`, `VGAE`,
    `ARGA`, `ARGVA`) for edge tasks, whose export failed on mismatched edge sizes: edge features no longer land
    in their edge-weight argument. The exported inputs are the ones the plan names. `GraphUNet` (its pooling
    branches on data values) and `SGFormer` to ONNX still do not export.
  - The factory no longer switches off GCN's self-loops (`add_self_loops`) when the data carries edge features:
    GCN is defined with them, and it is never given edge features.
  - Fine-tuning with the encoder frozen freezes the parameters that compute the model's declared
    representation and trains the rest; it froze every parameter whose name contained "conv", which left
    nothing to train in a PyG message-passing model built without a separate head (all of its weights sit
    in `convs`). A model that declares no representation is refused, naming why.
  - Checkpoints record the plan (`model_info["call_plan"]`); a load whose rebuilt model takes other inputs is
    refused. A checkpoint from before keeps the inputs it was trained with: one recording
    `uses_edge_features: false` runs without the edge features its networks take optionally, with a warning
    to retrain.
  - A model that composes others (a plugin) declares its inputs with `milia_call_plan`; one whose primary
    output another method returns registers an `EntryPoint` (`call_plan.register_entry_point`), as PyG's graph
    autoencoders (`encode`) are.

- Link prediction no longer fails on molecules with as many bonds as targets, and a failed data preparation stops
  the run. Each molecule carried the names of its target columns as lists (`y_property_names`,
  `node_y_property_names`); PyG takes a list attribute whose length equals a molecule's bond (atom) count for a
  per-bond (per-atom) attribute, so `RandomLinkSplit` failed on such molecules, the failure was logged as
  "Keeping original data" and training later stopped with `KeyError 'edge_label'`. The names are now the
  dataset's: taken off each molecule as soon as it is converted, before any pre-transform, written once to
  `target_columns.json` beside the processed file, held in `miliaDataset.target_columns`, and bound by data
  preparation to the target selection that the factory and the run information read. A dataset processed
  before has its names taken off its molecules when it loads (no reprocessing); molecules built in memory and
  given to training keep their names through every split, HPO trial, fold and final model. A molecule that names
  its columns unlike the rest of its dataset is refused, and a transform that fails for a molecule stops data
  preparation, naming the molecule and the split, instead of keeping it untransformed.

- A built model can be deep-copied again (`copy.deepcopy`, as `torch.optim.swa_utils.AveragedModel` does for SWA
  and EMA, and distillation for its student). Since task refusals were added, `ModelCapabilities` kept them as a
  read-only `MappingProxyType`, which cannot be copied or pickled, so copying any model built by the factory failed
  with `cannot pickle 'mappingproxy' object`; the capabilities now copy and pickle with the view restored. A custom
  architecture kept a reference to the process-wide layer registry (`cannot pickle '_thread.RLock' object`); it now
  resolves each layer's metadata when it is built. Saving a whole model with `pickle` or `torch.save(model)` is not
  supported: MILIA saves the state dict with the recipe to rebuild the model (see the README, "Saving and copying a
  model").

- A model is offered only the tasks it can serve. Layers, decoders, label-propagation and embedding models in PyG's
  registry (InnerProductDecoder, LabelPropagation, CorrectAndSmooth, MaskLabel, SignedGCN, LPFormer, GPSE,
  GPSENodeEncoder, DeepGCNLayer, JumpingKnowledge, HeteroJumpingKnowledge, GroupAddRev, MetaLayer, LINKX, LightGCN,
  Node2Vec, MetaPath2Vec, RENet, TGNMemory, DeepGraphInfomax) were offered every task of their kind and failed after
  the dataset was processed, or trained to meaningless outputs; ARLinkPredictor was offered node and graph tasks.
  `ModelCapabilities.refusals` maps a task type (or `"*"`, every task) to the documented reason; an unknown task type
  or an empty reason is refused when declared. Refused tasks leave `supported_tasks`, `list_available_models(task)`
  and the hyperparameter search's candidates, and `ModelFactory.task_refusal` names the reason, which `create_model`
  raises (`cannot serve task '<task>': <reason>`). `milia` refuses a declared task (`--task-type`,
  `models.selection.task_type`, or the hyperparameter search's) right after the configuration is validated, before
  any dataset is processed, and `--validate-config` and `--dry-run` report it; an inferred task is refused once
  inferred, before any model is built. An ensemble with a refused member is refused, naming the member and its
  reason. A plugin whose manifest lists a task its model refuses is refused when it loads; the plugin template
  documents `refusals`.
- Graph autoencoders (GAE, VGAE, ARGA, ARGVA) build again for link prediction and node embedding when the factory is
  given a sample graph, as training and hyperparameter search give it. Since the output projections are built at
  construction, the factory measured the output width of every network that declares none on that graph, even
  where no projection uses it; an autoencoder's `forward` delegates to its encoder and cannot be called on a bare
  graph, so the build failed (`forward() missing 2 required positional arguments`), as did `MetaLayer` for node and
  link tasks. The width is now measured only where a projection may need it, for the graph-level wrapper and for a
  member of a composition; node, edge and embedding tasks never call the model to measure it.
- An ensemble or composition with a 3D member (SchNet, DimeNet, ViSNet, GNNFF) predicts as it trains. `Predictor`
  read the signature of the ensemble's own `forward(x, edge_index, ..., **kwargs)` and passed `pos` but never `z`, so
  the 3D member refused every prediction (`--predict`, serving, MLflow, packages, reference outputs, the
  applicability domain at inference), and a catch-all fallback retried without `z` or `pos`, replacing the model's
  own error with a second one. The Trainer decided by class names ("Ensemble", "Composition", "Stack"). Both now
  call one function, `_batch_input.position_routing` (resolved once per model) and `position_kwargs` (per batch): a
  model gets `z` and `pos` when a network inside it declares `requires_positions`, whatever its class is called; a
  3D model itself is called by keyword; `pos` travels only with `z`; data without either is refused before the call,
  naming it, in training as at serving (the Trainer skipped them without a message). The Predictor calls the model
  once and lets its errors propagate; only reading the forward signature may fall back.
- The projections that adapt a network's output width are trained. `GraphLevelModelWrapper` (SchNet and ViSNet
  output one value per molecule whatever the number of targets) and `ParallelEnsemble` (members of different widths,
  projected up to the widest) created them in their first `forward`, after the optimizer had been built from the
  model's parameters, so they kept their random initial weights for the whole training. Both now build them at
  construction, from the width of each network's primary output, resolved when the factory builds it
  (`milia_pipeline.models.output_width`): the declared `OutputSpec.width` (SchNet 1, ViSNet's energy 1, DimeNet and
  DimeNet++ `out_channels`), else the `out_channels` it was built with, else measured once on the sample graph with
  the function the edge wrapper uses. A graph-level model whose width is none of these and that has no sample graph
  is refused, naming the declaration to add; `check_model_capabilities` verifies that an undeclared output has the
  `out_channels` width. `forward` creates no module. The loader no longer pre-creates the wrapper's projection from
  the checkpoint: the rebuilt model has it, so the strict load checks every key, and checkpoints saved with the
  previous projections (same names) load unchanged, those of heterogeneous ensembles included. A model trained
  before this fix carries untrained projections: retrain it.
- Link prediction trains with binary cross-entropy whatever regression loss is configured: the loss selection
  treated a task as classification only when its name contained "classification", so the shipped `loss: mse` was
  kept for link prediction (while the loss compatibility check refused it) and dot-product logits were regressed onto
  0/1 labels. A task's category is declared once (`capabilities.LABEL_TASKS`: the classification tasks and
  `BINARY_TASKS`, link prediction; `REGRESSION_TASKS`) and read by the loss selection, the loss and metric
  compatibility checks, the Trainer's target types and the edge rows; a configured regression loss for link
  prediction is replaced by `bce_with_logits` with a warning.
- Networks whose own last layer cannot be trained on as the task's output now train: PyG Polynormer and SGFormer
  end with `log_softmax` (with one target the output was exactly 0 and every gradient 0; with more, every value
  was at most 0, and link prediction scored every atom pair at P ≥ 0.5), NeuralFingerprint returns a sum of
  softmax readouts (with one target, atoms × layers whatever the weights), and GIN and EdgeCNN without `jk` pass
  their output through `out_channels` activations (with one target, one unit that could output the same value for
  every molecule). Each declares why in `ModelCapabilities.head` (one of `HEAD_REASONS`), proved by
  `check_model_capabilities` on the network without the head; the factory builds a declared network at its hidden
  width with a trainable `Linear(hidden_channels, out_channels)` prediction head on its primary output (before
  graph pooling or edge decoding; after NeuralFingerprint's readout), for every task type, job and ensemble
  member. The network keeps its class name, forward signature and representation; NeuralFingerprint gains one,
  the input of its head. The head is recorded with the hyperparameters (`head`: the reason, `null`, or one entry
  per ensemble member), so a checkpoint, a package or a registered model rebuilds as it was trained; a checkpoint
  from before has none and is rebuilt without heads, with a warning to retrain a declared network trained for
  regression or link prediction. The plugin template documents the declaration.
- Models whose forward requires `batch` (PyG Polynormer, SGFormer) can be trained for link prediction, edge
  regression and edge classification: the edge wrapper measured its embedding width on the single graph `milia`
  builds a model from, without a batch vector, and the build failed. It now measures on that graph collated as
  training collates it (`Batch.from_data_list`), so the model receives the same inputs.
- A prediction server answering concurrent requests could mix their ensemble member outputs, giving one request's
  intervals another's member spread: every forward pass of a predictor, with the hooks that record from it, now
  runs under one lock.
- Training with DataLoader workers started by `spawn` or `forkserver` works. Such a worker receives the dataset
  through pickle, and the dataset carried its descriptor calculator, whose RDKit descriptor functions are lambdas
  that pickle cannot store ("Can't pickle <function <lambda>>"). `forkserver` is Python 3.14's default start method
  on Linux and `spawn` the default on macOS and Windows; `fork`, the Linux default before 3.14, copied the dataset
  without pickling it. The dataset now leaves the calculator out of its pickled state and rebuilds it from its
  recorded settings when unpickled; subsets still share it.
- A molecule built from an identifier and a QM record (QM9, DFT, DMC, and any dataset declaring the
  `identifier_coordinate_based` strategy) is the record's molecule. Its atoms took the identifier's order and each
  atom the coordinates of the first unused record atom of its element, so positions sat on other atoms than the
  bonds join (in 51 % of the DFT slice's records, 65 % of DMC's and 99.7 % of QM9's whose geometry shows the
  identifier's bonds) and per-atom record values (`Vesp`,
  `Qmulliken`, bond lengths, vibrational modes) on other nodes; hydrogens followed the one tautomer a standard
  InChI is read as (formamide as an imidic acid). Now every atom is the record's atom at its unchanged position;
  heavy-atom bonds are the identifier's, each a bond of the geometry; hydrogens are bonded as in the geometry;
  bond orders are perceived for that connectivity (`rdDetermineBonds`), or are the identifier's where none fit
  (hypervalent Si, P, S species); stereochemistry is the geometry's. Each graph records how it was built
  (`molecule_route`: `skeleton` or `identifier`). A record whose geometry lacks an identifier bond (a relaxed
  geometry that dissociated) or a hydrogen bonded to no single atom is refused with the reason, counted in the
  processing log. A SMILES identifier now gains its hydrogens (they were refused as an atom-count mismatch).

- Processed files of such datasets record how their molecules were built (`<processed name>.molecules.json`); a file
  without that record is rebuilt once from the raw files, as a file of an older layout is. A model trained on
  molecules built before this release refuses structure inputs and predictions from such a dataset (its graphs are
  now built in record order, unlike the model's training graphs) and says to re-process the dataset and retrain; a
  checkpoint that does not record how its molecules were built is judged by the dataset it predicts. Prediction
  from a processed file (`--test-path <file>.pt`) refuses a file without the record and names how to rebuild it.

- Molecular descriptors are computed on the molecule their definitions are written for. The molecule a QM dataset
  builds is complete (every atom, hydrogens included, at its optimized geometry), and every descriptor saw it as
  such, so graph descriptors defined on the hydrogen-suppressed graph counted hydrogens as atoms: for ethanol
  `NumRotatableBonds` 2 instead of 0, `fr_Al_OH_noTert` and the E-state count `NsOH` 0 instead of 1, `Zagreb1` 42
  instead of 6; 573 of the 1,967 graph descriptors differed from the same molecule given as a SMILES. Now a
  descriptor whose metadata requires 3D coordinates is computed on the complete molecule at its own coordinates,
  and every other descriptor on a hydrogen-suppressed copy (`Chem.RemoveHs`); the molecule itself is unchanged and
  is what the graph is built from. A copy RDKit cannot make fails those descriptors instead of computing them on the
  complete molecule. Datasets given as SMILES get the same values as before.

- A 3D descriptor's cached value belongs to its geometry. The calculator's cache keyed values by SMILES and name, so
  a second geometry of a molecule (a conformer, a trajectory frame, a stereoisomer without assigned stereochemistry)
  got the first one's 3D values (butane: `PMI1` 21.86 for a geometry whose own value is 37.92). The key of a 3D
  descriptor now includes the atoms and their coordinates.

- A processed file records how its descriptors were computed: `<processed name>.descriptors.json` next to it holds the
  hydrogen view and the RDKit version. Loading a file whose record is missing (descriptors computed before this
  release) or different warns, naming the difference and `milia --process --force-reload`; the file is still used.
  Reprocess datasets that hold descriptors to replace the values above.

- A graph featurized from its SMILES or InChI keeps no positions of its source record. An SDF/MOL molecule rebuilt
  from its SMILES kept the file's heavy-atom coordinates as `pos`, in the file's atom order, while its nodes follow the
  SMILES and, for a model trained with hydrogens, include them (an ethanol record: 9 nodes, 3 position rows; without
  hydrogens, row 0 of `pos` was the oxygen and node 0 a carbon).

- HPO trials train as standard training and the final model do. A trial used `adam` whatever
  `models.training.optimizer.name` said, a scheduler only when a scheduler parameter was searched (always
  `reduce_on_plateau`), the task's default loss whatever `models.training.loss.name` said, no target scaling and no
  sample weighting, and sorted searched parameters by fixed name lists (a searched `loss.delta` became a model
  hyperparameter); cross-validation folds also built their model without the target selection, so they trained and
  were scored on every target column. Now a trial's configuration is the run's `models` section with the trial's
  parameters applied by category (as the final model's), and the loss, optimizer, scheduler, target scaling and
  sample weighting are built from it by `milia_pipeline.models.training.components`, the builders standard training
  uses. Each trial logs what it trains with. A search space category standard training does not read is refused
  before any trial. A study records its training objective (`milia.objective`: loss, optimizer, scheduler with
  their non-searched parameters, target scaling, sample weighting, target selection); resuming it with another is
  refused, and so is a study with finished trials but no record (measured the old way): start a new study name.

- Loss weighting by each label's uncertainty works. `dmc.yaml` shipped `use_for_loss_weighting: true`, but the
  trainer never received the weights, so every DMC model was trained unweighted. The setting is now
  `models.training.loss.sample_weighting` (`enabled`, `strategy: inverse_variance`, `additional_variance`), off by
  default so that existing runs train as before: molecule i weighs 1/(σᵢ² + τ²) in the training loss (σ: the dataset's
  uncertainty, DMC `std` in Hartree; τ² = `additional_variance`, keeping molecules with very small σ from
  dominating), each batch's loss the weighted mean. `val_loss` and every metric stay unweighted. It applies to graph
  regression with one target and loss `mse` or `rmse`; anything else is refused before training with the reason. The
  run records it in `run_info.loss_weighting`.

- DMC processing applies the dataset's uncertainty section. The pipeline's dataset configuration read
  `data.dmc_uncertainty`, a key no configuration has, so `dmc_config.uncertainty_handling` was ignored: no molecule
  carried its uncertainty, `std` was not validated and no threshold applied. It now reads the section of any dataset
  that declares `uncertainty_handling`, and the uncertainty is kept whether or not `use_for_loss_weighting` is set (that
  setting is for training).

- The uncertainty threshold excludes molecules. `filter_config.dmc_uncertainty_filter.max_uncertainty`
  (`--max-uncertainty`) was validated but no filter compared a molecule with it; the filter stage now excludes a
  molecule whose uncertainty exceeds it (DMC: `std`, the error bar of `Etot`, in Hartree), counted as filtered like the
  atom-count filters. The dataset's former threshold rejected a molecule as a handler error instead; it now applies
  through the same filter (see Deprecated). On a dataset without a per-molecule uncertainty the setting has no effect
  and says so once. The shipped example threshold, which had no stated basis, is removed: the value is the user's data
  policy (no default).

- An HPO study's final model (`--train --hpo`, `--hpo-finalize`) is trained by standard training with the study's best
  parameters applied to a copy of the configuration (`milia_pipeline.models.hpo.best_params.apply_best_params`:
  `hyperparameters.*` → `models.hyperparameters`, `optimizer.*`/`scheduler.*`/`loss.*` → the section's `params` under
  `models.training`, `training.*` → `models.training`; `final_training_epochs` → the epochs). Its checkpoint had no
  run information, target scaling, input reference or featurization record (`explicit_hydrogens`, `input_filters`,
  `input_transforms`, `molecule_creation`, `qm_input_*`, `structural_features_config`), and packaging it succeeded, so
  it could be served without lineage and with other featurization than training's. It now records what any training
  records and, with `models.deployment.enabled`, deploys as any training does. A failed final training fails the run
  (it was a warning and exit 0); a best parameter of a category standard training does not read is refused.

- A molecule without bonds (a single atom such as `O` without explicit hydrogens, or a salt of free ions) batches with
  bonded molecules. It had no `edge_attr` while bonded molecules had one, so collation failed (`KeyError: 'edge_attr'`):
  the server answered HTTP 500 and `--predict` failed for any batch holding it. A bondless graph now carries an empty
  `edge_attr` of the bond-feature width (`[0, F]`, as PyG's `from_smiles`), on every featurization path (structure
  inputs: `convert_to_pyg` from SMILES, InChI or an RDKit molecule; dataset processing and structure featurization:
  `add_structural_features`); `edge_attr` is absent only when no bond feature is configured, for every graph alike.

- Transform plugins are found when MILIA runs from a directory other than the project root. A relative
  `plugins.plugin_paths` entry resolved against the working directory, so the shipped
  `milia_pipeline/plugins/transformations` was "not a directory" elsewhere and no transform plugin was discovered;
  a relative descriptor plugin path resolved against the directory holding the package. Transform, descriptor and
  model plugins now share one rule (`milia_pipeline/plugins/_plugin_paths.py`): `include_builtin` adds the system's
  built-in container, found through the package; a configured path is `~`-expanded, absolute as given, else relative to
  the configuration root (`configs/`). The shipped `configs/plugins.yaml` and `configs/descriptors.yaml` use
  `include_builtin: true` and an empty `plugin_paths`; an entry naming the built-in container is dropped with a message.
  `--plugin-path` stays relative to the working directory (a command-line value).

- Training uses the shipped epoch count and batch size. `configs/models.yaml` set `epochs: 3` and `batch_size: 8`
  under `models.hyperparameters`, which no training path reads, so a run without `--epochs` trained up to 100
  epochs with batch size 32 (the code defaults). The two settings now live in `models.training`, where training
  reads them; `learning_rate` and `weight_decay` are `models.training.optimizer.params` (unchanged values).
- Command-line overrides write the setting their reader reads: `--max-atoms`, `--min-atoms`, `--max-uncertainty`
  and `--no-filters` write `filter_config` (they wrote an unread `filters` key, while the log listed them as active
  filters); `--test-limit` writes `data_config.common_settings.test_molecule_limit`; `--root-dir` writes
  `global_paths.working_root_dir`, so processing, training and prediction use the same root (training and prediction
  ignored it). `--enable-descriptors`/`--disable-descriptors` (`molecular_descriptors.enabled`),
  `--descriptor-categories` (the enabled `molecular_descriptors.categories`; a category not configured is refused),
  `--ensemble-strategy` (`models.ensemble.strategy`) and `--fusion-method` (`models.ensemble.fusion.method`, also over
  `--ensemble-config`'s file) take effect; they were accepted and never read. A contract test sets each override and
  reads it back through the pipeline's accessor, and every parser flag is read or deprecated.

- EdgeCNN and NeuralFingerprint (and LightGCN) build with the shipped configuration. `configs/models.yaml`'s shared
  `add_self_loops` and `normalize` are GCNConv parameters; a hand-written table forwarded them through `**kwargs` to
  every model it did not list, whose conv rejected them ("MessagePassing.__init__() got an unexpected keyword argument
  'add_self_loops'"). The keys a model forwards are now read from the conv class its constructor builds
  (`pyg_introspector.conv_kwargs`: the conv's parameters and, when it forwards its own `**kwargs`,
  `MessagePassing`'s), for every registered model and PyG release; the tables `KNOWN_CONV_KWARGS`,
  `MODEL_SPECIFIC_CONV_KWARGS` and `get_model_conv_kwargs` are removed.
- A model rebuilt with conv parameters no longer warns that they are unknown (`Signature validation warnings for
  'GCN': ["Unknown parameter: 'add_self_loops'", …]`): the signature check accepts what the model forwards to its
  conv and still reports a key no part of the model takes.
- Serving structures no longer warns `No scalar graph targets configured for <dataset> dataset`: a structure built
  for prediction has no labels by design. The dataset build warns instead (`miliaDataset.process`).

- A classification package is served. Its signature recorded the class count as the output count, while a served
  row is one predicted class, so the server refused to start ("The model returns 1 values per molecule; the
  package's signature records 10"). The signature and the model family now count one value per row for every
  classifier (`package.served_output_count`), the family alike, so the gate finds the published versions of a
  classifier's family.

- `milia --predict` and the model server give MILIA's edge decoder (`EdgeLevelModelWrapper`) the pairs the data
  names (`edge_label_index`). The predictor read the forward signature of the model inside the decoder, which takes
  no pairs, so a link-prediction model scored the molecule's bonds instead of the named pairs (4 rows for 3 named
  pairs of a three-atom molecule).

- `edge_regression` is calibrated (split conformal, per molecule) and `milia --predict --predict-uncertainty` gives
  each atom-pair row its interval (`lower_<name>`/`upper_<name>`; the JSON nests them per molecule). A molecule's
  bonds are not exchangeable calibration points; molecules are (Lee, Barber & Willett, arXiv:2306.06342), so a
  molecule's score is its largest bond score and the calibration records `"scope": "molecule"`, as for node-level
  models. The calibration is computed on the rows the files report (one per atom pair, a bond's two directions
  averaged, the targets and ensemble spreads alike: `milia_pipeline/models/edge_rows.py`, shared by the
  calibration and the prediction files). Before, an edge-level model was not calibrated.
- An `edge_regression` selection of the targets is sized on the edge targets (`edge_y`, as the trainer reads
  them), not on the dataset's graph targets: with every registered dataset's graph targets present (DFT: 7), an
  edge regression on a one-column bond target built a 7-output decoder and stopped at the first batch ("the model
  output has shape [52, 7] and the target [52, 1]").

- `milia --predict` with an edge-level model (`edge_regression`, `edge_classification`, `link_prediction`) writes one
  row per atom pair, mapped to its molecule (`Predictor.predict_edges`). Before, the file held one bare value per
  directed edge of the whole batch (on the DFT sample, 308 values for 42 molecules: each bond twice, with no molecule
  or atom on any row). The CSV has `molecule`, `atom_i`, `atom_j` (`i < j`), `atomic_number_i`, `atomic_number_j`,
  then the outputs; the JSON one entry per molecule with its `atom_pairs` and `"output_level": "edge"`. A bond or
  pair property is one value per unordered pair, so the two directions are combined: regression outputs averaged; a
  classifier's class is the argmax of its averaged class probabilities; a binary output (link prediction) is the
  averaged probability. The pairs scored are the data's `edge_label_index` when it names them (passed to the model,
  as training does), else its bonds.

- `--config` is the configuration of the whole run. It reached only the command line's own dictionary: the
  accessors, the configuration constants, the plugin and descriptor set-up and every `load_config()` without a path
  read `./configs` (a run from the project root with `--config` naming another configuration logged "Dataset type:
  DFT" and then "Dataset type: QM9"; from another directory, "Configuration directory not found: ./configs/").
  `main` now sets it for the process at start-up (`config_loader.set_config_path`, which also clears what was read
  before), and a configuration has one cached dictionary whatever its spelling (`configs`, `configs/`, `./configs`,
  absolute), so the command line's overrides are seen by every reader.

- `models.selection.target_selection` applies to an ensemble (the shipped mode) and a custom architecture as to a
  single model. Standard training built their `model_info` by hand with no target selection: an ensemble configured
  with `properties: ["Etot"]` trained all the targets (7 on the DFT sample) and recorded them, while HPO, which
  builds every model through the model factory, applied the selection. Every mode is now built by the factory: the
  selection and the class count applied, the selection, the readout and the output width recorded for the
  checkpoint's rebuild. Ensembles trained with a configured selection before this release trained every target
  and should be retrained.
- Edge regression and edge classification train in an ensemble. The edge decoder read node embeddings of a guessed
  width (the first member's `out_channels` or `hidden_channels`, else 64), so an ensemble whose members output
  another width failed on its first batch ("mat1 and mat2 shapes cannot be multiplied"). A single model and an
  ensemble now share one edge decoder: its input width is measured on a sample graph with the inputs training
  passes (or read from the checkpoint), and its output width, decoder and input width are recorded so the
  checkpoint rebuilds it without a sample. A target selection for edge regression sizes the decoder's output (it
  set the node embeddings' width), and an edge classification without a class count is refused instead of
  defaulting to 10 classes.
- A package is published, loaded and served from any working directory. Building a structure input read the
  configuration in `./configs` (the conversion constants, the structural-feature and transformation settings, the
  configured dataset's constants), so `milia serve`, `milia --deploy` and an MLflow model loaded outside the
  project directory failed with "Configuration directory not found" for every package with a structure example.
  Structure inputs are now built from the model's record alone (its molecule creation, featurization switches,
  structural features, coordinate units and their conversion factor, the element table of its input filters);
  identifier keys and coordinate units come from the registered dataset class. A package trained before this
  release is served anywhere too, unless its dataset is in bohr or it records a heavy-atom filter: those read
  their factor or element table from `./configs` as before; retrain it to serve it elsewhere.
- A package that serves both SMILES and structures registers. Its MLflow request example held SMILES rows and
  structure rows in one frame, whose empty cells pandas filled with `NaN`, which MLflow's schema check refuses
  (`atomic_numbers`, and `charge` declared an integer). The example leaves the other kind's values `None`, and the
  optional `charge` column is a double (MLflow's guidance for an integer column that may be missing); a request
  whose charge is not a whole number is refused naming its row. A registered model's signature changes: `charge`
  is now a double; a client sending integers is unaffected.
- A molecule built without an identifier (every coordinate-based dataset: ANI-1ccx, ANI-1x, ANI-2x, QDPi, QM40,
  rMD17, Wavefunction, XXMD, and any molecule whose entry lacks one) no longer stores its index label `molecule_<i>`
  as its SMILES. The label became the run's input example, packaging could not parse it ("Invalid SMILES:
  molecule_0"), and deployment after training failed for these datasets. An identifier is now stored under its
  type (`inchi` or `smiles`), a molecule without one stores neither and is identified by `original_mol_idx`; both
  attributes are strings on every molecule (`""` when absent), so molecules with and without an identifier collate
  into one dataset. A run's example SMILES are only ones RDKit parses, which also covers datasets processed before
  this release: no reprocessing is needed.
- A graph-level regression with one target is trained on each graph's own target. Its targets were batched as
  `[batch]` against the model's `[batch, 1]` output, so the loss broadcast to `[batch, batch]` (every prediction
  compared with every target of its batch, which pulls each prediction to the batch mean) and validation failed
  ("Predictions and targets are expected to have the same shape"). This affected every dataset whose selection has
  one scalar target (ANI-1ccx, ANI-1x, ANI-2x, DMC, QDPi, rMD17 and XXMD as shipped) and any selection narrowed to one.
  Graph-level targets are now shaped `[batch, targets]` for any number of targets; a batch whose target count
  disagrees with the model's `out_channels` is refused. Models trained with one target before this release should
  be retrained.
- Every task type trains on its own targets, in standard training, HPO trials, cross-validation folds and the HPO
  final model alike (HPO now uses the data preparation of standard training; its own copy is removed):
  - Node and edge targets are read from the attribute the data declares for them (`node_y`; `edge_y`, else
    `edge_value`), never from a shape that happens to match: a molecule with as many atoms as graph targets had its
    graph targets trained as per-atom targets, for node regression and node classification.
    `y` serves a node task only when the data declares no graph targets (PyG's convention for node labels).
  - Classification (graph, node and edge) classifies the one target `models.selection.target_selection` names; the
    selection used to be ignored (the first column was classified). A selection of several targets, or several
    targets and no selection, is refused naming the columns. Integer targets are classes 0 … largest; float targets
    are discretized with bins fitted on the training split. The HPO final model fitted its bins on the test split
    itself; a molecule that cannot be discretized is refused instead of being kept with float targets.
  - Edge classification has one output per class: its decoder had the node-embedding width (`out_channels`) as its
    class count. Edge regression with one target has an `[edges, 1]` output, as every regression.
  - Link prediction is scored on the pairs `RandomLinkSplit` labelled (`edge_label_index`): the trainer did not pass
    them to the edge wrapper, which scored the message-passing edges and failed. A target selection is refused.
  - The discretization (`n_bins`, `strategy`) is read from one place for every job (`models.training.discretize`,
    then `models.transforms.DiscretizeTargets`, then `models.preprocessing.discretize`); standard training ignored it
    and HPO trials and the final model read different places. A `target_column` or `attrs` there is refused: the
    target is chosen by `target_selection`.
  - Before the loss, the output and target shapes are checked against the task's kind (regression and link
    prediction: equal; classification: `[rows, classes]` scores and `[rows]` class indices, as many classes as the
    data has; for a `Trainer` built without `model_info`, as `create_training_pipeline` builds it, the kind follows
    from the target); a mismatch is refused naming both shapes, never broadcast. One target per row stored as
    `[rows]` takes a `[rows, 1]` output's shape for every caller.
- The graph-level readout (`models.selection.pooling_method`) now reaches every model in standard training and HPO.
  Before, a single model pooled with the mean whatever was configured, while its checkpoint recorded the configured
  value (the setting was filtered out as not one of the model's parameters), and an ensemble pooled with the mean
  even when HPO passed it the setting (its members were pooled with a default instead). The readout is validated
  when training or HPO starts (`mean`, `add`, `max`; another name is refused, where it used to become the mean with a
  warning), applied to single models, model plugins and every ensemble strategy, and recorded in the checkpoint
  (`model_info.readout`), so prediction, packages, serving and the registry rebuild the readout trained. A
  checkpoint from before is rebuilt as it was trained (mean), with a warning if it records another value. `add`
  suits targets that are sums of atomic contributions (total energies); `mean` stays the default.
- An unbounded conformal interval (a calibration set too small for 1 − α gives an infinite quantile) was written as
  `Infinity` in `--predict` JSON, which is not JSON (RFC 8259 §6: numeric values "such as Infinity and NaN" are not permitted), and as an
  unexplained `null` by the server. Both now write `null` bounds and name the output in `intervals.unbounded`;
  `--predict` JSON is strict (a non-finite prediction raises instead of writing `NaN`).
- A node-level model recorded the graph targets' names as its own (`run_info.targets.names`; the DFT dataset:
  `Etot` ... `Edisp` for a model of `Qmulliken`): names now come from the attribute the targets are taken from
  (`node_y` for node tasks, or the target selection's source), and none when it is unknown.
- Packaging compares the source's and the package's predictions as the model returns them; it reshaped them to one
  row per molecule, which failed for a node-level model whose molecules differ in size.
- The input contract treats a record whose value is `None` (`qm_input_features`, `qm_input_sources`,
  `molecule_creation`, `input_filters`) as unrecorded: a checkpoint written by a training path that does not compute
  the records (the HPO final model stores `None` for each) was accepted for identifiers as if it had no QM inputs.
- The molecular charge read from an InChI is its net charge: the `/q` charge layer (every component, separated by
  `;`) plus the `/p` protonation layer. Only a single-component `/q` was read before, so a hydroxide
  (`InChI=1S/H2O/h1H2/p-1`) was neutral and `/q+2;/p-1` was read as 0 with a warning; an unreadable layer is now an
  error, not neutral.
- `create_mol_with_dataset_support` builds with the charge the dataset handler gives, as the converter does (it built
  every molecule as neutral, which determined wrong bonds for charged molecules built from coordinates), and sets
  `molecular_charge`.
- `data_config.property_selection.<dataset>.node_features_to_add` is applied: the listed per-atom properties are
  appended to `x`, in order, after the structural features, by one step for every dataset type. No code read the
  key before (the Wavefunction handler instead replaced `x` with atomic numbers when it was set; that code is
  removed). With the shipped configuration DFT (VQM24) graphs gain the electrostatic potential at each nucleus
  (`Vesp`, `x` 18 → 19 columns; re-process DFT data and retrain models trained on it); the other datasets keep
  their `x`. A property already read by `atomic_charge` (`atomic_charges_property`) may not be listed again, so the
  shipped DFT, QM9, QM40, ANI-1x and ANI-1ccx lists drop `Qmulliken` / `hirshfeld_charges`. Such properties are
  recorded as `x.<property>` in `data_info.qm_input_features`.
- Each molecule is enriched by its dataset handler once, not twice (the second call also ignored errors the first
  raised).
- The `VirtualNode` transform is refused for any dataset whose graphs carry per-atom dataset values (inputs,
  targets or atomic charges), not only for DFT, QM9, QM40, ANI-1x and ANI-1ccx when their charges were listed as
  node features.
- A model whose structural features came from its dataset's QM data is no longer fed molecule identifiers.
  The dataset's atomic charges (a QM result; read from a SMILES or InChI the feature was 0.0) and bond lengths of the
  QM-optimized geometry (an identifier only gives a generated conformer) cannot be reproduced from a SMILES, an
  InChI or a structure file. Training records these features (`data_info.qm_input_features`, decided as the
  molecule converter decides what it passes to the structural featurization, and for the geometry only when the
  training graphs carry coordinates); `Predictor.prepare_inputs` then refuses identifier inputs with the reason, so
  `--predict` on molecule files exits 1 and the server does not start. Such a model is predicted from a dataset of
  the same type (`--predict --test-path <dataset directory or processed file>`), whose processing keeps the QM
  geometry and charges as they are. Packaging skips its SMILES reproduction check (checksums are still verified),
  ONNX export refuses it, and the signature and model card state the QM inputs.
- Inference reproduces the hydrogens of the training graphs. Datasets built from QM data (DFT, QM9, …) hold
  hydrogens as atoms, with the QM-optimized coordinates of every atom, but `--predict` on molecule files,
  deployment-package verification, the ONNX export sample and serving featurized SMILES and InChI with implicit
  hydrogens. `add_hydrogens=True` did not help: the structural-feature step re-read the molecule from its SMILES or
  InChI and dropped the hydrogens, so it now adds them again; formats with coordinates (XYZ, ASE) ignore the option
  and keep every atom and position as given. Training records whether its graphs hold hydrogens
  (`data_info.explicit_hydrogens`, from their atomic numbers) and every inference path featurizes accordingly
  (`Predictor.featurization_kwargs`). The package signature and model card state it.
- `val_loss` is scored on the standardized targets when target scaling is on, as the training loss is, so every
  target weighs alike in early stopping, the choice of `best.pt` and the deploy gate (`metric: val_loss`). Scored
  in the targets' units, it followed the targets with the largest spread: a run with two energy targets of std 921
  and five targets of std 0.01 to 421 selected its checkpoint on the energies alone. Validation and test metrics
  stay in the targets' units and are also reported per target (`val_mae_<target>`, `test_rmse_<target>`; target
  names from the run's record, else `t0`, `t1`, …). A `gate.threshold` on `val_loss` is now in standardized units, and `compare_to_current` compares `val_loss`
  only with a package trained with the same `target_scaler` (other scales are skipped with a warning).
- Regression targets are scaled with statistics of the training split. `models.training.target_scaling:
  standard` (the shipped default) standardizes each target with its mean and population std over the training
  split only, for the training loss; validation and test metrics, conformal calibration and every prediction
  (`Predictor`, `--predict`, serving) are in the targets' own units. The scaler is stored in every checkpoint and
  in the package manifest as `target_scaler`, and the model card states it (a model exported to ONNX outputs the
  standardized values). It replaces the per-molecule `StandardizeTargets` transform, which was enabled by default:
  a dataset processed with it must be re-processed (training stops on the mismatch with the configured pipeline)
  and its models retrained. `Trainer(target_scaling=None)`, the Python API default, trains on the targets as they
  are.
- Inference applies the training data's pre-transforms. A dataset applies its configured `pre_transform` (by
  default `NormalizeFeatures`, which scales each row of `x` to sum to one) when it is processed, but `--predict`
  on molecule files, deployment-package verification, the ONNX export sample and serving featurized molecules
  without it, so the model received inputs scaled differently from its training data. Training now records the
  pipeline in the checkpoint (`data_info.input_transforms`: the transform names and arguments, and PyG's
  description of the pipeline), and every inference path rebuilds it with the code the dataset uses, checks it is
  the same pipeline, and applies it (`Predictor.prepare_inputs`); graphs read from a processed dataset are not
  transformed again. Training stops when the dataset was processed with another pipeline than the configured one
  (re-process it), and inference refuses a recorded pipeline it cannot rebuild. The package signature and model
  card state the transforms. Checkpoints written before this change do not record them: their inputs are used as
  featurized, with a warning, and the card says "not recorded". Models trained on pre-transformed data need
  retraining to be served correctly.
- Standard training reads `models.evaluation`, where `configs/models.yaml` and `ModelConfig` put it. It read
  `models.training.evaluation`, which the shipped configuration does not have, so `evaluation.metrics`,
  `test_after_training` and `visualization` from the configuration had no effect and the defaults were used.
- The test evaluation after training scores the best checkpoint. `Trainer.fit()` tested the weights of the last
  epoch, and `milia` training then tested those same weights a second time, while `checkpoints/best.pt` — the
  checkpoint MILIA packages and predicts with — holds the best validation epoch. `fit()` now evaluates the test set
  once with the weights of the checkpoint a `ModelCheckpoint` saved as best (as PyTorch Lightning's
  `trainer.test()` does after `fit`), stores the metrics in that checkpoint as `test_metrics`, and returns its path
  as `tested_checkpoint`; the final weights stay in the model, so `final_model.pt` is unchanged. Without a checkpoint
  callback the final weights are tested, as before. `Trainer.test(ckpt_path=...)` evaluates a given checkpoint
  (`"best"` or a path) and restores the current weights. `fit(test=False)` skips the test set, and
  `evaluation.test_after_training: false` now turns the test evaluation off; before, `fit()` tested regardless.
- CLI errors name what failed. A wrong command-line argument (for example `--predict --test-path` pointing at a file
  that does not exist) was reported as `Configuration error: Failed to load configuration: Test path not found: ...`.
  Argument errors are now reported as they are (`Test path not found: ...`); only a configuration file that cannot be
  loaded reads `Failed to load configuration <path>: ...`.
- AttentiveFP and NeuralFingerprint export to ONNX. They pool each molecule themselves, which MILIA's graph-level wrapper
  inferred from the number of output rows, a data-dependent branch `torch.export` cannot capture. The wrapper and
  ensembles now read graph-level output from the capability tags the factory attaches to a built model. The README
  lists which architectures export and which are blocked upstream, with the cause and the upstream issue
  (pyg-team/pytorch_geometric#10914, #10915; pyg-team/pyg-lib#740); `tests/test_onnx_export_coverage.py` pins both.
- PyG's `MLP` trains and predicts through MILIA. Its `forward(x, batch=None, ...)` takes no `edge_index`, but MILIA called
  every 2D model as `model(x, edge_index, ...)`, so `edge_index` landed in `batch`. A model whose capability tags say it
  does not read the graph's edges now gets `x` without `edge_index` from the graph-level wrapper and the Predictor.
- PNA built without `edge_dim` predicts, joins ensembles and exports. PyG's PNA and GAT accept a molecule's bond
  features only when built with `edge_dim` (PNAConv creates its edge encoder, GATConv its edge projection, only
  then), but the Predictor, ensembles and ONNX export passed them whenever the class could take them, and PNAConv
  failed with `'PNAConv' object has no attribute 'edge_encoder'`. The model factory now attaches to each model the
  capabilities resolved for the hyperparameters it was built with (`attach_capabilities` /
  `attached_capabilities`), and the graph-level wrapper, ensembles and the Predictor pass edge features only to a
  model built to use them. A GAT built without `edge_dim` ignored them already, so its predictions do not change.
- ViSNet trains and predicts through MILIA. PyG's `ViSNet` returns `(energy, forces or None)`; the graph-level
  wrapper called `.size` on the tuple, and an ensemble's 3D member path passed the tuple on to fusion. Both now take
  the output a model's capability tags declare as primary (the energy). A model that returns a tuple it does not
  declare raises an error naming it, instead of being cut to its first element in ensembles. `ViSNet(derivative=True)`
  is rejected when the model is built: it computes forces with `torch.autograd.grad` inside `forward`, which fails
  under the `torch.no_grad` of evaluation and prediction, and MILIA trains on the energy only.
- Graph-level training and prediction give one row per molecule for models whose `forward` takes no `batch`
  (PyG `PMLP`, for example). The Trainer and `Predictor` chose keyword arguments from the wrapped model's signature,
  so `batch` never reached `GraphLevelModelWrapper`, which then pooled the whole mini-batch into one row. The wrapper
  now declares that it consumes `batch` and passes it on only to a model that accepts it; both callers pass it.
  Pooling several graphs without `batch` now raises `ValueError` instead of merging them.
- ONNX export works. `ModelOptimizer.export_to_onnx` and `optimize_model_for_deployment(export_onnx=True)`
  called PyTorch's default exporter (`torch.export`-based since 2.9), which needs onnxscript; MILIA's environment
  had neither it nor onnx, so every export failed. The new `milia_pipeline.models.deployment.onnx_export` (install
  the `onnx` extra) exports a graph model from a PyG `Data`/`Batch` example with inputs `x`, `edge_index`,
  `edge_attr` (when present) and `batch` and dynamic node and edge counts, so the ONNX model takes any batch and
  returns one row per graph. MILIA captures the model with `torch.export` in strict mode, which keeps the graph
  count symbolic (the exporter's own non-strict capture fails on every MILIA graph model), and falls back to
  non-strict. Each export is run with ONNX Runtime on the example and compared with PyTorch; a mismatch removes
  the file. A model neither capture handles raises `ExportError` naming both causes. `opset_version` now defaults
  to the exporter's own.
- TorchScript no longer returns a graph model that computes wrong results. `torch.jit.trace` keeps the example
  batch's sizes and the branches taken for it: a traced GIN, GAT or GraphSAGE model returned one row for a
  two-graph batch. `ComputationOptimizer.optimize_model` with `jit_compile` and `example_inputs`, and
  `ModelOptimizer.optimize_for_mobile`, now raise `OptimizationError` and `ExportError` for a graph model instead
  of tracing it (any model containing a PyTorch Geometric or MILIA module). Other modules are still traced.
- A graph-level ensemble (`ParallelEnsemble` that reads out, `SequentialStack`, `HierarchicalComposition`) and
  `GraphLevelModelWrapper` declare that their output has one row per graph (`produces_graph_output`). The wrapper
  and the ensembles no longer infer it by comparing the output's row count with the node count, a branch on the
  graph count (a value of `batch`) that `torch.export` cannot trace; a wrapped ensemble now exports. Eager results
  are unchanged; a batch of single-atom molecules (graph count = node count) is no longer pooled a second time.
- `predict()` on the `aws`, `gcp`, `azure` and `container` deployment targets no longer returns `None`, which looked
  like a prediction. `deploy()` on these targets prepares a serving image and creates no endpoint, so `predict()`
  now raises `DeploymentError` naming the endpoint route (SageMaker `POST /invocations`, Vertex AI
  `AIP_PREDICT_ROUTE`, `POST /predict`) and the request body `{"instances": [SMILES, ...]}`.

- Local deployment works. `LocalDeploymentStrategy.deploy` called `torch.load(...).eval()` on the `state_dict` that
  `prepare_model` saved, which raised `AttributeError`; unit tests mocked `torch.load`, which hid it. Deploying a
  prepared module now loads its weights back into that module with `torch.load(weights_only=True)`, and the
  local target (`DeploymentManager`, `deploy_locally`) also takes the path of a MILIA checkpoint. That writes a
  deployment package (new `milia_pipeline.models.deployment.package`): `model.pt` holds the checkpoint reduced to
  inference (weights, recreation metadata, data and version info), and `deployment.json` records the format,
  MILIA version, model name, task type and SHA-256. Any process can deploy the package: the digest is checked
  and `ModelLoader` rebuilds the model. Deploying a weights-only directory from a fresh strategy now names this
  remedy instead of failing.
- `milia_pipeline.exceptions` now defines `HardwareError`, `DeviceNotAvailableError`, `AcceleratorMemoryError`
  (re-exported by `milia_pipeline.models.acceleration` as `VQMMemoryError`), `OptimizationError`,
  `DistributedError`, `DeploymentError`, `ExportError`, `MonitoringError` and `AlertError`. The acceleration and
  deployment modules imported these names inside `try`/`except ImportError` and, because they did not exist,
  each module defined its own copies. A `DeploymentError` imported from `milia_pipeline.models.deployment` did
  not catch one raised by a deployment strategy, and none of these errors was a `BaseProjectError`. The modules
  now import the classes directly, so every re-export is the same class, and the documented hierarchies hold.
  `ConfigurationError` from these modules is MILIA's `ConfigurationError` (before, a stand-in subclass of
  `ModelError`), and every one of these exceptions takes a message.
- `milia_pipeline.exceptions` now defines `TransformExecutionError` (a `TransformError`, exported by
  `milia_pipeline`), raised when a transform fails while it is applied; it keeps the underlying exception as
  `original_error`. `milia_pipeline.transformations.custom_transforms` imported it inside `try`/`except
  ImportError` and, because it did not exist, defined its own `TransformExecutionError`,
  `TransformConfigurationError` and `TransformValidationError` derived from `Exception`. So `except
  BaseProjectError`, `except TransformError` or `except ConfigurationError` did not catch errors of custom or
  plugin transforms, including `TransformPreconditionError`. The module now imports the central classes, and
  their messages name the transform ("... (Transform: NormalizeTargets)"). Keyword arguments these classes do not
  define are kept in `extra_info` (before, in a `details` dictionary).

### Security

- docutils 0.23.2 (before, 0.21.2; installed with the `docs` extra) fixes GHSA-c3cf-rq9c-2hg9 (TeX injection in the
  LaTeX writer through percent-encoded image URIs) and GHSA-v94f-35v7-v735 (XSS in the HTML writers through the
  image directive's `:alt:` option), both fixed in 0.23.1 and reported by the OSV scan since 2026-12-04. Sphinx 9.1,
  the last line for Python 3.12, caps docutils below 0.23, so the documentation is built on Python 3.13 with Sphinx
  9.2: the `docs` extra and `docs/requirements.txt` carry `python_version >= '3.13'`, and Read the Docs and the CI
  docs job use 3.13. MILIA's runtime, tests and images are unchanged (none installs the `docs` extra).
- Known advisory without a usable fix: pillow 13.0.0, GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940; moderate,
  availability only): ImageMath integer division or modulo of INT32_MIN by -1 raises a hardware divide exception.
  Pillow is installed with matplotlib; MILIA, matplotlib and RDKit do not use ImageMath. No Pillow release has the
  fix yet (13.1.0 is planned for 2027-01-02); OSV-Scanner ignores it until 2027-01-31 (`osv-scanner.toml`), then
  fails the scan again.
- filelock 4.3.0 (before, 4.2.10; installed with torch, ray and cdk-pywrapper). 4.3.0 is the lowest release that
  fixes the 30 advisories against 4.2.10 that the OSV scan reports since 2026-12-07 (5 Moderate, 25 Low;
  GHSA-386w-3w6q-9c53 is fixed from 4.2.12, the other 29 from 4.3.0): lock races and denial-of-service by a local
  account sharing the lock directory, in `ReadWriteLock`, the soft and async locks and, on Windows, the soft-lock
  recovery. MILIA does not import filelock; torch uses it for its compilation (inductor) caches, and ray in its
  runtime.
- certifi 2026.11.20 (before, 2026.10.18; installed with requests). 2026.10.18, the first fix of
  GHSA-6q48-6c7w-9gw2 (eMudhra intermediates with compromised keys), removed every emSign root; the advisory
  recommends 2026.10.19 or later, which trust again the emSign roots those intermediates do not chain to.
  2026.11.20 trusts `emSign Root CA - G1` and no longer trusts Buypass Class 2 Root CA, Buypass Class 3 Root CA,
  Certigna Root CA, QuoVadis Root CA 1 G3 and QuoVadis Root CA 3 G3 (113 roots; before, 117).
- Checkpoint loading no longer falls back to full unpickling. `CheckpointManager.load`, `Trainer.load_checkpoint`,
  `Trainer.get_checkpoint_info` and `DistributedManager.load_checkpoint` read files with
  `torch.load(weights_only=True)` only (new `milia_pipeline.models.checkpoint_io.load_checkpoint_file`); before,
  any rejected file — corrupt or crafted — was retried with `weights_only=False`, which can run code embedded in
  it. A rejected file now raises `pickle.UnpicklingError` with a note; for a file you trust, pass
  `weights_only=False` explicitly. Checkpoints MILIA writes hold only state dicts and plain metadata and load as
  before.
- Processed datasets and processing chunks are read with `torch.load(weights_only=True)` only (new
  `milia_pipeline.datasets.processed_io`). The processed file is written in PyG's `InMemoryDataset.save` layout
  (`data.to_dict()`, slices, data class) and chunks as plain dictionaries; before, both were pickled `Data`
  objects, which PyG's loader retried with full unpickling (its "Weights only load failed" warning on every
  run). A processed file in the older layout is rebuilt once from the raw data, with a warning; predicting on a
  `.pt` file accepts only the new layout.
- MILIA requires Python 3.11.5 or later, or 3.12 (`requires-python = ">=3.11.5,<3.13"`; before, 3.11.4).
  Python 3.11.5 fixes CVE-2023-40217 (TLS handshake bypass on closed sockets in `ssl`), and the soupsieve fixes
  below need it. On Python 3.11.4, pip keeps installing the previous MILIA release.
- soupsieve 4.0, reached through the `docs` extra's Sphinx theme, fixes CVE-2026-126190 (fixed in 4.0),
  CVE-2026-126191 and CVE-2026-126193 (fixed in 3.0.2), which 1.21.0 had listed as known advisories without a
  usable fix. OSV-Scanner no longer ignores them (`osv-scanner.toml`), so a soupsieve that reintroduced them would
  fail the scan.
- Every published Docker image carries signed attestations: a SLSA build provenance and an SPDX SBOM of the
  image, created with GitHub artifact attestations (Sigstore) and stored in GHCR next to the image. Before, the
  images had neither. Verify an image with
  `gh attestation verify oci://ghcr.io/shahram-boshra/milia:<tag> -R shahram-boshra/MILIA`, adding
  `--predicate-type https://spdx.dev/Document/v2.3` for the SBOM. The publish workflow checks both after each push.

## [1.21.0] - 2026-11-14

Platform release. MILIA moves to PyTorch 2.12.1 and PyTorch Geometric 2.8.1 and adds CUDA 12.6 and CUDA 13.0
variants (extras and container images); model creation reports a missing PyG compiled operation with PyG's own
message; dataset archives are extracted with tarfile's `data` filter; locked dependencies move to the releases
that fix their published advisories (filelock, aiohttp, certifi, Mako, msgpack, multidict, Pillow, soupsieve,
urllib3), and the remaining known ones are listed under Security. **Behaviour notes:** MILIA requires Python
3.11.4 or later, or 3.12 (on Python 3.10, pip keeps installing 1.20.0); the `cu118`, `cu121` and `cu124` extras
are removed and `:cu124` images are no longer updated (use `cu126` or `cu130`); `torch-cluster`,
`torch-spline-conv` and the unused `hydra-core` are no longer installed; custom transforms work on a shallow copy
of the input `Data`, so attributes they set no longer appear on the caller's object; `compute_graph_statistics`
reports `num_nodes` as `None` when the count is not defined.

### Added

- CUDA 13.0 and CUDA 12.6 variants: accelerator extras `cu130` and `cu126`, container images `:cu130` and `:cu126`
  (with `X.Y.Z-` / `X.Y-` prefixed release tags). `cu130` needs NVIDIA driver 580 or newer and a Turing or newer
  GPU; `cu126` serves Maxwell, Pascal and Volta GPUs and older drivers.

### Changed

- PyTorch 2.4.0 → 2.12.1 and PyTorch Geometric 2.6.1 → 2.8.1, with `pyg-lib` 0.9.0, `torch-scatter` 2.1.2 and
  `torch-sparse` 0.6.18 built for torch 2.12. PyG 2.8 takes radius, k-NN, FPS and spline operations from
  `pyg-lib`.

### Removed

- Python 3.10 support: Python 3.10 reached end of life on 2026-10-01 (PEP 619). MILIA requires Python 3.11
  (3.11.4 or later) or 3.12; the Docker images use Python 3.12.
- Accelerator extras `cu118`, `cu121` and `cu124` and the `:cu124` images (no torch 2.12 builds exist for CUDA
  11.8, 12.1 or 12.4); existing `:cu124` tags stay available but are no longer updated.
- `torch-cluster` and `torch-spline-conv`, deprecated by PyG 2.8 in favour of `pyg-lib`.
- `hydra-core` (and with it `omegaconf` and `antlr4-python3-runtime`): declared but never imported by MILIA
  (deptry rule DEP002, unused dependency). Its locked 1.3.2 was affected by CVE-2026-68508 and CVE-2026-106441.

### Fixed

- Model creation checks PyG's optional compiled operations (`radius_graph`, `radius`, `knn`, `knn_graph`, `fps`,
  `nearest`) by calling PyG's own function, and reports PyG's message naming the missing package. It previously
  matched words in the model's source against a fixed package list, so it could reject a model whose code only
  mentioned a name (for example `scatter`) and would name the wrong package from PyG 2.8 on.
- Custom transforms (`CustomTransformBase`, used by every transformation plugin, `DiscretizeTargets` and the
  classification data preparation) could not be instantiated with PyG 2.8, where `BaseTransform.forward` is
  abstract. The validation wrapper is now `forward`, called through PyG's `BaseTransform.__call__`, which
  shallow-copies the input first: attributes a transform sets or replaces no longer change the caller's
  `Data` object.
- `compute_graph_statistics` takes the node count from node features, an explicit `num_nodes` or node positions,
  and reports it as unknown (`None`) otherwise. It previously read PyG's `Data.num_nodes`, which then guesses from
  `edge_index` and warns that it cannot infer the count accurately.
- A process that imported filelock 3.32.2 (installed with torch, Ray and CDK-pywrapper) could print
  `Exception ignored in audit hook … TypeError` at exit, as the test run did: its fork-safety audit hook ran after
  CPython had cleared the module globals. The lock now has filelock 4.2.10 (fixed in 3.32.3, filelock changelog).

### Security

- CVE-2025-32434 (PyTorch ≤ 2.5.1): `torch.load(..., weights_only=True)` could still run code from a crafted
  file. MILIA's checkpoint loading tries `weights_only=True` first; PyTorch 2.12.1 contains the fix (2.6.0).
- Dataset archives (QDπ, ANI-2x, rMD17 and `extract_from_archive`) are extracted with tarfile's `data` filter
  (PEP 706), which refuses absolute paths, members outside the target directory and special files. Python 3.12
  warns on unfiltered extraction and 3.14 makes `data` the default; the filter needs Python 3.11.4 or later.
- filelock 4.2.10 (installed with torch, Ray and CDK-pywrapper; MILIA does not import it): from 3.20.4 to before
  4.2.1, a local user who can rename entries in a lock's directory could make `ReadWriteLock` overwrite or delete
  files (CVE-2026-112940) or let two processes hold one `SoftFileLock` (CVE-2026-112935, CVE-2026-112939).
- Locked dependencies moved to the lowest release that contains each fix: aiohttp 3.14.4 (8 advisories, e.g.
  CVE-2026-123817, CVE-2026-111064, CVE-2026-111066), certifi 2026.10.18 (GHSA-6q48-6c7w-9gw2, emSign roots with
  compromised intermediate keys), Mako 1.4.2 (CVE-2026-102991), msgpack 1.2.3 (CVE-2026-114613), multidict 6.9.1
  (CVE-2026-104874), Pillow 13.0.0 (43 advisories, e.g. heap overflows CVE-2026-112393, CVE-2026-112398 and
  CVE-2026-112403, Ghostscript argument injection CVE-2026-112900), soupsieve 2.10 (CVE-2026-126192) and urllib3
  2.8.0 (CVE-2026-97687, CVE-2026-97688, CVE-2026-97689); aiohttp 3.14.4 requires yarl 1.25.1.
- Known advisories without a usable fix in this release: torch 2.12.1, CVE-2025-3000 (low; local memory
  corruption in `torch.jit.script`, which MILIA calls only on models it builds, when TorchScript optimisation is
  enabled; fixed in 2.13.0, for which PyG publishes no compiled-extension wheels yet); setuptools 81.0.0,
  CVE-2026-59890 and GHSA-xmj3-9gf7-h52w (torch 2.12.1 requires setuptools < 82; both concern building sdists and
  installing legacy wheels on Windows, not running MILIA); soupsieve 2.10, CVE-2026-126190, CVE-2026-126191 and
  CVE-2026-126193 (reached only through the `docs` extra's Sphinx theme, on MILIA's own documentation; the fixed
  releases, 3.0.2 and 4.0, need Python 3.11.5 or later).

## [1.20.0] - 2026-11-12

Correctness and safety release. Atomization energies are computed only from isolated-atom references at the
dataset's own level of theory, each declared with its source, program and citation and recorded next to the
processed data; transformation plugins listed as disabled are no longer imported; `import milia_pipeline`
works outside a project directory. **Behaviour notes:** QM9 atomization energies now use the authors'
published atom references and xxMD ones references at its own level of theory, so both change; QDπ
computes `energy_ATOM` for neutral molecules; the DFT dataset (VQM24) provides its published `Eatomization`
instead of a computed `Etot_ATOM`; QM40, ANI-1x, ANI-1ccx, ANI-2x and rMD17 compute no atomization energy
until references at their level of theory are available. Reprocess datasets processed earlier. The global
`atomic_energies_hartree`, inert transformation plugin settings, plugin trust marking and importing through
a plugin path on `sys.path` are deprecated, ahead of their removal in 2.0.0.

### Added

- `get_heavy_atom_symbols_to_z()`, `get_har2ev()` and `get_processed_data_filename()` in
  `milia_pipeline.config` (and `config.config_constants`): call-time accessors of
  `HEAVY_ATOM_SYMBOLS_TO_Z`, `HAR2EV` and `PROCESSED_DATA_FILENAME`, returning the same objects. Importing
  an accessor loads no configuration; importing one of those constants by name does.
- Per-dataset atomic reference energies with provenance: `<dataset>_config.atomic_references` (`source`:
  `author-published`, `milia-computed` or `user-supplied`; `level_of_theory`, `program`, `citation`; one
  table of isolated-atom energies per energy property). Read with
  `milia_pipeline.config.get_dataset_atomic_references(dataset_type)` (`AtomicReferences`); a malformed
  declaration raises `ConfigurationError`. Processing saves `<processed stem>.atomic_references.json` next
  to the processed file: the references used, or why the atomization energy was not computed. Policy and
  per-dataset status: `docs/atomic_reference_energies.md`.
- QM9 declares its authors' published atom references (`atomref.txt`: U0, U, H and G for H, C, N, O, F;
  B3LYP/6-31G(2df,p), Gaussian 09). xxMD-DFT, which publishes none, declares references MILIA computed at
  its level of theory (UKS M06/6-31G, Psi4 1.11), with the script, locked environment and raw outputs in
  `docs/atomic_references/xxmd/`. QDπ, which publishes none either, declares references computed for its
  13 elements in its own program (ωB97M-D3(BJ)/def2-TZVPPD, Psi4 1.7), in `docs/atomic_references/qdpi/`.

### Changed

- **Atomization energies are computed only from atomic references at the dataset's level of theory.**
  They subtracted one global table (`atomic_energies_hartree` in `configs/main.yaml`) for every dataset,
  with no recorded level of theory or source and matching none of them. QM9 (`U0_ATOM`, and U/H/G when
  selected) now uses its published references, so its values change; xxMD uses its computed ones. The DFT
  dataset (VQM24) no longer requests `Etot_ATOM`: its authors publish each molecule's atomization energy
  as `Eatomization`. QM40, ANI-1x, ANI-1ccx, ANI-2x and rMD17 publish no atomic references and were
  computed in Gaussian or ORCA, so their atomization energy is not computed (a warning says why);
  `docs/atomic_references/<dataset>/` holds exact inputs, run commands and a parser
  (`parse_outputs.py`) for computing them in the original program. Total energies and forces are
  unchanged. `MoleculeConverter` no longer fills
  `atomic_energies_hartree` from the global table. Reprocess datasets processed earlier: processed files
  are not rebuilt automatically.

### Deprecated

- The global `atomic_energies_hartree` (`configs/main.yaml`) and `config_constants.ATOMIC_ENERGIES_HARTREE`:
  MILIA no longer uses them; reading the constant emits a `DeprecationWarning`. Removed in 2.0.0.
  `property_enrichment.calculate_atomization_energy` takes `atomic_energies_hartree=`; without it, it
  falls back to the global table with a `DeprecationWarning` (required in 2.0.0).

- Transformation plugin settings that have no effect: `plugins.validation_level`, `trusted_plugins`,
  `allow_experimental`, `allow_override_builtin`, `enforce_checksums`, `security_scanning`, `max_plugins`,
  `require_metadata`, `fail_on_plugin_error`, `initialization_timeout`, `log_level`, `log_discovery`,
  `log_validation`, and the undocumented `require_validation`, `trust_mode` and `enabled_plugins`. No code
  acted on them (`enabled_plugins` only filtered the enabled set, which nothing consults). Setting one now
  emits a `FutureWarning`, also logged, saying what to use instead; the undocumented alias `plugins.paths`
  warns the same way and keeps working (use `plugin_paths`). All will be removed in 2.0.0. The shipped
  `configs/plugins.yaml` no longer sets them, and the plugin schema validator reports them instead of
  recommending `security_scanning` and `enforce_checksums` in strict mode; `get_plugin_config_summary`,
  `create_default_plugin_config` and `create_example_plugin_config` no longer include them.
  `DEPRECATED_PLUGIN_CONFIG_KEYS` and `deprecated_plugin_config_keys()` (in `milia_pipeline.config`) list
  them.
- `PluginRegistry.set_trusted` (`DeprecationWarning`) and `--trust-plugin` (`FutureWarning`): plugin trust
  has no effect, since plugin code is not vetted. Both still record the flag; removal in 2.0.0.
  `--trust-plugin` no longer logs that trusted plugins bypass security checks.
- Importing modules through a transformation plugin path on `sys.path`. The loader imports plugin modules
  from their files and does not need the entry; from 2.0.0 it is no longer added, and a plugin imports its
  own modules relatively.

### Fixed

- `PluginValidator.validate_plugin_comprehensive` (and `--validate-plugin-comprehensive`) works: it read
  the plugin's metadata as a dictionary copy and failed with `AttributeError` for every plugin, and the
  CLI then read report keys that did not exist. Its report scores only what it measures: code quality
  (before, a fixed 0.95) and security carry no score, are listed in the new `not_checked`, and do not
  count in `overall_score`; scored sections include their `weight`. A transform that cannot be
  benchmarked is shown as not benchmarked instead of 0 ms. `SECURITY_NOT_CHECKED` and
  `CODE_QUALITY_NOT_CHECKED` give the reasons reported.
- `milia_pipeline.transformations.discover_and_register_plugins` treated each path string as a list of
  paths, so `["/tmp"]` added the filesystem root `/` as a plugin path and to `sys.path`, then failed. Each
  path is now added once and the plugin paths are searched once; a path that cannot be added counts in
  `failed_count`. It and `PluginRegistry.discover_plugins` raise `TypeError` for a single path instead of
  a list.
- A transformation plugin path is appended to `sys.path` instead of being inserted first, so a directory
  in it can no longer shadow an installed package or a standard-library module of the same name.
- Re-registering a model with `ModelRegistry.register_model(..., force=True)` replaces the previous
  registration entirely. Before, the model stayed in its previous category as well, so `list_by_category`
  and the registry statistics counted it twice, and a plugin name from the previous registration survived
  a re-registration without one.
- Packages that MILIA imports unconditionally are declared dependencies: `pydantic`, `typing-extensions`,
  `requests`, `tqdm`, `sqlalchemy` and `networkx` were installed only as dependencies of other packages,
  so a change in those could have removed them. Each is pinned to the version already locked (networkx
  per Python range, as locked), so installed versions do not change. A test now fails when first-party
  code imports a package unconditionally that is not declared.
- `import milia_pipeline` works outside a project directory. It failed with `ConfigurationError:
  Configuration directory not found: ./configs/` unless the working directory held `configs/`: the
  module-level `__getattr__` of `milia_pipeline.config.config_constants` loaded the configuration for any
  missing attribute and returned `None` for unknown ones, so the import system's `__path__` probe loaded
  `./configs`. It now loads the configuration only for its lazily computed constants and raises
  `AttributeError` for any other name (PEP 562), so `hasattr(config_constants, name)` is `False` for a
  name it does not define. Modules that imported the lazily computed constants by name
  (`from milia_pipeline.config.config_constants import HAR2EV`), which also loads the configuration at
  import, read them when used through the new accessors. Every subpackage and `main.py` now import from
  any directory; the configuration is loaded when a constant is first used.
- xxMD atomization energies (`energy_ATOM`) mixed two levels of theory: the handler imported its
  references from a module that does not exist and always used built-in values equal to the QM9
  B3LYP/6-31G(2df,p) atom references, while xxMD-DFT energies are unrestricted M06/6-31G. It now uses
  references at the xxMD-DFT level (see Added).
- QDπ requested an atomization energy (`energy_ATOM`) that its handler never computed. It is now computed
  for neutral molecules from QDπ's references; charged molecules get none, since their dissociation products
  would include an ion.
- The DFT handler no longer rejects a configuration that requests an atomization energy when no atomic
  references are available; the energy is not computed and a warning says why.

### Security

- A transformation plugin listed in `plugins.disabled_plugins` is no longer imported. Before, discovery
  imported the plugin's modules and registered its transforms, so its code ran and its transforms could be
  used; the list only kept the plugin out of the enabled set. Disabled plugins are now blocked before
  discovery: their code is never imported, and no transform of theirs is registered.
  `PluginRegistry.set_blocked(name)` and `PluginRegistry.is_blocked(name)` provide this to code that calls
  the registry directly; blocking a plugin that is already registered unregisters its transforms.
- Transformation plugin validation no longer reports security checks it does not perform. The security
  test always passed (its code scan was a placeholder, and its checksum check only tested that a digest
  MILIA computed itself was present); it is now reported as skipped, with the reason, and counts neither
  as a pass nor as a failure. `--validate-plugin` shows it as `SKIP` and no longer says that a validated
  plugin "can be safely enabled". The plugin trust model (plugins are trusted code; discovering one runs
  it) is stated in the loader, `configs/plugins.yaml` and the transformation plugin README.

## [1.19.0] - 2026-11-08

Model plugin release: model plugins become a working plugin kind, beside descriptors and transformations.
Plugins are discovered from plugin directories and from installed distributions (the `milia.models` entry-point
group), checked against a versioned manifest schema and their version requirements, and registered with
complete metadata. Their models are used by name, alone or in ensembles with PyG models, for every task type;
a first-party example plugin ships with MILIA. **Behaviour notes:** with the shipped configuration, the first
`ModelFactory` now discovers and registers model plugins (set `models.plugins.enabled: false` to turn this
off); a plugin whose validation reports errors is no longer registered at any `validation_level`; the `custom`
model-selection mode now emits a `FutureWarning`, ahead of its removal in 2.0.0.

### Added

- `milia_pipeline.models.registry.build_metadata_for_class(model_name, model_class, import_path)` builds model
  metadata from an already imported class, using the same introspection as PyG model discovery. It works for
  any model class, including plugin models. Metadata for PyG models is unchanged.
- `milia_pipeline.config.get_config_root(config_path=None)` returns the configuration root: the
  configuration directory itself, or the directory of a single configuration file (default `./configs`),
  as an absolute path.
- `models.plugins.include_builtin` (default `true`) scans the built-in model plugin container
  `milia_pipeline/plugins/models`.
- Model plugins can be distributed as packages: an installed distribution declares an entry point in the
  `milia.models` group naming a package that holds `plugin.yaml` (the entry-point name must equal the
  manifest's `plugin_name`; `class` references are absolute import paths). These plugins are discovered
  after the plugin directories, checked and registered the same way, while
  `models.plugins.discover_entry_points` is `true` (the default). A failing entry point is logged and does
  not stop the others. `ModelPluginLoader.discover_entry_point_plugins()` discovers them on their own.
- `milia_pipeline.models.model_plugin_system.ensure_model_plugins_discovered(config_path=None)` discovers
  and loads the configured model plugins once per process and returns the names of the plugins loaded. It
  never raises: errors are logged. `ModelFactory()` and HPO search-space filtering call it, so plugin
  models can be built without any call of your own; importing `milia_pipeline.models` does not run it.
- A first-party example model plugin, `example_models`, ships in the built-in container: `ExampleGNN`, a
  small message-passing GNN (PyTorch and PyG's `MessagePassing` only) for every task type: node, graph and
  edge regression and classification, and link prediction. It is discovered with the shipped
  configuration and can be built with `ModelFactory().create_model("ExampleGNN", ...)`, on its own or as a
  member of parallel, sequential and hierarchical ensembles with PyG models.

### Changed

- The model plugin loader now lives at `milia_pipeline.models.model_plugin_system`, next to the descriptor
  and transformation plugin loaders. It provides every name the old `milia_pipeline.models.plugins` package
  offered, including `discover_and_load_plugins`, `get_plugin_summary`, `safe_load_plugin` and the other
  convenience functions.
- The API reference states what MILIA's public API is and how deprecations are handled.
- Model plugin modules are now imported under a package of their own,
  `milia_pipeline.models._loaded_plugins.<plugin_name>`, and loading a plugin no longer adds its directory to
  `sys.path`. **Plugin authors:** import other modules of your plugin with relative imports
  (`from .helpers import build_mlp`); a bare `import helpers` no longer finds a sibling module. A plugin's
  `plugin_name` must be a valid Python identifier.
- Model plugin `dependencies` are now PEP 508 requirements on distribution names, checked against the
  installed packages' metadata; nothing is imported. An entry whose environment marker does not match is
  skipped. **Plugin authors:** list distribution names (`scikit-learn`, not `sklearn`).
- `packaging` is now a declared dependency (`packaging==26.2`, the version already locked). MILIA imports it
  directly; before, it was installed only as a dependency of other packages.
- Model plugin manifests (`plugin.yaml`) now have a versioned schema. A manifest with `schema_version: 2` is
  validated strictly: unknown keys are rejected, and every error names its field (for example
  `models.0.category: unknown category 'gnn'`). The user template and README describe the schema. A manifest
  that is not valid is rejected when plugins are discovered; before, many mistakes surfaced only when the
  plugin was loaded, or not at all. **Plugin authors:** `plugin_name` must match `^[a-z][a-z0-9_]*$`,
  `version` must be a Semantic Versioning version, and model `category` and `supported_tasks` must use the
  names MILIA's model registry accepts.
- Defaults for fields a legacy manifest omits changed: `author`, `license` and the version requirements are
  empty instead of `Unknown` and `>=4.0.0`/`>=2.0.0`/`>=3.8`, `plugin_type` is `user` instead of
  `user_experimental`, and a model's `category` is `general` instead of `custom` (which the registry
  rejected).
- Errors registering a plugin model are raised as `PluginModelError` (a `PluginError` and a `ModelError`)
  naming the plugin and the model.
- The model plugin template (`plugins/models/user_template/`) follows the model conventions: the
  constructor takes `in_channels`, `hidden_channels` and `out_channels`, sets `self.in_channels` and
  `self.out_channels`, and `forward(x, edge_index, batch=None)` returns one row per node. Its README
  documents the conventions and the warnings for a model that is not composable or not chainable.
- `models.plugins.plugin_paths` now lists only your own model plugin directories; its default and the
  shipped value are `[]`, because the built-in container comes from `include_builtin`. The directories
  scanned with the shipped configuration are unchanged. A relative path now resolves against the
  configuration root instead of the working directory, `~` is expanded, each directory is scanned once,
  and a path that is not an existing directory is logged instead of being dropped silently. If you list
  directories of your own, the built-in container is now scanned as well; set `include_builtin: false` to
  leave it out.

### Deprecated

- The legacy model plugin manifest format (no `schema_version`): it is read and converted, with a
  `DeprecationWarning` and a log warning for each legacy key, attributed to the manifest file. Legacy keys:
  `class_name` + `module_path` (use `class: "<module>:<Class>"`), `milia_version`, `pyg_version`,
  `min_pyg_version`, `python_version` (use `requirements`), `reference_paper`, `reference_url` (use
  `reference`); keys outside the schema are ignored. Support will be removed in 2.0.0.
- `milia_pipeline.models.plugins` and `milia_pipeline.models.plugins.model_plugin_system`: import from
  `milia_pipeline.models.model_plugin_system` instead. The old paths keep working as aliases of the same
  objects and emit a `DeprecationWarning`; they will be removed in 2.0.0.
- The `custom` model-selection mode: `models.selection.mode: custom`, `models.custom_architecture`, and the
  CLI `--mode custom`, `--custom-architecture` and `--architecture-config`. Model selection has two modes,
  `single` and `ensemble`; write a new architecture as a model plugin (start from
  `plugins/models/user_template`) and use it by name in either mode, alone or with PyG and other plugin
  models. Custom architectures still work, with a `FutureWarning` and a log warning, until their removal
  in 2.0.0.
- `builder_type` (`models.custom_architecture.builder_type`, CLI `--builder-type`): it never had an effect.
  Using it now gives a `FutureWarning`; it will be removed in 2.0.0. Combine models with an ensemble's
  strategy instead. The shipped `configs/models.yaml` no longer sets it, and `--builder-type` has no
  default.
- A relative `models.plugins.plugin_paths` entry that exists only relative to the working directory: it is
  still used, with a `DeprecationWarning` attributed to the configuration root and a log warning. Use a
  path relative to the configuration root, or an absolute path; the fallback will be removed in 2.0.0.

### Fixed

- Plugin version requirements no longer cap future releases. The first-party transformation plugins, the
  model and transformation plugin templates, and the transformation plugin loader's defaults (used when a
  plugin omits them) required `milia_version` `<2.0.0` and `pyg_version` `<2.7.0`, so every such plugin would
  have been rejected by MILIA 2.0.0 or by a newer PyG even when compatible. They now state minimum versions
  only (`>=1.2.2`, `>=2.6.0`), and a test checks that every first-party manifest and template does the same.
  A plugin may still declare an upper bound of its own; the loader continues to enforce it.
- The source distribution and the wheel now include the plugin READMEs and the user templates
  (`milia_pipeline/plugins/*/user_template/`) that plugin authors are told to copy. Before, they existed only
  in a git checkout, so an installed MILIA had no templates to start a plugin from. A test builds the sdist,
  then the wheel from that sdist, and checks that every data file in the package is in both.
- `PluginModelError` is now a `PluginError` as well as a `ModelError`, so code that catches plugin errors
  (`except PluginError`) also catches errors about plugin models. Like other plugin errors, its message names
  the plugin, e.g. `load failed (Plugin: my_plugin)`. `ModelError` now passes `details` to its base class
  by keyword, so `details` is kept when a model error is combined with another error type.
- `ModelFactory` now reads model metadata from the model registry, which holds it for every registered model,
  so models registered by plugins or with `register_model` can be built. Before, it read only the PyG model
  catalogue and failed with an `AttributeError` for any other model. PyG models are unchanged: the registry
  stores the same metadata for them. A registered model without metadata now raises `ModelInstantiationError`.
- HPO search spaces and model listings now include models registered by plugins or with `register_model`.
  `SearchSpaceBuilder.for_model` generates a registered model's space from its own constructor parameters
  instead of falling back to the generic GNN space, and `SearchSpaceBuilder.list_available_models` lists
  registered models after the discovered PyG models. The category breakdown in `get_module_info()` now comes
  from the model registry, the same source as `total_models`. Results for PyG models are unchanged.
  `ModelRegistry` gains `get_search_space` and `list_discovered_model_names`.
- Two model plugins whose modules have the same name (for example both `model.py`) can now be loaded
  together. Before, the second plugin found the first plugin's module and failed to load.
- A second model plugin with an already discovered `plugin_name` is now rejected with an error naming both
  directories, and the first plugin is kept. Before, it silently replaced the first. Discovering the same
  directory again is not a duplicate and keeps the plugin's state, so a loaded plugin stays loaded.
- The model plugin loader no longer holds its lock while plugin code runs, so a plugin module that calls the
  loader (for example `get_plugin_loader().list_plugins()`) while it is imported no longer deadlocks. Loading
  the same plugin from several threads imports it once; the other callers wait for that load and get its
  result, including its error. A plugin whose code loads itself gets a `PluginError` instead of hanging.
- Model plugin dependencies with a version specifier (for example `torch>=2.0`) are no longer reported as
  missing when they are installed. The check also reports an installed version that does not satisfy the
  specifier, and an invalid requirement.
- Plugin models are registered with complete metadata, built from the model class the same way as for PyG
  models (constructor and `forward` parameters, generated hyperparameter schema), with the manifest's
  declarations on top. Before, the metadata had no constructor parameters, so the factory dropped
  `in_channels`, `out_channels` and every other argument the manifest did not declare, and plugin models
  could not be chained in `sequential` or `hierarchical` ensembles. Omitted `supported_tasks` and
  `description` are now inferred from the class; `reference` and the plugin's `torch_geometric` lower bound
  reach the model metadata.
- Manifest hyperparameter overrides are validated: each is a mapping of the factory's schema keys (`type`,
  `required`, `default`, `min`, `max`, `options`, `description`) with a known `type`, and must name a
  constructor parameter. Legacy manifests keep loading their bare values (read as `default`) and unknown
  types, with a deprecation warning.
- When a plugin model is registered, MILIA checks the conventions ensembles rely on and logs a warning,
  without blocking registration, if the model cannot be composed (its `forward` does not take
  `(x, edge_index, ...)` or `(z, pos, ...)`) or chained (its constructor lacks `in_channels` and
  `out_channels`/`hidden_channels`). The result is recorded as `composable`/`chainable` on the model
  declaration.
- A model plugin's version requirements (`requirements.milia`, `.python`, `.torch_geometric`) are now
  checked when plugins are discovered. A plugin that the installed MILIA, Python or PyG version does not
  satisfy is not registered, and a warning gives the reason, for example
  `requires milia >=2.0 (installed: 1.19.0)`. Before, the requirements were stored and never compared.
  A pre-release counts as its version (`1.19.0rc1` satisfies `>=1.0`).
- A model plugin's `requires_extra` is now honoured: when that MILIA extra (for example
  `descriptors-cdk`) is not installed, the plugin is skipped with an info message, as descriptor plugins
  already are. The extra's requirements are read from MILIA's installed metadata; nothing is imported.
- A model plugin whose validation reports errors is no longer registered, at any `validation_level`.
  Before, it was skipped only at `strict` and registered anyway at `standard` (the default) and
  `permissive`. Errors are the same at every level: a missing, unsatisfied or invalid dependency, or an
  incomplete model declaration. `validation_level` now decides only what else counts: `strict` also
  rejects a plugin with warnings (a missing version or no models). A model without `supported_tasks` is
  no longer reported, since its tasks are inferred.
- The model plugin code scan is no longer presented as a security check. Loading a plugin runs its code, so
  plugins are trusted code, and a list of code patterns cannot make an untrusted plugin safe. The scan's
  findings (`eval(`, `exec(`, `__import__(`, `os.system(`, `import subprocess`) are now logged at INFO as
  hints at `standard` and `strict` and never block registration; before, `strict` rejected a plugin for
  them. The `os.system` pattern, which matched no valid Python, now matches calls. The README no longer
  claims "security controls" for plugins, and `SECURITY.md` states the trust model: what an installed
  plugin's code does is out of scope; MILIA loading plugin code that was not configured is in scope.
- Model plugins are now used: the `models.plugins` settings (`enabled`, `auto_discover`, `auto_validate`,
  `validation_level`, sources) take effect when the first `ModelFactory` is created, and the plugins' models
  are registered before any model is built. Before, nothing in MILIA called the plugin loader, so these
  settings had no effect.
- `discover_and_load_plugins()` without `paths` now uses the configured sources, as documented. Before, it
  raised `TypeError`.
- Hierarchical ensembles work on graph-level tasks (`graph_regression`, `graph_classification`). Every
  level used to pool its output per graph, so the next level received one row per graph with the node
  `edge_index` and failed with an index error. Now only the last level pools; the other levels pass node
  outputs on to the next level's message passing. `ParallelEnsemble` gains `readout` (default `true`) for
  this.
- `edge_regression` models output one column per edge target. The output width was taken from `edge_attr`,
  so with 3 edge features and 1 selected target the model predicted 3 values; it now follows the target the
  trainer uses (`edge_value`, else `edge_y`), for single models and ensembles. Data without either still
  uses `edge_attr`.
- `ModelFactory.create_model(..., "edge_classification")` without `out_channels` or `num_classes` raised
  `UnboundLocalError`; it now uses the documented default of 10 classes, with a warning.
- A model is treated as a 3D molecular model (requiring `z` and `pos`) only when its `forward` takes `z` and
  `pos`. Before, a name containing `schnet`, `egnn`, `mace` and similar also counted, so a model such as
  `ExampleGNN` was rejected for ordinary graphs; the signature check already covered every 3D model in the
  registry (and `GNNFF`, which the name list missed).
- For edge-level tasks (`link_prediction`, `edge_regression`, `edge_classification`) every model outputs node
  embeddings of width `hidden_channels` for the edge decoder. A model whose `out_channels` has its own
  default (for example a plugin model with `out_channels=1`) used to output that width instead, which broke
  sequential and hierarchical ensembles. With `num_classes_override` for `edge_classification`,
  `create_model_with_info` now passes the class count to the edge decoder (`num_classes`) instead of
  narrowing the model's embeddings to the class count.

## [1.18.0] - 2026-10-14

HPO release: multi-objective studies with Pareto-front results, Optuna's Gaussian-process sampler and Wilcoxon
pruner, and fixes to the optimized metric and the threshold pruner. **Behaviour note:** a study whose
`study.metric` is not `val_loss` now optimizes that metric instead of the validation loss, so its values differ
from those of earlier runs; start a new study rather than resuming one recorded before this release.
Configurations that use `val_loss` run as before. Setting `pruner.n_brackets` now emits a `FutureWarning`.

### Added

- Multi-objective HPO: `models.hpo.study.objectives` lists two or more metrics with their directions (for
  example validation MAE and model size), instead of `metric` / `direction`. Each trial reports one value per
  objective; `n_parameters` (the model's parameter count) is available as an objective. The best trial is the
  Pareto-optimal trial that is best on the first objective. Multi-objective studies need `pruner.type: none`
  (Optuna cannot prune them) and a sampler other than `cmaes`; both are checked when the configuration is read.
  Shared studies (`--hpo-init`, `--hpo-worker`, `--hpo-finalize`) work with several objectives.
- Multi-objective results: `pareto_front.json` lists the Pareto-front trials with their objective values and
  parameters and names the selected trial (whose parameters are in `best_params.json`); `study_statistics.json`
  reports best, worst and mean per objective, the selected trial and the size of the Pareto front.
- `sampler.type: gp` — Optuna's Gaussian-process sampler (`GPSampler`), which Optuna recommends for budgets up to
  about 500 trials. It handles float, integer and categorical parameters and one or several objectives, takes
  `seed` and `n_startup_trials`, and accounts for trials running in other workers once their parameters are
  chosen (two workers sampling at the same moment can still pick the same point).
- `pruner.type: wilcoxon` — Optuna's `WilcoxonPruner` for cross-validated HPO (`cv_folds`): after each fold a
  paired Wilcoxon signed-rank test compares the trial's fold scores with the best trial's on the same folds, and a
  trial that is significantly worse (`p_threshold`, default 0.1) stops early. As Optuna advises for this pruner,
  folds run in an order shuffled per trial, and a stopped trial completes with the mean of its evaluated folds
  (user attribute `cv_folds_evaluated`) so the sampler learns from it. It needs `cv_metric_aggregation: mean` and
  more folds than a test needs to stop a trial (5 or more with the defaults); both are checked when the
  configuration is read.

### Fixed

- `study_statistics.json` reported the lowest value as `best_value` (and the highest as `worst_value`) even for
  studies that maximize; best and worst now follow the study's direction. The chosen parameters were not affected.
- HPO optimized the validation loss whatever `models.hpo.study.metric` named: a metric other than `val_loss`
  (for example `val_mae`) silently fell back to the best validation loss. A trial now reports the configured
  metric at the epoch with the lowest validation loss — the model early stopping keeps — and a metric that
  training does not produce fails the trial with the list of available metrics. Studies that use `val_loss`
  get the same values as before.
- `pruner.type: threshold` was accepted but HPO failed when the study was created, because there was no way to
  set the bound Optuna's `ThresholdPruner` requires. `pruner.lower` and `pruner.upper` (finite; one or both,
  `lower <= upper`) now set it, and `interval_steps` applies to this pruner too; a threshold pruner without a
  bound is rejected when the configuration is read.

### Deprecated

- `pruner.n_brackets` has never had an effect: Optuna's `HyperbandPruner` derives the number of brackets from
  `min_resource`, `max_resource` and `reduction_factor`. Setting it now emits a `FutureWarning`; it will be
  removed in a future release.

## [1.17.0] - 2026-10-10

Parallel HPO release: several processes or containers optimize one Optuna study kept in shared storage
(PostgreSQL, or a journal file on one host). **Behaviour note:** `sampler.constant_liar` now defaults to `true`;
a single process has no other running trials, so its results are unchanged (set `false` to keep the previous
setting). Configurations without the new settings otherwise run as before.

### Added

- `models.hpo.study.storage_options`, a typed alternative to `study.storage` (never both):
  - `kind: rdb` — the database URL is read when HPO starts, from an environment variable (`url_env`) or a file
    such as a Docker secret (`url_file`); it never appears in YAML, and logs and errors show it with the password
    hidden. Optional `engine_kwargs` are passed to `sqlalchemy.create_engine`.
  - Trial heartbeat for `rdb` (`heartbeat_interval`, `grace_period`, `max_retry`): the trial of a killed worker
    is marked failed and re-run at most `max_retry` times.
  - `kind: journal_file` — Optuna's journal storage for several processes on one host; `journal_lock`
    (`symlink`, Optuna's default, or `open`) selects the lock for shared file systems.
- Shared studies from the CLI: `milia --hpo-init` creates the study once; `milia --train --hpo --hpo-worker INDEX`
  runs trials only; `milia --train --hpo --hpo-finalize` writes the results and trains the final model once.
  A worker needs shared storage (in-memory and SQLite are rejected; `rdb` needs a heartbeat) and a dataset
  processed beforehand (`milia --process`).
- `n_trials_total`: a study-wide budget of finished trials across all workers.
- Each worker derives its own sampler seed from `sampler.seed` and its index, so workers do not repeat
  configurations.
- `show_progress_bar` (default: shown in a single process, hidden in workers) and `gc_after_trial` (Optuna's
  garbage collection after every trial).
- The `hpo-postgres` extra (psycopg 3), installed in every image.
- Docker Compose profile `hpo` (`compose.yaml`; `compose.gpu.yaml` for one GPU per worker): PostgreSQL 18,
  dataset processing → study creation → two workers → finalize, optuna-dashboard on localhost, secrets as files.
  See the README section "Parallel HPO with Docker Compose".
- Worker resource checks: a worker logs its CPU threads, usable CPUs, visible GPUs and available memory (host
  and container limit); it warns when no CPU thread budget is set (`OMP_NUM_THREADS`; Compose sets
  `MILIA_WORKER_THREADS`, default 1) or more than one GPU is visible, and stops before loading a processed
  dataset larger than the memory available to it.

### Changed

- `sampler.constant_liar` defaults to `true`, Optuna's recommendation for parallel optimization.
- CI runs the shared-study tests against a real PostgreSQL server (five runs per change), and every CI job has
  a time limit.

### Fixed

- `python main.py` now exits with the status `main()` returns; it exited 0 when `main()` returned an error
  status (the `milia` command was not affected).
- Neural architecture search kept only some HPO settings when it added its search space; it now keeps all of
  them.
- The README DOI badge and `CITATION.cff` named an earlier manual Zenodo deposit (v1.1.0) as the concept DOI;
  they now use `10.5281/zenodo.21854751`, the concept that every GitHub release is published under. The v1.16.0
  version DOI is `10.5281/zenodo.23212466`.

## [1.16.0] - 2026-10-07

Acceleration and GPU image release: the `models.acceleration` configuration now drives every training path.
**Behaviour notes:** acceleration remains disabled by default, and disabled runs train exactly as before.
Validation and test now raise on a failed batch instead of skipping it — an epoch whose batches all failed
previously returned `val_loss = inf`, which HPO recorded as a completed trial (it is now a failed one).

### Added

- Config-driven acceleration for `train`, HPO trials, cross-validation folds and the final HPO model: with
  `models.acceleration.enabled: true`, mixed precision (`bf16`/`fp16`; a `GradScaler` only for fp16 on CUDA),
  `torch.compile`, gradient checkpointing and data-loader workers apply automatically. Validation and test stay
  in fp32 so HPO objectives remain comparable across trials.
- `computation.compile_dynamic` (default `true`, PyG's guidance for mini-batches of varying graph size);
  `compile_mode` accepts `max-autotune-no-cudagraphs`.
- `computation.dataloader` (`num_workers`, `pin_memory`, `persistent_workers`, `prefetch_factor`) applies to all
  training loaders when acceleration is enabled; `pin_memory` takes effect only for CUDA targets.
- CUDA 12.4 container images: `ghcr.io/shahram-boshra/milia:1.16.0-cu124` (also `:1.16-cu124`, `:cu124`), built
  and smoke-tested alongside the CPU image; see the README "GPU usage" section.
- `Trainer(acceleration=…)` and `create_training_pipeline(acceleration=…, loader_options=…)` for the Python API.

### Changed

- With acceleration enabled, settings the runtime cannot execute are rejected before training, with every
  problem listed: `fp8`, `deepspeed`, `horovod` without the package, `distributed.enabled` (the CLI and HPO
  paths run one process), invalid topology, and data-loader values torch rejects. Disabled sections load as
  before. `distributed.strategy` accepts `dp`.
- Checkpoints from compiled models are saved with standard parameter names, so they load into uncompiled models.
- Faster training loops: graph pooling receives the batch's graph count, and epoch losses are accumulated on the
  device (one host read per epoch; values are unchanged).
- Test image: includes the C/C++ toolchain, so the test suite exercises `torch.compile` as the runtime image runs it.

### Fixed

- The trainer no longer masks errors raised inside a model's forward pass: it tries another calling convention
  only when the arguments do not fit, and reports every attempt with the original error as the cause.
- `fp8` previously ran silently in fp32, and bf16 runs created an unnecessary `GradScaler`.

## [1.15.1] - 2026-09-30

HPO correctness patch. **Behaviour note:** HPO configuration values that were previously rewritten
silently or failed only mid-run now fail at configuration validation with a message listing the accepted
values (unknown pruner/sampler/direction/parameter types; sampler `motpe`; backend `ray_tune`).

### Security

- Storage URLs are redacted (`user:***@host`) in logs and in `StudyNotFoundError`; malformed URLs are never
  echoed (`milia_pipeline.exceptions.redact_url`).

### Fixed

- Pruned HPO trials are recorded as `PRUNED`, not `FAIL`: `Trainer.fit()` no longer wraps
  `optuna.TrialPruned` in `TrainingError`, so TPE learns from pruned trials.
- The HPO callback is registered once, and `Trainer` no longer mutates the caller's callbacks list.
- `resume_study(additional_trials=N)` runs the requested trials (new keyword-only objective inputs); it no
  longer silently creates a new study when the name does not exist, and rejects a stored study whose
  direction or recorded metric differs from the configuration.
- `--resume-study` continues the named study via `resume_study()` and requires persistent storage.
- CLI > YAML > default precedence for `--hpo-backend`, `--sampler`, `--pruner` (YAML values were ignored),
  and explicit zero values such as `--cv-folds 0` are honoured.
- `config_bridge` fails fast on invalid HPO enum values instead of falling back to defaults; its enums now
  accept the same values as the HPO configuration.
- Parameter importance `mdi` uses `MeanDecreaseImpurityImportanceEvaluator` (it silently computed fANOVA).
- Cross-validation pruning is fold-level: each fold's score is reported at `step=fold_idx` and pruning is
  decided between folds; a warning is logged when `n_warmup_steps >= cv_folds` disables pruning.

### Changed

- The HPO configuration is the single validator of `--hpo-backend`/`--sampler`/`--pruner` values; the CLI
  no longer hard-codes choices (they had drifted and rejected valid values such as `qmc`, `nsgaii`).
- Sampler `motpe` (absent in the pinned Optuna 4.9.0; use `tpe`) and backend `ray_tune` (not implemented)
  are rejected at validation, in both the HPO configuration and the config bridge.
- Test image: JRE and dev dependencies are cached in a `test-deps` stage; build verification is shared
  (`docker/verify_build.py`). The published `runtime` image is unchanged.

## [1.15.0] - 2026-09-24

### Added

- **Molecular Descriptors — Pace 11 follow-up: 3 Ghose-Crippen descriptors** (`ALogP`, `ALogp2`, `AMR`) added
  to the DEP-BOUND `cdk_substructure` plugin, computed with the canonical CDK engine (`ALOGPDescriptor`) via
  the same persistent-JVM path as the 307 Laggner substructure counts. `category: constitutional`,
  `block: ALOGP`. The plugin now provides **310** descriptors (307 + 3); with `[descriptors-cdk]` on Python
  3.11+ the total is **3,336** (default install unchanged at 3,026). Deterministic; validated against the
  CDK-generated frozen snapshot (self-consistent, engine == oracle). Ghose-Crippen ALogP/AMR are distinct from
  the RDKit `MolLogP`/`MolMR` already in the base (different atom-typed implementation).
- **Scope note:** the originally-planned edge-adjacency `EE_*` family (9) was dropped — it has no CDK
  descriptor class (it is PaDEL-specific), so it cannot use the persistent-JVM CDK engine, and it is of
  marginal value over the 177 existing `matrix_spectral` spectral descriptors.

### Fixed

- **Performance tests hardened against CI flakiness (root-cause fix).** `test_single_descriptor_speed` and
  `test_multiple_descriptors_speed` used a single absolute wall-clock measurement (`assert elapsed < 1.0/2.0`),
  a known flaky anti-pattern on shared CI (a load spike made a trivial 100×`MolWt` run take ~2.9 s). Rewritten
  to **warm up + measure best-of-5 (minimum), clearing the cache each run** so they time real compute. Per the
  Python `timeit` docs the minimum is the machine's lower bound — higher values come from other processes
  interfering, not the code — so min-of-N is immune to load spikes. Registered a `perf` marker for optional
  separate running. No production-code change; the tests remain in the gate but no longer flake.

## [1.14.1] - 2026-09-23

### Fixed

- **`[descriptors-cdk]` extra now installs `jpype1`.** The `cdk_substructure` plugin loads the CDK jar via
  `jpype` directly, but `CDK-pywrapper` does not depend on jpype (it uses `install-jdk`), so the v1.14.0 extra
  was missing `jpype1` — installing `milia-py[descriptors-cdk]` (or the CI `test-cdk` job) failed with
  `ModuleNotFoundError: No module named 'jpype'`, and the plugin was silently skipped even with the extra
  present. Added `jpype1>=1.5` (Python >= 3.11 marker, matching CDK-pywrapper) to the extra. No behavior change
  for the base install or the default descriptor count (3,026); the CDK plugin (3,333 with the extra on
  Python 3.11+ with a JRE) now activates and is gated by the `test-cdk` CI job as intended.

## [1.14.0] - 2026-09-20

### Added

- **Molecular Descriptors — Pace 11: 307 CDK Laggner substructure-count descriptors** as the first-party
  **DEP-BOUND, opt-in** `cdk_substructure` plugin (`SubFPC1..307`). Counts of the 307 Christian Laggner /
  InteLigand functional-group SMARTS, computed with the **canonical CDK engine**
  (`SubstructureFingerprinter.getCountFingerprint`) via a persistent in-process JVM (`jpype`), with the
  complete CDK jar sourced from the `CDK-pywrapper` wheel. `category: fragments`, `block: SubstructureCount`,
  `requires_3d: false`.
- **Plugin system: completed the `requires_extra` optional-dependency gate (core).** The `requires_extra`
  field existed since Pace 1 but was an inert stub; it is now wired end-to-end — a plugin that declares
  `requires_extra: <extra>` is skipped cleanly at discovery (not registered or validated) when that extra is
  not importable (probed via the plugin's own module import). This gives MILIA proper support for DEP-BOUND
  plugins: `cdk_substructure` declares `requires_extra: descriptors-cdk`, so the default install (and any env
  without the extra / Python < 3.11) keeps the count at **3,026** with the plugin cleanly absent, while an env
  with the extra sees it discovered and validated. Only plugins that declare `requires_extra` are affected;
  the other 11 plugins are untouched. Covered by a new core test (`test_requires_extra_gate`).
- **Opt-in / DEP-BOUND (first dependency-gated plugin).** Requires the new `[descriptors-cdk]` extra
  (`CDK-pywrapper` + `jpype1`), a JRE, and **Python ≥ 3.11** (CDK-pywrapper drops 3.10; marker-gated so
  MILIA core stays 3.10-compatible and the plugin auto-skips on 3.10). Without them the plugin is auto-skipped by the optional-dependency
  skip-not-fail mechanism, so the **base install and default descriptor count (3,026) are unaffected**;
  installing the extra activates it (**→ 3,333**).
- **Why an engine wrapper, not RDKit-native.** RDKit and CDK differ in aromaticity/SMARTS perception, so an
  RDKit reimplementation reproduces CDK on only ~98.86% of the 307 patterns (~11 fused-heteroaromatic/tautomer
  patterns diverge, unfixable by aromaticity-model choice). Using CDK itself makes the values canonical and
  bit-exact by construction. Full evaluation (padelpy vs jpype; scyjava vs CDK-pywrapper; the zero-core-edit
  and repo-size constraints; benchmarks) is recorded in the Blueprint §9 Pace-11 STRATEGY EVALUATION.
- **Design.** Zero core modification: the plugin owns the JVM lifecycle (lazy boot ~0.4 s, then ~7 ms/mol) and
  thread-safety (module lock; the descriptor calculator is sequential by default) entirely in-plugin;
  block-cache; `name == function_name` (0 bonus); None/failure → NaN. The CDK jar is never bundled in the repo
  (repo stays 3.8 MB) and never fetched from Maven at runtime (offline-safe).
- **Validation.** Frozen CDK snapshot (307 integer counts × panel) — self-consistent (engine == oracle),
  deterministic, cross-platform; test module (4007) covers the snapshot, determinism, contract, and NaN
  robustness, and `importorskip`s the CDK engine so CI without Java skips cleanly.

## [1.13.0] - 2026-09-19

### Added

- **Molecular Descriptors — Pace 10: 25 extended-Hückel conceptual-DFT reactivity descriptors** shipped as
  the first-party `eht_electronic` plugin (auto-discovered, zero core edits). Computed with RDKit's extended
  Hückel engine (`rdkit.Chem.rdEHTTools` = YAeHMOP) on the MILIA-core conformer
  (`AddHs → EmbedMolecule(randomSeed=42) → MMFFOptimizeMolecule`):
  - Frontier orbitals — `E_HOMO`, `E_LUMO`, `HOMO_LUMO_Gap`.
  - Conceptual DFT (Koopmans; Parr–Pearson/Gázquez) — `IonizationPotential`, `ElectronAffinity`,
    `Electronegativity`, `ChemicalPotential`, `ChemicalHardness`, `ChemicalSoftness`, `ElectrophilicityIndex`,
    `ElectrodonatingPower`, `ElectroacceptingPower`.
  - `EHT_TotalEnergy`, `EHT_FermiEnergy`; EHT partial-charge descriptors; condensed **Fukui** indices
    (f⁺/f⁻/f⁰ + dual descriptor) via finite differences on the N±1 species at fixed geometry.
  `category: electronic`, `block: EHT`, `requires_3d: true`, `dependencies: []`. Crosses **3,026** descriptors.
- **Level of theory (documented prominently).** These are **EHT-level (qualitative, semi-empirical),
  method- and geometry-dependent** reactivity descriptors — not DFT-grade; use as relative QSAR features only.
- **Validation.** RDKit-native and deterministic; frozen-conformer snapshot (MolBlock + full-precision
  coordinates + values, pinned to `rdkit==2025.3.6`) → bit-exact (300/300); plus a live re-derivation of the
  conceptual-DFT formulas from raw `rdEHTTools` primitives. Test module (401) covers the snapshot, formulas,
  determinism, robustness, contract, and analytical identities.
- **Scope decision (Blueprint §9 Pace-10 DECISION RECORD).** EHT was chosen over GFN2-xTB (`tblite`) and DFT
  after full due diligence: mordred has no quantum oracle; mainstream descriptor platforms compute no QM;
  GFN2-xTB is more accurate but is a heavy compiled dependency needing a tolerance (non-bit-exact) oracle and
  is 3–5× slower (an SCF per molecule) — architecturally misplaced in MILIA's inline, cached featurizer,
  where quantum-grade features belong in an offline/precomputed path. EHT is the canonical in-model choice
  (RDKit-native, deterministic, bit-exact, zero-dependency). Disablable via `plugins.yaml disabled_plugins`.

## [1.12.0] - 2026-09-19

### Added

- **Molecular Descriptors — Pace 9: 50 charged-partial-surface-area, gravitational & geometrical 3D
  descriptors** shipped as the first-party `cpsa_geometric_3d` plugin (auto-discovered, zero core edits).
  Computed on the MILIA-core conformer (`AddHs → EmbedMolecule(randomSeed=42) → MMFFOptimizeMolecule`):
  - **CPSA (42)** — Stanton & Jurs charged partial surface areas: `PNSA/PPSA/DPSA/FNSA/FPSA/WNSA/WPSA`
    (versions 1–5), `RNCG/RPCG`, `RNCS/RPCS`, `TASA/RASA/RPSA`. Surface area = Shrake–Rupley dot
    tessellation over a level-5 icosphere (vdW + 1.4 Å); charges = RDKit Gasteiger.
  - **GravitationalIndex (4)** — `GRAV/GRAVH/GRAVp/GRAVHp`.
  - **GeometricalIndex (4)** — `GeomDiameter/GeomRadius/GeomShapeIndex/GeomPetitjeanIndex`.
  `category: geometric`, `requires_3d: true`, `dependencies: []`.
- **Validation.** All 50 reproduce the `mordredcommunity` 2.0.7 oracle bit-exact (rel-err 0; 600/600 across
  a 12-molecule panel), verified under both rdkit 2025.3.6 (repo pin) and 2026.03.6. The frozen snapshot
  stores the exact conformer (MolBlock + full-precision coordinates) + mordred values, so the test
  reconstructs the geometry rather than re-embedding — version-robust. Test module
  `tests/test_descriptor_cpsa_geometric_3d_unit.py` (778) gates the snapshot, live mordred cross-check,
  determinism, missing-conformer/None → NaN, contract, de-dup guards, and analytical identities.
- **Design.** RDKit + NumPy + stdlib only; deterministic on the pinned conformer; `NaN` on any failure;
  compute-once-per-molecule block-cache; `name == function_name` (0 bonus discoveries). Crosses **3,000+**
  configurable descriptors (2,951 → 3,001).
- **Scope.** Pace 9 was **re-scoped** from the Blueprint's "~90, DEP-BOUND `[descriptors-3d]`": 3D ships in
  base like `addcore_3d` (RDKit-only), and after de-dup the real count is 50 — the mordred CPSA `TPSA`
  (name-clash with HAVE topological TPSA), `MomentOfInertia` (= HAVE `PMI1/2/3`) and `PBF` (= HAVE) are
  excluded.

## [1.11.0] - 2026-09-17

### Added

- **Molecular Descriptors — Pace 8: 45 Extended Topochemical Atom (ETA) descriptors** shipped as the
  first-party `eta` plugin (auto-discovered, zero core-file edits). Second-generation ETA indices of
  Roy & Ghosh: core count (`ETA_alpha`), shape (`ETA_shape_p/y/x`), valence-electron-mobile counts
  (`ETA_beta` sigma/nonsigma/delta), composite index (`ETA_eta` local/reference/functionality/branching),
  `ETA_dAlpha`, epsilon (`ETA_epsilon_1..5`), `ETA_dEpsilon`, `ETA_dBeta`, `ETA_psi`/`ETA_dPsi`, each in
  plain and averaged (`AETA_*`) forms. `category: topological`, `block: ExtendedTopochemicalAtom`.
- **Validation.** All 45 reproduce the `mordredcommunity` 2.0.7 oracle
  (`mordred.ExtendedTopochemicalAtom`) bit-exact (rel-err 0; 855/855 across a 19-molecule panel including
  aromatic heterocycles, charged, halogen, triple-bond and fused-ring cases). Test module
  `tests/test_descriptor_eta_unit.py` (985) gates the frozen snapshot + live cross-check, determinism,
  robustness, contract, and analytical guards (e.g. alkane `ETA_alpha` == 0.5·heavy-count).
- **Design.** RDKit + NumPy + stdlib only; 2D (`requires_3d: false`); deterministic; `NaN` on failure;
  disconnected or 0-atom molecules → `NaN` for all (oracle `require_connected`). Reference (all-carbon,
  single-bond) and saturated skeletons are built exactly as the oracle does. Compute-once-per-molecule
  block-cache; `name == function_name` (all valid identifiers, 0 bonus discoveries).
- **Scope.** Pace 8 was **re-scoped** from the Blueprint's original edge-adjacency + extended-rank Burden:
  mordred has neither (its `BCUT` is only `1h/1l`, already shipped in `matrix_spectral`), so those
  Dragon-specific families carry no mordred oracle and were **deferred to Pace 11** (PaDEL/CDK-residual).
  ETA is the largest clean, mordred-backed, zero-collision 2D family that remained.

## [1.10.0] - 2026-09-17

### Added

- **Molecular Descriptors — Pace 7: 466 atom-typing descriptors** shipped as two first-party
  `PLUGIN-NATIVE` descriptor plugins, auto-discovered with zero core-file edits:
  - **`estate_atomtype` (316)** — Kier-Hall electrotopological-state (E-State) atom-type descriptors:
    `N`/`S`/`MAX`/`MIN` (count, sum, max, min of E-State values) over 79 Kier-Hall atom types.
    Computed RDKit-natively (`rdkit.Chem.EState` `TypeAtoms` + `EStateIndices`, H-suppressed graph),
    `category: electronic`, `block: AtomTypeEState`.
  - **`cats2d` (150)** — CATS2D topological pharmacophore-pair descriptors (Chemically Advanced
    Template Search; Schneider et al. 1999): 15 canonical potential-pharmacophore-point pairs
    (D/A/P/N/L) × 10 topological-distance bins (0-9), raw counts. `category: fragments`,
    `block: CATS2D`.
- **Validation.** All 466 reproduce an independent oracle bit-exact: E-State vs `mordredcommunity`
  2.0.7 (3160/3160, rel-err 0; RDKit's 79-label vocabulary proven identical to the oracle), CATS2D vs
  the peer-reviewed PyBioMed reference implementation (Dong et al. 2018) at `scale=1` raw counts
  (2100/2100, 0 mismatches). Test modules `tests/test_descriptor_estate_atomtype_unit.py` (5082) and
  `tests/test_descriptor_cats2d_unit.py` (2715) gate frozen oracle snapshots, determinism, robustness,
  contract (registration counts, name==function_name, no HAVE/prior-pace collision), and assertive
  guards.
- **Design.** Both families 2D (`requires_3d: false`), pure (RDKit + stdlib), deterministic, `NaN` on
  failure; 0-atom (invalid) molecule → `NaN` for all. `name == function_name` (all valid identifiers,
  0 bonus discoveries). Compute-once-per-molecule block-cache (`functools.lru_cache(maxsize=1)`).
- **Scope.** `MoeType` (53) was **excluded** — all 53 names (`LabuteASA`, `PEOE_VSA*`, `SMR_VSA*`,
  `SlogP_VSA*`, `EState_VSA*`, `VSA_EState*`) are already in the HAVE RDKit baseline (name-uniqueness
  invariant). The Ghose-Crippen `ALOGP`/`ALOGP2`/`AMR` triplet was **deferred to Pace 11**
  (PaDEL/CDK residual): oracle identified and verified (PaDEL 2.21 via `padelpy`; distinct from HAVE
  `MolLogP`/`MolMR`), but faithful native reproduction requires porting CDK's incomplete 120-type
  atom-typer — disproportionate for 3 descriptors and squarely a CDK-residual task.

## [1.9.0] - 2026-09-17

### Added

- **Molecular Descriptors — Pace 6: 606 2D topological autocorrelation descriptors** shipped as the
  first-party `autocorrelation_2d` descriptor plugin (`plugins/descriptors/autocorrelation_2d/`),
  implemented `PLUGIN-NATIVE` from primary literature and auto-discovered with zero core-file edits.
  Families (all H-included graph, `explicit_hydrogens=True`):
  - **ATS** — Moreau-Broto autocorrelation w^T B_k w (Moreau & Broto 1980), 11 props × lags 0-8 (99)
  - **AATS** — Averaged Moreau-Broto ATS_k / Δ_k, 11 props × lags 0-8 (99)
  - **ATSC** — Centred Moreau-Broto, 12 props × lags 0-8 (108; Todeschini 2009)
  - **AATSC** — Averaged + centred Moreau-Broto, 12 props × lags 0-8 (108)
  - **MATS** — Moran coefficient N·AATSC_k/var(w_c), 12 props × lags 1-8 (96; Moran 1950)
  - **GATS** — Geary coefficient, 12 props × lags 1-8 (96; Geary 1954)
- **Validation.** All 606 reproduce the `mordredcommunity` oracle at `rtol ≤ 1e-4` (actual ≤ 6e-7).
  Test module `tests/test_descriptor_autocorrelation_2d_unit.py` gates a frozen oracle snapshot (with
  a live `mordredcommunity` cross-check when installed), determinism, robustness, contract (606
  registrations, family composition), and assertive guards (AATS0 denominator regression, MATS/GATS
  lag=0 engine guard, zero HAVE/addcore_3d name collision).
- **Design.** All 2D (`requires_3d: false`), pure (RDKit + stdlib + numpy), deterministic, `NaN` on
  failure. `name == function_name` (all valid Python identifiers, 0 bonus discoveries). Single
  `_autocorr(mol, kind, lag, short)` engine shared across all 6 families.
- **Scope.** Zero de-dup required: mordred 2D autocorrelations (named `ATS*/MATS*/GATS*`) are
  entirely distinct from `addcore_3d`'s `AUTOCORR3D_*` (3D, conformer-based) and RDKit's
  `AUTOCORR2D_*` (different weighting). **AATS0 normalization bug** (Δ_0 = n_atoms, not ½n)
  was caught during the build and is regression-guarded in the test suite.

## [1.8.0] - 2026-09-15

### Added

- **Molecular Descriptors — Pace 5: 177 eigenvalue/matrix-spectral descriptors** shipped as the
  first-party `matrix_spectral` descriptor plugin (`plugins/descriptors/matrix_spectral/`), implemented
  `PLUGIN-NATIVE` from primary literature and auto-discovered with zero core-file edits. Families:
  - **AdjacencyMatrix** — `SpAbs/SpMax/SpDiam/SpAD/SpMAD/LogEE/VE1-3/VR1-3` (12)
  - **DistanceMatrix** — same spectra (12)
  - **DetourMatrix** — + `SM1` (13; Trinajstić)
  - **BaryszMatrix** — spectra × 8 atomic-property weightings `Z/m/v/se/pe/are/p/i` (104; Barysz et al. 1983)
  - **BCUT** — Burden eigenvalues × 12 weightings × hi/lo (24; Pearlman & Smith 1999)
  - **MolecularId** — `MID/AMID` × {any, hetero, C, N, O, X} (12; Randić 1984)
- **Validation.** All 177 reproduce the `mordredcommunity` oracle to `rtol ≤ 1e-4` (in practice ≤ 6e-8).
  Test module `tests/test_descriptor_matrix_spectral_unit.py` gates a frozen oracle snapshot (with a live
  cross-check when installed), determinism, robustness (invalid / disconnected → `NaN`), contract (177
  unique registrations, per-family composition, BCUT name-sanitization), de-dup guards, and SM1-trace
  boundary identities.
- **Design.** All 2D (`requires_3d: false`), pure (RDKit + stdlib + numpy, no networkx), deterministic;
  `require_connected` → `NaN` on disconnected graphs, never raises. `name == function_name`; the 24 BCUT
  names are hyphen-sanitized to valid identifiers (canonical Mordred string in each description) → 0 bonus.
- **Scope.** mordred BCUT is kept (different Burden convention than the HAVE RDKit `BCUT2D`, not a
  duplicate); the scalar `DetourIndex` is not shipped here (it is in `walk_path_information`, Pace 4).

## [1.7.0] - 2026-09-13

### Added

- **Molecular Descriptors — Pace 4: 86 walk/path + information-content descriptors** shipped as the
  first-party `walk_path_information` descriptor plugin (`plugins/descriptors/walk_path_information/`),
  implemented `PLUGIN-NATIVE` from primary literature and auto-discovered with zero core-file edits.
  Families:
  - **WalkCount** — `MWC01-10`, `TMWC10`, `SRW02-10`, `TSRW10` (Rücker & Rücker 1993; Harary 1969)
  - **PathCount** — `MPC2-10`, `TMPC10`, `piPC1-10`, `TpiPC10` (Randić 1979)
  - **DetourIndex** — `DetourIndex` (Trinajstić, *Chemical Graph Theory*)
  - **InformationContent** — `IC/TIC/SIC/BIC/CIC/MIC/ZMIC` × orders 0-5 (Bonchev & Trinajstić 1977; Basak 1999)
  - **VertexAdjacencyInformation** — `VAdjMat` (Todeschini & Consonni, *Handbook*)
- **Validation.** All 86 reproduce the `mordredcommunity` oracle **bit-exact** (`rtol ≤ 1e-4`). Test module
  `tests/test_descriptor_walk_path_information_unit.py` gates a frozen oracle snapshot (with a live
  `mordredcommunity` cross-check when installed), determinism, robustness, and contract (86 unique
  registrations, per-family composition, boundary values).
- **Design.** All 2D (`requires_3d: false`), pure (RDKit + stdlib + numpy), deterministic, `NaN` on invalid
  input (never raises); `name == function_name` (all valid identifiers → 0 bonus discoveries). WalkCount /
  PathCount / DetourIndex / VAdjMat use the heavy-atom graph; InformationContent uses the H-included,
  kekulized graph (the oracle's default). The detour index (longest-simple-path, NP-hard) has a DFS
  step-budget that returns `NaN` for pathological fused-polycyclics rather than hanging.
- **Scope.** `MWC03 = 2·Zagreb2` is a known affine correlation (distinct value, not a duplicate) — both
  shipped. The 13 detour-matrix eigenvalue-spectra (`SpAbs_Dt`/`VE*_Dt`/`VR*_Dt`/`SM1_Dt`/`LogEE_Dt`) are
  deferred to the eigenvalue/matrix-spectra pace (Pace 5).

## [1.6.0] - 2026-09-12

### Added

- **Molecular Descriptors — Pace 3: 107 topological/connectivity indices** shipped as the first-party
  `topological_connectivity` descriptor plugin (`plugins/descriptors/topological_connectivity/`),
  implemented `PLUGIN-NATIVE` from primary literature and auto-discovered with zero core-file edits.
  Families:
  - **Wiener** — `WPath`, `WPol` (Wiener 1947)
  - **Zagreb** — `Zagreb1`, `Zagreb2`, `mZagreb1`, `mZagreb2` (Gutman & Trinajstić 1972)
  - **Atom-bond connectivity** — `ABC`, `ABCGG` (Estrada 1998; Graovac-Ghorbani 2016)
  - **Eccentric connectivity** — `ECIndex` (Sharma, Goswami & Madan 1997)
  - **Topological shape** — `Diameter`, `Radius`, `TopoShapeIndex`, `PetitjeanIndex` (Petitjean 1992)
  - **Schultz** — `MTI`, `SchultzIndex`, `ModSchultzIndex` (Schultz 1989)
  - **Gálvez topological charge** — `GGI1-10`, `JGI1-10`, `JGT10` (Gálvez et al. 1994)
  - **Molecular distance edge** — `MDEC`/`MDEO`/`MDEN` (Liu, Cai & Yao 1998)
  - **Kier-Hall Chi** — path/cluster/path-cluster/chain, simple + valence (Kier & Hall 1976/1986)
- **Validation.** The 104 Mordred-defined descriptors reproduce the `mordredcommunity` oracle **bit-exact**
  (`rtol ≤ 1e-4`); the 3 Schultz indices are gated against published reference values (benzene 132/54/54;
  propane 5/3) and the identity `MTI = Zagreb1 + 2·SchultzIndex`. Test module
  `tests/test_descriptor_topological_connectivity_unit.py` gates a frozen oracle snapshot (with a live
  `mordredcommunity` cross-check when installed), determinism, robustness, and contract (107 unique
  registrations).
- **Design.** All are 2D (`requires_3d: false`), pure (RDKit + stdlib + numpy), deterministic, and return
  `NaN` (never raise) on invalid input. Registered `name` equals `function_name` (valid identifiers, e.g.
  `Xp_0d`, `MDEC_11`; the canonical Mordred string is preserved in each descriptor's `description`) —
  honouring the single-registration invariant, so all 107 register exactly once with 0 bonus discoveries.
- **Scope.** The 5 valence-path low orders `Xp-0dv…Xp-4dv` are de-duplicated (not shipped — identical to
  the existing `HAVE` RDKit `Chi0v…Chi4v`). The ~166 eigenvalue/matrix-spectra descriptors
  (Barysz/adjacency/distance/detour spectra, BCUT) are deferred to a dedicated later pace.

## [1.5.0] - 2026-09-11

### Added

- **Molecular Descriptors — Pace 2: 20 constitutional-ext + property/physicochemical descriptors** shipped
  as the first-party `constitutional_property` descriptor plugin
  (`plugins/descriptors/constitutional_property/`), implemented `PLUGIN-NATIVE` from primary literature and
  auto-discovered with zero core-file edits. Descriptors:
  - **McGowan volume** — `VMcGowan` (Abraham & McGowan 1987)
  - **vdW volume (atom-and-bond)** — `Vabc` (Zhao, Abraham & Zissimos 2003)
  - **Polarizability** — `apol`, `bpol` (Miller 1990)
  - **CarbonTypes** — `C1SP1 C2SP1 C1SP2 C2SP2 C3SP2 C1SP3 C2SP3 C3SP3 C4SP3` + `HybRatio`
    (Todeschini & Consonni 2009; Yang et al. 2010)
  - **Framework / complexity** — `fMF` (Bemis & Murcko 1996), `fragCpx` (Nilakantan et al. 2006)
  - **Drug-likeness rule filters** — `Lipinski`, `GhoseFilter`, `VeberFilter`, `EganFilter`
    (Lipinski 2001; Ghose 1999; Veber 2002; Egan 2000)
- **Validation.** The 18 Mordred-defined descriptors reproduce the `mordredcommunity` oracle to
  `rtol ≤ 1e-4` (bit-identical on the validation panel); `VeberFilter`/`EganFilter` are gated against their
  published thresholds. Test module `tests/test_descriptor_constitutional_property_unit.py` gates a frozen
  oracle snapshot (with a live `mordredcommunity` cross-check when installed), determinism, robustness, and
  contract (20 unique registrations, `block`/`category`/`requires_3d` metadata).
- **Design.** All are 2D (`requires_3d: false`), pure (RDKit + stdlib only), deterministic, and return
  `NaN` (never raise) on invalid input or an out-of-parameter element; boolean rule flags honour the scalar
  contract by returning `1.0`/`0.0`.
- **Scope.** `FCSP3` is not shipped (numerically identical to the existing `HAVE` `FractionCSP3`,
  de-duplicated); MLFER/Abraham descriptors are deferred to the PaDEL/CDK-residual pace (no RDKit/mordred
  oracle).

## [1.4.0] - 2026-09-02

### Added

- **Molecular Descriptors — Pace 1: 1,019 ADD-CORE RDKit 3D descriptors** shipped as the first-party `addcore_3d` descriptor plugin (`plugins/descriptors/addcore_3d/`), extending the descriptor universe beyond the ~492-descriptor RDKit `HAVE` baseline. Blocks (RDKit-native, verified against the pinned runtime): WHIM (114), GETAWAY (273), RDF (210), 3D-MoRSE (224), Autocorr3D (80), USR (12), USRCAT (60), MQN (42), and heavy-atom oxidation-number aggregates (min/max/mean/sum). Vector blocks use a compute-once-per-molecule block-cache (`functools.lru_cache(maxsize=1)` keyed on the molecule), exposing each element as an individually-named scalar descriptor while issuing a single RDKit call per block. All descriptors are deterministic under the pinned ETKDG seed (42) and return `NaN` (never raise) on invalid input or unmet preconditions (e.g. USR's ≥3-atom requirement). One-per-family test module `tests/test_descriptor_addcore3d_unit.py` gates ground-truth-vs-RDKit-oracle equality, determinism, robustness, and contract (1,019 unique registrations, `block`/`category`/`requires_3d` metadata).
- Descriptor-plugin discovery is now config-driven for the descriptor kind-container: `configs/descriptors.yaml` gains a `molecular_descriptors.plugins` block (`enabled`, `plugin_paths`, `auto_discover`, `auto_validate`) pointing at `milia_pipeline/plugins/descriptors/` — adding a descriptor plugin requires no core-file edits.

### Changed

- `DescriptorMetadata` (`descriptors/descriptor_categories.py`) gains a non-breaking optional `block` field carrying the Dragon/Todeschini block-provenance label (e.g. `WHIM`, `GETAWAY`), so descriptors record fine-grained provenance without expanding the six-value `DescriptorCategory` enum per release. `DescriptorDeclaration` (`descriptors/descriptor_plugin_system.py`) gains matching optional `block` and `requires_extra` fields (the latter reserved for optional-dependency skip-not-fail wiring in later paces); both are threaded from `plugin.yaml` through registration into the registry metadata. All additions default to `None`/absent — existing plugins and metadata are unaffected.
- Pinned `rdkit==2025.3.5` → `rdkit==2025.3.6`. Release 2025.03.6 fixes GETAWAY nondeterminism ([rdkit#7264](https://github.com/rdkit/rdkit/issues/7264)); the previous pin was the last release exhibiting call-to-call GETAWAY variance, which would otherwise violate the descriptor determinism gate. Baseline descriptor values are bit-identical across the two patch releases (no regression).


## [1.3.0] - 2026-08-26

### Added

- **55 novel graph transforms across 9 first-party plugin families**, all configuration-driven and composable: graph products (Cartesian, Tensor, Strong, Lexicographic, Rooted, Corona), combinatorial & dual operators (line/Levi graphs, quotient, transitive closure/reduction, bipartite projection, graph dual), curvature-based rewiring (Forman–Ricci, effective-resistance, spectral-gap, resistance-curvature), topological lifts (hypergraph clique/star expansion, persistent-homology features), spectral & signal transforms, graph reduction/coarsening, structural padding for static batching, non-spatial augmentation, and latent-structural encodings (motif compression, structural-role, anonymous-walk). Brings the discoverable transform total to 130+.

### Changed

- Reorganised `milia_pipeline/plugins/` into per-kind containers: transformation plugins now live under `plugins/transformations/` (symmetric with `plugins/descriptors/`), and a `plugins/models/` container was added. Introduced `user_template/` scaffolds for the transformation and model kinds and `get_transform_plugins_directory()` / `get_model_plugins_directory()` helpers; model plugin discovery now resolves package-relative (CWD-independent) instead of relative to the working directory. The `pyg_augmentation` plugin moved into `plugins/transformations/`; the empty `plugins/myplugins/` scaffold was removed (users add plugins via each kind's `user_template/` or an external `plugins.plugin_paths` entry).
- Made the plugin compatibility smoke-test precondition-aware: a new `TransformPreconditionError` distinguishes transforms that require caller-supplied inputs (a second operand graph, a partition, or a graph property such as planarity/acyclicity/bipartiteness) from genuine defects. Such transforms are now reported as skipped (informational) rather than failed; constructor parameters are synthesised from declared constraints where possible, and paramless-constructor defects are still surfaced as failures.

### Fixed

- `RandomNodeSample` now defaults to `ratio=0.5` when neither `num` nor `ratio` is given, making it usable bare and consistent with the sibling augmentation transforms (which default `p=0.5`); with `num` set, `ratio` remains `None`.
- Logging setup tests: removed a stale `inspect` mock (the code no longer uses `inspect`) and corrected an obsolete file-handler-`OSError` expectation — `setup_logging` intentionally falls back to console-only logging on file errors rather than raising. Aligned the `Raises:` docstring accordingly.

## [1.2.2] - 2026-08-08

### Added

- Bundled sample inputs under `test_data/` (`molecules.csv`, `molecules_inchi.csv`, `molecules.sdf`, `molecules.xyz`) covering every `--predict` input format; re-tracked via `.gitignore` (text fixtures only — heavy binaries remain ignored, and the samples stay excluded from the PyPI sdist/wheel).

### Changed

- `--predict` walkthrough in `README.md`, `QUICKSTART.md`, and `docs/getting-started.md` now points at the bundled `test_data/molecules.csv`.
- Enabled the models master switch in `configs/models.yaml`.

### Fixed

- Corrected stale documentation: checkpoint filename `best_model.pt` → `best.pt`; test-suite counts `127` → 163 test files / 1,965 smoke; removed the inaccurate "pytest runs inside the container" claim (the runtime image has no test tooling).

## [1.2.1] - 2026-08-06

### Changed

- PyPI distribution name is now `milia-py` (installed via `pip install milia-py`).
  The bare name `milia` was unavailable on PyPI (blocked by its name-similarity
  check), so the distribution name is decoupled from the import name — a standard
  practice (cf. `scikit-learn`/`sklearn`, `Pillow`/`PIL`). The import package
  (`import milia_pipeline`), the `milia` CLI entry point, the GitHub repository
  (`MILIA`), and the Zenodo/Mendeley DOIs are unchanged.

### Added

- First automated PyPI release via GitHub Actions **Trusted Publishing** (OIDC,
  no API tokens), gated through a `pypi` deployment environment.
- `PyPI` project URL in `[project.urls]`.

## [1.2.0] - 2026-06-26

### Added

- QM40 dataset support: 162,954 neutral drug-like ZINC molecules (10-40 heavy
  atoms) at B3LYP/6-31G(2df,p), with optimized geometries, Mulliken charges,
  16 scalar quantum-mechanical properties, and per-bond local vibrational mode
  force constants. Reference: Madushanka, Moura Jr. & Kraka, *Scientific Data*
  11, 1376 (2024). Includes dataset implementation, handler, preprocessor (ZIP
  of three CSV files joined by Zinc_id), CSV parser, colocated YAML
  configuration, and `config_constants` registry entries. Uses the
  `coordinate_based` molecule-creation strategy (SMILES present, no InChI) and
  is neutral-only (`supports_charged_molecules()` is `False`).

## [1.1.0] - 2026-02-12

### Added

- Multi-format molecular conversion with RDKit integration (`molecules/`).
- Automated structural and chemical feature extraction and enrichment.
- PyTorch Geometric compatible dataset implementation (`miliaDataset`).
- Modular wavefunction data preprocessing for MOLDEN and FCHK formats.
- Extensible graph transformation system with experimental setup support.
- Three-tier plugin architecture for descriptors, transformations, and general extensions.
- Unified dataset handler pattern with DFT and DMC support (`create_handler`).
- Schema-validated YAML configuration system (`config/`).
- Comprehensive CLI with interactive mode and `milia` entry point.
- GNN model training with hyperparameter optimization support (`models/`).
- Post-training prediction and inference workflow with checkpoint support (`models/post_training/`).
- Transfer learning via `FineTuner` and `FreezeStrategy`.
- Multi-format input support via `DataConverterRegistry`.
- Molecular descriptor calculation with plugin system (`descriptors/`).
- Three-tier exception hierarchy with 50+ specialized exception classes.
- Registry integration for dataset type validation and CLI diagnostics.
- Full test suite with pytest configuration (`tests/`).
- MIT license.
- Production `pyproject.toml` with PEP 517/518/621/639 compliance.
- Comprehensive `README.md` with installation, quick start, and API reference.

[unreleased]: https://github.com/shahram-boshra/MILIA/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/shahram-boshra/MILIA/compare/v1.21.0...v2.0.0
[1.21.0]: https://github.com/shahram-boshra/MILIA/compare/v1.20.0...v1.21.0
[1.20.0]: https://github.com/shahram-boshra/MILIA/compare/v1.19.0...v1.20.0
[1.19.0]: https://github.com/shahram-boshra/MILIA/compare/v1.18.0...v1.19.0
[1.18.0]: https://github.com/shahram-boshra/MILIA/compare/v1.17.0...v1.18.0
[1.17.0]: https://github.com/shahram-boshra/MILIA/compare/v1.16.0...v1.17.0
[1.16.0]: https://github.com/shahram-boshra/MILIA/compare/v1.15.1...v1.16.0
[1.15.1]: https://github.com/shahram-boshra/MILIA/compare/v1.15.0...v1.15.1
[1.15.0]: https://github.com/shahram-boshra/MILIA/compare/v1.14.1...v1.15.0
[1.14.1]: https://github.com/shahram-boshra/MILIA/compare/v1.14.0...v1.14.1
[1.14.0]: https://github.com/shahram-boshra/MILIA/compare/v1.13.0...v1.14.0
[1.13.0]: https://github.com/shahram-boshra/MILIA/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/shahram-boshra/MILIA/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/shahram-boshra/MILIA/compare/v1.10.0...v1.11.0
[1.10.0]: https://github.com/shahram-boshra/MILIA/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/shahram-boshra/MILIA/compare/v1.8.0...v1.9.0
[1.8.0]: https://github.com/shahram-boshra/MILIA/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/shahram-boshra/MILIA/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/shahram-boshra/MILIA/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/shahram-boshra/MILIA/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/shahram-boshra/MILIA/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/shahram-boshra/MILIA/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/shahram-boshra/MILIA/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/shahram-boshra/MILIA/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/shahram-boshra/MILIA/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/shahram-boshra/MILIA/releases/tag/v1.1.0
