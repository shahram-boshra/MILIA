# Model Plugin — User Template

Scaffold for adding your own **model** plugin, symmetric with
`../../descriptors/user_template/`.

## Steps

1. Copy this `user_template/` directory to a new one named for your plugin, e.g.
   `milia_pipeline/plugins/models/my_model/`, or a new directory inside one you list in
   `models.plugins.plugin_paths` (absolute, `~/...`, or relative to `configs/`; it need not
   live inside the package tree).
2. Rename the template files:
   - `plugin.yaml.template` → `plugin.yaml`
   - `model.py.template` → `model.py`
3. Fill in `plugin.yaml` (manifest schema version 2: metadata, `requirements` and the
   `models:` declarations). Each declaration's `class` is `"<module>:<Class>"`, e.g.
   `"model:MyModel"` for the class `MyModel` in `model.py`. Unknown keys are rejected, and
   each error names its field. `category` must be a category of MILIA's model registry;
   omit `supported_tasks` to infer them from the class. A manifest without
   `schema_version` is the deprecated legacy format (`class_name` + `module_path`,
   `milia_version`, …): it still loads, with a deprecation warning per legacy key, until
   MILIA 3.0.0.
4. Implement your model class in `model.py` (a `torch.nn.Module`) following the conventions
   below. Import MILIA and third-party packages with absolute imports; import other
   modules of your plugin with relative imports (`from .helpers import build_mlp`). The
   loader imports the plugin directory as its own package and does not add it to
   `sys.path`, so `import helpers` would not find a sibling module.
   `plugin_name` must be a valid Python identifier (e.g. `my_models`).
5. The loader discovers the plugin by scanning for `plugin.yaml` (one level) under each
   configured model plugin path, when the first `ModelFactory` is created.

`../example_models/` is a complete, working plugin to compare against.

## Model conventions

- Constructor parameters `in_channels`, `hidden_channels` and `out_channels`; set
  `self.in_channels` and `self.out_channels`.
- `forward(x, edge_index, batch=None)` (`edge_attr` may follow `edge_index`), or
  `forward(z, pos, batch=None)` for 3D models, returning one row per node
  (`[num_nodes, out_channels]`). For graph-level tasks the factory pools the rows per graph.
- MILIA calls every model by keyword, once, with the inputs of its call plan
  (`milia_pipeline.models.call_plan`), resolved when the model is built: `z` and `pos` for a
  model whose capabilities declare `requires_positions`, else `x`, `edge_index` when it reads
  the edges (`uses_graph_structure`), `edge_attr` when it takes edge features as built
  (`accepts_edge_attr`; undeclared, read from the forward: a `supports_edge_attr` class
  attribute, else an `edge_attr` parameter), and `batch` when the forward names it. Data
  without an input the plan names is refused before the call. A model that composes others
  declares its own plan with a `milia_call_plan(self)` method returning a `CallPlan`; a model
  whose primary output comes from another method (as PyG's autoencoders' `encode`) registers
  an `EntryPoint` (`call_plan.register_entry_point`). The plan is recorded in checkpoints and
  must match the rebuilt model's when one is loaded.
- A model that returns something else declares it with a `milia_capabilities(cls,
  hyperparameters)` classmethod returning `milia_pipeline.models.capabilities.ModelCapabilities`:
  for example one row per graph (`OutputSpec("property", "graph", "property")`, graph tasks
  only) or a per-atom vector (`OutputSpec("forces", "node", "vector", width=3)`, node
  regression only). The tasks the registry lists for the model follow from it when the
  manifest omits `supported_tasks`. `check_model_capabilities(MyModel, hyperparameters,
  graphs)` builds the model and checks the declaration against its real outputs.
- A model that cannot serve some tasks its output would allow declares them with a reason
  (`ModelCapabilities(..., refusals={"graph_regression": "why"})`, or `{"*": "why"}` for every
  task): the registry no longer offers them and the factory refuses them naming the reason,
  before any data is processed when the task is configured. The tasks offered are the
  manifest's `supported_tasks` when given, else those inferred from the output, minus the
  refusals; a manifest that lists a task the class refuses is refused when the plugin loads.
- A model whose output width is not its `out_channels` (one value per molecule whatever the
  number of targets, as SchNet) declares it (`OutputSpec(..., width=1)`): the factory builds the
  projection to the task's width before training from it. Undeclared, the width is
  `out_channels`, else measured on the sample graph; a graph-level model with none of these is
  refused.
- Declare where the model's learned representation is with a `milia_representation(cls,
  hyperparameters)` classmethod returning `milia_pipeline.models.capabilities.RepresentationSpec`:
  the submodule's dotted path, whether its `"input"` or `"output"` is taken, and its level
  (`"node"` or `"graph"`), e.g. `RepresentationSpec("lin_out", "input", "node")` for the last
  hidden layer. MILIA measures there how far a molecule is from the training molecules (the
  applicability domain). The submodule must be called (as `module(...)`) exactly once per
  forward; `check_model_capabilities` verifies it. A model that declares none has no
  applicability domain, and an ensemble containing it has none either.
- A model whose last layer cannot be trained on as the task's output (it returns
  log-probabilities, a sum of softmax readouts, or passes its output through `out_channels`
  activations) says so in `ModelCapabilities(head=...)` with one of
  `milia_pipeline.models.capabilities.HEAD_REASONS`. The factory then builds it with
  `out_channels = hidden_channels` and adds a trainable linear prediction head to
  `out_channels`; `check_model_capabilities` proves the reason on the model built without it.
  Such a model needs `hidden_channels` and `out_channels` constructor parameters.

A model that does not follow them is still registered, with a warning:

- `forward() does not follow (x, edge_index[, edge_attr][, batch]) or (z, pos[, batch]);
  registered; not composable in ensembles`: it can be built on its own, not in ensembles.
- `constructor lacks in_channels and out_channels/hidden_channels; registered; not chainable
  in sequential or hierarchical ensembles`: it can join parallel ensembles only, because
  sequential and hierarchical ensembles set each member's `in_channels` from the previous
  member's output size.

## Notes

- The built-in container (`milia_pipeline/plugins/models`) is found package-relative via
  `milia_pipeline.plugins.get_model_plugins_directory()` (independent of the working
  directory) and scanned while `models.plugins.include_builtin` is `true`.
- Keep the plugin self-contained; declare third-party needs under `dependencies` as PEP 508
  requirements on distribution names (e.g. `"torch>=2.4"`, `"scikit-learn"`, not the import name
  `sklearn`). They are checked against the installed packages; nothing is imported.
- A plugin is registered only if it is compatible and valid. When the installed MILIA, Python
  or PyG version does not satisfy `requirements`, or the MILIA extra named by `requires_extra`
  is not installed, the plugin is skipped and the log gives the reason. A plugin whose
  validation reports errors (for example a missing dependency) is not registered at any
  `validation_level`; `strict` also rejects warnings (for example a missing version).
