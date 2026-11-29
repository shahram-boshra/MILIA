"""Contract: every registered dataset's model trains, packages, is served and registered from its
package alone.

Rows come from ``datasets.registry.list_all()``, so a dataset added later is covered without edits.
Each dataset's molecules are built its own way (``StructureBuilder`` with its
``molecule_creation_record``, its real handler for the graph properties, its configured per-atom
inputs ``node_features_to_add`` appended to ``x`` as processing does), then:

- one epoch of standard training (``main._run_standard_training``);
- a package that verifies (``package_checkpoint`` predicts the recorded examples and compares);
- the served model (``PackagedPredictor``, the code ``milia serve`` runs), loaded in an empty
  working directory (a package carries what serving reads: no ``configs/`` is consulted),
  predicts the package's own examples, one finite row per instance with the recorded output
  names; a model it cannot serve (one trained on dataset values such as DFT's per-atom ``Vesp``)
  is refused at load, naming them;
- with MLflow installed, the published package registers, and the registered model, loaded in an
  empty working directory, predicts the package's examples as the served package does.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math

import numpy as np
import pytest
import torch
from test_contract_dataset_graph_properties import DATASETS, _selection
from test_molecule_identifiers import FEATURES, _graphs
from torch_geometric.data import InMemoryDataset

import main
from milia_pipeline.config.config_loader import load_config
from milia_pipeline.molecules.property_enrichment import add_node_features

pytestmark = pytest.mark.contract
LOG = logging.getLogger("serving-contract")


def _per_atom_inputs(dataset: str) -> list[str]:
    return list(_selection(dataset).get("node_features_to_add") or [])


def _molecules(dataset: str):
    graphs = _graphs(dataset)
    inputs = _per_atom_inputs(dataset)
    rng = np.random.default_rng(2)
    for i, graph in enumerate(graphs):  # as processing appends them (one column each)
        values = {name: rng.normal(size=graph.num_nodes) for name in inputs}
        if inputs:
            add_node_features(graph, values, i, LOG, inputs)

    class Molecules(InMemoryDataset):
        def __init__(self):
            super().__init__(None)
            self.data, self.slices = self.collate(graphs)
            self.dataset_type = dataset
            self.structural_features_config = FEATURES
            self.data_config = _selection(dataset)

    return Molecules()


@pytest.fixture(scope="module", params=DATASETS)
def trained(request, tmp_path_factory):
    """(dataset, working root, its per-atom inputs) after one epoch of standard training and a
    verified package."""
    from milia_pipeline.models.deployment.package import package_checkpoint

    dataset = request.param
    root = tmp_path_factory.mktemp(dataset)
    config = copy.deepcopy(load_config("configs"))
    config["dataset_type"] = dataset
    config["global_paths"]["working_root_dir"] = str(root)
    models = config["models"]
    models["selection"].update(mode="single", model_name="GCN")
    models["training"]["batch_size"] = 4
    models["hyperparameters"]["epochs"] = 1
    models["deployment"]["enabled"] = False
    torch.manual_seed(0)
    code = main._run_standard_training(argparse.Namespace(), LOG, _molecules(dataset), config)
    assert code == 0
    package_checkpoint(root / "checkpoints" / "best.pt", root / "package")  # raises if unverified
    return dataset, root, _per_atom_inputs(dataset)


def test_every_registered_dataset_trains_and_packages(trained):
    _, root, _ = trained
    assert (root / "package").is_dir()


def test_the_served_model_predicts_its_examples_or_is_refused_with_its_reason(
    trained, tmp_path, monkeypatch
):
    from milia_pipeline.exceptions import DeploymentError
    from milia_pipeline.models.deployment.serving import PackagedPredictor

    _, root, inputs = trained
    monkeypatch.chdir(tmp_path)  # no configs/ here
    if inputs:  # trained on dataset values a request does not carry: refused at load
        with pytest.raises(DeploymentError) as refused:
            PackagedPredictor.from_package(root / "package")
        assert all(f"x.{name}" in str(refused.value) for name in inputs)
        return
    served = PackagedPredictor.from_package(root / "package")
    assert served.unservable_reason() is None
    instances = served.structure_example if served.serves_structures else ["CCO", "O"]
    rows, _, _ = served.predict_response(instances)
    names = served.output_names
    assert len(rows) == len(instances)
    assert all(len(row) == len(names) and all(math.isfinite(v) for v in row) for row in rows)


def test_the_registered_model_predicts_what_the_package_predicts(trained, tmp_path, empty_cwd):
    """Published, registered and loaded by MLflow from an empty working directory, the model
    takes the package's examples (both kinds in one frame when it serves both) and predicts
    what the served package predicts; a dataset-only model is not registered, with its reason."""
    pytest.importorskip("mlflow")
    import mlflow

    from milia_pipeline.models.deployment.mlflow_pyfunc import input_example, output_columns
    from milia_pipeline.models.deployment.package import publish_package
    from milia_pipeline.models.deployment.registry import register_package
    from milia_pipeline.models.deployment.serving import PackagedPredictor
    from milia_pipeline.models.deployment.settings import RegistrySettings

    _, root, inputs = trained
    version = publish_package(root / "checkpoints" / "best.pt", tmp_path / "deployments")
    result = register_package(version, RegistrySettings(enabled=True), tmp_path)
    if inputs:  # it serves no request kind: skipped with the reason
        assert result.version is None and "neither SMILES nor structure" in result.skipped
        return
    mlflow.set_tracking_uri(result.tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{result.model_name}@{result.alias}")
    served = PackagedPredictor.from_package(version)
    frame = input_example(served.manifest)
    predicted = model.predict(frame)
    instances = list(frame["smiles"].dropna()) if "smiles" in frame else []
    instances += served.structure_example if served.serves_structures else []
    rows, _, _ = served.predict_response(instances)
    np.testing.assert_allclose(
        predicted[output_columns(served.manifest)].to_numpy(dtype=float),
        np.asarray(rows, dtype=float),
        atol=1e-6,
    )
