"""The configured split (``models.training.data_split``): its method, or the dataset's
recommended one, checked against the data before splitting."""

from __future__ import annotations

import random

import pytest
import torch
from torch_geometric.data import Data

from milia_pipeline.datasets.base import SPLIT_METHODS, DatasetSchema
from milia_pipeline.exceptions import DataError
from milia_pipeline.models.training.data_splitting import (
    DataSplitter,
    recommended_split,
    split_dataset,
    split_settings,
)

pytest.importorskip("rdkit")

# Benzene ring scaffolds, a naphthalene, an acyclic group (ethanol, propane) and a pyridine
SMILES = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1O", "c1ccc2ccccc2c1", "CCO", "CCC", "c1ccncc1"]


def _graph(**attributes) -> Data:
    return Data(x=torch.zeros(1, 1), y=torch.tensor([0.0]), **attributes)


def _molecules(smiles=SMILES, inchi=None):
    inchi = inchi or [""] * len(smiles)
    return [_graph(smiles=s, inchi=i) for s, i in zip(smiles, inchi, strict=True)]


def _indices(subset) -> list[int]:
    return list(subset.indices)


def test_settings_refuse_unknown_keys_methods_and_ratios():
    with pytest.raises(DataError, match="stratify_by: Extra inputs are not permitted"):
        split_settings({"stratify_by": "y"})
    with pytest.raises(DataError, match="'kennard_stone': one of"):
        split_settings({"method": "kennard_stone"})
    with pytest.raises(DataError, match="must be 1.0"):
        split_settings({"train_ratio": 0.9})
    with pytest.raises(DataError, match="allocation"):
        split_settings({"scaffold": {"allocation": "spread"}})
    with pytest.raises(DataError, match="identifiers"):
        split_settings({"scaffold": {"identifiers": ["selfies"]}})


def test_a_null_method_is_the_datasets_recommended_split(monkeypatch):
    graphs = _molecules(SMILES * 3)  # 21 graphs: 16/2/3
    result = split_dataset(graphs, {"method": None}, dataset_type="QM9")
    assert result.method == recommended_split("QM9") == "random"
    assert result.record()["method"] == "random"


def test_every_registered_dataset_recommends_a_known_method():
    from milia_pipeline.datasets.registry import get_default_registry

    for dataset_class in get_default_registry().list_all_classes():
        assert dataset_class.schema.recommended_split in SPLIT_METHODS


def test_a_schema_refuses_an_unknown_recommended_split():
    with pytest.raises(ValueError, match="recommended_split must be one of"):
        DatasetSchema(required_properties=("energy",), recommended_split="cluster")


def test_the_random_split_is_the_seeded_shuffle_without_touching_the_global_rng():
    random.seed(7)
    expected_next = random.random()
    random.seed(7)
    train, val, test = DataSplitter.random_split(list(range(20)), random_seed=3)
    assert random.random() == expected_next  # the global generator was not reseeded
    order = list(range(20))
    random.Random(3).shuffle(order)
    assert _indices(train) + _indices(val) + _indices(test) == order


def test_scaffold_groups_and_pools_acyclic_molecules_largest_first():
    result = split_dataset(
        _molecules(),
        {"method": "scaffold", "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2},
    )
    groups = [set(_indices(part)) for part in (result.train, result.val, result.test)]
    benzene, acyclic = {0, 1, 2}, {4, 5}
    # whole groups only: the benzene derivatives together, the acyclic molecules together
    assert any(benzene <= g for g in groups) and any(acyclic <= g for g in groups)
    assert benzene <= groups[0]  # the largest group fills train first
    assert sorted(set().union(*groups)) == list(range(len(SMILES)))


def test_scaffold_reads_inchi_when_there_is_no_smiles():
    from milia_pipeline.models.training.data_splitting import _scaffold_groups

    inchi = "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H"
    graphs = _molecules(["c1ccccc1C", ""], ["", inchi])
    # toluene's SMILES and benzene's InChI: one benzene group
    assert dict(_scaffold_groups(graphs, range(2), ("smiles", "inchi"), False)) == {
        "c1ccccc1": [0, 1]
    }


def test_a_part_left_empty_by_whole_scaffold_groups_is_refused_with_the_groups():
    # DFT on the host: 187 of 200 molecules acyclic, larger than the train part (160), so
    # largest-first sends them to test and the validation part stays empty
    graphs = _molecules(["CCO"] * 187 + ["c1ccccc1" + "C" * i for i in range(1, 14)])
    with pytest.raises(DataError) as refused:
        split_dataset(graphs, {"method": "scaffold"}, dataset_type="DFT")
    message = str(refused.value)
    assert "the val part is empty (train=13, val=0, test=187; requested 0.8/0.1/0.1)" in message
    assert "the parts take 160/20/20 molecules" in message
    assert "largest: the acyclic group, 187 of 200" in message
    assert message.endswith("the dataset's recommended split is 'random'")


def test_every_split_method_refuses_an_empty_requested_part():
    # 7 graphs at 0.8/0.1/0.1: 5 train, int(0.7) = 0 validation
    with pytest.raises(DataError, match=r"'random': the val part is empty \(train=5, val=0"):
        split_dataset(_molecules(), {"method": "random"}, dataset_type="QM9")
    timed = [_graph(time=torch.tensor(float(t))) for t in range(3)]
    with pytest.raises(DataError, match="'temporal': the val part is empty"):
        split_dataset(timed, {"method": "temporal"}, dataset_type="QM9")
    # a part requested at 0 may be empty
    result = split_dataset(
        _molecules(SMILES * 3),
        {"method": "random", "train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": 0.0},
        dataset_type="QM9",
    )
    assert (len(result.train), len(result.val), len(result.test)) == (16, 4, 1)


def test_settings_require_a_train_and_a_validation_part():
    for ratios in (
        {"train_ratio": 0.0, "val_ratio": 0.5, "test_ratio": 0.5},
        {"train_ratio": 0.9, "val_ratio": 0.0, "test_ratio": 0.1},
    ):
        with pytest.raises(DataError, match="greater than 0"):
            split_settings(ratios)
    assert split_settings({"train_ratio": 0.9, "val_ratio": 0.1, "test_ratio": 0.0})


def test_a_splitters_error_is_a_data_error():
    # one member of class 1: scikit-learn's stratified split raises ValueError
    graphs = [_graph() for _ in range(20)]
    for i, graph in enumerate(graphs):
        graph.y = torch.tensor([1 if i == 0 else 0])
    with pytest.raises(DataError, match="'stratified': .*least populated class"):
        split_dataset(graphs, {"method": "stratified"}, "graph_classification", "QM9")


def test_scaffold_refuses_unreadable_molecules_instead_of_inventing_scaffolds():
    graphs = _molecules(["c1ccccc1", "not-a-smiles"])
    with pytest.raises(DataError, match=r"1 of 2 molecules have no scaffold \(1: RDKit"):
        DataSplitter.scaffold_split(graphs)


# A DFT molecule (an N-Si-Si ring): its InChI holds no bond orders, and the orders RDKit rebuilds
# give N a valence of 5, so RDKit's full sanitization refuses it
UNUSUAL_VALENCE_INCHI = "InChI=1S/H3NSi2/c1-2-3-1/h2H,1H2"


def test_an_identifier_failing_only_the_valence_check_keeps_its_ring_scaffold(caplog):
    from rdkit import Chem

    from milia_pipeline.models.training.data_splitting import _scaffold_groups

    assert Chem.MolFromInchi(UNUSUAL_VALENCE_INCHI) is None
    graphs = _molecules(["c1ccccc1C", "", "CCO"], ["", UNUSUAL_VALENCE_INCHI, ""])
    with caplog.at_level("WARNING"):
        groups = _scaffold_groups(graphs, range(3), ("smiles", "inchi"), False)
    assert {scaffold: members for scaffold, members in groups.items()} == {
        "c1ccccc1": [0],
        "[NH2]1=[Si]=[SiH]1": [1],
        "": [2],
    }
    assert "1 of 3 molecules fail RDKit's valence check" in caplog.text
    assert "(indices: 1)" in caplog.text


def test_partial_sanitization_gives_the_strict_scaffold_of_a_valid_molecule():
    from rdkit import Chem
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    from milia_pipeline.models.training.data_splitting import (
        _murcko_scaffold,
        _partially_sanitized,
    )

    valid = [*SMILES, "O=C(N[C@H]1CCCc2ccccc21)c1n[nH]c2ccccc21", "N#Cc1ccccc1N1CC(C(=O)[O-])CC1=O"]
    for smiles in valid:
        for chirality in (False, True):
            inchi = Chem.MolToInchi(Chem.MolFromSmiles(smiles))
            partial = _partially_sanitized(Chem.MolFromInchi, inchi)
            strict = MurckoScaffoldSmiles(mol=Chem.MolFromInchi(inchi), includeChirality=chirality)
            assert _murcko_scaffold(partial, chirality, None) == strict


def test_the_split_of_a_dataset_with_an_unusual_valence_molecule_keeps_every_graph():
    graphs = _molecules([*SMILES * 3, ""], [""] * len(SMILES) * 3 + [UNUSUAL_VALENCE_INCHI])
    result = split_dataset(
        graphs, {"method": "scaffold", "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}
    )
    parts = [_indices(part) for part in (result.train, result.val, result.test)]
    assert sorted(sum(parts, [])) == list(range(len(graphs)))


def test_scaffold_needs_an_identifier_on_every_graph():
    graphs = _molecules(["c1ccccc1", ""])
    with pytest.raises(DataError, match="needs a smiles or inchi on every graph; 1 of 2"):
        split_dataset(graphs, {"method": "scaffold"})


def test_balanced_allocation_is_seeded():
    smiles = [f"c1ccccc1{'C' * k}" for k in range(1, 4)] + [
        "C1CCCCC1",
        "C1CCCC1",
        "C1CCC1",
        "c1ccncc1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CCNCC1",
    ]
    settings = {
        "method": "scaffold",
        "random_seed": 5,
        "scaffold": {"allocation": "balanced"},
    }
    first = split_dataset(_molecules(smiles), settings)
    again = split_dataset(_molecules(smiles), settings)
    assert _indices(first.test) == _indices(again.test)
    assert first.settings.scaffold.allocation == "balanced"


def test_temporal_needs_its_time_field():
    graphs = [_graph(time=torch.tensor(t)) for t in (3.0, 1.0, 2.0)] + [_graph()]
    with pytest.raises(DataError, match="temporal needs 'time' on every graph; 1 of 4"):
        split_dataset(graphs, {"method": "temporal"})
    timed = [_graph(time=torch.tensor(t)) for t in (3.0, 1.0, 2.0, 6.0, 5.0, 4.0)]
    result = split_dataset(
        timed, {"method": "temporal", "train_ratio": 0.34, "val_ratio": 0.33, "test_ratio": 0.33}
    )
    assert _indices(result.train) == [1, 2]  # earliest first


def test_stratified_split_reads_a_graph_label_of_one_value_as_its_class():
    """PyG's graph label y has shape [1]: its class is that value (argmax of one value was 0)."""
    graphs = [Data(x=torch.zeros(1, 1), y=torch.tensor([i % 2])) for i in range(40)]
    result = split_dataset(graphs, {"method": "stratified"}, "graph_classification")
    for part, size in ((result.train, 32), (result.val, 4), (result.test, 4)):
        labels = [int(graphs[i].y) for i in _indices(part)]
        assert (len(labels), labels.count(0)) == (size, size // 2)


def test_stratified_needs_a_classification_task_and_class_labels():
    graphs = [_graph() for _ in range(4)]
    with pytest.raises(DataError, match="classification task, not 'graph_regression'"):
        split_dataset(graphs, {"method": "stratified"}, "graph_regression")
    with pytest.raises(DataError, match="float targets become classes after the split"):
        split_dataset(graphs, {"method": "stratified"}, "graph_classification")


def _fold_indices(folds):
    return [(set(_indices(train)), set(_indices(val))) for train, val in folds]


def test_cross_validation_folds_never_touch_the_test_part():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    graphs = [_graph() for _ in range(40)]
    settings = {"method": "random", "random_seed": 3}
    test = set(_indices(split_dataset(graphs, settings).test))
    folds = _fold_indices(cross_validation_folds(graphs, settings, 4))
    assert len(folds) == 4
    for train, val in folds:
        assert not (train | val) & test and not train & val
    assert set().union(*(val for _, val in folds)) == set(range(40)) - test
    assert folds == _fold_indices(cross_validation_folds(graphs, settings, 4))  # seeded


def test_scaffold_folds_never_share_a_scaffold():
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    rings = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccoc1", "c1ccsc1", "C1CCNCC1"]
    smiles = [rings[i % 6] + "C" * (i // 6 + 1) for i in range(36)]
    graphs = _molecules(smiles)
    folds = cross_validation_folds(
        graphs, {"method": "scaffold", "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}, 3
    )
    for train, val in folds:
        scaffold = {i: MurckoScaffoldSmiles(smiles[i]) for i in _indices(train) + _indices(val)}
        assert not {scaffold[i] for i in _indices(train)} & {scaffold[i] for i in _indices(val)}


def test_scaffold_folds_need_as_many_scaffolds_as_folds():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    # five groups of ten at 0.6/0.2/0.2: three fill train, one validation, one test
    rings = ["c1ccccc1C", "c1ccncc1C", "C1CCCCC1C", "c1ccoc1C", "c1ccsc1C"]
    graphs = _molecules([ring for ring in rings for _ in range(10)])
    split = {"method": "scaffold", "train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}
    with pytest.raises(DataError, match="4 scaffolds for 5 folds"):
        cross_validation_folds(graphs, split, 5)


def test_temporal_folds_validate_on_later_graphs():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    graphs = [_graph(time=torch.tensor(float(40 - i))) for i in range(40)]
    for train, val in cross_validation_folds(graphs, {"method": "temporal"}, 3):
        latest = max(float(graphs[i].time) for i in _indices(train))
        assert all(float(graphs[i].time) > latest for i in _indices(val))


def test_stratified_folds_keep_the_class_proportions():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    graphs = [Data(x=torch.zeros(1, 1), y=torch.tensor([i % 2])) for i in range(40)]
    folds = cross_validation_folds(graphs, {"method": "stratified"}, 2, "graph_classification")
    for _, val in folds:
        labels = [int(graphs[i].y) for i in _indices(val)]
        assert abs(labels.count(0) - labels.count(1)) <= 1


def test_cross_validation_needs_two_folds():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    with pytest.raises(DataError, match="at least 2 folds"):
        cross_validation_folds([_graph()], {"method": "random"}, 1)


def test_a_splitters_error_in_the_folds_is_a_data_error():
    from milia_pipeline.models.training.data_splitting import cross_validation_folds

    # 10 timed graphs at 0.8/0.1/0.1: 9 development graphs; TimeSeriesSplit needs more than
    # n_folds samples, so 9 folds are refused by scikit-learn
    graphs = [_graph(time=torch.tensor(float(i))) for i in range(10)]
    split = {"method": "temporal", "train_ratio": 0.8, "val_ratio": 0.1, "test_ratio": 0.1}
    with pytest.raises(DataError, match=r"cross-validation \(temporal\): Cannot have number"):
        cross_validation_folds(graphs, split, 9)
