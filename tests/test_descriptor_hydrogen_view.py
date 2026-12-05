"""Each descriptor is computed on the molecule its definition is written for.

A QM dataset's molecule is complete: every atom, hydrogens included, at its optimized geometry.
A 3D descriptor is computed on it as it is; every other descriptor on a hydrogen-suppressed copy
(``Chem.RemoveHs``), so the molecule built from coordinates and the same molecule from a SMILES get
the same graph-based values (ethanol: one OH group, no rotatable bond). The molecule itself is never
changed, and a 3D value is cached per geometry, not per SMILES.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdMolDescriptors

from milia_pipeline.descriptors.descriptor_calculator import (
    HYDROGEN_VIEW,
    DescriptorCalculator,
    descriptor_provenance,
)
from milia_pipeline.descriptors.descriptor_registry import DescriptorRegistry

# Small QM-dataset-like molecules: alcohol, acid, aromatic, amine, ring, nitrile, amide
PANEL = ["CCO", "CC(=O)O", "c1ccncc1", "NCC(=O)O", "OC1CC1", "CC#N", "O=CNC"]


def _from_coordinates(smiles: str, seed: int = 7) -> Chem.Mol:
    """The complete molecule as a coordinate-based dataset builds it (bonds from the geometry).

    Heavy atoms keep the SMILES order (hydrogens follow), so values that RDKit rounds stay
    comparable with the SMILES molecule's.
    """
    embedded = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(embedded, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(embedded)
    mol = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(embedded))
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    return mol


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


@pytest.fixture(scope="module")
def registry():
    return DescriptorRegistry.get_instance()


@pytest.fixture(scope="module")
def graph_descriptors(registry):
    names = [
        name
        for name in registry.list_all_descriptors()
        if not getattr(registry.get_metadata(name), "requires_3d", False)
    ]
    assert len(names) > 100
    return names


@pytest.mark.parametrize("smiles", PANEL)
def test_graph_descriptors_of_the_complete_molecule_equal_the_smiles_values(
    smiles, graph_descriptors
):
    complete = DescriptorCalculator(enable_cache=False).calculate_batch(
        _from_coordinates(smiles), graph_descriptors, smiles
    )
    from_smiles = DescriptorCalculator(enable_cache=False).calculate_batch(
        Chem.MolFromSmiles(smiles), graph_descriptors, smiles
    )
    assert complete.successful.keys() == from_smiles.successful.keys()
    differ = [
        name
        for name, value in complete.successful.items()
        if not _same(value, from_smiles.successful[name])
    ]
    assert differ == []


PLUGINS_DIR = Path(__file__).resolve().parents[1] / "milia_pipeline" / "plugins" / "descriptors"
# Every built-in descriptor plugin that runs in-process (cdk_substructure needs a JVM)
PLUGINS = sorted(
    p.parent.name for p in PLUGINS_DIR.glob("*/plugin.yaml") if p.parent.name != "cdk_substructure"
)


class _PluginRegistry:
    """One plugin's declared descriptors (plugin.yaml), outside the shared registry singleton."""

    def __init__(self, plugin: str):
        module = importlib.import_module(f"milia_pipeline.plugins.descriptors.{plugin}.descriptors")
        declared = yaml.safe_load((PLUGINS_DIR / plugin / "plugin.yaml").read_text())
        self._functions = {
            d["name"]: getattr(module, d["function_name"]) for d in declared["descriptors"]
        }
        self._metadata = {
            d["name"]: SimpleNamespace(requires_3d=bool(d.get("requires_3d", False)))
            for d in declared["descriptors"]
        }

    def names(self, *, requires_3d: bool) -> list[str]:
        return [n for n, m in self._metadata.items() if m.requires_3d is requires_3d]

    def has_descriptor(self, name: str) -> bool:
        return name in self._functions

    def get_descriptor(self, name: str):
        return self._functions[name]

    def get_metadata(self, name: str):
        return self._metadata.get(name)


@pytest.mark.parametrize("plugin", PLUGINS)
def test_plugin_descriptors_follow_the_hydrogen_view(plugin):
    registry = _PluginRegistry(plugin)
    graph, geometric = registry.names(requires_3d=False), registry.names(requires_3d=True)
    for smiles in PANEL:
        mol = _from_coordinates(smiles)
        complete = DescriptorCalculator(registry, enable_cache=False).calculate_batch(
            mol, graph + geometric, smiles
        )
        from_smiles = DescriptorCalculator(registry, enable_cache=False).calculate_batch(
            Chem.MolFromSmiles(smiles), graph, smiles
        )
        assert {n: v for n, v in complete.successful.items() if n in graph}.keys() == (
            from_smiles.successful.keys()
        )
        assert [
            n for n, v in from_smiles.successful.items() if not _same(complete.successful[n], v)
        ] == [], smiles
        for name in geometric:  # every atom at its own coordinates
            if name in complete.successful:
                assert _same(complete.successful[name], float(registry.get_descriptor(name)(mol)))


def test_ethanol_counts_as_the_definitions_state():
    values = (
        DescriptorCalculator(enable_cache=False)
        .calculate_batch(
            _from_coordinates("CCO"),
            ["NumRotatableBonds", "NumHAcceptors", "fr_Al_OH_noTert", "NumHeavyAtoms"],
        )
        .successful
    )
    assert values == {
        "NumRotatableBonds": 0,
        "NumHAcceptors": 1,
        "fr_Al_OH_noTert": 1,
        "NumHeavyAtoms": 3,
    }


def test_3d_descriptors_use_every_atom_at_its_own_coordinates():
    mol = _from_coordinates("CCO")
    values = (
        DescriptorCalculator(enable_cache=False)
        .calculate_batch(mol, ["PMI1", "RadiusOfGyration"])
        .successful
    )
    assert values["PMI1"] == pytest.approx(rdMolDescriptors.CalcPMI1(mol), rel=1e-12)
    assert values["RadiusOfGyration"] == pytest.approx(
        rdMolDescriptors.CalcRadiusOfGyration(mol), rel=1e-12
    )
    heavy = Chem.RemoveHs(mol)
    assert values["PMI1"] != pytest.approx(rdMolDescriptors.CalcPMI1(heavy), rel=1e-3)


def test_the_molecule_is_not_changed(graph_descriptors):
    mol = _from_coordinates("NCC(=O)O")
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    positions = mol.GetConformer().GetPositions().copy()
    DescriptorCalculator().calculate_batch(mol, [*graph_descriptors, "PMI1"])
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == atoms
    assert (mol.GetConformer().GetPositions() == positions).all()


def test_a_3d_value_is_cached_per_geometry():
    first, second = _from_coordinates("CCCC", seed=1), _from_coordinates("CCCC", seed=99)
    assert Chem.MolToSmiles(first) == Chem.MolToSmiles(second)
    calculator = DescriptorCalculator(enable_cache=True)
    names = ["PMI1", "NPR1", "NumRotatableBonds"]
    calculator.calculate_batch(first, names)
    cached = calculator.calculate_batch(second, names).successful
    fresh = DescriptorCalculator(enable_cache=False).calculate_batch(second, names).successful
    assert cached == fresh
    assert cached["PMI1"] != pytest.approx(
        DescriptorCalculator(enable_cache=False)
        .calculate_batch(first, ["PMI1"])
        .successful["PMI1"],
        rel=1e-3,
    )
    assert calculator.get_statistics()["cache_hits"] == 1  # the graph descriptor is shared


def test_without_a_hydrogen_suppressed_copy_a_graph_descriptor_fails():
    mol = _from_coordinates("CCO")
    with patch(
        "milia_pipeline.descriptors.descriptor_calculator.Chem.RemoveHs",
        side_effect=RuntimeError("cannot remove"),
    ):
        result = DescriptorCalculator(enable_cache=False).calculate_batch(
            mol, ["NumRotatableBonds", "PMI1"]
        )
    assert list(result.successful) == ["PMI1"]
    assert result.failed["NumRotatableBonds"] == (
        "hydrogen-suppressed copy failed: RuntimeError: cannot remove"
    )


def test_the_provenance_records_the_hydrogen_view_and_rdkit():
    import rdkit

    assert descriptor_provenance() == {
        "format": 1,
        "hydrogen_view": HYDROGEN_VIEW,
        "rdkit": rdkit.__version__,
    }
