"""milia_pipeline._yaml_io: the one YAML boundary refuses a repeated mapping key.

YAML 1.2.2 section 3.2.1.1: the keys of a mapping are unique. The boundary is checked on its own,
against PyYAML's SafeLoader on every shipped YAML file, and through each public entry that reads
YAML (configuration, builder configurations, plugin manifests, research and ensemble files).
"""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from milia_pipeline._yaml_io import (
    DuplicateKeyError,
    UniqueKeySafeLoader,
    load,
    load_file,
    load_json,
)

REPO = Path(__file__).resolve().parents[1]
REPEATED = "data:\n  root: /a\n  limit: 200\n  root: /b\n"


# Directories that hold no shipped YAML: version control, environments, build output and caches
# (the test image's /app holds its .venv and no .git).
_NOT_SHIPPED = {
    ".git",
    ".venv",
    "venv",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}


def _tracked_yaml() -> list[Path]:
    """The repository's YAML files: the tracked ones in a git work tree, else every one on disk.

    The test image has no git executable and no .git (.dockerignore), so the files come from the tree
    copied into it, with the directories that ship no YAML left out.
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "*.yaml", "*.yml"], cwd=REPO, capture_output=True, text=True
        )
    except FileNotFoundError:  # no git executable
        listed = None
    if listed is not None and listed.returncode == 0:
        return [REPO / name for name in listed.stdout.split()]
    return sorted(
        path
        for pattern in ("*.yaml", "*.yml")
        for path in REPO.rglob(pattern)
        if not _NOT_SHIPPED.intersection(path.relative_to(REPO).parts[:-1])
    )


class TestRepeatedKeys:
    @pytest.mark.parametrize(
        "document, key",
        [
            ("a: 1\na: 2\n", "'a'"),
            ("m:\n  k: 1\n  k: 2\n", "'k'"),
            ("{a: 1, a: 2}\n", "'a'"),
            ("- {k: 1}\n- k: 1\n  k: 2\n", "'k'"),
            ("1: a\n0x1: b\n", "1"),
            ("true: a\nyes: b\n", "True"),
            ("s: !!set {a, a}\n", "'a'"),
            ("base: &b {x: 1}\nd:\n  <<: *b\n  y: 1\n  y: 2\n", "'y'"),
        ],
        ids=[
            "root",
            "nested",
            "flow",
            "sequence_item",
            "int_forms",
            "bool_forms",
            "set",
            "beside_merge",
        ],
    )
    def test_refused(self, document, key):
        with pytest.raises(DuplicateKeyError, match=f"found duplicate key {key}"):
            load(document)

    def test_both_occurrences_located(self):
        with pytest.raises(DuplicateKeyError) as caught:
            load(REPEATED)
        message = str(caught.value)
        assert "first defined at line 2, column 3" in message
        assert caught.value.problem_mark.line + 1 == 4
        assert caught.value.problem_mark.column + 1 == 3

    def test_file_named(self, tmp_path):
        path = tmp_path / "models.yaml"
        path.write_text(REPEATED, encoding="utf-8")
        with pytest.raises(DuplicateKeyError, match="models.yaml"):
            load_file(path)

    def test_is_a_yaml_error(self):
        assert issubclass(DuplicateKeyError, yaml.YAMLError)

    def test_unhashable_key_keeps_pyyaml_error(self):
        with pytest.raises(yaml.constructor.ConstructorError, match="unhashable") as caught:
            load("? [1, 2]\n: x\n")
        assert not isinstance(caught.value, DuplicateKeyError)


class TestMergeKeys:
    """Merge keys insert pairs the mapping's own keys override (yaml.org/type/merge.html)."""

    @pytest.mark.parametrize(
        "document",
        [
            "base: &b {x: 1, y: 2}\nd:\n  <<: *b\n  x: 9\n",
            "a: &a {x: 1}\nb: &b {x: 2}\nc: {<<: [*a, *b]}\n",
            "a: &a {x: 1}\nb: &b {x: 2}\nd: {<<: *a, <<: *b}\n",
            "a: &a {y: 1}\np:\n  k: &b {<<: *a, y: 2}\n  <<: *b\n",
            "a: &a {x: 1}\nb: {<<: *a}\nc: {<<: *a, x: 3}\n",
        ],
        ids=["override", "merge_list", "two_merge_keys", "nested_merge", "alias_merged_twice"],
    )
    def test_same_as_safe_loader(self, document):
        assert load(document) == yaml.load(document, Loader=yaml.SafeLoader)


class TestShippedFiles:
    @pytest.mark.parametrize("path", _tracked_yaml(), ids=lambda p: p.relative_to(REPO).as_posix())
    def test_same_as_safe_loader(self, path):
        with open(path, "rb") as stream:
            expected = list(yaml.load_all(stream, Loader=yaml.SafeLoader))
        with open(path, "rb") as stream:
            assert list(yaml.load_all(stream, Loader=UniqueKeySafeLoader)) == expected


class TestEncoding:
    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16-le", "utf-16-be"])
    def test_byte_order_mark(self, tmp_path, encoding):
        path = tmp_path / "c.yaml"
        bom = {"utf-16-le": "\ufeff", "utf-16-be": "\ufeff"}.get(encoding, "")
        path.write_text(bom + "name: молекула\n", encoding=encoding)
        assert load_file(path) == {"name": "молекула"}


class TestJson:
    def test_repeated_name_refused(self):
        with pytest.raises(DuplicateKeyError, match="found duplicate key 'a' in a JSON object"):
            load_json('{"a": 1, "a": 2}')

    def test_nested_repeated_name_refused(self):
        with pytest.raises(DuplicateKeyError, match="'b'"):
            load_json('{"a": [{"b": 1, "b": 2}]}')

    def test_valid(self):
        assert load_json('{"a": {"b": 1}, "c": [1, {"b": 2}]}') == {
            "a": {"b": 1},
            "c": [1, {"b": 2}],
        }


class TestEntries:
    """Each public entry that reads YAML refuses a repeated key."""

    @pytest.fixture
    def split_dir(self, tmp_path):
        configs = tmp_path / "configs"
        configs.mkdir()
        (configs / "main.yaml").write_text(REPEATED, encoding="utf-8")
        return configs

    def test_load_config_split_dir(self, split_dir):
        from milia_pipeline.config.config_loader import clear_config_cache, load_config
        from milia_pipeline.exceptions import ConfigurationError

        clear_config_cache()
        try:
            with pytest.raises(ConfigurationError, match="found duplicate key 'root'") as caught:
                load_config(str(split_dir), force_reload=True)
        finally:
            clear_config_cache()
        assert isinstance(caught.value.__cause__, DuplicateKeyError)
        assert "main.yaml" in str(caught.value)

    def test_load_config_single_file(self, split_dir):
        from milia_pipeline.config.config_loader import clear_config_cache, load_config
        from milia_pipeline.exceptions import ConfigurationError

        clear_config_cache()
        try:
            with pytest.raises(ConfigurationError, match="found duplicate key 'root'"):
                load_config(str(split_dir / "main.yaml"), force_reload=True)
        finally:
            clear_config_cache()

    def test_validate_config_file(self, split_dir):
        from milia_pipeline.config.config_loader import validate_config_file

        result = validate_config_file(str(split_dir))
        assert result["valid"] is False
        assert any("found duplicate key 'root'" in error for error in result["errors"])

    def test_migrate_legacy_config(self, split_dir, tmp_path):
        from milia_pipeline.config.config_loader import migrate_legacy_config
        from milia_pipeline.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="found duplicate key 'root'"):
            migrate_legacy_config(
                str(split_dir / "main.yaml"), output_path=str(tmp_path / "out.yaml"), backup=False
            )

    def test_config_schemas_file_and_string(self, split_dir):
        from milia_pipeline.config.config_schemas import (
            load_and_validate_yaml_config,
            validate_yaml_config_string,
        )
        from milia_pipeline.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="found duplicate key 'root'"):
            load_and_validate_yaml_config(split_dir / "main.yaml")
        with pytest.raises(ConfigurationError, match="found duplicate key 'root'"):
            validate_yaml_config_string(REPEATED)

    @pytest.mark.parametrize(
        "name, text",
        [
            ("arch.yaml", "type: custom\nlayers: []\nlayers: [1]\n"),
            ("arch.json", '{"type": "custom", "layers": [], "layers": [1]}'),
            ("arch.cfg", '{"type": "custom", "layers": [], "layers": [1]}'),
        ],
        ids=["yaml_file", "json_file", "other_suffix"],
    )
    def test_builder_config_file(self, tmp_path, name, text):
        from milia_pipeline.exceptions import ConfigurationError
        from milia_pipeline.models.builders.config_parser import load_config

        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigurationError, match="found duplicate key 'layers'"):
            load_config(path)

    @pytest.mark.parametrize(
        "text",
        [
            "type: custom\nlayers: []\nlayers: [1]\n",
            '{"type": "custom",\n "layers": [], "layers": [1]}',
        ],
        ids=["yaml", "json"],
    )
    def test_builder_config_string(self, text):
        from milia_pipeline.exceptions import ConfigurationError
        from milia_pipeline.models.builders.config_parser import ArchitectureConfigParser

        with pytest.raises(ConfigurationError, match="found duplicate key 'layers'"):
            ArchitectureConfigParser()._load_config(text)

    def test_model_plugin_manifest(self, tmp_path):
        from milia_pipeline.exceptions import PluginModelError
        from milia_pipeline.models.model_plugin_system import ModelPluginLoader

        manifest = tmp_path / "plugin.yaml"
        manifest.write_text("plugin_name: p\nversion: 1.0.0\nversion: 2.0.0\n", encoding="utf-8")
        with pytest.raises(PluginModelError, match="found duplicate key 'version'"):
            ModelPluginLoader()._load_plugin_metadata(manifest)

    def test_descriptor_plugin_manifest(self, tmp_path, caplog):
        from milia_pipeline.descriptors.descriptor_plugin_system import DescriptorPluginLoader

        manifest = tmp_path / "plugin.yaml"
        manifest.write_text("plugin_name: p\nversion: 1.0.0\nversion: 2.0.0\n", encoding="utf-8")
        assert DescriptorPluginLoader()._load_plugin_metadata_from_yaml(manifest) is None
        assert "found duplicate key 'version'" in caplog.text

    def test_transformation_plugin_manifest(self, tmp_path, caplog):
        from milia_pipeline.transformations.plugin_system import PluginRegistry

        manifest = tmp_path / "plugin.yaml"
        manifest.write_text("plugin_name: p\nversion: 1.0.0\nversion: 2.0.0\n", encoding="utf-8")
        assert PluginRegistry._load_plugin_metadata_from_yaml(manifest) is None
        assert "found duplicate key 'version'" in caplog.text

    def test_research_experiment_file(self, tmp_path):
        from milia_pipeline.transformations.research_api import ExperimentConfiguration

        path = tmp_path / "experiment.yaml"
        path.write_text("name: e\nnum_runs: 1\nnum_runs: 3\n", encoding="utf-8")
        with pytest.raises(DuplicateKeyError, match="found duplicate key 'num_runs'"):
            ExperimentConfiguration.load_from_yaml(path)

    def test_research_experiments_config(self, tmp_path):
        from milia_pipeline.transformations.research_api import load_experiments_from_config

        path = tmp_path / "research_experiments.yaml"
        path.write_text("experiments: {}\nexperiments: {}\n", encoding="utf-8")
        with pytest.raises(DuplicateKeyError, match="found duplicate key 'experiments'"):
            load_experiments_from_config(path)

    def test_ensemble_config_file(self, tmp_path):
        import main

        path = tmp_path / "ensemble.yaml"
        path.write_text("strategy: parallel\nstrategy: sequential\n", encoding="utf-8")
        args = SimpleNamespace(ensemble_config=str(path))
        with pytest.raises(DuplicateKeyError, match="found duplicate key 'strategy'"):
            main._model_selection(args, {})
