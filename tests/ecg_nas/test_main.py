import os
import sys
from time import sleep
import shutil
import pytest
import yaml

from click.testing import CliRunner
from ecg_nas.cli import search, models  # Import CLI commands
from ecg_nas.__main__ import cli  # Import the main CLI group
from ecg_nas import cli as clim

# Just a useful method to debug import issues in tests
def test_print_import_path():
    print("\nCurrent sys.path:")
    for path in sys.path:
        print(path)

    assert True  # Ensure the test passes


def test_validate_config():

    # Test default config
    config = {}
    clim.validate_config(config)
    out_dir = os.path.join(os.path.expanduser("~"), ".ecg_nas")
    exp_dir = os.path.join(
        out_dir, "exp_" + clim.datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    )
    assert "output_dir" in config
    assert "experiment_name" in config
    assert "experiment_dir" in config
    assert os.path.exists(config["output_dir"])
    assert os.path.exists(config["experiment_dir"])
    assert config["output_dir"] == out_dir

    # Delete the created directories
    shutil.rmtree(config["experiment_dir"])
    sleep(1)  # Sleep to avoid non-uniqueness of experiment_dir

    # Test config with output_dir and experiment_name
    config = {"output_dir": "~/.ecg_nas", "experiment_name": "test"}
    clim.validate_config(config)

    assert "output_dir" in config
    assert "experiment_name" in config
    assert "experiment_dir" in config
    assert os.path.exists(config["output_dir"])
    assert os.path.exists(config["experiment_dir"])

    # Delete the created directories
    shutil.rmtree(config["experiment_dir"])
    sleep(1)

    # Test config with same experiment_name and output_dir
    config = {"output_dir": "~/.ecg_nas", "experiment_name": "test"}
    clim.validate_config(config)
    assert "output_dir" in config
    assert "experiment_name" in config
    assert "experiment_dir" in config
    assert os.path.exists(config["output_dir"])
    assert os.path.exists(config["experiment_dir"])

    # Delete the created directories
    shutil.rmtree(config["experiment_dir"])
    sleep(1)

    config = {"output_dir": "test", "experiment_name": "test"}
    clim.validate_config(config)
    assert "output_dir" in config
    assert "experiment_name" in config
    assert "experiment_dir" in config
    assert os.path.exists(config["output_dir"])
    assert os.path.exists(config["experiment_dir"])

    # Delete the created directories
    shutil.rmtree(config["experiment_dir"])

@pytest.fixture
def runner():
    return CliRunner()

@pytest.fixture
def dummy_config(tmp_path):
    """Create a dummy YAML config file."""
    config_data = {
        "experiment_name": "test_exp",
        "output_dir": "/tmp/test_output"
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)
    return str(config_path)

def test_search_required_args(runner, tmp_path, monkeypatch):
    """Test search command with required arguments."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()  # Create a fake dataset directory

    # Mock the Evolution class and its run method to avoid actual execution
    class MockEvolution:
        def __init__(self, **kwargs):
            pass

        def run(self):
            print("Search completed")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(search, ["7", str(dataset_path)], obj={})

    assert result.exit_code == 0
    # Instead of checking for "Not implemented yet", check for successful completion
    assert "Search completed" in result.output

def test_search_with_space(runner, tmp_path, monkeypatch):
    """Test search command with --space option."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class
    class MockEvolution:
        def __init__(self, **kwargs):
            pass

        def run(self):
            print("Search completed")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(search, ["--space", "1x5-3", "7", str(dataset_path)], obj={})

    assert result.exit_code == 0
    assert "Search completed" in result.output

def test_search_with_config_file(runner, dummy_config, tmp_path, monkeypatch):
    """Test search command with a YAML config file."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class
    class MockEvolution:
        def __init__(self, **kwargs):
            pass

        def run(self):
            print("Search completed")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(cli, ["--config", dummy_config, "search", "7", str(dataset_path)])

    assert result.exit_code == 0
    assert "Search completed" in result.output

def test_models_list(runner):
    """Test models command with --list option."""
    sleep(1)
    result = runner.invoke(models, ["--list"], obj = {})

    assert result.exit_code == 0
    assert "Not implemented yet" in result.output

def test_models_top_n(runner):
    """Test models command with --top option."""
    sleep(1)
    result = runner.invoke(models, ["--top", "5"], obj = {})

    assert result.exit_code == 0
    assert "Not implemented yet" in result.output

def test_models_filter_by_nodes(runner):
    """Test models command with --nodes option."""
    sleep(1)
    result = runner.invoke(models, ["--nodes", "7"], obj = {})

    assert result.exit_code == 0
    assert "Not implemented yet" in result.output

def test_models_filter_by_operations(runner):
    """Test models command with multiple --op options."""
    sleep(1)
    result = runner.invoke(models, ["--op", "conv", "--op", "dws"], obj = {})

    assert result.exit_code == 0
    assert "Not implemented yet" in result.output

def test_models_train(runner):
    """Test models command with --train option."""
    sleep(1)
    result = runner.invoke(models, ["--train"], obj = {})

    assert result.exit_code == 0
    assert "Not implemented yet" in result.output

def test_search_with_activation(runner, tmp_path, monkeypatch):
    """Test search command with --activation option."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class
    class MockEvolution:
        def __init__(self, **kwargs):
            self.activation = kwargs.get('activation')

        def run(self):
            print(f"Search completed with activation: {self.activation}")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(search, ["--activation", "gelu", "5", str(dataset_path)], obj={})

    assert result.exit_code == 0
    assert "Search completed with activation: gelu" in result.output


def test_search_with_custom_nodes(runner, tmp_path, monkeypatch):
    """Test search command with custom number of nodes."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class
    class MockEvolution:
        def __init__(self, **kwargs):
            self.num_nodes = kwargs.get('num_nodes')

        def run(self):
            print(f"Search completed with nodes: {self.num_nodes}")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    # Test with explicit node count (different from default 5)
    result = runner.invoke(search, ["7", str(dataset_path)], obj={})

    assert result.exit_code == 0
    assert "Search completed with nodes: 7" in result.output


def test_search_with_multiple_options(runner, tmp_path, monkeypatch):
    """Test search command with multiple options including activation and nodes."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class to capture and report all parameters
    class MockEvolution:
        def __init__(self, **kwargs):
            self.activation = kwargs.get('activation')
            self.operation_space = kwargs.get('operation_space')
            self.num_nodes = kwargs.get('num_nodes')

        def run(self):
            print(f"Search completed with: activation={self.activation}, "
                  f"space={self.operation_space}, nodes={self.num_nodes}")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(search, [
        "--activation", "mish",
        "--space", "1x3_1x5-12",
        "--population", "15",
        "6",
        str(dataset_path)
    ], obj={})

    assert result.exit_code == 0
    assert "Search completed with: activation=mish" in result.output
    assert "space=ECG_1x3_1x5_12" in result.output
    assert "nodes=6" in result.output


def test_validate_config_with_activation(monkeypatch):
    """Test validation of config with activation parameter."""

    sleep(1)

    # Test valid activation
    config = {"activation": "relu"}
    clim.validate_config(config)
    assert config["activation"] == "relu"

    sleep(1)

    # Test valid activation
    config = {"activation": "gelu"}
    clim.validate_config(config)
    assert config["activation"] == "gelu"

    sleep(1)

    # Test invalid activation
    config = {"activation": "invalid_activation"}
    with pytest.raises(ValueError) as excinfo:
        clim.validate_config(config)
    assert "Invalid activation function" in str(excinfo.value)


def test_search_invalid_nodes(runner, tmp_path, monkeypatch):
    """Test search command with invalid number of nodes."""

    sleep(1)

    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Test with nodes value that's too small (less than 3)
    result = runner.invoke(search, ["2", str(dataset_path)], obj={})
    assert result.exit_code != 0

    # Test with nodes value that's too large (more than 7)
    result = runner.invoke(search, ["8", str(dataset_path)], obj={})
    assert result.exit_code != 0


def test_search_with_init_chan(runner, tmp_path, monkeypatch):
    """Test search command with --init-chan option."""
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    # Mock the Evolution class to capture the init_chan parameter
    class MockEvolution:
        def __init__(self, **kwargs):
            self.init_chan = kwargs.get('init_chan')

        def run(self):
            print(f"Search completed with init_chan: {self.init_chan}")

    monkeypatch.setattr("ecg_nas.cli.Evolution", MockEvolution)

    sleep(1)
    result = runner.invoke(search, ["--init-chan", "32", "5", str(dataset_path)], obj={})

    assert result.exit_code == 0
    assert "Search completed with init_chan: 32" in result.output
