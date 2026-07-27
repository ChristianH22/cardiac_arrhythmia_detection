import os
import pytest
from ecg_nas.config.schema import ConfigSchema


def test_config_schema_initialization():
    """Test that ConfigSchema initializes correctly with all expected parameters."""
    schema = ConfigSchema()

    # Check that core parameters exist in schema
    essential_params = ["output_dir", "experiment_name", "activation", "nodes",
                       "population", "cycles", "seed", "max_edges", "space"]

    for param in essential_params:
        assert param in schema.parameters, f"Expected parameter '{param}' not found in schema"

    # Check that valid_keys property excludes cli_only keys
    valid_keys = schema.valid_keys
    assert "space" not in valid_keys, "CLI-only parameter 'space' should not be in valid_keys"
    assert "output_dir" in valid_keys, "'output_dir' should be in valid_keys"


def test_config_schema_validation():
    """Test that ConfigSchema correctly validates configuration parameters."""
    schema = ConfigSchema()

    # Valid configuration
    valid_config = {
        "activation": "relu",
        "nodes": 5,
        "max_edges": 7,
        "population": 20,
        "cycles": 50
    }

    # This should not raise any exceptions
    schema.validate_config(valid_config)

    # Invalid activation value
    invalid_activation = valid_config.copy()
    invalid_activation["activation"] = "invalid_activation"
    with pytest.raises(ValueError) as excinfo:
        schema.validate_config(invalid_activation)
    assert "activation" in str(excinfo.value)

    # Invalid nodes value (too small)
    invalid_nodes = valid_config.copy()
    invalid_nodes["nodes"] = 2
    with pytest.raises(ValueError) as excinfo:
        schema.validate_config(invalid_nodes)
    assert "nodes" in str(excinfo.value)

    # Invalid nodes value (too large)
    invalid_nodes = valid_config.copy()
    invalid_nodes["nodes"] = 8
    with pytest.raises(ValueError) as excinfo:
        schema.validate_config(invalid_nodes)
    assert "nodes" in str(excinfo.value)

    # Invalid key
    invalid_key = valid_config.copy()
    invalid_key["not_a_valid_key"] = "some_value"
    with pytest.raises(ValueError) as excinfo:
        schema.validate_config(invalid_key)
    assert "Invalid config key" in str(excinfo.value)


def test_click_options_generation():
    """Test that ConfigSchema correctly generates Click options."""
    schema = ConfigSchema()

    # Test options for search command
    search_options = schema.get_click_options("search")
    assert len(search_options) > 0, "Expected search options to be generated"

    # Test options for train command
    train_options = schema.get_click_options("train")
    assert len(train_options) > 0, "Expected train options to be generated"

    # We need a dummy function to apply the decorators to
    def dummy_func():
        pass

    # Apply each decorator to the dummy function to get the parameter objects
    train_params = []
    for decorator in train_options:
        # Apply the decorator to our dummy function
        decorated = decorator(dummy_func)
        # Extract the parameter that was added by this decorator
        # The parameter is added to the __click_params__ list of the function
        param = getattr(decorated, "__click_params__", [])[-1]
        train_params.append(param)

    # Now extract the parameter names from the options
    train_option_names = [param.name for param in train_params if hasattr(param, "name")]

    print("Train option names:", train_option_names)
    assert "model" in train_option_names, "'model' should be in train options"
    assert "activation" not in train_option_names, "'activation' should not be in train options"


def test_click_arguments_generation():
    """Test that ConfigSchema correctly generates Click arguments."""
    schema = ConfigSchema()

    # Test arguments for search command
    search_args = schema.get_click_arguments("search")
    assert len(search_args) > 0, "Expected search arguments to be generated"

    # We need a dummy function to apply the decorators to
    def dummy_func():
        pass

    # Apply each decorator to the dummy function to get the parameter objects
    search_params = []
    for decorator in search_args:
        # Apply the decorator to our dummy function
        decorated = decorator(dummy_func)
        # Extract the parameter that was added by this decorator
        param = getattr(decorated, "__click_params__", [])[-1]
        search_params.append(param)

    # Now extract the parameter names from the arguments
    arg_names = [param.name for param in search_params if hasattr(param, "name")]

    print("Search argument names:", arg_names)
    assert "nodes" in arg_names, "'nodes' should be a search argument"
    assert "dataset_path" in arg_names, "'dataset_path' should be a search argument"
