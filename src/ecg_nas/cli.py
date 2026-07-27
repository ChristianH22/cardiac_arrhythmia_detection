import os
import logging
import datetime
import click
import yaml
import ast
import shutil
from typing import Any, Dict, Optional
from ecg_nas.nas.evolution.cnn.evolution import Evolution
from ecg_nas.config.schema import config_schema
import random


def validate_config(config: Dict[str, Any]) -> None:
    """Validate the configuration dictionary against allowed keys and values.

    Args:
        config: Dictionary containing configuration parameters

    Raises:
        ValueError: If invalid keys or values are found in the configuration
    """
    # Use schema to validate keys and values
    config_schema.validate_config(config)

    # Read "output_dir" from config first, validate it and create dir
    out_dir = config.get("output_dir", None)
    if out_dir is None:
        out_dir = os.path.join(os.path.expanduser("~"), ".ecg_nas")
        config["output_dir"] = out_dir
        logging.debug(f"Set default output path: {config['output_dir']}")
    elif out_dir.startswith("~"):
        out_dir = os.path.expanduser(out_dir)
        config["output_dir"] = out_dir
        logging.debug(f"Expanded output path: {config['output_dir']}")

    if not os.path.exists(out_dir):
        logging.info(f"Creating output directory: {out_dir}")
        os.makedirs(out_dir)

    # Read "experiment_name" from config, validate it and create dir
    exp_name = config.get("experiment_name", None)
    if exp_name is None:
        exp_name = "exp_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        config["experiment_name"] = exp_name
    exp_dir = os.path.join(out_dir, exp_name)
    if os.path.exists(exp_dir):
        exp_dir = exp_dir + "_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    config["experiment_dir"] = exp_dir
    os.makedirs(exp_dir)

    # Save json database path in config
    config["json_db_path"] = os.path.join(exp_dir, "db.json")

    # Set up log file if not already set
    log_dir = config.get("log_dir", None)
    if log_dir is None:
        log_file = os.path.join(exp_dir, f"{exp_name}.log")
        config["log_file"] = log_file
    else:
        # If log_dir is a file, raise an error
        if os.path.isfile(log_dir):
            raise ValueError(f"log_dir cannot be a file: {log_dir}")

        # If log_dir does not exist, create it
        log_dir = os.path.expanduser(log_dir)
        if not os.path.exists(log_dir):
            logging.info(f"Creating log directory: {log_dir}")
            os.makedirs(log_dir)
        log_file = os.path.join(log_dir, f"{exp_name}.log")
        config["log_file"] = log_file

    # Set up mermaid file if not already set
    if "mermaid_file" not in config:
        mermaid_file = os.path.join(exp_dir, "evolution_mermaid.md")
        config["mermaid_file"] = mermaid_file

    # Ensure seed has a value if not provided
    if "seed" not in config or config["seed"] is None:
        # Use a combination of current time and OS-provided randomness for better entropy
        random_seed = int(datetime.datetime.now().timestamp() * 1000) % (2**31 - 1)
        config["seed"] = random_seed
        logging.info(f"No seed provided, using generated seed: {random_seed}")


def validate_space(space: str, config: Dict[str, Any]) -> None:
    """Validate and process the search space configuration.

    Args:
        space: String defining the search space in format "filter_size-ecg_channels"
        config: Configuration dictionary to update with search space information

    Raises:
        ValueError: If the search space format or values are invalid
    """
    # Split the space string into filter and ecg_channels
    try:
        filter_size, ecg_channels = space.split("-")
    except ValueError:
        raise ValueError("Invalid search space format. Expected format: filter_size-ecg_channels")

    # Validate the search space
    valid_filters = ["1x3", "1x5", "1x3_1x5"]
    if filter_size not in valid_filters:
        raise ValueError(f"Invalid search space: {space}. Valid filter sizes are: {valid_filters}")

    valid_ecg_channels = ["1", "3", "12"]
    if ecg_channels not in valid_ecg_channels:
        raise ValueError(f"Invalid ECG channels: {ecg_channels}. Valid channels are: {valid_ecg_channels}")

    # Get numeric ecg_channels and add to config
    n_channels = int(ecg_channels)
    config["data_channels"] = n_channels

    # Construct the search space name
    search_space_name = f"ECG_{filter_size}_{n_channels}"
    logging.debug(f"Search space: {search_space_name}")
    config["search_space"] = search_space_name


def save_config_to_experiment(config: Dict[str, Any], config_file_path: Optional[str] = None) -> None:
    """Save the configuration to the experiment directory.

    This function saves both the original config file (if provided) and the final
    merged configuration after all processing.

    Args:
        config: The configuration dictionary
        config_file_path: Path to the original config file, if any
    """
    exp_dir = config["experiment_dir"]

    # Save the final configuration
    final_config_path = os.path.join(exp_dir, "final_config.yaml")
    with open(final_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logging.info(f"Saved final configuration to {final_config_path}")

    # If an original config file was provided, copy it to the experiment directory
    if config_file_path:
        config_filename = os.path.basename(config_file_path)
        original_config_path = os.path.join(exp_dir, f"original_{config_filename}")
        shutil.copy2(config_file_path, original_config_path)
        logging.info(f"Copied original config file to {original_config_path}")


def print_config(config: Dict[str, Any], config_file_path: Optional[str] = None) -> None:
    """Print the configuration in a formatted table using schema definitions.

    This function dynamically extracts parameters and their display names from the schema,
    organizing them by command type categories without requiring manual updates when
    the schema changes.

    Args:
        config: The configuration dictionary
        config_file_path: Path to the original config file, if any
    """
    # Determine which command is being executed based on config content
    if "nodes" in config and "search_space" in config:
        command_type = "search"
        header_text = "ECG Neural Architecture Search Configuration"
    elif "model" in config and ("epochs" in config or "optimizer" in config):
        command_type = "train"
        header_text = "ECG Model Training Configuration"
    else:
        command_type = "models"
        header_text = "ECG Models Configuration"

    # Print header
    print("\n" + "=" * 80)
    print(f"{header_text:^80}")
    print("=" * 80)
    print(f"{'Parameter':<30}{'Value':<50}")
    print("-" * 80)

    # Get schema parameters
    schema_params = config_schema.parameters

    # Helper function to get display name from schema
    def get_display_name(key: str) -> str:
        """Get a user-friendly display name for a configuration parameter."""
        param_info = schema_params.get(key, {})
        if "help" in param_info:
            # Use the first sentence of the help text
            return param_info["help"].split(".")[0]
        else:
            # Fall back to formatting the key name
            return key.replace("_", " ").title()

    # Helper function to format complex values
    def format_value(value: Any) -> str:
        """Format configuration values for display."""
        if isinstance(value, (list, tuple)):
            if len(value) <= 3:
                return str(value)
            else:
                return f"{str(value[:3])[:-1]}, ... +{len(value)-3} more]"
        elif isinstance(value, dict):
            if len(value) <= 2:
                return str(value)
            else:
                items = list(value.items())
                return f"{str(dict(items[:2]))[:-1]}, ... +{len(value)-2} more}}"
        elif callable(value) or value is None:
            return str(value)
        else:
            return str(value)

    # Automatically extract parameters for each category from schema
    base_params = []
    command_specific_params = []

    # Get all parameters that should be displayed
    for key, param_info in schema_params.items():
        # Skip internal or CLI-only parameters
        if param_info.get("internal", False) or param_info.get("cli_only", True):
            continue

        # Check if this parameter is relevant for the current command type
        cli_sources = param_info.get("cli_sources", [])

        # Base parameters are in multiple command types
        if len(cli_sources) > 1 and key in config:
            base_params.append(key)
        # Command-specific parameters only appear in one command type
        elif command_type in cli_sources and key in config:
            command_specific_params.append(key)

    # Display base parameters first
    if base_params:
        for param in sorted(base_params):
            display_name = get_display_name(param)
            formatted_value = format_value(config[param])
            print(f"{display_name:<30}{formatted_value:<50}")

    # Display command-specific parameters
    if command_specific_params:
        if base_params:  # Add separator if we displayed base params
            print("-" * 80)

        for param in sorted(command_specific_params):
            display_name = get_display_name(param)
            formatted_value = format_value(config[param])
            print(f"{display_name:<30}{formatted_value:<50}")

    # Find any remaining parameters that aren't defined in the schema
    remaining_params = sorted([
        param for param in config
        if param not in base_params and
           param not in command_specific_params and
           not param.startswith('_') and
           not callable(config[param])
    ])

    # Display any remaining parameters
    if remaining_params:
        print("-" * 80)
        print("Other Parameters:")
        for param in remaining_params:
            display_name = param.replace("_", " ").title()
            formatted_value = format_value(config[param])
            print(f"{display_name:<30}{formatted_value:<50}")

    # Print file paths
    print("-" * 80)
    print("Configuration Files:")
    if config_file_path:
        print(f"{'Original Config File':<30}{config_file_path:<50}")
        filename = os.path.basename(config_file_path)
        print(f"{'Saved Config Copy':<30}{os.path.join(config['experiment_dir'], f'original_{filename}'):<50}")

    print(f"{'Final Config File':<30}{os.path.join(config['experiment_dir'], 'final_config.yaml'):<50}")
    print("-" * 80)


def apply_click_decorators(decorators):
    """Apply a list of click decorators to a function."""
    def decorator(f):
        for d in reversed(decorators):  # Apply in reverse to maintain proper order
            f = d(f)
        return f
    return decorator

@click.command()
@click.pass_context
@apply_click_decorators(config_schema.get_click_options("search"))
@apply_click_decorators(config_schema.get_click_arguments("search"))
def search(ctx, **kwargs):
    """
    Perform a ECG Neural Architecture Search (NAS) using a given search space and number of nodes.
    Dataset path should be a directory containing the ECG dataset. Default search space is
    filter size 1x3 and 1 ECG channel.
    """
    args = ctx.obj
    config_file_path = None

    if args.get("config_file", None) is not None:
        # Load YAML configuration
        config_file_path = args["config_file"]
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Command line options override config file
    exp = args.get("exp", None)
    out = args.get("out", None)
    if exp is not None:
        config["experiment_name"] = exp
    if out is not None:
        config["output_dir"] = out
    if args.get("log_dir") is not None:
        config["log_dir"] = args.get("log_dir")

    # Command line options passed directly from kwargs
    for key, value in kwargs.items():
        if value is not None:
            # Handle mapping CLI param names to config keys
            if key == "population":
                config["population"] = value
            elif key == "mermaid_path":
                config["mermaid_file"] = value
            else:
                config[key] = value

    # Special handling for space parameter
    if "space" in kwargs and kwargs["space"] is not None:
        validate_space(kwargs["space"], config)

    # Validate the complete configuration
    validate_config(config)

    # Save the config to the experiment directory
    save_config_to_experiment(config, config_file_path)

    # Print the configuration
    print_config(config, config_file_path)

    # Set up logging to file
    file_handler = logging.FileHandler(config["log_file"])
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)

    # Get the root logger and add the file handler
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)

    # Run evolution
    logging.info(f"Starting NAS search with configuration: {config}")
    print("\nStarting evolution...\n")

    evolution = Evolution(
        population_size=config.get("population", 10),
        cycles=config.get("cycles", 20),
        sample_size=3,  # Default
        crossover=config.get("crossover", False),
        mermaid_path=config.get("mermaid_file"),
        seed=config.get("seed"),
        operation_space=config.get("search_space"),
        activation=config.get("activation"),
        num_nodes=config.get("nodes"),
        max_edges=config.get("max_edges"),
        length=config.get("length"),
        dataset_path=config.get("dataset_path"),
        json_db_path=config.get("json_db_path"),
        init_chan=config.get("init_chan"),
        exp_factor=config.get("exp_factor"),
        data_channels=config.get("data_channels"),
        drop_skip=config.get("drop_skip"),
        reduce_spatial=config.get("reduce_spatial"),
        reduce_spatial_factor=config.get("reduce_spatial_factor"),
    )

    evolution.run()

    logging.info("Search completed")

    # Flush and close the file handler
    file_handler.flush()
    file_handler.close()

@click.command()
@click.pass_context
@apply_click_decorators(config_schema.get_click_options("models"))
@apply_click_decorators(config_schema.get_click_arguments("models"))
def models(ctx, **kwargs):
    """
    Explore the available models after NAS search. Filter models by number of nodes, operations, and GSNR score.
    Train the filtered models if the --train option is provided. Experiment name and output directory are required.
    """
    args = ctx.obj
    if args.get("config_file", None) is not None:
        # Load YAML configuration
        filename = args["config_file"]
        with open(filename, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Command line options override config file
    exp = args.get("exp", None)
    out = args.get("out", None)
    if exp is not None:
        config["experiment_name"] = exp
    if out is not None:
        config["output_dir"] = out

    validate_config(config)

    # Print the configuration
    print_config(config)

    print("Not implemented yet")

from ecg_nas.train.train import run_train
@click.command()
@click.pass_context
@apply_click_decorators(config_schema.get_click_options("train"))
def train(ctx, **kwargs):
    """Train one of the models.

    example: ecgnas train --label-type multi-class --sample --normalize --num-folds 1 --device cuda --leads 0 --leads 1 --leads 2 --leads 3 --leads 4 --model-params '{"conv1_in": 5, "conv1_out": 32, "conv1_ks": 6, "conv1_padding": 2}' --learning-rate 0.001 --model Simple1DCNN --loss-function focal_loss --shuffle --batch-size 32 --optimizer adam
    """
    args = (ctx.obj if ctx is not None and ctx.obj is not None else {})
    if args.get("config_file", None) is not None:
        # Load YAML configuration
        filename = args["config_file"]
        with open(filename, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # Configure the logger based on the CLI option
    logger_option = kwargs.get("logger", "tensorboard")
    if logger_option == "tensorboard":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler()]
        )
        logger_instance = logging.getLogger("TensorboardLogger")
    elif logger_option == "wandb":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler()]
        )
        logger_instance = logging.getLogger("WandbLogger")
    else:
        raise ValueError(f"Unsupported logger: {logger_option}")

    # Example usage of the logger
    logger_instance.info(f"Using {logger_option} logger")

    # Command line options override config file
    exp = args.get("exp", None)
    out = args.get("out", None)
    if exp is not None:
        config["experiment_name"] = exp
    if out is not None:
        config["output_dir"] = out

    # Parse string parameters that need conversion
    model_params = kwargs.get("model_params")
    if isinstance(model_params, str):
        kwargs["model_params"] = ast.literal_eval(model_params)

    optimizer_params = kwargs.get("optimizer_params")
    if isinstance(optimizer_params, str):
        kwargs["optimizer_params"] = ast.literal_eval(optimizer_params)

    loss_params = kwargs.get("loss_params")
    if isinstance(loss_params, str):
        kwargs["loss_params"] = ast.literal_eval(loss_params)

    # Update config with all command line parameters
    for key, value in kwargs.items():
        if value is not None:
            config[key] = value

    # Set logger instance
    config["logger"] = logger_instance

    # Validate the configuration
    validate_config(config)

    # Print the configuration
    print_config(config)

    # Call the run function to start training using the updated config
    if config["gsnr"] == True:
        gsnr = run_train(config)
        return gsnr
    else:
        run_train(config)
