"""Configuration schema definition for ECG Neural Architecture Search (NAS).

This module provides a centralized configuration schema that defines all valid parameters,
their types, validation rules, and CLI option specifications. It serves as a single source
of truth for configuration management across the application.
"""

import os
import click
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union, Callable, Set, Tuple

from flask import cli


@dataclass
class ConfigSchema:
    """Schema definition for configuration parameters with validation rules.

    This class serves as a single source of truth for configuration parameters that
    both the Click CLI and YAML validation can use, ensuring consistency across
    different interfaces.

    Attributes:
        parameters: Dictionary mapping parameter names to their definitions
    """

    # Parameter definitions with type, default, help text, validation rules,
    # and explicitly defined short options
    parameters: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        # Base configuration parameters
        "output_dir": {
            "type": str,
            "default": None,
            "help": "Directory to store experiment outputs",
            "short_opt": "o",
            "validator": lambda x: x is None or isinstance(x, str),
            "cli_sources": ["search", "models", "train"]
        },
        "experiment_name": {
            "type": str,
            "default": None,
            "help": "Name of the experiment",
            "short_opt": "e",
            "validator": lambda x: x is None or isinstance(x, str),
            "cli_sources": ["search", "models", "train"]
        },
        "experiment_dir": {
            "type": str,
            "default": None,
            "internal": True,  # Not exposed as CLI option
            "validator": lambda x: x is None or isinstance(x, str),
        },
        "json_db_path": {
            "type": str,
            "default": None,
            "internal": True,
            "validator": lambda x: x is None or isinstance(x, str),
        },
        "log_file": {
            "type": str,
            "default": None,
            "internal": True,
            "validator": lambda x: x is None or isinstance(x, str),
        },
        "log_dir": {
            "type": str,
            "default": None,
            "help": "Directory to store log files",
            "short_opt": "L",
            "validator": lambda x: x is None or isinstance(x, str),
            "cli_sources": ["search", "models", "train"]
        },

        # Neural architecture search parameters
        "seed": {
            "type": int,
            "default": None,
            "help": "Random seed for reproducibility",
            "short_opt": "S",
            "validator": lambda x: x is None or (isinstance(x, int) and x >= 0),
            "cli_sources": ["search"]
        },
        "space": {
            "type": str,
            "default": "1x3-1",
            "help": "Search space [filter(s)-ecg_channels]: {1x3|1x5|1x3_1x5}-{1|3|12}",
            "short_opt": "s",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["search"],
            "cli_only": True  # Not stored directly in config, processed by validate_space
        },
        "search_space": {
            "type": str,
            "default": None,
            "help": "Search space name",
            "internal": True,
            "validator": lambda x: x is None or isinstance(x, str),
        },
        "activation": {
            "type": str,
            "default": "relu",
            "help": "Activation function to use",
            "short_opt": "a",
            "choices": ["relu", "relu6", "swish", "hswish", "mish", "gelu"],
            "validator": lambda x: x in ["relu", "relu6", "swish", "hswish", "mish", "gelu"],
            "cli_sources": ["search"]
        },
        "nodes": {
            "type": int,
            "default": 5,
            "help": "Number of nodes in the DAG",
            "min": 3,
            "max": 7,
            "validator": lambda x: isinstance(x, int) and 3 <= x <= 7,
            "cli_sources": ["search", "models"],
            "cli_arg": True  # Indicates this is a Click argument, not an option
        },
        "max_edges": {
            "type": int,
            "default": 9,
            "help": "Maximum number of edges in the DAG",
            "short_opt": "E",  # Changed from 'e' to avoid conflict
            "min": 1,
            "max": 9,
            "validator": lambda x: isinstance(x, int) and 1 <= x <= 9,
            "cli_sources": ["search"],
            "cli_param": "max-edges"
        },
        "population": {
            "type": int,
            "default": 10,
            "help": "Population size for evolution",
            "short_opt": "p",
            "min": 1,
            "max": 100,
            "validator": lambda x: isinstance(x, int) and 1 <= x <= 100,
            "cli_sources": ["search"],
            "cli_param": "population"  # Maps to "population" CLI param
        },
        "cycles": {
            "type": int,
            "default": 20,
            "help": "Number of evolution cycles",
            "short_opt": "c",
            "min": 1,
            "max": 100,
            "validator": lambda x: isinstance(x, int) and 1 <= x <= 100,
            "cli_sources": ["search"]
        },
        "crossover": {
            "type": bool,
            "default": False,
            "help": "Use crossover in evolutionary search",
            "short_opt": "r",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["search"]
        },
        "mermaid_file": {
            "type": str,
            "default": None,
            "help": "Path to save mermaid graphs (defaults to experiment dir)",
            "short_opt": "m",
            "validator": lambda x: x is None or isinstance(x, str),
            "cli_sources": ["search"],
            "cli_param": "mermaid-path"
        },
        "length": {
            "type": int,
            "default": 3,
            "help": "Length of the network (number of cells)",
            "short_opt": "l",
            "min": 1,
            "validator": lambda x: isinstance(x, int) and x > 0,
            "cli_sources": ["search"]
        },
        "init_chan": {
            "type": int,
            "default": 16,
            "help": "Initial number of channels",
            "short_opt": "i",
            "min": 8,
            "max": 64,
            "validator": lambda x: isinstance(x, int) and 8 <= x <= 64,
            "cli_sources": ["search"],
            "cli_param": "init-chan"
        },
        "exp_factor": {
            "type": int,
            "default": 2,
            "help": "Expansion factor for channels",
            "short_opt": "x",  # Changed from 'E' to avoid conflict
            "min": 1,
            "max": 4,
            "validator": lambda x: isinstance(x, int) and 1 <= x <= 4,
            "cli_sources": ["search"],
            "cli_param": "exp-factor"
        },
        "drop_skip": {
            "type": bool,
            "default": False,
            "help": "Drop skip connections on mismatching channels",
            "short_opt": "d",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["search"],
            "cli_param": "drop-skip"
        },
        "reduce_spatial": {
            "type": bool,
            "default": False,
            "help": "Reduce spatial dimensions in cells",
            "short_opt": "R",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["search"],
            "cli_param": "reduce-spatial"
        },
        "reduce_spatial_factor": {
            "type": int,
            "default": 2,
            "help": "Factor by which to reduce spatial dimensions",
            "short_opt": "f",
            "min": 1,
            "validator": lambda x: isinstance(x, int) and x > 0,
            "cli_sources": ["search"],
            "cli_param": "reduce-spatial-factor"
        },
        "dataset_path": {
            "type": str,
            "default": None,
            "help": "Path to dataset",
            "validator": lambda x: x is None or (
                isinstance(x, str) and
                os.path.exists(x) and
                os.path.isdir(x) and
                os.access(x, os.R_OK)
            ),
            "cli_sources": ["search"],
            "cli_arg": True  # This is a Click argument, not an option
        },
        "data_channels": {
            "type": int,
            "default": None,
            "help": "Number of ECG data channels",
            "internal": True,  # Derived from 'space', not directly configurable
            "validator": lambda x: x is None or (isinstance(x, int) and x > 0),
        },

        # Model parameters (for models command)
        "list": {
            "type": bool,
            "default": False,
            "help": "List all models",
            "short_opt": "L",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["models"],
            "cli_only": True  # Not stored in config
        },
        "top": {
            "type": int,
            "default": None,
            "help": "List top n models by GSNR score",
            "short_opt": "t",
            "validator": lambda x: x is None or (isinstance(x, int) and x > 0),
            "cli_sources": ["models"],
            "cli_only": True
        },
        "op": {
            "type": list,
            "default": [],
            "help": "Filter models by operation",
            "short_opt": "o",
            "choices": ["conv", "ir", "dws", "se", "sc"],
            "validator": lambda x: all(op in ["conv", "ir", "dws", "se", "sc"] for op in x),
            "cli_sources": ["models"],
            "cli_only": True
        },
        "gt_score": {
            "type": float,
            "default": None,
            "help": "Filter models by score greater than",
            "short_opt": "g",
            "validator": lambda x: x is None or isinstance(x, float),
            "cli_sources": ["models"],
            "cli_only": True,
            "cli_param": "gt-score"
        },
        "lt_score": {
            "type": float,
            "default": None,
            "help": "Filter models by score smaller than",
            "short_opt": "l",
            "validator": lambda x: x is None or isinstance(x, float),
            "cli_sources": ["models"],
            "cli_only": True,
            "cli_param": "lt-score"
        },
        "train": {
            "type": bool,
            "default": False,
            "help": "Train the filtered models (all if no filter)",
            "short_opt": "T",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["models"],
            "cli_only": True
        },

        # Training parameters (for train command)
        "model": {
            "type": str,
            "default": "baseline",
            "help": "Model to use",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"]
        },
        "model_params": {
            "type": dict,
            "default": {"in_channels": 2, "num_classes": 2},
            "help": "Model parameters as a dict string",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"]
        },
        "optimizer": {
            "type": str,
            "default": "adam",
            "help": "Optimizer to use",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"]
        },
        "optimizer_params": {
            "type": dict,
            "default": {"lr": 0.001},
            "help": "Optimizer parameters as a dict string",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"],
            "cli_param": "optimizer-params"
        },
        "loss_function": {
            "type": str,
            "default": "focal_loss",
            "help": "Loss function to use",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"],
            "cli_param": "loss-function"
        },
        "loss_params": {
            "type": dict,
            "default": {"gamma": 4},
            "help": "Loss function parameters as a dict string",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"]
        },
        "epochs": {
            "type": int,
            "default": 1,
            "help": "Number of epochs for training",
            "min": 1,
            "validator": lambda x: isinstance(x, int) and x > 0,
            "cli_sources": ["train"]
        },
        "learning_rate": {
            "type": float,
            "default": 0.001,
            "help": "Learning rate for the optimizer",
            "validator": lambda x: isinstance(x, float) and x > 0,
            "cli_sources": ["train"]
        },
        "batch_size": {
            "type": int,
            "default": 4,
            "help": "Training batch size",
            "min": 1,
            "validator": lambda x: isinstance(x, int) and x > 0,
            "cli_sources": ["train"]
        },
        "shuffle": {
            "type": bool,
            "default": False,
            "help": "Shuffle the training data",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["train"]
        },
        "early_stopping": {
            "type": bool,
            "default": False,
            "help": "Enable early stopping",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["train"]
        },
        "early_stopping_patience": {
            "type": int,
            "default": 5,
            "help": "Early stopping patience if enabled",
            "min": 1,
            "validator": lambda x: isinstance(x, int) and x > 0,
            "cli_sources": ["train"]
        },
        "checkpointing": {
            "type": bool,
            "default": False,
            "help": "Enable model checkpointing",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["train"]
        },
        "checkpoint_path": {
            "type": str,
            "default": None,
            "help": "Path to save checkpoints",
            "validator": lambda x: x is None or isinstance(x, str),
            "cli_sources": ["train"]
        },
        "metrics": {
            "type": list,
            "default": ["accuracy"],
            "help": "Metrics to evaluate",
            "validator": lambda x: isinstance(x, (list, tuple)) and all(isinstance(m, str) for m in x),
            "cli_sources": ["train"]
        },
        "device": {
            "type": str,
            "default": "cuda",
            "help": "Device to use (cpu or cuda)",
            "validator": lambda x: x in ["cpu", "cuda"],
            "cli_sources": ["train"]
        },
        "dataset": {
            "type": str,
            "default": "ptbxl",
            "help": "Dataset to use",
            "validator": lambda x: isinstance(x, str),
            "cli_sources": ["train"]
        },
        "label_type": {
            "type": str,
            "default": "notvnormal",
            "help": "Label type (multi-class, notvnormal or multi-label)",
            "validator": lambda x: x in ["multi-class", "notvnormal", "multi-label"],
            "cli_sources": ["train"]
        },
        "num_folds": {
            "type": int,
            "default": 1,
            "help": "Number of folds for cross-validation, 1 OR 8",
            "validator": lambda x: x in [1, 8],
            "cli_sources": ["train"]
        },
        "normalize": {
            "type": str,
            "default": "sample",
            "help": "Normalize the data (sample, global, or none)",
            "validator": lambda x: x in ["sample", "global", "none"],
            "cli_sources": ["train"]
        },
        "sample": {
            "type": bool,
            "default": False,
            "help": "Sample the dataset",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["train"]
        },
        "logger": {
            "type": str,
            "default": "tensorboard",
            "help": "Logger to use (tensorboard or wandb)",
            "validator": lambda x: x in ["tensorboard", "wandb"] if isinstance(x, str) else True,
            "cli_sources": ["train"]
        },
        "leads": {
            "type": list,
            "default": [6, 7],
            "help": "List of leads for classification. 0 -> 11",
            "validator": lambda x: isinstance(x, (list, tuple)) and all(isinstance(l, int) and 0 <= l <= 11 for l in x),
            "cli_sources": ["train"]
        },
        "diagnostic_class": {
            "type": str,
            "default": "diagnostic-superclass",
            "help": "Diagnostic superclass or diagnostic subclass",
            "validator": lambda x: x in ["diagnostic-superclass", "diagnostic-subclass"],
            "cli_sources": ["train"],
            "cli_param": "diagnostic-class"
        },
        "sex": {
            "type": str,
            "default": "both",
            "help": "Sex filter for classification. 0 is male, 1 is female",
            "validator": lambda x: x in ["male", "female", "both"],
            "cli_sources": ["train"]
        },
        "bmi": {
            "type": str,
            "default": "all",
            "help": "BMI filter for classification",
            "validator": lambda x: x in ["underweight", "normal", "overweight", "all"],
            "cli_sources": ["train"]
        },
        "gsnr": {
            "type": bool,
            "default": True,
            "help": "Use GSNR for training",
            "validator": lambda x: isinstance(x, bool),
            "cli_sources": ["train"]
        }
    })

    @property
    def valid_keys(self) -> List[str]:
        """Get list of valid configuration keys.

        Returns:
            List of valid configuration key names
        """
        return [
            key for key, params in self.parameters.items()
            if not params.get("cli_only", False)
        ]

    def get_click_options(self, command: str) -> List[Any]:
        """Generate Click options for a specific command.

        Args:
            command: The command for which to generate options ('search', 'models', 'train')

        Returns:
            List of Click option decorators based on schema definitions
        """
        options = []

        for key, params in self.parameters.items():
            # Skip parameters that aren't relevant to this command
            if "cli_sources" not in params or command not in params["cli_sources"]:
                continue

            # Skip internal parameters or arguments (not options)
            if params.get("internal", False) or params.get("cli_arg", False):
                continue

            print(f"Generating Click option for {key}")

            # Get the CLI parameter name (may differ from config key)
            cli_param = params.get("cli_param", key.replace("_", "-"))

            click_params = {}
            if "help" in params:
                click_params["help"] = params["help"]
            if "default" in params:
                click_params["default"] = params["default"]

            # Handle type conversion for Click
            if "type" in params:
                click_type = params["type"]
                if click_type == int and "min" in params and "max" in params:
                    click_params["type"] = click.IntRange(params["min"], params["max"])
                elif click_type == int and "min" in params:
                    click_params["type"] = click.IntRange(params["min"])
                elif click_type == float:
                    click_params["type"] = click.FLOAT
                elif click_type == bool:
                    click_params["is_flag"] = True
                elif click_type == list and "choices" in params:
                    click_params["type"] = click.Choice(params["choices"])
                    click_params["multiple"] = True
                elif "choices" in params:
                    click_params["type"] = click.Choice(params["choices"])

            # Create option declarations - use separate items for short and long options
            option_decls = [f"--{cli_param}"]
            if "short_opt" in params:
                option_decls.append(f"-{params['short_opt']}")

            option = click.option(*option_decls, **click_params)
            options.append(option)

        return options

    def get_click_arguments(self, command: str) -> List[Any]:
        """Generate Click arguments for a specific command.

        Args:
            command: The command for which to generate arguments

        Returns:
            List of Click argument decorators
        """
        arguments = []

        for key, params in self.parameters.items():
            # Skip parameters that aren't CLI arguments or aren't for this command
            if not params.get("cli_arg", False) or "cli_sources" not in params or command not in params["cli_sources"]:
                continue

            click_params = {}
            if "default" in params:
                click_params["default"] = params["default"]

            # Handle type conversion
            if "type" in params:
                click_type = params["type"]
                if click_type == int and "min" in params and "max" in params:
                    click_params["type"] = click.IntRange(params["min"], params["max"])
                elif click_type == str and key == "dataset_path":
                    click_params["type"] = click.Path(
                        exists=True, file_okay=False, dir_okay=True, readable=True
                    )

            argument = click.argument(key, **click_params)
            arguments.append(argument)

        return arguments

    def validate_config(self, config: Dict[str, Any]) -> None:
        """Validate configuration against the schema.

        Args:
            config: Dictionary containing configuration parameters

        Raises:
            ValueError: If the configuration contains invalid keys or values
        """
        # Check for invalid keys
        for key in config:
            if key not in self.valid_keys and not key.startswith("_"):
                raise ValueError(f"Invalid config key: {key}. Valid keys are: {self.valid_keys}")

        # Validate each parameter
        for key, value in config.items():
            if key in self.parameters and value is not None:
                param_spec = self.parameters[key]
                validator = param_spec.get("validator")
                if validator and not validator(value):
                    if "choices" in param_spec:
                        raise ValueError(
                            f"Invalid value for {key}: {value}. "
                            f"Valid options are: {param_spec['choices']}"
                        )
                    elif "min" in param_spec and "max" in param_spec:
                        raise ValueError(
                            f"Invalid value for {key}: {value}. "
                            f"Value must be between {param_spec['min']} and {param_spec['max']}"
                        )
                    elif "min" in param_spec:
                        raise ValueError(
                            f"Invalid value for {key}: {value}. "
                            f"Value must be >= {param_spec['min']}"
                        )
                    else:
                        raise ValueError(f"Invalid value for {key}: {value}")


# Create a singleton instance of the schema
config_schema = ConfigSchema()
