from typing import Callable, Dict, List, Type, Optional

import torch
import torch.nn as nn

# Define available activation functions
ACTIVATIONS: Dict[str, Type[nn.Module]] = {
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "swish": nn.SiLU,  # Swish is equivalent to SiLU in PyTorch
    "hswish": nn.Hardswish,
    "mish": nn.Mish,
    "gelu": nn.GELU,
}


def get_activation_function(name: str) -> nn.Module:
    if name is None:
        return nn.Identity()

    if name not in ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation function: {name}. "
            f"Choose from {list(ACTIVATIONS.keys())}"
        )
    return ACTIVATIONS[name]()


class Identity(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def __str__(self) -> str:
        return "id"


class ChannelConcat(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, *tensors: List[torch.Tensor]) -> torch.Tensor:
        # If only one tensor is provided, return it directly
        if len(tensors) == 1:
            return tensors[0]
        return torch.cat(tensors, dim=self.dim)

    def __str__(self) -> str:
        return "concat"


class Conv1dBnAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        activation = nn.GELU,
    ):
        super().__init__()
        if activation is None:
            activation = nn.Identity()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.layers = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(1) == self.in_channels, \
               f"Input channels {x.size(1)} do not match expected {self.in_channels}"
        return self.layers(x)

    def __str__(self) -> str:
        return f"Conv1dBnAct({self.in_channels}, {self.out_channels})"


class InvertedResidualBlock1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        activation = nn.GELU,
        expand_ratio: int = 6,
    ):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(hidden_dim),
                activation,
            ]
        layers += [
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size,
                stride,
                padding=kernel_size // 2,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm1d(hidden_dim),
            activation,
            nn.Conv1d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(1) == self.in_channels, \
               f"Input channels {x.size(1)} do not match expected {self.in_channels}"

        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

    def __str__(self) -> str:
        return f"InvertedResidualBlock1d({self.in_channels}, {self.out_channels}, {self.expand_ratio})"

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        activation = nn.GELU,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.layers = nn.Sequential(
            nn.Conv1d(
                in_channels,
                in_channels,
                kernel_size,
                stride,
                padding=kernel_size // 2,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(1) == self.in_channels, \
                f"Input channels {x.size(1)} do not match expected {self.in_channels}"

        return self.layers(x)

    def __str__(self) -> str:
        return f"DepthwiseSeparableConv1d({self.in_channels}, {self.out_channels})"


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 4, activation = nn.ReLU):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            activation(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pool(x).view(x.size(0), -1)  # Global average pooling
        out = self.fc(out)  # Channel-attention weights
        return x * out.unsqueeze(-1)  # Apply attention weights to each channel

    def __str__(self) -> str:
        return f"SqueezeExcitationBlock({self.in_channels})"

OPERATIONS: Dict[str, Callable[..., nn.Module]] = {
    "1x1_conv": lambda in_c, out_c, s, act: Conv1dBnAct(in_c, out_c, 1, s, act),
    "1x3_conv": lambda in_c, out_c, s, act: Conv1dBnAct(in_c, out_c, 3, s, act),
    "1x5_conv": lambda in_c, out_c, s, act: Conv1dBnAct(in_c, out_c, 5, s, act),
    "1x3_irb": lambda in_c, out_c, s, act: InvertedResidualBlock1d(
        in_c, out_c, 3, s, act, 6
    ),
    "1x5_irb": lambda in_c, out_c, s, act: InvertedResidualBlock1d(
        in_c, out_c, 5, s, act, 6
    ),
    "1x3_dws": lambda in_c, out_c, s, act: DepthwiseSeparableConv1d(
        in_c, out_c, 3, s, act
    ),
    "1x5_dws": lambda in_c, out_c, s, act: DepthwiseSeparableConv1d(
        in_c, out_c, 5, s, act
    ),
    "concat": lambda: ChannelConcat(),
    "id": lambda: Identity(),
}


# Use ReLU6 as the default activation function as it can be used in quantized models
class Operation:
    def __init__(
        self,
        op_id: str,
        in_channels: int = 0,
        out_channels: int = 0,
        stride: int = 0,
        activation_name: str = "relu6",
    ):
        self.op_id = op_id
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.activation_name = activation_name

    def __call__(self) -> nn.Module:
        if self.op_id == "se_block":
            return SqueezeExcitationBlock(self.in_channels)
        elif self.op_id == "id" or self.op_id == "concat":
            return OPERATIONS[self.op_id]()
        else:
            return OPERATIONS[self.op_id](
                self.in_channels,
                self.out_channels,
                self.stride,
                get_activation_function(self.activation_name),
            )

    def __str__(self) -> str:
        if self.op_id == "skip":
            return f"{self.op_id}(0, 0, 0)"
        elif self.op_id == "se_block":
            return f"{self.op_id}({self.in_channels}, 0, 0)"
        return f"{self.op_id}({self.in_channels}, {self.out_channels}, {self.stride}, {self.activation_name})"

    def __repr__(self) -> str:
        return str(self)

class NetworkSearchSpace:
    """Defines the search space for network architecture configurations.

    Attributes:
        op_search_space (List[str]): Available operations for network nodes
        length (int): Number of cells in the network
        exp_factor (int): Expansion factor for channel scaling
        init_chan (int): Initial number of channels
        activation_name (str): Activation function name to use
        data_channels (int): Number of input ECG channels
        drop_skip (bool): Whether to drop the skip connection from the operation space
        reduce_spatial (bool): Whether to reduce spatial dimensions
        reduce_spatial_factor (int): Factor by which to reduce spatial dimensions
    """
    INPUT_NODE_EDGE_OP = "id"
    OUTPUT_NODE_EDGE_OP = "concat"
    CELL_OUT_PROJECTION_OP = "1x1_conv"

    def __init__(
        self,
        op_search_space: List[str],
        length: int = 3,
        exp_factor: int = 2,
        init_chan: int = 16,
        activation_name: str = "relu6",
        data_channels: int = 1,
        drop_skip: bool = False,
        reduce_spatial: bool = False,
        reduce_spatial_factor: int = 2,
    ):
        self.op_search_space = op_search_space
        self.length = length
        self.exp_factor = exp_factor
        self.init_chan = init_chan
        self.activation_name = activation_name
        self.data_channels = data_channels
        self.drop_skip = drop_skip
        self.reduce_spatial = reduce_spatial
        self.reduce_spatial_factor = reduce_spatial_factor

    def __getitem__(self, idx: int) -> Operation:
        return Operation(
            self.op_search_space[idx],
            activation_name=self.activation_name,
        )

    def __len__(self) -> int:
        return len(self.op_search_space)

    def __str__(self) -> str:
        ops_str = ", ".join(self.op_search_space)
        return (f"NetworkSearchSpace(ops=[{ops_str}], length={self.length}, "
                f"exp_factor={self.exp_factor}, init_chan={self.init_chan}, "
                f"activation_name={self.activation_name}, data_channels={self.data_channels}, "
                f" drop_skip={self.drop_skip} reduce_spatial={self.reduce_spatial}, "
                f"reduce_spatial_factor={self.reduce_spatial_factor}")

    def __repr__(self) -> str:
        return str(self)

def create_ecg_operation_spaces(
    activation_name: str = "relu6",
    length: int = 3,
    exp_factor: int = 2,
    init_chan: int = 16,
    data_channels: int = 1,
    drop_skip: bool = False,
    reduce_spatial: bool = False,
    reduce_spatial_factor: int = 2,
) -> Dict[str, NetworkSearchSpace]:
    """Return a dict of all ECG NetworkSearchSpaces, created with the provided parameters.

    Args:
        activation_name: Activation function to use (defaults to 'relu6')
        length: Number of cells in the network (defaults to 3)
        exp_factor: Expansion factor for channels (defaults to 2)
        init_chan: Initial number of channels (defaults to 16)
        data_channels: Number of input ECG channels (defaults to 1)
        drop_skip: Whether to drop the skip connection from the operation space (defaults to False)
        reduce_spatial: Whether to reduce spatial dimensions (defaults to False)
        reduce_spatial_factor: Factor by which to reduce spatial dimensions (defaults to 2)

    Returns:
        Dictionary of named NetworkSearchSpace configurations

    Raises:
        ValueError: If an unsupported activation function is provided
    """
    # Validate or default the activation
    if activation_name not in ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation function: {activation_name}. "
            f"Choose from {list(ACTIVATIONS.keys())}"
        )

    ecg_spaces = {
        "ECG_3x3_12": NetworkSearchSpace(
            ["1x3_conv", "1x3_irb", "1x3_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x3_1": NetworkSearchSpace(
            ["1x3_conv", "1x3_irb", "1x3_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x3_3": NetworkSearchSpace(
            ["1x3_conv", "1x3_irb", "1x3_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x5_12": NetworkSearchSpace(
            ["1x5_conv", "1x5_irb", "1x5_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x5_1": NetworkSearchSpace(
            ["1x5_conv", "1x5_irb", "1x5_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x5_3": NetworkSearchSpace(
            ["1x5_conv", "1x5_irb", "1x5_dws", "skip", "se_block"],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x3_1x5_12": NetworkSearchSpace(
            [
                "1x3_conv",
                "1x3_irb",
                "1x3_dws",
                "1x5_conv",
                "1x5_irb",
                "1x5_dws",
                "skip",
                "se_block",
            ],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x3_1x5_1": NetworkSearchSpace(
            [
                "1x3_conv",
                "1x3_irb",
                "1x3_dws",
                "1x5_conv",
                "1x5_irb",
                "1x5_dws",
                "skip",
                "se_block",
            ],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
        "ECG_1x3_1x5_3": NetworkSearchSpace(
            [
                "1x3_conv",
                "1x3_irb",
                "1x3_dws",
                "1x5_conv",
                "1x5_irb",
                "1x5_dws",
                "skip",
                "se_block",
            ],
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            activation_name=activation_name,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor,
        ),
    }
    return ecg_spaces

operation_spaces_cache = {}
def get_operation_space(
    operation_space_name: str,
    activation: str,
    length: int = 3,
    exp_factor: int = 2,
    init_chan: int = 16,
    data_channels: int = 1,
    drop_skip: bool = False,
    reduce_spatial: bool = False,
    reduce_spatial_factor: int = 2,
) -> NetworkSearchSpace:
    """Get or create a network search space from the cache.

    Args:
        operation_space_name: The name of the operation space.
        activation: The activation function to use.
        length: Number of cells in the network.
        exp_factor: Expansion factor for channels.
        init_chan: Initial number of channels.
        data_channels: Number of input ECG channels.
        drop_skip: Whether to drop the skip connection from the operation space.
        reduce_spatial: Whether to reduce spatial dimensions.
        reduce_spatial_factor: Factor by which to reduce spatial dimensions.

    Returns:
        NetworkSearchSpace: The search space for the given parameters.

    Raises:
        ValueError: If the specified operation space is not found.
    """
    # Generate a unique cache key based on parameters (excluding seed)
    cache_key = f"{operation_space_name}_{activation}_{length}_{exp_factor}_{init_chan}_{data_channels}_{drop_skip}_{reduce_spatial}_{reduce_spatial_factor}"
    if cache_key not in operation_spaces_cache:
        # Create operation spaces if not already cached
        operation_spaces = create_ecg_operation_spaces(
            activation_name=activation,
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=True,
            reduce_spatial_factor=2,
        )

        # Ensure the requested operation space exists
        if operation_space_name not in operation_spaces:
            logger.error(f"Operation space {operation_space_name} not found.")
            raise ValueError(f"Operation space {operation_space_name} not found.")

        operation_spaces_cache[cache_key] = operation_spaces[operation_space_name]

    return operation_spaces_cache[cache_key]
