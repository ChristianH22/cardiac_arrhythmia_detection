import sys
import torch
import pytest

from ecg_nas.nas.evolution.cnn.operations import (
    Operation,
    DepthwiseSeparableConv1d,
    InvertedResidualBlock1d,
    Conv1dBnAct,
    SqueezeExcitationBlock,
)


def test_print_import_path():
    print("\nCurrent sys.path:")
    for path in sys.path:
        print(path)
    # Just ensuring the test is recognized as passing
    assert True


def test_operations():
    # 1x3_conv
    op = Operation("1x3_conv", 3, 6, 1)
    assert str(op) == "1x3_conv(3, 6, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), Conv1dBnAct)
    x = torch.randn(1, 3, 10)  # (batch_size, in_channels, seq_len)
    out = op()(x)
    assert out.shape == (1, 6, 10)

    # se_block
    op = Operation("se_block", in_channels=6)
    assert str(op) == "se_block(6, 0, 0)"
    assert repr(op) == str(op)
    assert isinstance(op(), SqueezeExcitationBlock)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 6, 10)

    # 1x3_irb
    op = Operation("1x3_irb", 6, 12, 1)
    assert str(op) == "1x3_irb(6, 12, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), InvertedResidualBlock1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # 1x5_dws
    op = Operation("1x5_dws", 6, 12, 1)
    assert str(op) == "1x5_dws(6, 12, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), DepthwiseSeparableConv1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # 1x5_irb
    op = Operation("1x5_irb", 6, 12, 1)
    assert str(op) == "1x5_irb(6, 12, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), InvertedResidualBlock1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # 1x3_dws
    op = Operation("1x3_dws", 6, 12, 1)
    assert str(op) == "1x3_dws(6, 12, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), DepthwiseSeparableConv1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # 1x5_conv
    op = Operation("1x5_conv", 6, 12, 1)
    assert str(op) == "1x5_conv(6, 12, 1, relu6)"
    assert repr(op) == str(op)
    assert isinstance(op(), Conv1dBnAct)  # Replaces Conv1dBnReLU6
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # Test with activation function relu
    op = Operation("1x3_conv", 3, 6, 1, activation_name="relu")
    assert str(op) == "1x3_conv(3, 6, 1, relu)"
    assert repr(op) == str(op)
    assert isinstance(op(), Conv1dBnAct)
    x = torch.randn(1, 3, 10)
    out = op()(x)
    assert out.shape == (1, 6, 10)

    # Test with activation function Siwsh
    op = Operation("1x3_conv", 3, 6, 1, activation_name="swish")
    assert str(op) == "1x3_conv(3, 6, 1, swish)"
    assert repr(op) == str(op)
    assert isinstance(op(), Conv1dBnAct)
    x = torch.randn(1, 3, 10)
    out = op()(x)
    assert out.shape == (1, 6, 10)

    # Test with activation function Mish
    op = Operation("1x3_conv", 3, 6, 1, activation_name="mish")
    assert str(op) == "1x3_conv(3, 6, 1, mish)"
    assert repr(op) == str(op)
    assert isinstance(op(), Conv1dBnAct)
    x = torch.randn(1, 3, 10)
    out = op()(x)
    assert out.shape == (1, 6, 10)

    # Test InvertedResidualBlock1d with activation function relu6
    op = Operation("1x3_irb", 6, 12, 1, activation_name="relu")
    assert str(op) == "1x3_irb(6, 12, 1, relu)"
    assert repr(op) == str(op)
    assert isinstance(op(), InvertedResidualBlock1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # Test InvertedResidualBlock1d with activation function Siwsh
    op = Operation("1x3_irb", 6, 12, 1, activation_name="swish")
    assert str(op) == "1x3_irb(6, 12, 1, swish)"
    assert repr(op) == str(op)
    assert isinstance(op(), InvertedResidualBlock1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # Test InvertedResidualBlock1d with activation function Mish
    op = Operation("1x3_irb", 6, 12, 1, activation_name="mish")
    assert str(op) == "1x3_irb(6, 12, 1, mish)"
    assert repr(op) == str(op)
    assert isinstance(op(), InvertedResidualBlock1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # Test DepthwiseSeparableConv1d with activation function relu
    op = Operation("1x3_dws", 6, 12, 1, activation_name="relu")
    assert str(op) == "1x3_dws(6, 12, 1, relu)"
    assert repr(op) == str(op)
    assert isinstance(op(), DepthwiseSeparableConv1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)

    # Test DepthwiseSeparableConv1d with activation function Siwsh
    op = Operation("1x3_dws", 6, 12, 1, activation_name="swish")
    assert str(op) == "1x3_dws(6, 12, 1, swish)"
    assert repr(op) == str(op)
    assert isinstance(op(), DepthwiseSeparableConv1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)

    # Test DepthwiseSeparableConv1d with activation function Mish
    op = Operation("1x3_dws", 6, 12, 1, activation_name="mish")
    assert str(op) == "1x3_dws(6, 12, 1, mish)"
    assert repr(op) == str(op)
    assert isinstance(op(), DepthwiseSeparableConv1d)
    x = torch.randn(1, 6, 10)
    out = op()(x)
    assert out.shape == (1, 12, 10)


def test_operation_space_activations():
    """Test that operation spaces are created with the correct activation functions."""
    from ecg_nas.nas.evolution.cnn.operations import create_ecg_operation_spaces, ACTIVATIONS

    # Test each activation function
    for activation_name in ACTIVATIONS.keys():
        spaces = create_ecg_operation_spaces(activation_name=activation_name)

        # Verify all spaces have the correct activation
        for space_name, space in spaces.items():
            assert space.activation_name == activation_name

            # Create an operation from this space and verify activation
            if len(space.op_search_space) > 0 and space.op_search_space[0] != "skip" and space.op_search_space[0] != "se_block":
                op = space[0]
                assert op.activation_name == activation_name


def test_invalid_activation():
    """Test that an invalid activation raises an error."""
    from ecg_nas.nas.evolution.cnn.operations import create_ecg_operation_spaces

    with pytest.raises(ValueError):
        create_ecg_operation_spaces(activation_name="invalid_activation")


def test_network_search_space():
    """Test the NetworkSearchSpace class with its new parameters."""
    from ecg_nas.nas.evolution.cnn.operations import NetworkSearchSpace

    # Test initialization with default parameters
    space = NetworkSearchSpace(["1x3_conv", "1x5_conv", "skip"])
    assert space.op_search_space == ["1x3_conv", "1x5_conv", "skip"]
    assert space.length == 3
    assert space.exp_factor == 2
    assert space.init_chan == 16
    assert space.activation_name == "relu6"
    assert space.data_channels == 1

    # Test initialization with custom parameters
    space = NetworkSearchSpace(
        ["1x3_dws", "1x5_dws", "se_block"],
        length=5,
        exp_factor=4,
        init_chan=32,
        activation_name="gelu",
        data_channels=12
    )
    assert space.op_search_space == ["1x3_dws", "1x5_dws", "se_block"]
    assert space.length == 5
    assert space.exp_factor == 4
    assert space.init_chan == 32
    assert space.activation_name == "gelu"
    assert space.data_channels == 12

    # Test getitem method
    op = space[0]
    assert op.op_id == "1x3_dws"
    assert op.activation_name == "gelu"

    # Test length method
    assert len(space) == 3

    # Test string representation
    assert "1x3_dws" in str(space)
    assert "1x5_dws" in str(space)
    assert "se_block" in str(space)
