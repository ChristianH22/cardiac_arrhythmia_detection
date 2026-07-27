import pytest
import numpy as np
import torch
from typing import List
from ecg_nas.nas.evolution.cnn.synthesis import Cell, CellSkipConnection, validate_dag_architecture
from ecg_nas.nas.evolution.cnn.dag import NeuralDAG
from ecg_nas.nas.evolution.cnn.operations import NetworkSearchSpace, get_operation_space

import torch.nn as nn



class TestValidateDAGArchitecture:
    """Test suite for validate_dag_architecture function."""

    def test_valid_dag(self):
        """Test with a valid DAG architecture."""
        # Create a simple valid DAG
        adj_matrix = np.array([
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", "1x5_conv", None],
            [None, None, "1x3_irb", "1x1_conv"],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 1, 2]

        assert validate_dag_architecture(adj_matrix, op_matrix, node_levels)

    def test_input_to_output_direct_connection(self):
        """Test with a DAG having direct input to output connection."""
        adj_matrix = np.array([
            [0, 1, 1, 1],  # Direct connection from input to output
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", "1x5_conv", "1x1_conv"],
            [None, None, "1x3_irb", "1x1_conv"],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 1, 2]

        assert not validate_dag_architecture(adj_matrix, op_matrix, node_levels)

    def test_input_connects_to_non_first_level(self):
        """Test with input node connecting to non-first level nodes."""
        adj_matrix = np.array([
            [0, 1, 0, 1],  # Input connects to node 3 which is not first level
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", None, "1x1_conv"],
            [None, None, "1x3_irb", None],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 2, 3]

        assert not validate_dag_architecture(adj_matrix, op_matrix, node_levels)

    def test_output_receives_from_non_last_level(self):
        """Test with output node receiving from non-last level nodes."""
        adj_matrix = np.array([
            [0, 1, 1, 0],
            [0, 0, 0, 1],  # Node 1 connects to output but is not in last level
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", "1x5_conv", None],
            [None, None, None, "1x1_conv"],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 2, 3]

        assert not validate_dag_architecture(adj_matrix, op_matrix, node_levels)

    def test_invalid_skip_connection(self):
        """Test with invalid skip connection placement."""
        adj_matrix = np.array([
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", "skip", None],  # Skip from input to node 2 is invalid
            [None, None, "1x3_irb", "1x1_conv"],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 1, 2]

        assert not validate_dag_architecture(adj_matrix, op_matrix, node_levels)

    def test_only_skip_connection_to_node(self):
        """Test where a node has only skip connections as inputs."""
        adj_matrix = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])
        op_matrix = [
            [None, "1x3_conv", None, None],
            [None, None, "skip", "1x1_conv"],  # Node 2 has only skip connections
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]
        node_levels = [0, 1, 2, 3]

        assert not validate_dag_architecture(adj_matrix, op_matrix, node_levels)


class TestCellSkipConnection:
    """Test suite for CellSkipConnection class."""

    def test_skip_connection_without_projection(self):
        """Test skip connection where channels match."""
        # Create a mock cell with matching channel counts
        class MockCell:
            def __init__(self):
                self.channels = [16, 16, 16, 16]
                self.node_outputs = {2: torch.ones(1, 16, 10)}
                self.drop_skip = False

        cell = MockCell()
        skip_conn = CellSkipConnection(cell, 1, 2)

        # Input tensor with matching channels
        x = torch.ones(1, 16, 10)
        output = skip_conn(x)

        # Output should be input + node_output (2 in this case)
        assert torch.allclose(output, x + cell.node_outputs[2])
        assert skip_conn.projection is None

    def test_skip_connection_with_projection(self):
        """Test skip connection with projection layer for channel mismatch."""
        # Create a mock cell with channel mismatch
        class MockCell:
            def __init__(self):
                self.channels = [8, 16, 32, 64]
                self.node_outputs = {2: torch.ones(1, 32, 10)}
                self.drop_skip = False

        cell = MockCell()
        skip_conn = CellSkipConnection(cell, 1, 2)

        # Input tensor with mismatched channels
        x = torch.ones(1, 16, 10)
        output = skip_conn(x)

        # Output should have same shape as node output
        assert output.shape == cell.node_outputs[2].shape
        assert hasattr(skip_conn, 'projection')

    def test_skip_connection_with_drop_skip(self):
        """Test skip connection with drop_skip=True."""
        # Create a mock cell with channel mismatch and drop_skip=True
        class MockCell:
            def __init__(self):
                self.channels = [8, 16, 32, 64]
                self.node_outputs = {2: torch.ones(1, 32, 10)}
                self.drop_skip = True

        cell = MockCell()
        skip_conn = CellSkipConnection(cell, 1, 2)

        # Input tensor with mismatched channels
        x = torch.ones(1, 16, 10)
        output = skip_conn(x)

        # With drop_skip=True, output should be the input tensor without modification
        assert torch.allclose(output, x)
        assert skip_conn.projection is None


class TestCell:
    """Test suite for Cell class."""

    @pytest.fixture
    def simple_dag(self):
        """Create a simple DAG for testing."""
        # Create a simple DAG with 4 nodes

        op_space = get_operation_space(
            operation_space_name="ECG_1x3_1x5_12",
            activation="relu6",
            length=3,
            exp_factor=2,
            init_chan=16,
            data_channels=1,
            drop_skip=False
        )
        num_nodes = 4
        dag = NeuralDAG(num_nodes=num_nodes, rand_init=False, operation_space=op_space)

        # Manually set adjacency matrix and operations
        dag.adj_matrix = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ])

        dag.op_matrix = [
            [None, "id", None, None],
            [None, None, "1x3_irb", None],
            [None, None, None, "1x3_dws"],
            [None, None, None, None]
        ]

        return dag

    @pytest.fixture
    def dag_with_skip_and_drop_skip(self):
        """Create a DAG with skip connections for a 5-node network and drop_skip=True.

        Node 0 (input) connects only to nodes in the first level of the topological order.
        Node 4 (output) receives connections only from nodes in the last level of the
        topological order before the output.
        """
        # Create a DAG with skip connections
        op_space = get_operation_space(
            operation_space_name="ECG_1x3_1x5_12",
            activation="relu6",
            length=3,
            exp_factor=2,
            init_chan=16,
            data_channels=1,
            drop_skip=True
        )

        num_nodes = 5
        dag = NeuralDAG(num_nodes=num_nodes, rand_init=False, operation_space=op_space)

        # Manually set adjacency matrix and operations
        # Node 0 is input, node 4 is output
        # Nodes 1, 2 are first level (connected from input)
        # Node 3 is second level (connected to output)
        dag.adj_matrix = np.array([
            [0, 1, 1, 0, 0],  # Node 0 (input) connects to nodes 1 and 2
            [0, 0, 0, 1, 0],  # Node 1 connects to node 3
            [0, 0, 0, 1, 0],  # Node 2 connects to node 3
            [0, 0, 0, 0, 1],  # Node 3 connects to node 4 (output)
            [0, 0, 0, 0, 0]   # Node 4 (output) has no outgoing connections
        ])

        dag.op_matrix = [
            [None, "id", "id", None, None],
            [None, None, None, "1x1_conv", None],
            [None, None, None, "skip", None],  # Skip connection from node 2 to node 3
            [None, None, None, None, "1x3_dws"],
            [None, None, None, None, None]
        ]

        return dag

    @pytest.fixture
    def dag_with_skip(self):
        """Create a DAG with skip connections for a 5-node network.

        Node 0 (input) connects only to nodes in the first level of the topological order.
        Node 4 (output) receives connections only from nodes in the last level of the
        topological order before the output.
        """
        # Create a DAG with skip connections
        op_space = get_operation_space(
            operation_space_name="ECG_1x3_1x5_12",
            activation="relu6",
            length=3,
            exp_factor=2,
            init_chan=16,
            data_channels=1,
            drop_skip=False
        )

        num_nodes = 5
        dag = NeuralDAG(num_nodes=num_nodes, rand_init=False, operation_space=op_space)

        # Manually set adjacency matrix and operations
        # Node 0 is input, node 4 is output
        # Nodes 1, 2 are first level (connected from input)
        # Node 3 is second level (connected to output)
        dag.adj_matrix = np.array([
            [0, 1, 1, 0, 0],  # Node 0 (input) connects to nodes 1 and 2
            [0, 0, 0, 1, 0],  # Node 1 connects to node 3
            [0, 0, 0, 1, 0],  # Node 2 connects to node 3
            [0, 0, 0, 0, 1],  # Node 3 connects to node 4 (output)
            [0, 0, 0, 0, 0]   # Node 4 (output) has no outgoing connections
        ])

        dag.op_matrix = [
            [None, "id", "id", None, None],
            [None, None, None, "1x1_conv", None],
            [None, None, None, "skip", None],  # Skip connection from node 2 to node 3
            [None, None, None, None, "1x3_dws"],
            [None, None, None, None, None]
        ]

        return dag

    @pytest.fixture
    def op_space(self):
        """Create operation space for testing."""
        return get_operation_space(
            operation_space_name="ECG_1x3_1x5_12",
            activation="relu6",
            length=3,
            exp_factor=2,
            init_chan=16,
            data_channels=1,
            drop_skip=False
        )

    def test_cell_initialization(self, simple_dag):
        """Test Cell initialization with basic DAG."""
        # Save the original value to restore later
        original_debug = Cell.DEBUG
        op_space = simple_dag.operation_space
        Cell.DEBUG = True

        try:
            cell = Cell(
                in_channels=16,
                out_channels=32,
                dag=simple_dag,
                operation_space=op_space
            )

            # Check if the cell was created correctly
            assert cell.cell_in_channels == 16
            assert cell.cell_out_channels == 32
            assert cell.num_nodes == 4
            assert not cell.drop_skip

            # Check that operations were created for each edge in the DAG
            edge_count = np.sum(simple_dag.adj_matrix)
            assert len(cell.operations) == edge_count

        finally:
            # Restore the original value
            Cell.DEBUG = original_debug

    def test_cell_with_skip_connections(self, dag_with_skip):
        """Test Cell with skip connections."""
        # Save the original values to restore later
        original_debug = Cell.DEBUG
        original_reduce_input = Cell.REDUCE_ON_INPUT
        op_space = dag_with_skip.operation_space

        Cell.DEBUG = True
        Cell.REDUCE_ON_INPUT = True
        Cell.REDUCE_ON_OUTPUT = False

        try:
            cell = Cell(
                in_channels=16,
                out_channels=32,
                dag=dag_with_skip,
                operation_space=op_space
            )

            # Check that skip connection was created
            skip_edge_key = "2_3"  # From node 2 to node 3
            assert skip_edge_key in cell.operations
            assert isinstance(cell.operations[skip_edge_key], CellSkipConnection)

        finally:
            # Restore the original values
            Cell.DEBUG = original_debug
            Cell.REDUCE_ON_INPUT = original_reduce_input

    def test_cell_forward_pass(self, simple_dag):
        """Test forward pass through a Cell."""
        # Save the original values to restore later
        original_debug = Cell.DEBUG
        original_reduce_input = Cell.REDUCE_ON_INPUT
        op_space = simple_dag.operation_space

        Cell.DEBUG = True
        Cell.REDUCE_ON_INPUT = True
        Cell.REDUCE_ON_OUTPUT = False

        try:
            cell = Cell(
                in_channels=16,
                out_channels=32,
                dag=simple_dag,
                operation_space=op_space
            )

            # Create input tensor
            x = torch.randn(2, 16, 100)  # [batch_size, channels, seq_len]

            # Forward pass
            output = cell(x)

            # Check output shape
            assert output.shape[0] == 2  # Batch size
            assert output.shape[1] == 32  # Output channels
            # Seq length might change depending on operations, so we don't check it

        finally:
            # Restore the original values
            Cell.DEBUG = original_debug
            Cell.REDUCE_ON_INPUT = original_reduce_input

    def test_cell_with_drop_skip(self, dag_with_skip_and_drop_skip):
        """Test Cell with drop_skip=True."""
        # Save the original values to restore later
        original_debug = Cell.DEBUG
        original_reduce_input = Cell.REDUCE_ON_INPUT

        Cell.DEBUG = True
        Cell.REDUCE_ON_INPUT = True
        Cell.REDUCE_ON_OUTPUT = False

        try:
            # Create a modified operation space with drop_skip=True
            drop_skip_op_space = dag_with_skip_and_drop_skip.operation_space
            cell = Cell(
                in_channels=16,
                out_channels=32,
                dag=dag_with_skip_and_drop_skip,
                operation_space=drop_skip_op_space  # Use the modified operation space
            )

            # Check that skip connection was created with drop_skip=True
            skip_edge_key = "2_3"
            assert skip_edge_key in cell.operations
            assert isinstance(cell.operations[skip_edge_key], CellSkipConnection)
            assert cell.drop_skip

            # Create input tensor
            x = torch.randn(2, 16, 100)  # [batch_size, channels, seq_len]

            # Forward pass should work even with drop_skip=True
            output = cell(x)

            # Check output shape
            assert output.shape[0] == 2  # Batch size
            assert output.shape[1] == 32  # Output channels

        finally:
            # Restore the original values
            Cell.DEBUG = original_debug
            Cell.REDUCE_ON_INPUT = original_reduce_input

    def test_cell_reduce_on_output(self, simple_dag):
        """Test Cell with REDUCE_ON_OUTPUT=True."""
        # Save the original values to restore later
        original_debug = Cell.DEBUG
        original_reduce_input = Cell.REDUCE_ON_INPUT
        original_reduce_output = Cell.REDUCE_ON_OUTPUT

        Cell.DEBUG = True
        Cell.REDUCE_ON_INPUT = False
        Cell.REDUCE_ON_OUTPUT = True

        try:
            cell = Cell(
                in_channels=16,
                out_channels=32,
                dag=simple_dag,
                operation_space=op_space
            )

            # Create input tensor
            x = torch.randn(2, 16, 100)  # [batch_size, channels, seq_len]

            # Forward pass with REDUCE_ON_OUTPUT=True
            output = cell(x)

            # Check output shape
            assert output.shape[0] == 2  # Batch size
            assert output.shape[1] == 32  # Output channels

        finally:
            # Restore the original values
            Cell.DEBUG = original_debug
            Cell.REDUCE_ON_INPUT = original_reduce_input
            Cell.REDUCE_ON_OUTPUT = original_reduce_output
