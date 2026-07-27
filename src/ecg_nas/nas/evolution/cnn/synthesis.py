import torch
import torch.nn as nn
import logging
from typing import List, Optional
import numpy as np
from ecg_nas.nas.evolution.cnn.dag import NeuralDAG
from ecg_nas.nas.evolution.cnn.operations import NetworkSearchSpace, Operation, get_activation_function
from ecg_nas.nas.evolution.cnn.stats import get_stats

stats = get_stats()
logger = logging.getLogger(__name__)

def validate_dag_architecture(
    adj_matrix: np.ndarray,
    op_matrix: List[List[str]],
    node_levels: List[int]
) -> bool:
    """Validate that the DAG architecture follows all required architectural rules.

    Args:
        adj_matrix: Adjacency matrix of the DAG.
        op_matrix: Operation matrix of the DAG.
        node_levels: List of topological order levels for each node in the DAG.

    Returns:
        bool: True if the DAG structure follows all required architectural rules, False otherwise.
    """
    n = adj_matrix.shape[0]
    violations = []

    # Rule 1: Input node (0) must never connect directly to output node (n-1)
    if adj_matrix[0, n-1] == 1:
        violations.append(f"Rule violation: Input node (0) connects directly to output node ({n-1})")

    # Rule 2: Input node must connect only to first topological level
    for j in range(1, n):
        if adj_matrix[0, j] == 1 and node_levels[j] != 1:
            # First level after input should be 1
            violations.append(f"Rule violation: Input node connects to node {j} not in first level")

    # Rule 3: Output node must receive edges only from last level before output
    output_level = node_levels[n-1]
    expected_last_level = output_level - 1
    assert(expected_last_level >= 1), "Output node must have at least two levels before it"

    for i in range(1,n-1):
        if adj_matrix[i, n-1] == 1 and node_levels[i] != expected_last_level:
            violations.append(
                f"Rule violation: Output node receives edge from node {i} not in last level "
                f"(level {node_levels[i]} instead of {expected_last_level})"
            )

    # Rule 4: Skip connections only between intermediate nodes
    for i in range(n):
        for j in range(n):
            if adj_matrix[i, j] == 1 and op_matrix[i][j] == "skip" and (i == 0 or j == n-1):
                # Skip connections should only be between intermediate nodes (not input/output)
                violations.append(f"Rule violation: Skip connection between non-intermediate nodes: {i}->{j}")

    # Rule 5: Skip connections allowed to a node only if there are other non-skip edges incoming to the node
    for i in range(n):
        for j in range(i + 1, n - 1):
            # Nodes at level 1 should not receive skip connections
            if adj_matrix[i, j] == 1 and node_levels[j] == 1 and op_matrix[i][j] == "skip":
                violations.append(
                    f"Rule violation: Skip connection from {i} to {j} at level 1"
                )

            # Skip connections should not be the only incoming edge to a node
            incoming_edges = 0
            if adj_matrix[i, j] == 1 and op_matrix[i][j] == "skip":
                # Check if there are other incoming edges to node j
                for k in range(n):
                    if adj_matrix[k, j] == 1 and k != i and op_matrix[k][j] != "skip":
                        incoming_edges = 1
                        break

                if incoming_edges == 0:
                    violations.append(
                        f"Rule violation: Skip connection from {i} to {j} "
                        f"with no other incoming edges to node {j}"
                    )

    # General validation: All edges must go from earlier to later levels
    for i in range(n):
        for j in range(n):
            if adj_matrix[i, j] == 1:
                if i >= len(node_levels) or j >= len(node_levels):
                    violations.append(f"Invalid nodes in edge: {i}->{j}")
                elif node_levels[i] > node_levels[j]:  # Changed from >= to >
                    violations.append(
                        f"Edge {i}->{j} violates topological order: "
                        f"level({i})={node_levels[i]} > level({j})={node_levels[j]}"
                    )

    # Log all violations at once for better debugging
    if violations:
        for violation in violations:
            logger.error(violation)
        return False

    return True


class CellSkipConnection(nn.Module):
    """A module representing a skip connection between two nodes in the DAG."""

    def __init__(self, cell, i: int, j: int):
        """Initialize a skip connection.

        Args:
            cell: The cell containing the skip connection
            i: The input node index in cell DAG
            j: The output node index in cell DAG
        """
        super().__init__()

        self.i = i
        self.j = j
        self.cell = cell
        self.projection = None

        # Create projection layer to match channels
        if cell.channels[i] != cell.channels[j] and not cell.drop_skip:
            self.projection = Operation("1x1_conv",
                                        in_channels=cell.channels[i],
                                        out_channels=cell.channels[j],
                                        stride=1,
                                        activation_name=None)()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the skip connection.

        Args:
            x: Input tensor for node i

        Returns:
            Output tensor to be added to node j's output
        """
        if self.projection is not None:
            return self.projection(x) + self.cell.node_outputs[self.j]

        if self.cell.drop_skip:
            return x

        return x + self.cell.node_outputs[self.j]


class Cell(nn.Module):
    """A module representing a cell constructed from a NeuralDAG."""

    # TODO: Make these a CLI parameter
    REDUCE_ON_INPUT = True  # Project concatenated incoming channels through a projection layer to reduce channels
    REDUCE_ON_OUTPUT = False  # Concatenated incoming channels reduced by outgoing edge ops
    DEBUG = True # Debug mode to validate DAG architecture

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dag: NeuralDAG,
        operation_space: Optional[NetworkSearchSpace] = None
    ):
        """Initialize a DAG cell.

        Args:
            in_channels: channels of the input node
            out_channels: channels of the output node
            dag: NeuralDAG object containing the adjacency and operation matrices
            drop_skip: Whether to drop skip connections when channels mismatch
            operation_space: The operation space for operations (optional)
        """
        super().__init__()

        self.dag = dag
        self.operation_space = operation_space
        self.cell_in_channels = in_channels  # Input channels for the cell
        self.cell_out_channels = out_channels  # Output channels for the cell
        self.drop_skip = operation_space.drop_skip  # drop skip connections when channels mismatch
        self.reduce_spatial = operation_space.reduce_spatial
        self.reduce_spatial_factor = operation_space.reduce_spatial_factor  # Changed from spatial_reduction_factor to reduce_spatial_factor

        self.num_nodes = dag.adj_matrix.shape[0]

        self.channels = [0] * self.num_nodes  # Initialize non-skip input edge channel total counts for each node
        self.channels[0] = self.cell_in_channels

        self.operations = nn.ModuleDict()  # Dictionary to hold operations for each edge in the DAG
        self.projections = nn.ModuleDict()  # Dictionary to hold projection layers for nodes with multiple inputs

        # Get the topological sort of the DAG
        self.level_nodes, self.node_levels = dag.topo_sort(dag.adj_matrix)

        # Validate the DAG architecture in debug mode
        if Cell.DEBUG:
            # Check if the DAG structure follows all architectural rules
            is_valid = validate_dag_architecture(dag.adj_matrix, dag.op_matrix, self.node_levels)
            if not is_valid:
                logger.info(f"DAG: {dag}")
                logger.info(f"DAG: Edges:{dag.adj_matrix} Ops:{dag.op_matrix}")
                logger.info(f"Level nodes: {self.level_nodes}")
                logger.info(f"Node levels: {self.node_levels}")
                logger.info(f"Channels: {self.channels}")
                logger.info(f"Operation space: {operation_space}")
                logger.info(f"Drop skip: {self.drop_skip}")
                logger.info(f"Input channels: {self.cell_in_channels}, Output channels: {self.cell_out_channels}")
                logger.info(f"Node outputs: {self.node_outputs}")
                logger.info(f"Operations: {self.operations}")
                logger.info(f"Projections: {self.projections}")
                logger.info(f"Num nodes: {self.num_nodes}")
                logger.info(f"Reduce spatial: {self.reduce_spatial}")
                logger.info(f"Reduce spatial factor: {self.reduce_spatial_factor}")
                raise ValueError("DAG structure violates architectural rules")

        self._compute_channel_counts()
        self._create_operations()

        if Cell.REDUCE_ON_INPUT:
            assert not Cell.REDUCE_ON_OUTPUT, "Cannot use both REDUCE_ON_INPUT and REDUCE_ON_OUTPUT at the same time."
            self._create_projections()
        elif self.channels[-1] != self.cell_out_channels or self.reduce_spatial:
            # Create a projection op to project the output node to the cell output channels
            # and optionally reduce spatial dimensions
            stride = self.reduce_spatial_factor if self.reduce_spatial else 1
            self.projections["proj_" + str(self.num_nodes - 1)] = Operation(
                "1x1_conv",
                in_channels=self.channels[-1],
                out_channels=self.cell_out_channels,
                stride=stride,
                activation_name=None
            )()

    def _create_projections(self):
        """Create projection layers for nodes with multiple inputs.

        This will create projection ops (1x1 conv) at each node with multiple non-skip
        connections. For intermediate nodes it will concat all channels from incoming
        connections and project them to cell_in_channels. For output node it will
        concat all incoming channels and then project them to cell_out_channels.
        """
        _input_nodes = [j for j in range(self.num_nodes) if np.sum(self.dag.adj_matrix[:, j]) > 1]

        # Make sure output node is always processed for a projection
        if len(_input_nodes) == 0 or _input_nodes[-1] != self.num_nodes - 1:
            _input_nodes.append(self.num_nodes - 1)

        for j in _input_nodes:
            in_channels = sum(
                self.channels[i]
                for i in range(0, j)
                if self.dag.adj_matrix[i, j] == 1 and self.dag.op_matrix[i][j] != "skip"
            )

            assert Cell.REDUCE_ON_INPUT, (
                "Projection layer should only be created when REDUCE_ON_INPUT is True"
            )

            # For output node set this to cell_out_channels instead of cell_in_channels
            out_channels = self.cell_in_channels if j != self.num_nodes - 1 else self.cell_out_channels

            # Skip connections can cause this for nodes with multiple incoming connections
            if in_channels == out_channels:
                continue

            assert in_channels != out_channels, (
                f"Input channels ({in_channels}) should be different from "
                f"output channels ({out_channels}) for projection layer at node {j}"
            )
            assert in_channels > 0, (
                f"Input channels should be greater than 0 for projection layer "
                f"at node {j}"
            )

            # Determine stride for the projection operation
            # Only apply stride to the output node if spatial reduction is requested
            stride = 1
            if j == self.num_nodes - 1 and self.reduce_spatial:
                stride = self.reduce_spatial_factor

            self.projections["proj_" + str(j)] = Operation(
                "1x1_conv",
                in_channels=in_channels,
                out_channels=out_channels,
                stride=stride,
                activation_name=None
            )()

    def _compute_channel_counts(self):
        """Compute the channels at each node based on the DAG structure."""
        # Compute the input channels for each node level by level
        for level, nodes in enumerate(self.level_nodes):
            for node in nodes:
                # Top level nodes get cell_in_channels
                if level == 0 or level == 1:
                    self.channels[node] = self.cell_in_channels
                    continue

                # Skip connections do not contribute to the channel count
                assert node > 1, "Level 0 and 1 nodes should have been processed above"
                reduce = Cell.REDUCE_ON_INPUT or Cell.REDUCE_ON_OUTPUT
                for i in range(1, node):
                    if self.dag.adj_matrix[i, node] == 1 and self.dag.op_matrix[i][node] != "skip":
                        self.channels[node] += self.cell_in_channels if reduce else self.channels[i]

    def _create_operations(self):
        """Create operations for each edge in the DAG.

        Edges from the input node to intermediate nodes are represented by
        INPUT_NODE_EDGE_OP (identity operation). Intermediate nodes represent
        feature maps, and edges represent operations from NetworkSearchSpace.

        If the edge is a skip connection, the operation is CellSkipConnection.
        For edges to the output node, the operation is OUTPUT_NODE_EDGE_OP
        (concatenate channels).

        When REDUCE_ON_INPUT is True, concatenated input channels are projected
        through a projection layer. When REDUCE_ON_OUTPUT is True, concatenated
        input channels are reduced by outgoing edge operations.

        If drop_skip is True and REDUCE_ON_OUTPUT is False, skip connections
        are dropped if channel counts mismatch between the edge nodes.
        """
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                if self.dag.adj_matrix[i, j] == 1:
                    op = None
                    if i == 0:
                        # Input node, use the input node operation
                        op = Operation(op_id=self.operation_space.INPUT_NODE_EDGE_OP)  # Identity operation
                        self.operations[f"{i}_{j}"] = op()
                        continue
                    elif j == self.num_nodes - 1:
                        # Edges to output node concatenate inputs to the output node
                        op = Operation(self.operation_space.OUTPUT_NODE_EDGE_OP)  # Concat channels
                        self.operations[f"{i}_{j}"] = op()
                        continue

                    op_id = self.dag.op_matrix[i][j]

                    # Deal with skip connections
                    if op_id == "skip":
                        # print(f"Creating skip connection: {i}-{j}")
                        self.operations[f"{i}_{j}"] = CellSkipConnection(self, i, j)
                        continue

                    output_channels = self.cell_in_channels if Cell.REDUCE_ON_OUTPUT else self.channels[j]
                    in_channels = self.cell_in_channels if Cell.REDUCE_ON_INPUT else self.channels[i]

                    # Normal operation from the search space
                    op = Operation(
                        op_id=op_id,
                        in_channels=in_channels,
                        out_channels=output_channels,
                        stride=1,
                        activation_name=self.operation_space.activation_name
                    )
                    self.operations[f"{i}_{j}"] = op()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the cell.

        Args:
            x: Input tensor [batch_size, in_channels, seq_len]

        Returns:
            Output tensor [batch_size, out_channels, seq_len]
        """
        # Intermediate node outputs - create independent lists for each node
        node_outputs = [[] for _ in range(self.num_nodes)]
        output_channels = [0] * self.num_nodes  # Per node number of output channels

        # Initialize the first node with the input tensor
        node_outputs[0] = x
        output_channels[0] = node_outputs[0].shape[1]  # For debugging when needed

        # Iterate over each topological level of nodes in the DAG
        for level, nodes in enumerate(self.level_nodes):
            for node in nodes:
                # print(f">>> Processing level {level}: {node}")
                # print("-=-" * 30)

                if node == 0:  # Skip processing for input node as it's already set
                    continue

                has_skip = False  # Flag to check if a skip connection exists
                skip_edges = []  # Skip connections edge keys
                skip_sources = []  # Source nodes for skip connection

                # Process all input edges to the current node
                for i in range(0, node):
                    if self.dag.adj_matrix[i, node] == 1:
                        edge_key = f"{i}_{node}"

                        # Apply all non-skip operations on the source node's output first
                        if self.dag.op_matrix[i][node] != "skip":
                            op = self.operations[edge_key]
                            node_outputs[node].append(op(node_outputs[i]))
                        else:
                            has_skip = True
                            skip_edges.append(f"{i}_{node}")
                            skip_sources.append(i)

                # Concat all the incoming edge outputs at this node
                concatenated_inputs = False
                if len(node_outputs[node]) > 1:
                    node_outputs[node] = torch.cat(node_outputs[node], dim=1)
                    output_channels[node] = node_outputs[node].shape[1]
                    concatenated_inputs = True
                elif len(node_outputs[node]) == 1:  # Check if there's exactly one element
                    node_outputs[node] = node_outputs[node][0]
                    output_channels[node] = node_outputs[node].shape[1]
                else:
                    assert False, f"No inputs to node {node}. This should not happen in a valid DAG."

                # If a projection op was setup for this node, project incoming channels
                if "proj_" + str(node) in self.projections:
                    assert node == self.num_nodes - 1 or Cell.REDUCE_ON_INPUT, \
                           f"Projection present, but not reducing on input and not the output node. Node: {node}"

                    # Apply the projection layer (for nodes with multiple inputs)
                    assert node == self.num_nodes - 1 or concatenated_inputs, "Projection present. Not concatenating inputs!"
                    node_outputs[node] = self.projections["proj_" + str(node)](node_outputs[node])
                    output_channels[node] = node_outputs[node].shape[1]

                    # if node == self.num_nodes - 1:
                    #     print(f"Output node projection: {output_channels[node]}")

                # Skip connection will add its input to the node's output
                if has_skip:
                    assert node != 0, "Skip connection should not be present for input node"
                    assert node != self.num_nodes - 1, "Skip connection should not be present for output node"

                    for idx, edge in enumerate(skip_edges):
                        skip_source = skip_sources[idx]
                        skip_op = self.operations[edge]

                        assert skip_op.i == skip_source, f"Skip conn src {skip_op.i} != {skip_source}"
                        assert skip_op.j == node, f"Skip conn target {skip_op.j} != {node}"
                        assert node_outputs[skip_source] is not None, "Skip conn source not processed!"

                        node_outputs[node] = skip_op(node_outputs[skip_source])
                        output_channels[node] = node_outputs[node].shape[1]

        # print(self.dag.to_mermaid())
        # print(f"Output channels: {output_channels}")
        return node_outputs[-1]  # Return the output node tensor

def synthesize_model(experiment):
    pass
