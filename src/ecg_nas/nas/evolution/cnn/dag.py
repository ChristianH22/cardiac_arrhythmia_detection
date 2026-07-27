import random
import time
import json
from venv import logger
import numpy as np
import networkx as nx
from collections import defaultdict, deque
from copy import deepcopy
from typing import List
import matplotlib.pyplot as plt
import logging
from ecg_nas.utils.graph_util import hash_module, is_full_dag
from ecg_nas.nas.evolution.cnn.stats import get_stats

stats = get_stats()
logger = logging.getLogger(__name__)

class NeuralDAG:
    """A class representing a Neural Directed Acyclic Graph (DAG) for neural architecture search."""

    def __init__(self, num_nodes=5, rand_init=True, operation_space=None, max_edges=9):
        """Initialize a NeuralDAG instance.

        Args:
            num_nodes (int): The number of nodes in the DAG.
            rand_init (bool): Whether to randomly initialize the DAG with edges and operations.
            operation_space (NetworkSearchSpace): The operation space to use for initialization.
            max_edges (int, optional): Maximum number of edges allowed in the DAG.
        """
        self.num_nodes = num_nodes
        self.adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
        self.op_matrix = [[None for _ in range(num_nodes)] for _ in range(num_nodes)]
        self.max_edges = max_edges
        self.operation_space = operation_space
        self.operations = operation_space.op_search_space
        self.fitness = 0.0

        # Randomly initialize the DAG if specified and ensure it's a full DAG
        if rand_init:
            while True:
                self._random_init()
                if is_full_dag(self.adj_matrix[1:-1, 1:-1]):  # Check only the inner nodes
                    break
                self.adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
                self.op_matrix = [[None for _ in range(num_nodes)] for _ in range(num_nodes)]
                stats.retry_init += 1

    def mutate(self):
        """Mutate the DAG by adding or removing edges and changing operations.

        This method randomly selects edges to add or remove and randomly
        selects operations to change. The mutation is done in such a way that
        the resulting DAG remains a full DAG (no dangling vertices).
        """
        num_nodes = self.num_nodes
        assert(num_nodes > 2), "DAG must have at least 3 nodes (input, output, and at least one intermediate node)."

        if num_nodes == 3:
            return  # No mutations possible for a 3-node DAG

        # It's possible that one of the mutation is an add edge and the other is a remove edge
        # So the caller needs to check for duplicate models. This might return the same model.
        while True:
            modified = False
            reconnect = False
            new_adj_matrix = deepcopy(self.adj_matrix)
            new_op_matrix = deepcopy(self.op_matrix)

            # Mutations are applied only to intermediate nodes
            for _ in range(random.randint(1, 3)):  # Apply 1-3 mutations
                i, j = random.randint(1, num_nodes - 2), random.randint(1, num_nodes - 2)
                if i < j:
                    if new_adj_matrix[i, j] == 0:
                        operation = random.choice(self.operations)

                        # Check if there are other edges to j that are non-skip connections
                        # Only then we can add a skip connection
                        if operation == "skip" and not self._can_add_skip(j):
                            while True:
                                operation = random.choice(self.operations)
                                if operation != "skip":
                                    break

                        new_adj_matrix[i, j] = 1
                        new_op_matrix[i][j] = operation
                        stats.mutation_new_edges += 1
                        reconnect = True  # After adding an edge, node may not be top level anymore
                    elif random.random() < 0.5:  # 50% chance to remove the edge
                        new_adj_matrix[i, j] = 0
                        new_op_matrix[i][j] = None
                        stats.mutation_removed_edges += 1
                        reconnect = True
                    else:  # Change the operation
                        while True:
                            new_op = random.choice(self.operations)
                            if new_op == new_op_matrix[i][j]:
                                continue
                            if new_op == "skip" and not self._can_add_skip(j):
                                continue
                            break
                        new_op_matrix[i][j] = new_op
                        stats.mutation_changed_ops += 1
                    modified = True

            # Full DAG check is only made for the inner nodes
            if modified and is_full_dag(new_adj_matrix[1:-1, 1:-1]):
                self.adj_matrix = new_adj_matrix
                self.op_matrix = new_op_matrix

                # Disconnect previous input/output connections and reconnect
                if reconnect:
                    self._disconnect_input_output()
                    self._connect_input_output()
                break
            else:
                stats.retry_mutation += 1

    # TODO: Deal with skip connections in crossover
    def crossover(self, other_parent):
        """Perform crossover between two parents to create a child DAG."""
        # Create a new DAG with the same configuration as this parent
        child = NeuralDAG(
            num_nodes=self.num_nodes,
            rand_init=False,
            operation_space=self.operation_space,
            max_edges=self.max_edges)

        assert(self.num_nodes > 2), "DAG must have at least 3 nodes (input, output, and at least one intermediate node)."
        if self.num_nodes == 3:
            return child

        # Randomly inherit edges and operations from both parents' intermediate nodes
        for i in range(1, self.num_nodes - 1):
            for j in range(i + 1, self.num_nodes - 1):
                if random.random() < 0.5:  # Inherit from self
                    child.adj_matrix[i, j] = self.adj_matrix[i, j]
                    child.op_matrix[i][j] = self.op_matrix[i][j]
                else:  # Inherit from other_parent
                    child.adj_matrix[i, j] = other_parent.adj_matrix[i, j]
                    child.op_matrix[i][j] = other_parent.op_matrix[i][j]

        # Connect input and output nodes to the child inner nodes DAG
        child._connect_input_output()
        return child

    def clone(self):
        """Create a deep copy of the NeuralDAG instance."""
        new_dag = NeuralDAG(
            num_nodes=self.num_nodes,
            rand_init=False,
            operation_space=self.operation_space,
            max_edges=self.max_edges,
        )
        new_dag.adj_matrix = np.copy(self.adj_matrix)
        new_dag.op_matrix = [row[:] for row in self.op_matrix]
        return new_dag

    def is_full(self):
        """Check if the DAG is a full DAG (no dangling vertices)."""
        return is_full_dag(self.adj_matrix)

    def stats(self):
        """Compute and log statistics of the DAG.

        This method computes the number of edges, the hash of the module,
        and logs the statistics.
        """
        num_edges_count = num_edges(self.adj_matrix)
        module_hash = hash_module(self.adj_matrix, self.op_matrix)
        stats.best_fitness = max(stats.best_fitness, num_edges_count)
        stats.avg_fitness = (stats.avg_fitness + num_edges_count) / 2
        logger.info(f"Edges: {num_edges_count}, Hash: {module_hash}")

    def get_hash(self):
        """Get the hash of this model.

        Returns:
            str: A hash representing this model's structure.
        """
        return hash_module(self.adj_matrix, self.op_matrix)

    def _can_add_skip(self, j):
        """Check if a skip connection can be added between nodes i and j.

        Args:
            j (int): The target node.

        Returns:
            bool: True if a skip connection can be added, False otherwise.
        """
        # Check if there are other edges to j that are non-skip connections
        if np.sum(self.adj_matrix[:, j]) > 1:
            for i in range(len(self.op_matrix)):
                op = self.op_matrix[i][j]
                if op is not None and op != "skip":
                    return True
        return False

    def _disconnect_input_output(self):
        """This disconnects input node from top level nodes and bottom level nodes from output node."""

        num_nodes = self.adj_matrix.shape[0]

        # Disconnect input node from all nodes
        self.adj_matrix[0] = 0
        self.op_matrix[0] = [None for _ in range(num_nodes)]

        # Disconnect output node
        self.adj_matrix[:, num_nodes - 1] = 0
        for i in range(num_nodes):
            self.op_matrix[i][num_nodes - 1] = None

    def _connect_input_output(self):
        """This connects input node to top level nodes and bottom level nodes to output node."""

        num_nodes = self.adj_matrix.shape[0]

        # If no incoming edges to a node, connect input to those nodes
        for i in range(1, num_nodes - 1):
            if np.sum(self.adj_matrix[:, i]) == 0:
                self.adj_matrix[0, i] = 1
                self.op_matrix[0][i] = random.choice(self.operations)  # TODO: Fix operation for input node

        # If no outgoing edges from a node to any other node, connect it to the output node
        for i in range(1, num_nodes - 1):
            if np.sum(self.adj_matrix[i, :]) == 0:
                self.adj_matrix[i, num_nodes - 1] = 1
                self.op_matrix[i][num_nodes - 1] = random.choice(self.operations)  # TODO: Fix operation for output node

    def _topo_sort(self) -> List[List[int]]:
        """Perform a topological sort on the DAG.

        Returns:
            list: A list of nodes sorted by their levels. Excludes input and output nodes.
        """
        num_nodes = self.adj_matrix.shape[0]
        assert num_nodes >= 3, "Graph must have at least 3 nodes (input, output, and at least one intermediate node)."

        if num_nodes == 3:
            return [[1]]

    def topo_sort(self, adj_matrix) -> List[List[int]]:
        """Perform a topological sort on the DAG.

        Returns:
            list: A list of list of nodes per level sorted by level,
                  A list of levels for each node.
        """
        num_nodes = adj_matrix.shape[0]
        in_degree = np.sum(self.adj_matrix, axis=0)
        level = [0] * num_nodes
        result = defaultdict(list)

        # Start with all nodes having in-degree 0
        queue = deque([node for node in range(0, num_nodes) if in_degree[node] == 0])

        current_level = 0
        while queue:
            current = queue.popleft()
            current_level = level[current]
            result[current_level].append(current)

            for neighbor in range(current + 1, num_nodes - 1):
                if self.adj_matrix[current][neighbor] == 1:
                    in_degree[neighbor] -= 1
                    # Assign level only when we enqueue (i.e., in-degree becomes 0)
                    if in_degree[neighbor] == 0:
                        level[neighbor] = current_level + 1
                        queue.append(neighbor)

        level[-1] = current_level + 1  # Set level for output node
        current_level = level[-1]
        result[current_level].append(num_nodes - 1)

        # Convert result to a list of lists sorted by level
        sorted_levels = [result[lvl] for lvl in sorted(result.keys())]
        return sorted_levels, level

    def _random_init(self):
        """Randomly initialize the DAG by adding edges and operations."""
        for i in range(1, self.num_nodes - 1):
            for j in range(i + 1, self.num_nodes - 1):
                if random.random() < 0.5:  # Randomly decide whether to add an edge
                    self.adj_matrix[i, j] = 1
                    self.op_matrix[i][j] = random.choice(self.operations)
        self._connect_input_output()

    def visualize(self):
        """Visualize the DAG using NetworkX and Matplotlib."""
        g = nx.DiGraph()
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if self.adj_matrix[i, j] == 1:
                    g.add_edge(i, j, operation=self.op_matrix[i][j])
        pos = nx.spring_layout(g)
        labels = nx.get_edge_attributes(g, "operation")
        nx.draw(g, pos, with_labels=True, node_color="lightblue", node_size=700)
        nx.draw_networkx_edge_labels(g, pos, edge_labels=labels)
        plt.show(block=False)
        time.sleep(2)  # Keep the plot open for 2 seconds before continuing
        plt.close()    # Close the plot

    def to_mermaid(self, label="DAG"):
        """Convert a NeuralDAG instance to a Mermaid graph representation.

        Args:
            label (str): The label for the graph title.

        Returns:
            str: The Mermaid graph representation of the DAG.
        """
        mermaid_lines = [f"graph TD", f"title {label}"]
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if self.adj_matrix[i, j] == 1:
                    operation = self.op_matrix[i][j] if self.op_matrix[i][j] else "unknown"
                    mermaid_lines.append(f"    {i} -->|{operation}| {j}")
        return "\n".join(mermaid_lines)

    # String representation of the DAG
    def __str__(self):
        """Return a string representation of the NeuralDAG instance."""
        return self.to_mermaid()

    def __repr__(self):
        """Return a json string representation of the NeuralDAG instance."""

        hash = hash_module(self.adj_matrix, self.op_matrix)
        j = {
            hash : {
                "adj_matrix": self.adj_matrix.tolist(),
                "op_matrix": self.op_matrix,
            }
        }
        return json.dumps(j)
