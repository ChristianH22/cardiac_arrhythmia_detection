from ecg_nas.db import json_db
import pytest
import numpy as np
from copy import deepcopy
from unittest.mock import patch, MagicMock
from ecg_nas.nas.evolution.cnn.evolution import Evolution, NeuralDAG
from ecg_nas.utils.graph_util import is_full_dag
import random
import os
import json
import pathlib

test_db_path = None
test_dataset_path = None
test_mermaid_path = None

@pytest.fixture
def evolution_instance():
    """
    Fixture to create an instance of the Evolution class.

    Returns:
        Evolution: An initialized Evolution instance with default test parameters.
    """

    # Use test directory for the database at the root of the project (look for pyproject.toml)
    global test_db_path, test_dataset_path, test_mermaid_path
    root_dir = None
    current_dir = pathlib.Path(__file__).resolve()
    for parent in current_dir.parents:
        # check if the parent directory contains pyproject.toml
        toml_path = os.path.join(parent, "pyproject.toml")
        root_dir = parent
        if os.path.exists(toml_path):
            test_db_path = os.path.join(parent, "build", "tests", "test_db.json")
            test_dataset_path = os.path.join(parent, "build", "tests", "dataset")
            test_mermaid_path = os.path.join(parent, "build", "tests", "mermaid.md")
            break
    if test_db_path is None:
        raise FileNotFoundError("Could not find test database path.")

    # Create the tests directory if it doesn't exist
    # Get full path to tests directory (not just the directory name)
    test_db_dir = os.path.join(root_dir, "build", "tests")
    os.makedirs(test_db_dir, exist_ok=True)

    return Evolution(
        population_size=5,
        cycles=10,
        sample_size=3,
        op_space_name="ECG_1x5_3",  # Provide a valid operation space
        init_chan=16,  # Add default init_chan value
        activation="relu6",  # Add default activation value
        num_nodes=5,  # Add default num_nodes value
        exp_factor=2,  # Add default exp_factor value
        json_db_path=test_db_path,  # Use the test database path
        seed=42,
        dataset_path=os.path.join(test_db_dir, "dataset"),
        mermaid_path=os.path.join(test_db_dir, "mermaid.md"),
        crossover=True,
        length=5
    )


@pytest.fixture
def mock_operation_space():
    """Create a mock NetworkSearchSpace for testing."""
    mock_space = MagicMock()
    mock_space.op_search_space = ["op1", "op2", "op3"]
    mock_space.activation_name = "relu6"
    mock_space.length = 3
    mock_space.exp_factor = 2
    mock_space.init_chan = 16
    mock_space.data_channels = 1
    return mock_space


@pytest.fixture
def simple_dag(mock_operation_space):
    """Create a simple test DAG with predefined structure."""
    dag = NeuralDAG(num_nodes=5, rand_init=False, operation_space=mock_operation_space)

    # Set up a simple DAG structure (inner nodes only)
    # Node 1 connects to nodes 2 and 3
    # Node 2 connects to node 3
    dag.adj_matrix[1, 2] = 1
    dag.adj_matrix[1, 3] = 1
    dag.adj_matrix[2, 3] = 1

    # Add operations
    dag.op_matrix[1][2] = "op1"
    dag.op_matrix[1][3] = "op2"
    dag.op_matrix[2][3] = "op3"

    return dag


def test_initialization(evolution_instance):
    """Test the initialization of the Evolution class."""
    assert evolution_instance.population_size == 5
    assert evolution_instance.cycles == 10
    assert evolution_instance.sample_size == 3
    assert evolution_instance.population == []
    assert evolution_instance.history == []
    # Test default values for new parameters
    assert evolution_instance.num_nodes == 5
    assert evolution_instance.activation == "relu6"
    assert evolution_instance.operation_space_name == "ECG_1x5_3"


def test_custom_initialization():
    """Test the initialization with custom parameters."""
    evolution = Evolution(
        population_size=8,
        cycles=15,
        sample_size=4,
        op_space_name="ECG_1x5_3",
        activation="gelu",
        num_nodes=7,
        init_chan=16,
        exp_factor=2,
        json_db_path=test_db_path,
        seed=42,
        dataset_path=test_dataset_path,
        mermaid_path=test_mermaid_path,
        crossover=True,
        length=5
    )
    assert evolution.population_size == 8
    assert evolution.cycles == 15
    assert evolution.sample_size == 4
    assert evolution.operation_space_name == "ECG_1x5_3"
    assert evolution.activation == "gelu"
    assert evolution.num_nodes == 7
    assert evolution.init_chan == 16
    assert evolution.exp_factor == 2
    assert evolution.json_db_path == test_db_path
    assert evolution.seed == 42
    assert evolution.dataset_path == test_dataset_path
    assert evolution.mermaid_path == test_mermaid_path
    assert evolution.crossover is True


def test_evaluate_fitness(evolution_instance, mock_operation_space):
    """Test the evaluate_fitness method."""
    # Create operation search space
    dag = NeuralDAG(num_nodes=5, operation_space=mock_operation_space)
    fitness = evolution_instance.evaluate_fitness(dag)
    assert 0 <= fitness <= 1  # Fitness should be a random float between 0 and 1


def test_tournament_selection(evolution_instance, mock_operation_space):
    """Test the tournament_selection method."""
    # Create a mock population
    population = [NeuralDAG(num_nodes=5, operation_space=mock_operation_space) for _ in range(5)]
    for i, dag in enumerate(population):
        dag.fitness = i * 0.2  # Assign fitness scores (0.0, 0.2, 0.4, 0.6, 0.8)

    # Perform tournament selection
    selected_parent = evolution_instance.tournament_selection(population)

    # Ensure the selected parent is in the population
    assert selected_parent in population

    # Weak check: Ensure the selected parent is not the one with the minimum fitness
    sampled_candidates = random.sample(population, evolution_instance.sample_size)
    assert selected_parent.fitness != min([candidate.fitness for candidate in sampled_candidates])


def test_mutate(evolution_instance, mock_operation_space):
    """Test the mutate method."""
    dag = NeuralDAG(num_nodes=5, operation_space=mock_operation_space)
    original_adj_matrix = deepcopy(dag.adj_matrix)
    original_op_matrix = deepcopy(dag.op_matrix)
    dag.mutate()

    # Ensure the adjacency matrix has changed after mutation
    assert not (dag.adj_matrix == original_adj_matrix).all() or \
           not (dag.op_matrix == original_op_matrix)


@patch("ecg_nas.nas.evolution.cnn.evolution.Evolution.evaluate_fitness", return_value=0.5)
@patch("ecg_nas.nas.evolution.cnn.operations.get_operation_space", return_value=MagicMock())
def test_evolve(mock_get_operation_space, mock_evaluate_fitness, evolution_instance):
    """
    Test the evolve method of the Evolution class.

    Args:
        mock_get_operation_space: Mocked get_operation_space function.
        mock_evaluate_fitness: Mocked evaluate_fitness method.
        evolution_instance: The Evolution instance fixture.
    """
    # Configure the mock to return a valid operation space
    mock_operation_space = MagicMock()
    mock_operation_space.activation_name = evolution_instance.activation
    mock_operation_space.op_search_space = ["op1", "op2", "op3"]
    mock_get_operation_space.return_value = mock_operation_space

    # Execute the method being tested
    evolution_instance.evolve()

    # Ensure the population and history are populated
    assert len(evolution_instance.population) == evolution_instance.population_size, \
        f"Population size should be {evolution_instance.population_size} but got {len(evolution_instance.population)}"
    assert len(evolution_instance.history) >= evolution_instance.population_size, \
        f"History size should be >= {evolution_instance.population_size} but got {len(evolution_instance.history)}"

    # Ensure the population contains DAGs with fitness
    for dag in evolution_instance.population:
        assert isinstance(dag, NeuralDAG), f"Expected NeuralDAG instance but got {type(dag)}"
        assert 0 <= dag.fitness <= 1, f"Fitness should be between 0 and 1 but got {dag.fitness}"


@patch("ecg_nas.nas.evolution.cnn.operations.get_operation_space")  # Fix the patch target
def test_save_mermaid_graphs(mock_get_operation_space, evolution_instance, tmp_path):
    """
    Test the save_mermaid_graphs method.

    Args:
        mock_get_operation_space: Mocked get_operation_space function.
        evolution_instance: The Evolution instance fixture.
        tmp_path: Pytest fixture providing a temporary directory.
    """
    # Configure the mock to return a valid operation space
    mock_operation_space = MagicMock()
    mock_operation_space.activation_name = evolution_instance.activation
    mock_operation_space.op_search_space = ["op1", "op2", "op3"]
    mock_get_operation_space.return_value = mock_operation_space

    # Create mock history
    dag1 = NeuralDAG(num_nodes=5, operation_space=mock_operation_space)
    dag2 = NeuralDAG(num_nodes=5, operation_space=mock_operation_space)
    dag1.fitness = 0.8
    dag2.fitness = 0.9
    evolution_instance.history = [dag1, dag2]

    # Save graphs to a temporary file
    output_file = tmp_path / "evolution_mermaid.md"
    evolution_instance.save_mermaid_graphs(filename=output_file)

    # Ensure the file is created and contains Mermaid syntax
    assert output_file.exists(), f"Output file {output_file} does not exist"
    with open(output_file, "r") as f:
        content = f.read()
        assert "```mermaid" in content, "Mermaid syntax not found in output file"
        assert "Generation 0" in content, "Generation 0 not found in output file"
        assert "Generation 1" in content, "Generation 1 not found in output file"


@patch("ecg_nas.nas.evolution.cnn.evolution.Evolution.evaluate_fitness", return_value=0.5)
@patch("ecg_nas.nas.evolution.cnn.operations.get_operation_space")
def test_run_with_db_save(mock_get_operation_space, mock_evaluate_fitness, evolution_instance):
    """Test the run method with database saving functionality."""
    # Configure the mock to return a valid operation space
    mock_operation_space = MagicMock()
    mock_operation_space.activation_name = evolution_instance.activation
    mock_operation_space.op_search_space = ["op1", "op2", "op3"]
    mock_get_operation_space.return_value = mock_operation_space

    # Delete the test database file if it exists
    if os.path.exists(test_db_path):
        os.remove(test_db_path)

    # Run the evolution
    evolution_instance.run()

    # Check that the database file was created
    assert os.path.exists(test_db_path), f"Database file {test_db_path} not created"

    # Check the contents of the saved file
    with open(test_db_path, "r") as f:
        data = json.load(f)

    # Check that all required fields are present
    assert "version" in data
    assert "evolution_config" in data
    assert "nas_config" in data
    assert "evolution_stats" in data
    assert "models" in data

    # Check that configuration was saved correctly
    assert data["evolution_config"]["population"] == evolution_instance.population_size
    assert data["evolution_config"]["cycles"] == evolution_instance.cycles
    assert data["evolution_config"]["sample_size"] == evolution_instance.sample_size
    assert data["evolution_config"]["init_chan"] == evolution_instance.init_chan
    assert data["evolution_config"]["exp_factor"] == evolution_instance.exp_factor
    assert data["evolution_config"]["seed"] == evolution_instance.seed
    assert data["evolution_config"]["mermaid_path"] == evolution_instance.mermaid_path
    assert data["evolution_config"]["length"] == evolution_instance.length
    assert data["evolution_config"]["dataset_path"] == evolution_instance.dataset_path
    assert data["evolution_config"]["crossover"] == evolution_instance.crossover


    # Check that NAS configuration was saved correctly
    assert data["nas_config"]["num_nodes"] == evolution_instance.num_nodes
    assert data["nas_config"]["operation_space_name"] == evolution_instance.operation_space_name  # Changed from op_space_name
    assert data["nas_config"]["activation"] == evolution_instance.activation

    # Check that the population was saved
    assert len(data["models"]) == evolution_instance.population_size


def test_neural_dag_with_custom_nodes(evolution_instance):
    """Test NeuralDAG initialization with custom number of nodes."""
    mock_operation_space = MagicMock()
    mock_operation_space.activation_name = evolution_instance.activation
    mock_operation_space.op_search_space = ["op1", "op2", "op3"]
    mock_operation_space.length = 3
    mock_operation_space.exp_factor = 2
    mock_operation_space.init_chan = 16
    mock_operation_space.data_channels = 1
    dag = NeuralDAG(num_nodes=7, operation_space=mock_operation_space)
    assert dag.num_nodes == 7
    assert dag.adj_matrix.shape == (7, 7)
    assert len(dag.op_matrix) == 7
    assert all(len(row) == 7 for row in dag.op_matrix)

def test_disconnect_input_output(simple_dag):
    """Test that _disconnect_input_output correctly removes all input/output connections."""
    # First connect the input/output nodes
    simple_dag._connect_input_output()

    # Then disconnect them
    simple_dag._disconnect_input_output()

    # Check input node connections (row 0)
    assert np.sum(simple_dag.adj_matrix[0, :]) == 0, \
        f"Input node should have no outgoing connections, but found {np.sum(simple_dag.adj_matrix[0, :])}"

    # Check output node connections (column n-1)
    assert np.sum(simple_dag.adj_matrix[:, 4]) == 0, \
        f"Output node should have no incoming connections, but found {np.sum(simple_dag.adj_matrix[:, 4])}"

    # Check that operations to/from input/output are None
    assert all(simple_dag.op_matrix[0][j] is None for j in range(5)), \
        "Operations from input node should all be None"

    assert all(simple_dag.op_matrix[i][4] is None for i in range(5)), \
        "Operations to output node should all be None"


def test_connect_input_output(simple_dag):
    """Test that _connect_input_output correctly adds connections to source and sink nodes."""
    # First disconnect any existing input/output connections
    simple_dag._disconnect_input_output()

    # Then connect input/output
    simple_dag._connect_input_output()

    # Check that node 1 (which has no incoming edges from inner nodes)
    # is connected from input
    assert simple_dag.adj_matrix[0, 1] == 1, \
        "Node 1 should be connected from input node"

    # Check that node 3 (which has no outgoing edges to inner nodes)
    # is connected to output
    assert simple_dag.adj_matrix[3, 4] == 1, \
        "Node 3 should be connected to output node"

    # Check operations are assigned
    assert simple_dag.op_matrix[0][1] is not None, \
        "Operation from input to node 1 should not be None"

    assert simple_dag.op_matrix[3][4] is not None, \
        "Operation from node 3 to output should not be None"


def test_mutate_with_reconnection(simple_dag):
    """Test that mutation with reconnection properly maintains input/output connections."""
    # First ensure input/output connections exist
    simple_dag._connect_input_output()

    # Store the original adjacency matrix
    original_adj_matrix = deepcopy(simple_dag.adj_matrix)

    # Mock the is_full_dag function to always return True for testing simplicity
    with patch("ecg_nas.nas.evolution.cnn.evolution.is_full_dag", return_value=True):
        # Force a reconnection by removing an edge
        simple_dag.adj_matrix[1, 3] = 0
        simple_dag.op_matrix[1][3] = None

        # Apply mutation with reconnection
        simple_dag._disconnect_input_output()
        simple_dag._connect_input_output()

    # Check that node 3 is now connected to output
    assert simple_dag.adj_matrix[3, 4] == 1, \
        "After mutation and reconnection, node 3 should be connected to output"

    # Verify that the input/output connection logic has changed something
    assert not np.array_equal(original_adj_matrix, simple_dag.adj_matrix), \
        "Adjacency matrix should be different after mutation and reconnection"


def test_crossover_connections(simple_dag, mock_operation_space):
    """Test that crossover properly connects the child DAG to input and output."""
    # Create a second parent with a different structure
    other_parent = NeuralDAG(num_nodes=5, rand_init=False, operation_space=mock_operation_space)

    # Set up a different DAG structure
    # Node 1 connects to node 3
    # Node 2 connects to node 3
    other_parent.adj_matrix[1, 3] = 1
    other_parent.adj_matrix[2, 3] = 1

    # Add operations
    other_parent.op_matrix[1][3] = "op2"
    other_parent.op_matrix[2][3] = "op3"

    # Connect input/output for both parents
    simple_dag._connect_input_output()
    other_parent._connect_input_output()

    # Perform crossover
    child = simple_dag.crossover(other_parent)

    # Check that child has proper input connections
    has_input_connections = np.sum(child.adj_matrix[0, :]) > 0
    assert has_input_connections, \
        "Child DAG should have connections from input node"

    # Check that child has proper output connections
    has_output_connections = np.sum(child.adj_matrix[:, 4]) > 0
    assert has_output_connections, \
        "Child DAG should have connections to output node"

    # Check that source nodes are connected from input
    for i in range(1, 4):
        if np.sum(child.adj_matrix[1:4, i]) == 0:  # No incoming edges from inner nodes
            assert child.adj_matrix[0, i] == 1, \
                f"Source node {i} should be connected from input"

    # Check that sink nodes are connected to output
    for i in range(1, 4):
        if np.sum(child.adj_matrix[i, 1:4]) == 0:  # No outgoing edges to inner nodes
            assert child.adj_matrix[i, 4] == 1, \
                f"Sink node {i} should be connected to output"


def test_end_to_end_dag_validity(mock_operation_space):
    """Test end-to-end that a randomly initialized DAG maintains valid IO connections."""
    # Create a DAG with random initialization
    dag = NeuralDAG(num_nodes=5, rand_init=True, operation_space=mock_operation_space)

    # Check existence of at least one path from input to output
    # For this test, we'll use graph traversal
    node_queue = [0]  # Start at input node
    visited = {0}
    found_output_path = False

    while node_queue and not found_output_path:
        current = node_queue.pop(0)

        # Check all possible neighbors
        for neighbor in range(dag.num_nodes):
            if dag.adj_matrix[current, neighbor] == 1:
                if neighbor == dag.num_nodes - 1:
                    found_output_path = True
                    break
                if neighbor not in visited:
                    visited.add(neighbor)
                    node_queue.append(neighbor)

    assert found_output_path, \
        "There should be at least one path from input node to output node"

    # Check that source nodes (no incoming edges from inner nodes) are connected from input
    for i in range(1, dag.num_nodes - 1):
        if np.sum(dag.adj_matrix[1:dag.num_nodes-1, i]) == 0:
            assert dag.adj_matrix[0, i] == 1, \
                f"Source node {i} should be connected from input"

    # Check that sink nodes (no outgoing edges to inner nodes) are connected to output
    for i in range(1, dag.num_nodes - 1):
        if np.sum(dag.adj_matrix[i, 1:dag.num_nodes-1]) == 0:
            assert dag.adj_matrix[i, dag.num_nodes-1] == 1, \
                f"Sink node {i} should be connected to output"


def test_node_indegree_calculation(mock_operation_space):
    """Test that node indegree is calculated correctly when connecting to input."""
    # Create a DAG with no random initialization
    dag = NeuralDAG(num_nodes=5, rand_init=False, operation_space=mock_operation_space)

    # Add one edge: node 1 -> node 2
    dag.adj_matrix[1, 2] = 1
    dag.op_matrix[1][2] = "op1"

    # Connect input/output
    dag._connect_input_output()

    # Node 1 should be connected from input (indegree = 0 from inner nodes)
    assert dag.adj_matrix[0, 1] == 1, \
        "Node 1 should be connected from input node as it has no incoming edges"

    # Node 2 should not be connected from input (indegree > 0 from inner nodes)
    assert dag.adj_matrix[0, 2] == 0, \
        "Node 2 should not be connected from input node as it has incoming edges"


def test_node_outdegree_calculation(mock_operation_space):
    """Test that node outdegree is calculated correctly when connecting to output."""
    # Create a DAG with no random initialization
    dag = NeuralDAG(num_nodes=5, rand_init=False, operation_space=mock_operation_space)

    # Add one edge: node 1 -> node 2
    dag.adj_matrix[1, 2] = 1
    dag.op_matrix[1][2] = "op1"

    # Connect input/output
    dag._connect_input_output()

    # Node 2 should be connected to output (outdegree = 0 to inner nodes)
    assert dag.adj_matrix[2, 4] == 1, \
        "Node 2 should be connected to output node as it has no outgoing edges"

    # Node 1 should not be connected to output (outdegree > 0 to inner nodes)
    assert dag.adj_matrix[1, 4] == 0, \
        "Node 1 should not be connected to output node as it has outgoing edges"


def test_neural_dag_operation_space_parameters(mock_operation_space):
    """Test that NeuralDAG correctly handles NetworkSearchSpace parameters."""
    dag = NeuralDAG(
        num_nodes=6,
        operation_space=mock_operation_space,
    )

    # Check that parameters were stored correctly
    assert dag.num_nodes == 6

    # Check that the operation space was created with these parameters
    assert dag.operation_space.length == 3
    assert dag.operation_space.exp_factor == 2
    assert dag.operation_space.init_chan == 16
    assert dag.operation_space.activation_name == "relu6"
    assert dag.operation_space.data_channels == 1
