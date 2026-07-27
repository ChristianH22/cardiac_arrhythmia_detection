import os
import json
import numpy as np
import pytest
from ecg_nas.db.json_db import JSONDatabase
from ecg_nas.nas.evolution.cnn.dag import NeuralDAG
from ecg_nas.nas.evolution.cnn.stats import Stats
from ecg_nas.nas.evolution.cnn.operations import get_operation_space
from ecg_nas.utils.graph_util import hash_module

@pytest.fixture
def temp_db_path(tmp_path):
    """Fixture to create a temporary database file."""
    return os.path.join(tmp_path, "test_population.json")


@pytest.fixture
def sample_population():
    """Fixture to create a sample population of NeuralDAGs."""
    population = []
    for i in range(3):
        # Use get_operation_space to create the operation space properly
        operation_space = get_operation_space(
            "ECG_1x3_1",
            activation="relu6",
            length=3,
            exp_factor=2,
            init_chan=16,
            data_channels=1,
            drop_skip=False
        )

        dag = NeuralDAG(
            num_nodes=4,
            rand_init=False,
            operation_space=operation_space,  # Pass the operation space object
        )
        dag.adj_matrix = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 0]
        ], dtype=int)
        dag.op_matrix = [[None for _ in range(4)] for _ in range(4)]
        for row in range(4):
            for col in range(4):
                if dag.adj_matrix[row][col] == 1:
                    dag.op_matrix[row][col] = f"op{col + 1}"  # Assign operations based on column index
        dag.fitness = i * 0.1  # Assign fitness scores 0.0, 0.1, 0.2
        population.append(dag)
    return population


def test_initialize_database(temp_db_path):
    """Test that the database initializes correctly with version info."""
    db = JSONDatabase(temp_db_path)
    assert os.path.exists(temp_db_path), "Database file should be created."
    with open(temp_db_path, "r") as f:
        data = json.load(f)
    assert "version" in data, "Database should include version information."
    assert data["version"] == JSONDatabase.CURRENT_VERSION, "Database should use current version."
    assert data["models"] == [], "Database should initialize with an empty models list."


def test_save_population(temp_db_path, sample_population):
    """Test saving a population to the database with additional parameters."""
    # Create mock configurations and stats
    evolution_config = {
        "population": 5,
        "cycles": 10,
        "sample_size": 2,
        "crossover": True,
        "seed": 123,
        "length": 3,
        "exp_factor": 2,
        "init_chan": 16,
        "data_channels": 1,
        "drop_skip": False,
        "mermaid_path": "graphs.md"
    }

    nas_config = {
        "num_nodes": 4,
        "operation_space": "ECG_1x3_1",
        "activation": "relu6"
    }

    stats = Stats(
        best_fitness=0.8,
        avg_fitness=0.6,
        retry_mutation=3,
        retry_init=1,
        duplicate_models=2,
        mutation_new_edges=4,
        mutation_removed_edges=2,
        mutation_changed_ops=5
    )

    # Save population with additional parameters
    db = JSONDatabase(temp_db_path)
    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    # Verify saved data
    with open(temp_db_path, "r") as f:
        data = json.load(f)

    assert "version" in data, "Saved data should include version."
    assert data["version"] == JSONDatabase.CURRENT_VERSION, "Version should match current version."
    assert data["evolution_config"] == evolution_config, "Evolution config should match."
    assert data["nas_config"] == nas_config, "NAS config should match."
    assert data["evolution_stats"]["best_fitness"] == stats.best_fitness, "Stats best fitness should match."
    assert data["evolution_stats"]["avg_fitness"] == stats.avg_fitness, "Stats average fitness should match."

    models = data["models"]
    assert len(models) == len(sample_population), "Saved population size should match."
    for i, dag_data in enumerate(models):
        assert dag_data["adj_matrix"] == sample_population[i].adj_matrix.tolist(), \
            f"Adjacency matrix mismatch for model {i}."
        assert dag_data["op_matrix"] == sample_population[i].op_matrix, \
            f"Operation matrix mismatch for model {i}."
        assert dag_data["fitness"] == sample_population[i].fitness, \
            f"Fitness mismatch for model {i}."


def test_load_population(temp_db_path, sample_population):
    """Test loading a population from the database."""
    # Create mock configurations and stats
    evolution_config = {
        "population": 5,
        "cycles": 10,
        "sample_size": 2,
        "crossover": True,
        "seed": 123,
        "length": 3,
        "exp_factor": 2,
        "init_chan": 16,
        "data_channels": 1,
        "drop_skip": False,
        "mermaid_path": "graphs.md"
    }

    nas_config = {
        "num_nodes": 4,
        "operation_space_name": "ECG_1x3_1",
        "activation": "relu6"
    }

    stats = Stats(
        best_fitness=0.8,
        avg_fitness=0.6,
        retry_mutation=3,
        retry_init=1,
        duplicate_models=2,
        mutation_new_edges=4,
        mutation_removed_edges=2,
        mutation_changed_ops=5
    )

    db = JSONDatabase(temp_db_path)
    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    loaded_population = db.load_population()
    assert len(loaded_population) == len(sample_population), "Loaded population size should match."

    for i, dag in enumerate(loaded_population):
        np.testing.assert_array_equal(dag.adj_matrix, sample_population[i].adj_matrix)
        assert dag.op_matrix == sample_population[i].op_matrix, f"Operation matrix mismatch for model {i}."
        assert dag.fitness == sample_population[i].fitness, f"Fitness mismatch for model {i}."


def test_filter_population(temp_db_path, sample_population):
    """Test filtering the population based on fitness scores."""
    # Create mock configurations and stats
    evolution_config = {
        "population": 5,
        "cycles": 10,
        "sample_size": 2,
        "crossover": True,
        "seed": 123,
        "length": 3,
        "exp_factor": 2,
        "init_chan": 16,
        "data_channels": 1,
        "drop_skip": False,
        "mermaid_path": "graphs.md"
    }

    nas_config = {
        "num_nodes": 4,
        "operation_space_name": "ECG_1x3_1",
        "activation": "relu6"
    }

    stats = Stats(
        best_fitness=0.8,
        avg_fitness=0.6,
        retry_mutation=3,
        retry_init=1,
        duplicate_models=2,
        mutation_new_edges=4,
        mutation_removed_edges=2,
        mutation_changed_ops=5
    )

    db = JSONDatabase(temp_db_path)
    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    filtered_population = db.filter_population(min_fitness=0.1, max_fitness=0.2)
    assert len(filtered_population) == 2, "Filtered population size should match."
    assert all(0.1 <= dag.fitness <= 0.2 for dag in filtered_population), "Filtered fitness scores should be within range."


def test_deserialize_dag(temp_db_path, sample_population):
    """Test deserialization of a single DAG."""
    # Create mock configurations and stats
    evolution_config = {
        "population": 5,
        "cycles": 10,
        "sample_size": 2,
        "crossover": True,
        "seed": 123,
        "length": 3,
        "exp_factor": 2,
        "init_chan": 16,
        "data_channels": 1,
        "drop_skip": False,
        "mermaid_path": "graphs.md"
    }

    nas_config = {
        "num_nodes": 4,
        "operation_space_name": "ECG_1x3_1",
        "activation": "relu6"
    }

    stats = Stats(
        best_fitness=0.8,
        avg_fitness=0.6,
        retry_mutation=3,
        retry_init=1,
        duplicate_models=2,
        mutation_new_edges=4,
        mutation_removed_edges=2,
        mutation_changed_ops=5
    )

    db = JSONDatabase(temp_db_path)
    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    with open(temp_db_path, "r") as f:
        serialized_data = json.load(f)
        serialized_population = serialized_data["models"]

    # Create the operation space for deserialization
    operation_space = get_operation_space(
        nas_config["operation_space_name"],
        activation=nas_config["activation"],
        length=evolution_config["length"],
        exp_factor=evolution_config["exp_factor"],
        init_chan=evolution_config["init_chan"],
        data_channels=evolution_config["data_channels"],
        drop_skip=evolution_config["drop_skip"]
    )

    for i, dag_data in enumerate(serialized_population):
        dag = db._deserialize_dag(
            dag_data,
            num_nodes=nas_config["num_nodes"],
            operation_space=operation_space
        )
        np.testing.assert_array_equal(dag.adj_matrix, sample_population[i].adj_matrix)
        assert dag.op_matrix == sample_population[i].op_matrix, f"Operation matrix mismatch for model {i}."
        assert dag.fitness == sample_population[i].fitness, f"Fitness mismatch for model {i}."


def test_save_population_with_config(temp_db_path, sample_population):
    """Test saving a population with configuration and stats."""
    # Create a mock evolution configuration
    evolution_config = {
        "population": 10,
        "cycles": 20,
        "sample_size": 3,
        "crossover": True,
        "seed": 42,
        "drop_skip": False,
        "mermaid_path": "graphs.md"
    }

    # Create a mock NAS configuration
    nas_config = {
        "num_nodes": 4,
        "operation_space_name": "ECG_1x3_1",
        "activation": "relu6"
    }

    # Create mock evolution stats
    stats = Stats(
        best_fitness=0.9,
        avg_fitness=0.7,
        retry_mutation=5,
        retry_init=2,
        duplicate_models=3,
        mutation_new_edges=10,
        mutation_removed_edges=5,
        mutation_changed_ops=8
    )

    # Save to database
    db = JSONDatabase(temp_db_path)
    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    # Verify that the data was saved correctly
    with open(temp_db_path, "r") as f:
        data = json.load(f)

    assert data["version"] == JSONDatabase.CURRENT_VERSION
    assert data["evolution_config"] == evolution_config
    assert data["nas_config"] == nas_config

    # Stats should be stored as a dictionary
    assert data["evolution_stats"]["best_fitness"] == 0.9
    assert data["evolution_stats"]["avg_fitness"] == 0.7
    assert data["evolution_stats"]["retry_mutation"] == 5

    # Models should still be saved
    assert len(data["models"]) == len(sample_population)

    # Check that we can retrieve the stored configs
    retrieved_evolution_config = db.get_evolution_config()
    retrieved_nas_config = db.get_nas_config()
    retrieved_stats = db.get_evolution_stats()

    assert retrieved_evolution_config == evolution_config
    assert retrieved_nas_config == nas_config
    assert retrieved_stats.best_fitness == stats.best_fitness
    assert retrieved_stats.avg_fitness == stats.avg_fitness


def test_load_database(temp_db_path, sample_population):
    """Test loading the entire database content."""
    db = JSONDatabase(temp_db_path)

    # Add configuration and stats to the database
    evolution_config = {
        "population": 10,
        "cycles": 20,
        "length": 3,
        "exp_factor": 2,
        "init_chan": 16,
        "data_channels": 1,
        "drop_skip": False
    }
    nas_config = {
        "num_nodes": 4,
        "operation_space_name": "ECG_1x3_1",
        "activation": "relu6"
    }
    stats = Stats(best_fitness=0.8, avg_fitness=0.5)

    db.save_population(
        population=sample_population,
        evolution_config=evolution_config,
        nas_config=nas_config,
        evolution_stats=stats
    )

    # Load the database content
    db_content = db.load_database()

    # Verify database content
    assert db_content["version"] == JSONDatabase.CURRENT_VERSION, "Version should match."
    assert db_content["evolution_config"] == evolution_config, "Evolution config should match."
    assert db_content["nas_config"] == nas_config, "NAS config should match."
    assert db_content["evolution_stats"]["best_fitness"] == stats.best_fitness, "Stats should match."
    assert len(db_content["models"]) == len(sample_population), "Population size should match."

    # Test that old method still works
    loaded_population = db.load_population()
    assert len(loaded_population) == len(sample_population), "load_population should still work correctly."


def test_save_load_with_parameters(temp_db_path):
    """Test saving and loading DAGs with the NetworkSearchSpace parameters."""
    # Create evolution config with the parameters
    evolution_config = {
        "population": 10,
        "cycles": 5,
        "sample_size": 3,
        "length": 4,
        "exp_factor": 3,
        "init_chan": 32,
        "data_channels": 12,
        "drop_skip": False
    }

    # Create NAS config with parameters
    nas_config = {
        "num_nodes": 6,
        "operation_space_name": "ECG_1x5_3",
        "activation": "gelu"
    }

    operation_space = get_operation_space(
        nas_config["operation_space_name"],
        activation=nas_config["activation"],
        length=evolution_config["length"],
        exp_factor=evolution_config["exp_factor"],
        init_chan=evolution_config["init_chan"],
        data_channels=evolution_config["data_channels"],
        drop_skip=evolution_config["drop_skip"]
    )

    # Create a sample DAG with custom parameters
    dag = NeuralDAG(
        num_nodes=6,
        operation_space=operation_space,
    )
    dag.fitness = 0.95

    # Save to database
    db = JSONDatabase(temp_db_path)
    db.save_population([dag], evolution_config=evolution_config, nas_config=nas_config)

    # Load from database
    loaded_population = db.load_population()
    assert len(loaded_population) == 1

    # Check that parameters were preserved
    loaded_dag = loaded_population[0]
    assert loaded_dag.num_nodes == 6
    assert loaded_dag.fitness == 0.95
