from dataclasses import dataclass
import numpy as np
import random
import logging
import traceback
from ecg_nas.utils.graph_util import is_full_dag, hash_module
from ecg_nas.nas.evolution.cnn.operations import get_operation_space
from ecg_nas.nas.evolution.cnn.dag import NeuralDAG
from ecg_nas.nas.evolution.cnn.stats import log_stats, get_stats
from ecg_nas.db.json_db import JSONDatabase

stats = get_stats()
logger = logging.getLogger()

def log_population(population, generation):
    logger.info(f"Generation {generation} population:")
    for i, dag in enumerate(population):
        logger.info(f"  Candidate {i+1}: Fitness = {dag.fitness:.4f}")
        logger.info("```mermaid")
        logger.info(dag.to_mermaid(label=f"Generation {generation} DAG {i+1}"))
        logger.info("```")

class Evolution:
    """A class implementing the Aging Evolution algorithm for neural architecture search.

    This class manages a population of neural architectures represented as DAGs,
    evaluates their fitness, and evolves them over multiple cycles using mutation
    and optional crossover. The evolution process includes tournament selection
    and maintains a history of all architectures for visualization and analysis.
    """
    def __init__(self, population_size: int=10, cycles: int=20, sample_size: int=3, crossover: bool=False,
                 mermaid_path: str=None, seed: int=None, op_space_name: bool=None, activation: str="relu6",
                 num_nodes: int=5, max_edges: int=None, length: int=3, dataset_path: str=None, json_db_path: str=None,
                 init_chan=16, exp_factor=2, data_channels: int=1, drop_skip: bool=False,
                 reduce_spatial: bool=False, reduce_spatial_factor: int=2):
        """Initialize the Evolution class.

        Args:
            population_size (int): The maximum size of the population.
            cycles (int): The number of evolution cycles.
            sample_size (int): The number of candidates for tournament selection.
            crossover (bool): Whether to use crossover during evolution.
            mermaid_path (str, optional): Path to save mermaid graphs.
            seed (int, optional): Random seed for reproducibility.
            op_space_name (str, optional): Operation space to use for evolution.
            activation (str, optional): Activation function to use.
            num_nodes (int, optional): Number of nodes in the DAG. Default is 5.
            max_edges (int, optional): Maximum number of edges allowed in the DAG.
            length (int, optional): Length of the Network. Default is 3 cells.
            dataset_path (str, optional): Path to the dataset for evaluation.
            json_db_path (str, optional): Path to the JSON database for storing results.
            init_chan (int, optional): Initial number of channels. Default is 16.
            exp_factor (int, optional): Expansion factor for the number of channels.
            data_channels (int, optional): Number of data channels in the ECG. Default is 1.
            drop_skip (bool, optional): Whether to drop skip connections on channel mismatch. Default is False.
            reduce_spatial (bool, optional): Whether to reduce spatial dimensions. Default is False.
            reduce_spatial_factor (int, optional): Factor by which to reduce spatial dimensions. Default is 2.
        """
        self.population_size = population_size
        self.cycles = cycles
        self.sample_size = sample_size
        self.population = []
        self.history = []
        self.crossover = crossover
        self.model_hashes = set()  # Track unique model hashes
        self.fitness = 0.0
        self.mermaid_path = mermaid_path
        self.seed = seed
        self.activation = activation
        self.num_nodes = num_nodes
        self.max_edges = max_edges  # TODO: Implement this
        self.length = length
        self.dataset_path = dataset_path
        self.json_db_path = json_db_path
        self.init_chan = init_chan
        self.exp_factor = exp_factor
        self.data_channels = data_channels
        self.drop_skip = drop_skip
        self.reduce_spatial = reduce_spatial
        self.reduce_spatial_factor = reduce_spatial_factor

        self.operation_space_name = op_space_name
        self.operation_space = get_operation_space(op_space_name,
                                                   activation,
                                                   length,
                                                   exp_factor,
                                                   init_chan,
                                                   data_channels,
                                                   drop_skip,
                                                   reduce_spatial,
                                                   reduce_spatial_factor)

        assert(cycles > 0), "Number of cycles must be greater than 0."
        assert(population_size > 0), "Population size must be greater than 0."
        assert(sample_size > 0), "Sample size must be greater than 0."
        assert(op_space_name is not None), "Operation space name must be provided."
        assert(activation is not None), "Activation function must be provided."
        assert(dataset_path is not None), "Dataset path must be provided."
        assert(json_db_path is not None), "JSON database path must be provided."
        assert(init_chan > 0), "Initial channels must be greater than 0."
        assert(exp_factor > 0), "Expansion factor must be greater than 0."
        assert(data_channels > 0), "Data channels must be greater than 0."
        assert(length > 0), "Length must be greater than 0."
        assert(num_nodes >= 3), "Number of nodes must be at least 3."
        assert seed is not None, "Seed must be provided for evolution."
        random.seed(seed)
        np.random.seed(seed)

        logger.info(f"Evolution initialized with population size: {population_size}, cycles: {cycles}, sample size: {sample_size}")
        logger.info(f"Using operation space: {op_space_name}, activation: {activation}, nodes: {num_nodes}, init_chan: {init_chan}")
        logger.info(f"Max edges: {max_edges}, number of cells: {length}, exp_factor: {exp_factor}, dataset path: {dataset_path}")
        logger.info(f"JSON database path: {json_db_path}, data channels: {data_channels}, drop_skip: {drop_skip}")
        logger.info(f"Reduce spatial: {reduce_spatial}, reduce spatial factor: {reduce_spatial_factor}")

    def evaluate_fitness(self, dag):
        """Evaluate the fitness of a DAG.

        Placeholder for actual model evaluation using GSNR Zero-Shot proxy.

        Args:
            dag (NeuralDAG): The DAG to evaluate.

        Returns:
            float: The fitness score.
        """
        # TODO: Synthesize the DAG and evaluate its performance
        dag.fitness = random.uniform(0, 1)  # Placeholder for actual fitness evaluation
        return dag.fitness

    def is_unique_model(self, dag):
        """Check if a model is unique based on its hash.

        Args:
            dag (NeuralDAG): The DAG to check.

        Returns:
            bool: True if the model is unique, False otherwise.
        """
        model_hash = hash_module(dag.adj_matrix, dag.op_matrix)
        if model_hash in self.model_hashes:
            stats.duplicate_models += 1
            return False
        self.model_hashes.add(model_hash)
        return True

    def tournament_selection(self, population):
        """Perform tournament selection to choose a parent.

        Args:
            population (list): List of DAGs with their fitness scores.

        Returns:
            NeuralDAG: The selected parent DAG.
        """
        candidates = random.sample(population, self.sample_size)
        return max(candidates, key=lambda x: x.fitness)

    def evolve(self):
        """Perform the Aging Evolution algorithm."""

        # Initialize population
        while len(self.population) < self.population_size:
            dag = NeuralDAG(
                num_nodes=self.num_nodes,
                operation_space=self.operation_space)
            # Check if the model is unique
            retries = 0
            while not self.is_unique_model(dag):
                dag = NeuralDAG(
                    num_nodes=self.num_nodes,
                    operation_space=self.operation_space)
                retries += 1

            _ = self.evaluate_fitness(dag)
            self.population.append(dag)
            self.history.append(dag)

        # Log the best candidate in the initial population
        best_dag = max(self.population, key=lambda x: x.fitness)
        logger.info(f"Initial population: Best Fitness = {best_dag.fitness:.4f}")
        logger.info("```mermaid")
        logger.info(best_dag.to_mermaid(label=f"Initial Best Architecture (Fitness: {best_dag.fitness:.4f})"))
        logger.info("```")

        # Evolve for the specified number of cycles
        for cycle in range(self.cycles):
            # Select parent using tournament selection
            parent = self.tournament_selection(self.population)

            # Mutate the parent to create a child (crossover is off by default)
            # Throw away any DAGs which are not full or are duplicates
            valid_child = False
            while not valid_child:
                child = parent.crossover(self.tournament_selection(self.population)) if self.crossover else parent.clone()
                child.mutate()
                if is_full_dag(child.adj_matrix) and self.is_unique_model(child):
                    valid_child = True

            _ = self.evaluate_fitness(child)

            # Add child to population and history
            self.population.append(child)
            self.history.append(child)

            # Remove the oldest individual from the population
            self.population.pop(0)

            # Log the best candidate in the current cycle
            assert(len(self.population) == self.population_size), f"Population size should be {self.population_size} but is {len(self.population)}"
            best_dag = max(self.population, key=lambda x: x.fitness)
            logger.info(f"Cycle {cycle + 1}/{self.cycles}: Best Fitness = {best_dag.fitness:.4f}")

            # Log the best architecture as a mermaid graph for each cycle
            logger.info("```mermaid")
            logger.info(best_dag.to_mermaid(label=f"Cycle {cycle + 1} Best Architecture (Fitness: {best_dag.fitness:.4f})"))
            logger.info("```")

        # Save all Mermaid graphs to a Markdown file
        self.save_mermaid_graphs()

    def save_mermaid_graphs(self, filename=None):
        """Save all Mermaid graph definitions to a Markdown file.

        Args:
            filename (str, optional): The name of the file to save the graphs.
                If None, use the mermaid_path from initialization.
        """
        if filename is None and self.mermaid_path is not None:
            filename = self.mermaid_path
        elif filename is None:
            filename = "evolution_mermaid.md"

        with open(filename, "w") as f:
            for idx, dag in enumerate(self.history):
                f.write(f"### Generation {idx}: Fitness {dag.fitness}\n")
                f.write("```mermaid\n")
                f.write(dag.to_mermaid(label=f"Generation {idx}"))
                f.write("\n```\n\n")

    def run(self):
        """Run the evolution process and store results in JSON database."""
        try:
            logger.info("Starting evolution...")
            logger.info(f"Using operation space: {self.operation_space_name} with activation: {self.activation}")
            logger.info(f"Number of nodes in DAG: {self.num_nodes}")
            self.evolve()
            logger.info("Evolution completed successfully!")

            # Get the best architecture
            best_dag = max(self.history, key=lambda x: x.fitness)
            stats.best_fitness = best_dag.fitness
            stats.avg_fitness = np.mean([dag.fitness for dag in self.history])

            # Log statistics
            log_stats(stats)

            # Log evolution configuration
            logger.info("Evolution configuration:")
            logger.info(f"  Population size: {self.population_size}")
            logger.info(f"  Cycles: {self.cycles}")
            logger.info(f"  Sample size: {self.sample_size}")
            logger.info(f"  Crossover: {self.crossover}")
            logger.info(f"  Seed: {self.seed}")
            logger.info(f"  Length: {self.length}")
            logger.info(f"  Dataset path: {self.dataset_path}")
            logger.info(f"  Initial channels: {self.init_chan}")
            logger.info(f"  Mermaid graph log: {self.mermaid_path}")
            logger.info(f"  JSON database path: {self.json_db_path}")
            logger.info(f"  Expansion factor: {self.exp_factor}")
            logger.info(f"  Data channels: {self.data_channels}")
            logger.info(f"  Drop skip connections: {self.drop_skip}")
            logger.info(f"  Reduce spatial dimensions: {self.reduce_spatial}")
            logger.info(f"  Spatial reduction factor: {self.reduce_spatial_factor}")

            # Log NAS configuration
            logger.info("NAS configuration:")
            logger.info(f"  Number of nodes: {self.num_nodes}")
            logger.info(f"  Operation space name: {self.operation_space_name}")
            logger.info(f"  Activation: {self.activation}")
            logger.info(f"  Max edges: {self.max_edges}")

            # Log top 3 candidates in mermaid format
            top_candidates = sorted(self.population, key=lambda x: x.fitness, reverse=True)[:3]
            logger.info("Top 3 candidates:")
            for i, dag in enumerate(top_candidates):
                logger.info(f"Candidate {i+1} (Fitness: {dag.fitness:.4f}):")
                logger.info("```mermaid")
                logger.info(dag.to_mermaid(label=f"Top Candidate {i+1}"))
                logger.info("```")

            # Log best architecture
            logger.info("Best architecture found:")
            logger.info("```mermaid")
            logger.info(best_dag.to_mermaid(label=f"Best Architecture (Fitness: {best_dag.fitness:.4f})"))
            logger.info("```")

            # Save the population to the database if a json_db_path is provided
            if self.json_db_path:

                # Create evolution configuration dictionary
                evolution_config = {
                    "population": self.population_size,
                    "cycles": self.cycles,
                    "sample_size": self.sample_size,
                    "crossover": self.crossover,
                    "seed": self.seed,
                    "mermaid_path": self.mermaid_path,
                    "length": self.length,
                    "dataset_path": self.dataset_path,
                    "init_chan": self.init_chan,
                    "exp_factor": self.exp_factor,
                    "data_channels": self.data_channels,
                    "drop_skip": self.drop_skip,
                    "reduce_spatial": self.reduce_spatial,
                    "reduce_spatial_factor": self.reduce_spatial_factor,
                }

                # Create NAS configuration dictionary
                # TODO: Add max_edges
                nas_config = {
                    "num_nodes": self.num_nodes,
                    "operation_space_name": self.operation_space_name,
                    "activation": self.activation,
                }

                # Save to database
                db = JSONDatabase(self.json_db_path)
                db.save_population(
                    population=self.population,
                    evolution_config=evolution_config,
                    nas_config=nas_config,
                    evolution_stats=stats
                )
                logger.info(f"Saved population to database: {self.json_db_path}")

            # Visualize the best architecture if needed
            if self.mermaid_path:
                logger.info(f"Mermaid graphs saved to '{self.mermaid_path}'. Open the file to view the graphs.")

        except Exception as e:
            logger.error(f"An error occurred: {e}")
            logger.error(traceback.format_exc())
