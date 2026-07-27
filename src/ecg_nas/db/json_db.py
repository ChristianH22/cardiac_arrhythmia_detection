import json
import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from ecg_nas.nas.evolution.cnn.dag import NeuralDAG
from ecg_nas.nas.evolution.cnn.stats import Stats
from ecg_nas.nas.evolution.cnn.operations import NetworkSearchSpace, get_operation_space

class JSONDatabase:
    """JSON database for storing neural architecture search results."""
    # Current database schema version
    CURRENT_VERSION = 1

    def __init__(self, db_path: str):
        """Initialize the JSON database.

        Args:
            db_path (str): Path to the JSON database file.
        """
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)

        if not os.path.exists(self.db_path):
            # Initialize an empty database with version information
            with open(self.db_path, "w") as f:
                json.dump({
                    "version": JSONDatabase.CURRENT_VERSION,
                    "evolution_config": {},
                    "nas_config": {
                        "num_nodes": 5,  # Default value
                        "operation_space": "ECG_1x3_1",  # Default value
                        "activation": "relu6"  # Default value
                    },
                    "evolution_stats": {},
                    "models": []
                }, f, indent=4)
            self.logger.info(f"Initialized new database at {self.db_path}")

    def save_population(self,
                        population: List[NeuralDAG],
                        evolution_config: Optional[Dict[str, Any]] = None,
                        nas_config: Optional[Dict[str, Any]] = None,
                        evolution_stats: Optional[Stats] = None) -> None:
        """Save the population of DAGs to the JSON database with additional configuration.

        Args:
            population (List[NeuralDAG]): List of NeuralDAG objects.
            evolution_config (Optional[Dict[str, Any]]): Configuration parameters for evolution.
            nas_config (Optional[Dict[str, Any]]): Configuration for search space.
            evolution_stats (Optional[Stats]): Statistics from the evolution process.
        """
        # Extract common configs from the first DAG if available and nas_config not provided
        if not nas_config and population:
            first_dag = population[0]
            nas_config = {
                "num_nodes": first_dag.num_nodes,
                "operation_space": first_dag.operation_space_name,
                "activation": first_dag.activation,
            }

        # Calculate number of edges for each DAG and serialize
        serialized_population = [
            {
                "adj_matrix": dag.adj_matrix.tolist(),
                "op_matrix": dag.op_matrix,
                "fitness": dag.fitness,
                "hash": dag.get_hash(),
                "num_edges": int(np.sum(dag.adj_matrix))
            }
            for dag in population
        ]

        # Create the full database structure
        db_content = {
            "version": JSONDatabase.CURRENT_VERSION,
            "evolution_config": evolution_config or {},
            "nas_config": nas_config or {},
            "evolution_stats": vars(evolution_stats) if evolution_stats else {},
            "models": serialized_population
        }

        with open(self.db_path, "w") as f:
            json.dump(db_content, f, indent=4)

        self.logger.info(f"Saved {len(population)} models to database with configuration data")

    def load_database(self) -> Dict[str, Any]:
        """Load the entire database content from the JSON file.

        Returns:
            Dict[str, Any]: The complete database content including version, configuration,
                            statistics, and models.
        """
        try:
            with open(self.db_path, "r") as f:
                db_content = json.load(f)

            # Handle version validation
            version = db_content.get("version", 1)
            if version != JSONDatabase.CURRENT_VERSION:
                error_msg = f"Unsupported database version: {version}"
                self.logger.error(error_msg)
                raise ValueError(error_msg)

            self.logger.debug(f"Loaded database from {self.db_path}")
            return db_content
        except FileNotFoundError:
            self.logger.error(f"Database file not found at {self.db_path}")
            raise
        except json.JSONDecodeError:
            self.logger.error(f"Failed to parse JSON from {self.db_path}")
            raise

    def load_population(self) -> List[NeuralDAG]:
        """Load the population of DAGs from the JSON database.

        Returns:
            List[NeuralDAG]: List of NeuralDAG objects.
        """
        db_content = self.load_database()

        # Get NAS configuration for DAG creation
        serialized_population = db_content.get("models", [])
        nas_config = db_content.get("nas_config", {})
        num_nodes = nas_config["num_nodes"]
        operation_space_name = nas_config["operation_space_name"]
        activation = nas_config["activation"]

        evolution_config = db_content["evolution_config"]
        length = evolution_config["length"]
        exp_factor = evolution_config["exp_factor"]
        init_chan = evolution_config["init_chan"]
        data_channels = evolution_config["data_channels"]
        drop_skip = evolution_config["drop_skip"]
        # Get new parameters with defaults
        reduce_spatial = evolution_config.get("reduce_spatial", False)
        reduce_spatial_factor = evolution_config.get("reduce_spatial_factor", 2)

        operation_space = get_operation_space(
            operation_space_name,
            activation=activation,
            length=length,
            exp_factor=exp_factor,
            init_chan=init_chan,
            data_channels=data_channels,
            drop_skip=drop_skip,
            reduce_spatial=reduce_spatial,
            reduce_spatial_factor=reduce_spatial_factor
        )

        self.logger.debug(f"Loading population with operation space: {operation_space}")
        self.logger.info(f"Loading population of {len(serialized_population)} DAGs")
        return [
            self._deserialize_dag(
                dag_data,
                num_nodes=num_nodes,
                operation_space=operation_space,
            )
            for dag_data in serialized_population
        ]

    def _deserialize_dag(self,
                         dag_data: Dict[str, Any],
                         num_nodes: int,
                         operation_space: NetworkSearchSpace,
                         ) -> NeuralDAG:
        """Convert a dictionary back into a NeuralDAG object.

        Args:
            dag_data (Dict[str, Any]): Serialized DAG data.
            num_nodes (int): Number of nodes in the DAG.
            operation_space (str): Operation space to use.

        Returns:
            NeuralDAG: The reconstructed NeuralDAG object.
        """
        # Create the DAG with proper initialization parameters
        dag = NeuralDAG(
            num_nodes=num_nodes,
            rand_init=False,
            operation_space=operation_space
        )

        dag.adj_matrix = np.array(dag_data["adj_matrix"], dtype=int)
        dag.op_matrix = dag_data["op_matrix"]
        dag.fitness = dag_data["fitness"]
        dag._hash = dag_data["hash"]

        return dag

    def get_evolution_config(self) -> Dict[str, Any]:
        """Get the evolution configuration stored in the database.

        Returns:
            Dict[str, Any]: Evolution configuration parameters.
        """
        db_content = self.load_database()
        return db_content.get("evolution_config", {})

    def get_nas_config(self) -> Dict[str, Any]:
        """Get the NAS search space configuration stored in the database.

        Returns:
            Dict[str, Any]: NAS configuration parameters.
        """
        db_content = self.load_database()
        return db_content.get("nas_config", {})

    def get_evolution_stats(self) -> Stats:
        """Get the evolution statistics stored in the database.

        Returns:
            Stats: Evolution statistics.
        """
        db_content = self.load_database()
        stats_dict = db_content.get("evolution_stats", {})
        return Stats(**stats_dict)

    def filter_population(self,
                          min_fitness: float = 0.0,
                          max_fitness: float = 1.0,
                          min_edges: Optional[int] = None,
                          max_edges: Optional[int] = None) -> List[NeuralDAG]:
        """Filter the population based on fitness scores and number of edges.

        Args:
            min_fitness (float): Minimum fitness score.
            max_fitness (float): Maximum fitness score.
            min_edges (Optional[int]): Minimum number of edges.
            max_edges (Optional[int]): Maximum number of edges.

        Returns:
            List[NeuralDAG]: Filtered population.
        """
        db_content = self.load_database()
        serialized_population = db_content.get("models", [])
        filtered_data = []

        # Get NAS configuration for creating DAGs
        nas_config = db_content.get("nas_config", {})
        num_nodes = nas_config.get("num_nodes", 5)
        operation_space_name = nas_config.get("operation_space_name", "ECG_1x3_1")
        evolution_config = db_content.get("evolution_config", {})

        operation_space = get_operation_space(
            operation_space_name,
            activation=nas_config.get("activation", "relu6"),
            length=evolution_config.get("length", 5),
            exp_factor=evolution_config.get("exp_factor", 2),
            init_chan=evolution_config.get("init_chan", 16),
            data_channels=evolution_config.get("data_channels", 1),
            drop_skip=evolution_config.get("drop_skip", False),
            reduce_spatial=evolution_config.get("reduce_spatial", False),
            reduce_spatial_factor=evolution_config.get("reduce_spatial_factor", 2)
        )

        for dag_data in serialized_population:
            # Filter by fitness
            if not (min_fitness <= dag_data["fitness"] <= max_fitness):
                continue

            # Filter by number of edges if specified
            num_edges = dag_data.get("num_edges", np.sum(np.array(dag_data["adj_matrix"])[1:, :num_nodes-1]))
            if min_edges is not None and num_edges < min_edges:
                continue
            if max_edges is not None and num_edges > max_edges:
                continue

            filtered_data.append(dag_data)

        self.logger.info(f"Filtered population: {len(filtered_data)} models match criteria")
        return [
            self._deserialize_dag(
                dag_data,
                num_nodes=num_nodes,
                operation_space=operation_space,
            )
            for dag_data in filtered_data
        ]

    def update_schema_version(self):
        """Update the database to the current schema version without losing data.

        This is useful when migrating from an older database format.
        """
        # For now we just load and save the population to ensure compatibility
        # with the current version. In the future, this method can be expanded
        # to handle specific schema changes.
        self.logger.info("Updating database schema to version {}".format(JSONDatabase.CURRENT_VERSION))
        population = self.load_population()  # Load using version-aware loader
        self.save_population(population)
