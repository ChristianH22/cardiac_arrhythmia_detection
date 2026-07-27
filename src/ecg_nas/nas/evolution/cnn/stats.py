from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class Stats:
    """A class for storing statistics of the evolution process.

    Attributes:
        best_fitness (float): The best fitness score found during the evolution.
        avg_fitness (float): The average fitness score of the population.
        retry_mutation (int): The number of times a mutation was retried.
        mutation_new_edges (int): The number of new edges added during mutation.
        mutation_removed_edges (int): The number of edges removed during mutation.
        mutation_changed_ops (int): The number of operations changed during mutation.
    """
    best_fitness: float = 0.0
    avg_fitness: float = 0.0
    retry_mutation: int = 0
    retry_init: int = 0
    duplicate_models: int = 0
    mutation_new_edges: int = 0
    mutation_removed_edges: int = 0
    mutation_changed_ops: int = 0

stats = Stats()
def log_stats(stats):
    logger.info(f"Best fitness: {stats.best_fitness:.4f}")
    logger.info(f"Average fitness: {stats.avg_fitness:.4f}")
    logger.info(f"Retried mutations: {stats.retry_mutation}")
    logger.info(f"Retried initializations: {stats.retry_init}")
    logger.info(f"Duplicate models detected: {stats.duplicate_models}")
    logger.info(f"New edges added during mutation: {stats.mutation_new_edges}")
    logger.info(f"Edges removed during mutation: {stats.mutation_removed_edges}")
    logger.info(f"Operations changed during mutation: {stats.mutation_changed_ops}")

def get_stats():
    """Return the current stats."""
    return stats
