import pytest
import numpy as np
from src.ecg_nas.utils.graph_util import (
    gen_is_edge_fn,
    is_full_dag,
    num_edges,
    hash_module,
)


def test_gen_is_edge_fn():
    """Test the gen_is_edge_fn function."""
    # Test with bits = 21 (binary 10101)
    # Corresponds to edges: (0,1), (0,3), (1,2)
    is_edge_fn = gen_is_edge_fn(21)

    # Create a 4x4 matrix using the is_edge function
    matrix = np.fromfunction(is_edge_fn, (4, 4), dtype=int)

    # Expected matrix for bits = 21 (10101 in binary)
    expected = np.array([
        [0, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ])

    np.testing.assert_array_equal(matrix, expected)

    # Test with bits = 0 (no edges)
    is_edge_fn = gen_is_edge_fn(0)
    matrix = np.fromfunction(is_edge_fn, (4, 4), dtype=int)
    expected = np.zeros((4, 4), dtype=int)
    np.testing.assert_array_equal(matrix, expected)

    # Test with bits = 63 (all edges in 4x4 matrix)
    is_edge_fn = gen_is_edge_fn(63)  # 111111 in binary
    matrix = np.fromfunction(is_edge_fn, (4, 4), dtype=int)
    expected = np.array([
        [0, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    np.testing.assert_array_equal(matrix, expected)


def test_is_full_dag():
    """Test the is_full_dag function."""
    # Test a full DAG
    matrix = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    assert is_full_dag(matrix) is True

    # Test a DAG with a disconnected vertex (vertex 2)
    matrix = np.array([
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0],  # Row of all zeros except last row
        [0, 0, 0, 0]
    ])
    assert is_full_dag(matrix) is False

    # Test a DAG with a vertex that has no outgoing edges
    matrix = np.array([
        [0, 1, 0, 0],
        [0, 0, 0, 0],  # Row of all zeros except last row
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    assert is_full_dag(matrix) is False

    # Test a DAG with a vertex that has no incoming edges
    matrix = np.array([
        [0, 1, 0, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],  # Column of all zeros except first column
        [0, 0, 0, 0]
    ])
    assert is_full_dag(matrix) is False


def test_num_edges():
    """Test the num_edges function."""
    # Test with no edges
    matrix = np.zeros((4, 4), dtype=int)
    assert num_edges(matrix) == 0

    # Test with some edges
    matrix = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    assert num_edges(matrix) == 4

    # Test with all possible edges
    matrix = np.array([
        [0, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    assert num_edges(matrix) == 6


def test_hash_module():
    """Test the hash_module function."""
    # Test that identical graphs produce the same hash
    matrix1 = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    op_matrix1 = np.array([
        [0, 1, 2, 0],
        [0, 0, 0, 3],
        [0, 0, 0, 4],
        [0, 0, 0, 0]
    ])

    matrix2 = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    op_matrix2 = np.array([
        [0, 1, 2, 0],
        [0, 0, 0, 3],
        [0, 0, 0, 4],
        [0, 0, 0, 0]
    ])

    hash1 = hash_module(matrix1, op_matrix1)
    hash2 = hash_module(matrix2, op_matrix2)
    assert hash1 == hash2

    # Test that different graphs produce different hashes
    matrix3 = np.array([
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ])
    op_matrix3 = np.array([
        [0, 1, 0, 2],
        [0, 0, 3, 0],
        [0, 0, 0, 4],
        [0, 0, 0, 0]
    ])

    hash3 = hash_module(matrix3, op_matrix3)
    assert hash1 != hash3
