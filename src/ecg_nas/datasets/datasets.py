
from typing import Tuple
import numpy as np
import pandas as pd

# Import your loader from ptbxl.py
from ecg_nas.datasets.ptbxl.ptbxl import load_ptbxl_data

# Private module-level variables to cache data
_X = None
_y = None
# _X_TEST = None
# _y_TEST = None

def get_ptbxl_data(
    config,
    classification: str = "multi-class",
    path: str = "/home/cahoimes/Projects/ecg_nas/data/ptbxl/",
    sampling_rate: int = 100,
    # validation_fold: list = [9],
    test_fold: list = [10]
) -> Tuple[np.ndarray, pd.Series, np.ndarray, pd.Series]:
    """
    Return ecg data, called once 
    """
    global _X, _y, to_x

    if _X is None:
        # Load once, store in module-level variables
        _X, _y, to_x = load_ptbxl_data(
            config = config,
            classification=classification,
            path=path,
            sampling_rate=sampling_rate,
            # validation_fold=validation_fold,
            test_fold=test_fold
        )

    # Return references to the cached data
    return _X, _y, to_x