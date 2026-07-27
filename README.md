# Neural Architecture Search: Arrhythmia Detection

## Associated Papers

[PTB-XL](https://www.nature.com/articles/s41597-020-0495-6)
[MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
[Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)
[Regularized Evolution for Image Classifier Architecture Search](https://arxiv.org/abs/1802.01548)
[Unleashing the Power of Gradient Signal-to-Noise Ratio for Zero-Shot NAS](https://openreview.net/forum?id=gj0fKICSDn&referrer=%5Bthe%20profile%20of%20Shun%20Lu%5D(%2Fprofile%3Fid%3D~Shun_Lu1))
[Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027)

### Other Interesting Papers

[Bag of Tricks for Image Classification with Convolutional Neural Networks](https://arxiv.org/abs/1812.01187)
[ResNet strikes back: An improved training procedure in timm](https://arxiv.org/abs/2110.00476)
[Revisiting ResNets: Improved Training and Scaling Strategies](https://arxiv.org/abs/2103.07579)
[Explaining Convolutional Neural Networks through Attribution-Based Input Sampling and Block-Wise Feature Aggregation](https://arxiv.org/abs/2010.00672)

## Getting Started

- Install uv, python3.8 and hatch
- Clone the repository
- Change to the repository directory
- Create a virtual environment and check if everything works
- Build the project and run the tests

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.8.11
cd ecg_nas
uv venv
source .venv/bin/activate
uv pip install hatch-vcs
uv run python -c "import torch; print(1)"
uv pip list
hatch build
pytest -s -v tests
```

## Package Documentation

[uv Docs](https://docs.astral.sh/uv/)
[hatch Docs](https://hatch.pypa.io/latest/)
[ray Docs](https://docs.ray.io/en/latest/index.html)
[lightning Docs](https://lightning.ai/docs/pytorch/stable/)
[pytest Docs](https://docs.pytest.org/en/stable/)
[pytorch Docs](https://pytorch.org/docs/stable/index.html)

## Versioning

Versioning is managed using hatch, [hatch-vcs](https://github.com/ofek/hatch-vcs) and git.

## Neural Architecture Search

This project implements Neural Architecture Search (NAS) using an Aging Evolution algorithm to discover optimal neural network architectures for ECG arrhythmia detection. The evolution process generates directed acyclic graphs (DAGs) representing neural network architectures and evaluates them using a fitness metric.

### Architecture Components

The NAS implementation includes various neural network operations:
- Convolutional layers (1x3, 1x5)
- Inverted Residual Blocks
- Depthwise Separable Convolutions
- Squeeze-and-Excitation Blocks
- Skip Connections

### DAG Architecture Constraints

The architecture follows these rules for constructing valid DAGs:
- The number of nodes in the DAG must be between 3 and 7
- The input node connects only to topmost nodes in topological order using identity connections
- The output node receives edges only from bottommost nodes in topological order using concat operations
- Node i can have an edge to node j if and only if i < j
- A skip connection is allowed to a node only if the node receives other non-skip connections
- The network is composed of a stem, a series of cells and a head
- If reduce_spatial_factor is used, the spatial size of the output of a cell is reduced by a factor of 2 using a projection operation (1x1 conv) at the output node

### Persistent Storage

The architecture search results are stored in a JSON database that maintains:
- Model architectures (adjacency matrices and operations)
- Evolution configuration parameters
- NAS search space configurations
- Evolution statistics

This database enables:
- Comparing different search strategies
- Filtering models based on fitness scores and edge counts
- Analyzing the evolution process through stored statistics

### Usage

#### **1. `search` Command**

Perform a Neural Architecture Search (NAS) for cells with given number of nodes and a dataset.

```bash
ecgnas search [OPTIONS] NODES DATASET_PATH
```

**Arguments:**
- `NODES` *(integer, required)*: The number of nodes to use in the search (between 3 and 7).
- `DATASET_PATH` *(path, required)*: Path to the directory containing the ECG dataset.

**Options:**
- `-e, --max-edges INTEGER` *(optional, default=9)*: Maximum number of edges in the DAG.
- `-p, --population INTEGER` *(optional, default=10)*: Population size for evolution.
- `-r, --crossover` *(flag)*: Enable crossover in evolutionary search.
- `-c, --cycles INTEGER` *(optional, default=20)*: Number of evolution cycles.
- `-s, --space TEXT` *(optional, default=`1x3-1`)*: Search space in format `{filter}-{channels}`.
  - Filters: `1x3`, `1x5`, or `1x3_1x5`
  - Channels: `1`, `3`, or `12`
- `-a, --activation TEXT` *(optional, default=`relu`)*: Activation function to use. Choices: `relu`, `relu6`, `swish`, `hswish`, `mish`, `gelu`.
- `-m, --mermaid-path TEXT` *(optional)*: Path to save mermaid graphs.
- `-i, --init-chan INTEGER` *(optional, default=16)*: Initial number of channels.
- `-x, --exp-factor INTEGER` *(optional, default=2)*: Expansion factor for channels.
- `-d, --drop-skip` *(flag)*: Drop skip connections on mismatching channels.
- `-R, --reduce-spatial` *(flag)*: Enable spatial dimension reduction in cells.
- `-f, --reduce-spatial-factor INTEGER` *(optional, default=2)*: Factor by which to reduce spatial dimensions.
- `-S, --seed INTEGER` *(optional)*: Random seed for reproducibility.
- `--log-dir PATH` *(optional)*: Directory for log files.

**Example Usage:**

```bash
ecgnas search 5 ./data/ecg_dataset
ecgnas search --space 1x5-3 --activation gelu --population 15 --cycles 30 5 ./data/ecg_dataset
ecgnas search --crossover --seed 42 --init-chan 32 --exp-factor 2 --reduce-spatial --reduce-spatial-factor 2 4 ./data/ecg_dataset
```

#### **2. `models` Command**

Explore the models discovered from NAS, filter them by various criteria, and optionally train them.

```bash
ecgnas models [OPTIONS]
```

**Options:**
- `-L, --list` *(flag)*: List all available models.
- `-t, --top INTEGER` *(optional)*: List the top `n` models based on GSNR score.
- `-n, --nodes INTEGER` *(optional)*: Filter models by a specific number of nodes (between 1 and 100).
- `-o, --op TEXT` *(optional, multiple values allowed)*: Filter models by operation type. Choices: `conv`, `ir`, `dws`, `se`, `sc`.
- `-g, --gt-score FLOAT` *(optional)*: Filter models with a GSNR score greater than the specified value.
- `-l, --lt-score FLOAT` *(optional)*: Filter models with a GSNR score less than the specified value.
- `-T, --train` *(flag)*: Train the filtered models. If no filters are specified, all models are trained.

**Example Usage:**

```bash
ecgnas models --list
ecgnas models --top 5 --gt-score 0.8 --nodes 4
ecgnas models --train
```

#### **3. Global Options**

These options can be used with any command:

- `--config PATH` *(optional)*: Path to configuration file.
- `--exp TEXT` *(optional)*: Experiment name.
- `--out PATH` *(optional, default=`~/.ecg_nas`)*: Output directory.
- `--log-dir PATH` *(optional)*: Directory to save log file (defaults to experiment dir).

**Example Usage:**

```bash
ecgnas --exp "ecg_experiment" --out "./results" search 5 ./data/ecg_dataset
```

### Full Workflow Example

```bash
# Run search with custom parameters
ecgnas --exp "ecg_experiment" --out "~/ecg_results" --log-dir "~/ecg_logs" search --population 15 --cycles 25 --space "1x3_1x5-12" --seed 123 4 /path/to/dataset

# View the top 3 models from the search
ecgnas --exp "ecg_experiment" --out "~/ecg_results" models --top 3
```

## Configuration File Format

Configuration can be provided via a YAML file:

```yaml
output_dir: "~/.ecg_nas"
experiment_name: "normal_cell_evol_nas"
activation: "relu6"
max_edges: 9
population: 15
cycles: 30
seed: 42
log_dir: "~/logs"
crossover: true
search_space: "ECG_1x3_1x5_12"
nodes: 5
init_chan: 16
exp_factor: 2
data_channels: 12
drop_skip: false
reduce_spatial: true
reduce_spatial_factor: 2
```

Experiment data is stored in `output_dir/experiment_name`.

If config file is not provided, the default value of `output_dir` is `~/.ecg_nas`
and `experiment_name` is `ecg_{timestamp}`. Timestamp is in the format `%Y%m%d%H%M%S`.
If an experiment already exists, a timestamp is appended to the experiment name.

## Visualizing Evolution

The evolution process generates Mermaid diagrams for each generation, which can be viewed in the output file (default: `evolution_mermaid.md`). These diagrams show the structure of the neural network architectures at each generation.

## Statistics

The evolution process tracks various statistics:
- Best fitness score
- Average fitness score
- Number of mutation retries
- Number of new edges added during mutation
- Number of edges removed during mutation
- Number of operations changed during mutation
- Number of duplicate models detected

These statistics are logged and stored in the database to help analyze the evolution process.


## ecgnas train
Command used to run the MobileNetV2 implementation.
