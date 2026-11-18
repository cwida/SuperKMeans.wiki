# Usage (Python)

Below, we provide a minimal example to run k-means clustering, reading data from a `.hdf5` . In our Python bindings, the `.train()` method will decide at runtime whether to use vanilla SuperKMeans or Hierarchical SuperKMeans, depending on the number of data points. You can [override this behavior](#Configurations).

```python
import numpy as np
import sys
import h5py
import math
from superkmeans import SuperKMeans

def read_hdf5_data(hdf5_path):
    """Read train and test data from HDF5 file."""
    with h5py.File(hdf5_path, "r") as hdf5_file:
        train = np.array(hdf5_file["train"], dtype=np.float32)
        test = np.array(hdf5_file["test"], dtype=np.float32) if "test" in hdf5_file else None
    return train, test

def main():
    if len(sys.argv) < 2:
        print("Error: Missing HDF5 file path")
        return 1

    hdf5_path = sys.argv[1]

    print(f"Loading data from {hdf5_path}...")
    data, test = read_hdf5_data(hdf5_path)

    n, d = data.shape
    k = int(math.sqrt(n) * 4)
    
    print(f"Loaded {n:,} vectors with {d} dimensions")
    print(f"Number of clusters: {k}")

    kmeans = SuperKMeans(
        n_clusters=k,
        dimensionality=d,
    )

    print("Generating centroids...")
    centroids = kmeans.train(data)
    
    print("Assigning points to clusters...")
    assignments = kmeans.assign_training_points(data, centroids)

    print("Done!")

if __name__ == "__main__":
    main()
```

## Configurations

We provide a plethora of parameters for the customization of your clustering. You can pass these to the constructor:

```py
kmeans = SuperKMeans(
    n_clusters=k,
    dimensionality=d,
    quantizer = "f32",  # One of "f32", "sq8", "lvq4", "rabitq" (default="f32")
    angular = False,  # Use spherical k-means (default=False)
    iters = 10,       # Number of iterations in the core loop (default=10)
    sampling_fraction = 0.3, # Fraction of points to sample (default=None: 0.3, or 1.0 for hierarchical)

    n_threads = 32, # Number of threads to use (default=0, uses max available)
    seed = 42, # Random seed for reproducibility
    early_termination = True, # Whether to enable early termination mechanisms (default=True)
    tol = 1e-4, # Tolerance for WCSS improvement rate and centroids shift before stopping (default=1e-4) 
    verbose = False, # Prints debug logs
    pruning = True, # If False, disables SuperKMeans PRUNING phase (default=True)
    unrotate_centroids = True, # If False, returns the centroids in the rotated domain (default=True)
    full_precision_final_centroids = False, # Quantized only: recompute the final centroids from the float32 data (default=False)

    hierarchical = False,  # If False, forces the use of vanilla k-means (default=None, hierarchical is used depending on data size),
    iters_mesoclustering = 3, # Mesoclustering iterations for hierarchical k-means (default=3)
    iters_fineclustering = 5, # Fineclustering iterations for hierarchical k-means (default=5)
    # Additional vanilla k-means iterations to refine the clusters resulting from hierarchical k-means
    # In practice, these are very expensive and do not lead to substantial gains (default = 0)
    iters_refinement = 0 
)
```

## Assignment

```py
centroids = kmeans.train(data)

# Exact float32 assignment. Works on any vectors (e.g., new vectors to add to an index), even before train()
assignments = kmeans.assign(vectors, centroids)

# Quantized assignment. Fits a fresh quantizer on `vectors`; also works on any vectors, even before train()
assignments = kmeans.quantized_assign(vectors, centroids)

# Fast assignment of the training vectors, reusing the trained state.
# Requires train() first, the same `data` passed to it, and the centroids it returned
assignments = kmeans.assign_training_points(data, centroids)
```

The vectors and centroids must be in the same domain. `kmeans.train(data, overwrite_input=True)` halves the peak memory by rotating `data` in place.

## SuperEMeans

```py
from superkmeans import SuperEMeans

emeans = SuperEMeans(
    n_clusters=k,
    dimensionality=d,
    quantizer = "f32",  # One of "f32", "sq8", "lvq4", "rabitq" (default="f32")
    epochs = 2,  # Number of passes over the data (default=2)
    batch_size = None,  # Points per mini-batch (default=None, chosen from n, k and the epochs)
    initial_step = None,  # EMA step of the first mini-batch, in (0, 1] (default=None, chosen automatically)
    n_threads = 0, # Number of threads to use (default=0, uses max available)
    seed = 42, # Random seed for reproducibility
    pruning = True, # If False, disables SuperKMeans PRUNING phase (default=True)
    full_precision_final_centroids = False, # Quantized only: recompute the final centroids from the float32 data (default=False)
    verbose = False, # Prints debug logs
    angular = False, # Use spherical k-means (default=False)
    unrotate_centroids = True, # If False, returns the centroids in the rotated domain (default=True)
)

centroids = emeans.train(data)  # or emeans.train(data, overwrite_input=True)
assignments = emeans.assign_training_points(data, centroids)

print(emeans.batch_size_, emeans.initial_step_)  # The values used by train()
```