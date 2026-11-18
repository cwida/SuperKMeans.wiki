# Usage (C++)

Below, we provide a minimal example to run SuperKMeans clustering in C++. 

## Vanilla SuperKMeans

```cpp
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "superkmeans/pdx/utils.h"
#include "superkmeans/superkmeans.h"

int main(int argc, char* argv[]) {
    size_t n = 1000000;  // Number of embeddings
    size_t d = 768;      // Dimensionality of the embeddings
    size_t k = 1000;     // Number of clusters to create

    std::cout << "Generating " << n << " vectors with d=" << d << std::endl;
    std::vector<float> data = skmeans::MakeBlobs(n, d, 100, true);

    auto kmeans = skmeans::SuperKMeans(k, d);

    std::cout << "Running SuperKMeans with " << k << " clusters..." << std::endl;
    std::vector<float> centroids = kmeans.Train(data.data(), n);
    
    // Get assignments
    std::cout << "Getting final assignments..." << std::endl;
    std::vector<uint32_t> assignments = kmeans.AssignTrainingPoints(data.data(), centroids.data(), n, k);
}
```

## Hierarchical SuperKMeans

This variant is extremely fast. We recommend it if you have more than 100K data points.

```cpp
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "superkmeans/pdx/utils.h"
#include "superkmeans/hierarchical_superkmeans.h"

int main(int argc, char* argv[]) {
    size_t n = 1000000;
    size_t d = 768;
    size_t k = 1000;

    std::cout << "Generating " << n << " vectors with d=" << d << std::endl;
    std::vector<float> data = skmeans::MakeBlobs(n, d, 100, true);

    auto kmeans = skmeans::HierarchicalSuperKMeans(k, d);

    std::cout << "Running SuperKMeans with " << k << " clusters..." << std::endl;
    std::vector<float> centroids = kmeans.Train(data.data(), n);
    
    // Get assignments
    std::cout << "Getting final assignments..." << std::endl;
    std::vector<uint32_t> assignments = kmeans.AssignTrainingPoints(data.data(), centroids.data(), n, k);
}
```

## Quantized SuperKMeans

SuperKMeans can also cluster quantized vectors: `sq8` (8-bit scalar quantization), `lvq4` (4-bit LVQ) or `rabitq` (1-bit RaBitQ). You still pass `float32` data. The vectors are quantized internally, and the returned centroids are `float32`. The quantization scheme is a template parameter:

```cpp
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "superkmeans/pdx/utils.h"
#include "superkmeans/superkmeans.h"

int main(int argc, char* argv[]) {
    size_t n = 1000000;
    size_t d = 768;
    size_t k = 1000;

    std::cout << "Generating " << n << " vectors with d=" << d << std::endl;
    std::vector<float> data = skmeans::MakeBlobs(n, d, 100, true);

    // Or: SuperKMeansLVQ4, SuperKMeansRabitQ
    // Equivalent to: skmeans::SuperKMeans<skmeans::Quantization::sq8>(k, d)
    auto kmeans = skmeans::SuperKMeansSQ8(k, d);

    std::cout << "Running SuperKMeansSQ8 with " << k << " clusters..." << std::endl;
    std::vector<float> centroids = kmeans.Train(data.data(), n);

    // Get assignments
    std::cout << "Getting final assignments..." << std::endl;
    std::vector<uint32_t> assignments = kmeans.Assign(data.data(), centroids.data(), n, k);
}
```

The hierarchical variant has the same aliases: `HierarchicalSuperKMeansSQ8`, `HierarchicalSuperKMeansLVQ4` and `HierarchicalSuperKMeansRabitQ`. `lvq4` requires an even dimensionality, and `rabitq` a dimensionality divisible by 8 and at most 4096.

## SuperEMeans

[e-means](https://arxiv.org/abs/2611.09501) is a mini-batch k-means that updates centroids with an exponential moving average. 

```cpp
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "superkmeans/pdx/utils.h"
#include "superkmeans/superemeans.h"

int main(int argc, char* argv[]) {
    size_t n = 1000000;
    size_t d = 768;
    size_t k = 1000;

    std::cout << "Generating " << n << " vectors with d=" << d << std::endl;
    std::vector<float> data = skmeans::MakeBlobs(n, d, 100, true);

    // Or: SuperEMeansSQ8, SuperEMeansLVQ4, SuperEMeansRabitQ
    auto emeans = skmeans::SuperEMeans(k, d);

    std::cout << "Running SuperEMeans with " << k << " clusters..." << std::endl;
    std::vector<float> centroids = emeans.Train(data.data(), n);

    // Get assignments
    std::cout << "Getting final assignments..." << std::endl;
    std::vector<uint32_t> assignments = emeans.AssignTrainingPoints(data.data(), centroids.data(), n, k);
}
```

# Parameters

We provide a plethora of parameters for the customization of your clustering via a `config` object. 

## Vanilla SuperKMeans

```cpp
skmeans::SuperKMeansConfig config;

config.angular = false;              // Use spherical k-means (default=false)
config.iters = 10;                   // Number of iterations in the core loop (default=10)
config.sampling_fraction = 0.3f;     // Fraction of points to sample (default=0.3)
config.n_threads = 32;               // Number of threads to use (default=0, uses max available)
config.seed = 42;                    // Random seed for reproducibility
config.early_termination = true;     // Whether to enable early termination mechanisms (default=true)
config.tol = 1e-4f;                  // Tolerance for WCSS improvement rate and centroids shift before stopping (default=1e-4)
config.verbose = false;              // Prints debug logs
config.data_already_rotated = false; // If true, assumes input data is already rotated (default=false)
config.pruning = true;               // If false, disables the SuperKMeans PRUNING phase (default=true)

// The constructor accepts the `config` as a third parameter
auto kmeans = skmeans::SuperKMeans(k, d, config);
```

## Hierarchical SuperKMeans

```cpp
skmeans::HierarchicalSuperKMeansConfig config;

// Same parameters as vanilla k-means, plus:
config.iters_mesoclustering = 3; // Iterations for the mesoclustering phase
config.iters_fineclustering = 5; // Iterations for the fineclustering phase
// Additional vanilla k-means iterations to refine the clusters resulting from hierarchical k-means
// In practice, these are very expensive and do not lead to substantial gains (default = 0)
config.iters_refinement = 1;

// The constructor accepts the `config` as a third parameter
auto kmeans = skmeans::HierarchicalSuperKMeans(k, d, config);
```

## Quantized SuperKMeans

```cpp
skmeans::SuperKMeansConfig config; // or skmeans::HierarchicalSuperKMeansConfig

// Same parameters as above, plus:
config.quantized_centroid_update = true;       // Update centroids from the quantized vectors (default=true)
config.full_precision_final_centroids = false; // If true, recomputes the final centroids from the float32 data (default=false)

auto kmeans = skmeans::SuperKMeansSQ8(k, d, config);
```

## SuperEMeans

```cpp
skmeans::SuperEMeansConfig config;

// Same parameters as vanilla k-means (except the early termination ones), plus:
config.iters = 2;           // Number of epochs, i.e., passes over the data (default=2)
config.batch_size = 0;      // Points per mini-batch (default=0, chosen from n, k and the epochs)
config.initial_step = 0.0f; // EMA step of the first mini-batch, in [0, 1] (default=0, chosen automatically)

auto emeans = skmeans::SuperEMeans(k, d, config);
```