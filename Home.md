# SuperKMeans

SuperKMeans is a super-fast library for clustering high-dimensional vector embeddings. The main use case is to create partition-based indexes in large vector collections (e.g., IVF). 

We offer three clustering options: 

- **Vanilla SuperKMeans**: Classical Lloyd's k-means accelerated with dimension pruning. Clustering is of equivalent quality to FAISS.
  - [Usage example in C++](https://github.com/cwida/SuperKMeans/wiki/Documentation)
  - [Usage example in Python](https://github.com/cwida/SuperKMeans/wiki/Documentation-(Python))
  - [API Documentation](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API))
- **Hierarchical SuperKMeans**: Hierarchical k-means accelerated with dimension pruning. Extremely fast for large collections (+1M embeddings) with minimal quality loss.
  - [Usage example in C++](https://github.com/cwida/SuperKMeans/wiki/Documentation#hierarchical-super-k-means)
  - [Usage example in Python](https://github.com/cwida/SuperKMeans/wiki/Documentation-(Python))
  - [API Documentation](https://github.com/cwida/SuperKMeans/wiki/Hierarchical-SuperKMeans-(API))
- **SuperEMeans**: Mini-batch k-means with exponential moving average updates ([e-means](https://arxiv.org/abs/2611.09501)), accelerated with dimension pruning.
  - [Usage example in C++](https://github.com/cwida/SuperKMeans/wiki/Documentation#super-e-means)
  - [Usage example in Python](https://github.com/cwida/SuperKMeans/wiki/Documentation-(Python)#super-e-means)
  - [API Documentation](https://github.com/cwida/SuperKMeans/wiki/SuperEMeans-(API))

All of them can cluster `float32` vectors or quantized ones (`sq8`, `lvq4`, `rabitq`), from the same `float32` input.

## Use SuperKMeans if:

- You need to index a large collection of high-dimensional (d > 128) vector embeddings
- You need a lightweight and much faster alternative to FAISS clustering

## How to Install

Check [INSTALL.md](https://github.com/cwida/SuperKMeans/blob/main/INSTALL.md).

## Documentation (C++ API)
- [Vanilla SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API))
- [Hierarchical SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/Hierarchical-SuperKMeans-(API))
- [SuperEMeans](https://github.com/cwida/SuperKMeans/wiki/SuperEMeans-(API))
