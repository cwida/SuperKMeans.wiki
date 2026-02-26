# Super K-Means

SuperKMeans is a super-fast library for clustering high-dimensional vector embeddings. The main use case is to create partition-based indexes in large vector collections (e.g., IVF). 

We offer two clustering options: 

- Vanilla Super K-Means: Classical Lloyd's k-means, accelerated by [PDX](https://github.com/cwida/PDX) pruning.
- Hierarchical Super K-Means: Extremely fast for large collections (+1M embeddings) with minimal quality loss.

## Use Super K-Means if:

- You need to index a large collection of high-dimensional (d > 128) vector embeddings
- You need a lightweight and much faster alternative to FAISS clustering

## How to Install

Check [INSTALL.md](https://github.com/lkuffo/SuperKMeans/wiki/INSTALL.md).

## Documentation
- [C++](https://github.com/lkuffo/SuperKMeans/wiki/Documentation)
- [Python](https://github.com/lkuffo/SuperKMeans/wiki/Documentation-(Python))
