Implemented in [hierarchical_superkmeans.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/hierarchical_superkmeans.h)

> ##  _struct_ `HierarchicalSuperKMeansConfig`

Class for the clustering parameters. Can be passed to the constructor of the `HierarchicalSuperKMeans` object.

 _uint32_t_ `iters_mesoclustering = 3`    
  Number of iterations for the mesoclustering phase

 _uint32_t_ `iters_fineclustering = 5`    
  Number of iterations for the fineclustering phase

 _uint32_t_ `iters_refinement = 0`    
  Number of iterations for the refinement phase.    
  These correspond to vanilla k-means iterations to refine the clusters resulting from the hierarchical process.    
  In practice, these are very expensive and do not lead to substantial gains.

 _float_ `sampling_fraction = 1.0`   
  Fraction of points to sample. 

 _uint32_t_ `max_points_per_cluster = 256`    
  Maximum number of points per cluster to sample (FAISS style).    
  We [choose](https://github.com/cwida/SuperKMeans/blob/49c96d43356e7f884dba591219e406f08e5a5ccd/include/superkmeans/superkmeans.h#L1268) the `min(n_points * sampling_fraction, max_points_per_cluster * n_clusters)`.    
  Ignored if `sampling_fraction = 1.0`.

 _uint32_t_ `seed = 42`    
  Random seed for reproducibility

 _uint32_t_ `n_threads = 0`   
  Number of CPU threads to use (0 = max available)

 _bool_ `early_termination = true`    
  Whether to activate [early termination](https://github.com/cwida/SuperKMeans/blob/49c96d43356e7f884dba591219e406f08e5a5ccd/include/superkmeans/superkmeans.h#L1299) by centroids movement and WCSS improvement.

 _float_ `tol = 1e-4f`    
  Tolerance for WCSS improvement rate and centroids shift before stopping

 _bool_ `angular = false`   
  Whether to normalize centroids after each iteration (useful for inner product clustering)

 _bool_ `data_already_rotated = false`   
  Whether the provided data already went through a random orthogonal rotation.

 _bool_ `use_blas_only = false`   
  Disables pruning. Performance is then equivalent to FAISS' clustering.

 _bool_ `verbose = false`   

<br>

> ##  _class_ `HierarchicalSuperKMeans`

Hierarchical SuperKMeans clustering that interleaves GEMM routines and pruning kernels to accelerate training. 
- The clustering process is divided into two phases: MESO-CLUSTERING and FINE-CLUSTERING. 
- MESO-CLUSTERING: a coarser clustering using only $\sqrt{k}$ clusters, referred to as meso-clusters. 
- FINE-CLUSTERING: SuperKMeans is run within each meso-cluster, with the number of clusters set to $\sqrt{n_{i}}$, which corresponds to the number of points inside that i-th meso-cluster.
- REFINEMENT-CLUSTERING (optional): Vanilla k-means iterations to refine the clusters resulting from the hierarchical process. In practice, these are very expensive and do not lead to substantial gains.


### Public Functions

```c++ 
HierarchicalSuperKMeans(size_t n_clusters, size_t dimensionality)
```

```c++ 
HierarchicalSuperKMeans(size_t n_clusters, size_t dimensionality, const SuperKMeansConfig& config)
```


```c++ 
Train(const float * data, const size_t n_points)
```

  Run SuperKMeans training   
  **Parameters**:    
    • `data`: Pointer to training vectors. Size: n_points * dimensionality     
    • `n_points`: Number of training vectors   
  **Returns**:    
    • `std::vector<float> centroids`: Trained centroids. Size: n_clusters * dimensionality        

```c++ 
Assign(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

  Assign vectors to their nearest centroid using brute force search (full GEMM).   
  **Parameters**:    
    • `vectors`: Pointer to vectors to assign. Size: n_vectors * dimensionality    
    • `centroids`: Pointer to centroids. Size: n_centroids * dimensionality     
    • `n_points`: Number of training vectors    
    • `n_centroids`: Number of centroids    
  **Returns**:    
    • `std::vector<uint32_t> assignments`: Assignments to provided vectors. Size: n_points   


```c++ 
AssignTrainingPoints(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

  Fast assignment using GEMM+PRUNING with trained state.    
  Assumes that the vectors sent here are the same as those used in .Train().     
  Leverages the assignments from the training for a faster assignment.  
  **Parameters**:    
    • `vectors`: Pointer to vectors to assign. Size: n_vectors * dimensionality    
    • `centroids`: Pointer to centroids. Size: n_centroids * dimensionality     
    • `n_points`: Number of training vectors    
    • `n_centroids`: Number of centroids    
  **Returns**:    
    • `std::vector<uint32_t> assignments`: Assignments to provided vectors. Size: n_points   