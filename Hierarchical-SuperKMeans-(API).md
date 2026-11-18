Implemented in [hierarchical_superkmeans.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/hierarchical_superkmeans.h)

> ##  _struct_ `HierarchicalSuperKMeansConfig`

Class for the clustering parameters. Can be passed to the constructor of the `HierarchicalSuperKMeans` object.

&emsp;_uint32_t_ `iters_mesoclustering = 3`    
&emsp;&emsp;Number of iterations for the mesoclustering phase

&emsp;_uint32_t_ `iters_fineclustering = 5`    
&emsp;&emsp;Number of iterations for the fineclustering phase

&emsp;_uint32_t_ `iters_refinement = 0`    
&emsp;&emsp;Number of iterations for the refinement phase.    
&emsp;&emsp;These correspond to vanilla k-means iterations to refine the clusters resulting from the hierarchical process.    
&emsp;&emsp;In practice, these are very expensive and do not lead to substantial gains.

&emsp;_float_ `sampling_fraction = 1.0`   
&emsp;&emsp;Fraction of points to sample. 

&emsp;_uint32_t_ `max_points_per_cluster = 256`    
&emsp;&emsp;Maximum number of points per cluster to sample (FAISS style).    
&emsp;&emsp;We [choose](https://github.com/cwida/SuperKMeans/blob/49c96d43356e7f884dba591219e406f08e5a5ccd/include/superkmeans/superkmeans.h#L1268) the `min(n_points * sampling_fraction, max_points_per_cluster * n_clusters)`.    
&emsp;&emsp;Ignored if `sampling_fraction = 1.0`.

&emsp;_uint32_t_ `seed = 42`    
&emsp;&emsp;Random seed for reproducibility

&emsp;_uint32_t_ `n_threads = 0`   
&emsp;&emsp;Number of CPU threads to use (0 = max available)

&emsp;_bool_ `early_termination = true`    
&emsp;&emsp;Whether to activate [early termination](https://github.com/cwida/SuperKMeans/blob/49c96d43356e7f884dba591219e406f08e5a5ccd/include/superkmeans/superkmeans.h#L1299) by centroids movement and WCSS improvement.

&emsp;_float_ `tol = 1e-4f`    
&emsp;&emsp;Tolerance for WCSS improvement rate and centroids shift before stopping

&emsp;_bool_ `angular = false`   
&emsp;&emsp;Whether to normalize centroids after each iteration (useful for inner product clustering)

&emsp;_bool_ `data_already_rotated = false`   
&emsp;&emsp;Whether the provided data already went through a random orthogonal rotation.

&emsp;_bool_ `pruning = true`   
&emsp;&emsp;Whether to prune centroids during the assignment step, in every phase. Pruning is only applied when `dimensionality >= 128` and the number of clusters being trained is `> 256`.    
&emsp;&emsp;If `false`, every assignment runs an exact GEMM.

&emsp;_bool_ `verbose = false`   
&emsp;&emsp;Whether to print progress information

`HierarchicalSuperKMeansConfig` inherits from `SuperKMeansConfig`. See [SuperKMeans (API)](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)). 

<br>

> ##  _class_ `HierarchicalSuperKMeans`

Hierarchical SuperKMeans clustering that interleaves GEMM routines and pruning kernels to accelerate training. 
- The clustering process is divided into two phases: MESO-CLUSTERING and FINE-CLUSTERING. 
- MESO-CLUSTERING: a coarser clustering using only $\sqrt{k}$ clusters, referred to as meso-clusters. 
- FINE-CLUSTERING: the $k$ clusters are distributed among the meso-clusters proportionally to their sizes (at least one each), and SuperKMeans is run within each meso-cluster with its share of clusters. Meso-clusters are fine-clustered in parallel.
- REFINEMENT-CLUSTERING (optional): Vanilla k-means iterations to refine the clusters resulting from the hierarchical process. In practice, these are very expensive and do not lead to substantial gains.

```c++
template <Quantization q = Quantization::f32>
class HierarchicalSuperKMeans : public SuperKMeans<q>
```

As in [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)), `q` selects the quantization scheme, with the aliases `HierarchicalSuperKMeansSQ8`, `HierarchicalSuperKMeansLVQ4` and `HierarchicalSuperKMeansRabitQ`.

### Public Functions

```c++ 
HierarchicalSuperKMeans(size_t n_clusters, size_t dimensionality)
```

```c++ 
HierarchicalSuperKMeans(size_t n_clusters, size_t dimensionality, const HierarchicalSuperKMeansConfig& config)
```


```c++ 
Train(const float * data, const size_t n_points)
```

&emsp;&emsp;Run Hierarchical SuperKMeans training. It can only be called once per object.   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `data`: Pointer to training vectors. Size: n_points * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_points`: Number of training vectors   
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<float> centroids`: Trained centroids. Size: n_clusters * dimensionality        

```c++ 
TrainInPlace(float * data, const size_t n_points)
```

&emsp;&emsp;Memory-saving variant of `Train()`: the data is transformed in the caller's buffer, so no copy of it is allocated.    
&emsp;&emsp;After the call, `data` holds the rotated vectors and the returned centroids are in the same rotated domain (`unrotate_centroids` is forced to `false`).   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `data`: Pointer to training vectors. Overwritten with the rotated vectors. Size: n_points * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_points`: Number of training vectors   
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<float> centroids`: Trained centroids, in the rotated domain. Size: n_clusters * dimensionality        

```c++ 
Assign(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

&emsp;&emsp;Assign vectors to their nearest centroid using exact `float32` brute force search (full GEMM). Inherited from [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)).    
&emsp;&emsp;It does not need (nor use) a trained state: it works on any vectors and centroids. The vectors and centroids must be in the same domain (rotated after `TrainInPlace()` or with `unrotate_centroids = false`).   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `vectors`: Pointer to vectors to assign. Size: n_vectors * dimensionality    
&emsp;&emsp;&emsp;&emsp;• `centroids`: Pointer to centroids. Size: n_centroids * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_vectors`: Number of vectors to assign    
&emsp;&emsp;&emsp;&emsp;• `n_centroids`: Number of centroids    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<uint32_t> assignments`: Index of the nearest centroid of each vector. Size: n_vectors   

```c++ 
QuantizedAssign(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

&emsp;&emsp;Quantized counterpart of `Assign()`, inherited from [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)): it fits a fresh quantizer on `vectors` and assigns in the quantized domain, without needing (nor modifying) a trained state.   


```c++ 
AssignTrainingPoints(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

&emsp;&emsp;Fast assignment of the **training vectors**, using GEMM+PRUNING with the trained state instead of a brute force search.    
&emsp;&emsp;Requires a previous `Train()` (or `TrainInPlace()`), and must receive the same vectors passed to it (after `TrainInPlace()`, the buffer it overwrote) and the centroids it returned. It throws if the object is not trained or if `n_vectors` differs from the number of training vectors.    
&emsp;&emsp;With the default `sampling_fraction = 1.0`, it reuses the trained state; for the fallbacks with other settings, see [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)).   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `vectors`: Pointer to the training vectors. Size: n_vectors * dimensionality    
&emsp;&emsp;&emsp;&emsp;• `centroids`: Pointer to the centroids returned by `Train()`. Size: n_centroids * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_vectors`: Number of training vectors    
&emsp;&emsp;&emsp;&emsp;• `n_centroids`: Number of centroids    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<uint32_t> assignments`: Index of the nearest centroid of each vector. Size: n_vectors   