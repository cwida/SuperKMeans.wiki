Implemented in [superkmeans.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/superkmeans.h)


> ##  _struct_ `SuperKMeansConfig`

Class for the clustering parameters. Can be passed to the constructor of the `SuperKMeans` object.

&emsp;_uint32_t_ `iters = 10`    
&emsp;&emsp;Number of clustering iterations

&emsp;_float_ `sampling_fraction = 0.3`   
&emsp;&emsp;Fraction of points to sample. The default is 1.0 in HierarchicalSuperKMeans and SuperEMeans.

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

&emsp;_float_ `recall_tol = 0.005f`   
&emsp;&emsp;Recall-based early termination: training stops when the recall of the queries passed to `Train()` has not improved by more than `recall_tol` in 2 consecutive iterations.    
&emsp;&emsp;Only supported by the `f32` SuperKMeans.

&emsp;_bool_ `sample_queries = false`   
&emsp;&emsp;Whether to sample the `n_queries` queries for recall-based early termination from the data, instead of passing them to `Train()`.

&emsp;_size_t_ `objective_k = 100`   
&emsp;&emsp;Number of nearest neighbors per query used to compute the recall.

&emsp;_float_ `ann_explore_fraction = 0.01f`   
&emsp;&emsp;Fraction of centroids explored per query (as in an IVF index) when computing the recall.

&emsp;_bool_ `angular = false`   
&emsp;&emsp;Whether to normalize centroids after each iteration (useful for inner product clustering)

&emsp;_bool_ `data_already_rotated = false`   
&emsp;&emsp;Whether the provided data already went through a random orthogonal rotation.

&emsp;_bool_ `unrotate_centroids = true`   
&emsp;&emsp;Whether to rotate the trained centroids back to the original domain before returning them.    
&emsp;&emsp;Forced to `false` when `data_already_rotated = true` or when training with `TrainInPlace()`, so that data and centroids stay in the same domain.

&emsp;_bool_ `quantized_centroid_update = true`   
&emsp;&emsp;Quantized SuperKMeans only (`sq8`, `lvq4`, `rabitq`). Whether to update the centroids by averaging the quantized vectors (`true`) or the `float32` vectors (`false`).

&emsp;_bool_ `full_precision_final_centroids = false`   
&emsp;&emsp;Quantized SuperKMeans only, with `quantized_centroid_update = true`. Whether to recompute the final centroids from the `float32` vectors, using the final assignments.

&emsp;_bool_ `pruning = true`   
&emsp;&emsp;Whether to prune centroids during the assignment step. Pruning is only applied when `dimensionality >= 128` and `n_clusters > 256`, and never in the first iteration.    
&emsp;&emsp;If `false`, every assignment runs an exact GEMM; performance is then equivalent to FAISS' clustering.

&emsp;_bool_ `verbose = false`   
&emsp;&emsp;Whether to print progress information

&emsp;_bool_ `suppress_warnings = false`   
&emsp;&emsp;Whether to suppress warnings

&emsp;_ParallelExecutor*_ `executor = nullptr`   
&emsp;&emsp;Executor that runs the parallel loops (not owned). If `nullptr`, SuperKMeans creates its own with `n_threads` threads; otherwise `n_threads` is ignored.    
&emsp;&emsp;Implemented in [executor.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/executor.h).

&emsp;_MemoryAllocator*_ `allocator = nullptr`   
&emsp;&emsp;Allocator for the large buffers (not owned; it must outlive the SuperKMeans object). If `nullptr`, buffers are allocated with `new[]`.    
&emsp;&emsp;Implemented in [allocator.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/allocator.h).   

<br>

> ##  _class_ `SuperKMeans`

SuperKMeans clustering that interleaves GEMM routines and pruning kernels to accelerate training. 

```c++
template <Quantization q = Quantization::f32>
class SuperKMeans
```

The template parameter `q` selects how the vectors are represented during training. We encode the vectors internally.

| `q` | Alias | Representation | Dimensionality |
| --- | --- | --- | --- |
| `Quantization::f32` | `SuperKMeans<>` | 32-bit floats (default) | up to 16384 |
| `Quantization::sq8` | `SuperKMeansSQ8` | 8-bit scalar quantization | up to 16384 |
| `Quantization::lvq4` | `SuperKMeansLVQ4` | 4-bit LVQ | even, up to 16384 |
| `Quantization::rabitq` | `SuperKMeansRabitQ` | 1-bit RaBitQ | divisible by 8, up to 4096 |

### Public Functions

```c++ 
SuperKMeans(size_t n_clusters, size_t dimensionality)
```

```c++ 
SuperKMeans(size_t n_clusters, size_t dimensionality, const SuperKMeansConfig& config)
```


```c++ 
Train(const float * data, const size_t n_points, const float * queries = nullptr, const size_t n_queries = 0)
```

&emsp;&emsp;Run SuperKMeans training. It can only be called once per object, and requires `n_points >= n_clusters`.   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `data`: Pointer to training vectors. Size: n_points * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_points`: Number of training vectors   
&emsp;&emsp;&emsp;&emsp;• `queries` (optional): Pointer to query vectors for recall-based early termination (see `recall_tol`). Size: n_queries * dimensionality    
&emsp;&emsp;&emsp;&emsp;• `n_queries` (optional): Number of queries. With `sample_queries = true`, `queries` can be `nullptr` and `n_queries` are sampled from the data    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<float> centroids`: Trained centroids. Size: n_clusters * dimensionality        

```c++ 
TrainInPlace(float * data, const size_t n_points, const float * queries = nullptr, const size_t n_queries = 0)
```

&emsp;&emsp;Memory-saving variant of `Train()`: the data is transformed in the caller's buffer, so no copy of it is allocated.    
&emsp;&emsp;After the call, `data` holds the rotated vectors and the returned centroids are in the same rotated domain (`unrotate_centroids` is forced to `false`).    
&emsp;&emsp;Requires `sampling_fraction = 1.0`; a smaller value is overridden with a warning.   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `data`: Pointer to training vectors. Overwritten with the rotated vectors. Size: n_points * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_points`, `queries`, `n_queries`: As in `Train()`    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<float> centroids`: Trained centroids, in the rotated domain. Size: n_clusters * dimensionality        

```c++ 
Assign(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

&emsp;&emsp;Assign vectors to their nearest centroid using exact `float32` brute force search (full GEMM).    
&emsp;&emsp;It does not need (nor use) a trained state: it works on any vectors and centroids, e.g., new vectors to add to an index.    
&emsp;&emsp;The vectors and centroids must be in the same domain. With the default `unrotate_centroids = true`, pass the original vectors; after `TrainInPlace()` or with `unrotate_centroids = false`, the centroids are rotated, so the vectors must be rotated too.   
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

&emsp;&emsp;Quantized counterpart of `Assign()`: it fits a fresh quantizer (of the class' scheme `q`) on `vectors`, encodes the vectors and centroids, and assigns them in the quantized domain.    
&emsp;&emsp;Like `Assign()`, it does not need (nor modify) a trained state and works on any vectors; the same domain rule applies. The assignments are approximate, as distances are computed on quantized vectors.   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `vectors`: Pointer to vectors to assign. Size: n_vectors * dimensionality    
&emsp;&emsp;&emsp;&emsp;• `centroids`: Pointer to centroids. Size: n_centroids * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_vectors`: Number of vectors to assign    
&emsp;&emsp;&emsp;&emsp;• `n_centroids`: Number of centroids    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<uint32_t> assignments`: Index of the nearest centroid of each vector. Size: n_vectors   


```c++ 
AssignTrainingPoints(const float * vectors, const float * centroids, const size_t n_vectors, const size_t n_centroids)
```

&emsp;&emsp;Fast assignment of the **training vectors**, using GEMM+PRUNING with the trained state instead of a brute force search.    
&emsp;&emsp;Requires a previous `Train()` (or `TrainInPlace()`), and must receive the same vectors passed to it (after `TrainInPlace()`, the buffer it overwrote) and the centroids it returned. It throws if the object is not trained or if `n_vectors` differs from the number of training vectors.    
&emsp;&emsp;With `sampling_fraction = 1.0` (the default of the hierarchical and e-means variants), it reuses the trained state and the assignments from the training.    
&emsp;&emsp;With `sampling_fraction < 1.0`, `f32` reuses the assignments of the sampled vectors, while the quantized schemes fall back to `QuantizedAssign()` (with a warning).    
&emsp;&emsp;When pruning is disabled or not applicable, `f32` falls back to `Assign()` (with a warning).   
&emsp;&emsp;**Parameters**:    
&emsp;&emsp;&emsp;&emsp;• `vectors`: Pointer to the training vectors. Size: n_vectors * dimensionality    
&emsp;&emsp;&emsp;&emsp;• `centroids`: Pointer to the centroids returned by `Train()`. Size: n_centroids * dimensionality     
&emsp;&emsp;&emsp;&emsp;• `n_vectors`: Number of training vectors    
&emsp;&emsp;&emsp;&emsp;• `n_centroids`: Number of centroids    
&emsp;&emsp;**Returns**:    
&emsp;&emsp;&emsp;&emsp;• `std::vector<uint32_t> assignments`: Index of the nearest centroid of each vector. Size: n_vectors   

### Accessors

| Function | Returns |
| --- | --- |
| `IsTrained()` | Whether the object has been trained |
| `GetNClusters()`, `GetDimensionality()` | The number of clusters and the dimensionality |
| `GetIterationStats()` | One `SuperKMeansIterationStats` per training iteration: objective (WCSS), centroid shift, recall, fraction of vectors not pruned, and `d'` |
| `GetState()` | `SuperKMeansState`: how training was carried out (in place or not, whether the data was rotated, the rotator, and the code size and number of encoded vectors) |
| `GetQuantizer()` | The fitted quantizer (`nullptr` before training) |
| `GetQuantizedData()` | The encoded training vectors (`nullptr` for `f32`) |
| `static ComputeWCSS(data, centroids, assignments, n_vectors, d)` | The within-cluster sum of squares, computed in `float32` |