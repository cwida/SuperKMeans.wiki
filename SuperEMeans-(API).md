Implemented in [superemeans.h](https://github.com/cwida/SuperKMeans/blob/main/include/superkmeans/superemeans.h)


> ##  _struct_ `SuperEMeansConfig`

Class for the clustering parameters. Can be passed to the constructor of the `SuperEMeans` object.

&emsp;_uint32_t_ `iters = 2`    
&emsp;&emsp;Number of epochs, i.e., passes over the data

&emsp;_size_t_ `batch_size = 0`    
&emsp;&emsp;Number of points per mini-batch.    
&emsp;&emsp;If `0`, it is chosen from the number of points, clusters and epochs (a power of two, capped at roughly half of the points). `GetBatchSize()` returns the value used.

&emsp;_float_ `initial_step = 0.0f`    
&emsp;&emsp;Step of the exponential moving average (EMA) at the first mini-batch, in `[0, 1]`. It decays with a cosine schedule to 10% of its value at the end of training.    
&emsp;&emsp;If `0`, it is chosen from the number of points, clusters, epochs and the batch size. `GetInitialStep()` returns the value used.

&emsp;_size_t_ `assignment_chunk_size = 262144`    
&emsp;&emsp;Number of points assigned at once within a mini-batch. Bounds the memory used to gather the points of a mini-batch.

&emsp;_float_ `sampling_fraction = 1.0`   
&emsp;&emsp;Fraction of points to sample.

`SuperEMeansConfig` inherits from `SuperKMeansConfig`, so all its other fields (`seed`, `n_threads`, `pruning`, `angular`, `unrotate_centroids`, the quantization fields, `executor`, `allocator`, …) also apply; see [SuperKMeans (API)](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)).    
The early termination fields (`early_termination`, `tol`, `recall_tol`, `sample_queries`, `objective_k`, `ann_explore_fraction`) are ignored: training always runs all the epochs.

<br>

> ##  _class_ `SuperEMeans`

[e-means](https://arxiv.org/abs/2611.09501) on the SuperKMeans machinery: a mini-batch k-means in which, after each mini-batch is assigned, the centroids move towards the means of their assigned points with an exponential moving average. Rarely used centroids are periodically re-seeded by splitting popular ones. A couple of epochs are usually enough to converge.    
Assignments interleave GEMM routines and pruning kernels, as in SuperKMeans; the first epoch never prunes.

```c++
template <Quantization q = Quantization::f32>
class SuperEMeans : public SuperKMeans<q>
```

As in [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)), `q` selects the quantization scheme (same dimensionality constraints), with the aliases `SuperEMeansSQ8`, `SuperEMeansLVQ4` and `SuperEMeansRabitQ`.

### Public Functions

```c++ 
SuperEMeans(size_t n_clusters, size_t dimensionality)
```

```c++ 
SuperEMeans(size_t n_clusters, size_t dimensionality, const SuperEMeansConfig& config)
```


```c++ 
Train(const float * data, const size_t n_points)
```

&emsp;&emsp;Run SuperEMeans training for `iters` epochs. It can only be called once per object, and requires `n_points >= n_clusters`.   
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
GetBatchSize()
GetInitialStep()
```

&emsp;&emsp;The mini-batch size and initial EMA step used by `Train()`, including the ones chosen automatically.

`Assign()`, `QuantizedAssign()`, `AssignTrainingPoints()` and the accessors are inherited from [SuperKMeans](https://github.com/cwida/SuperKMeans/wiki/SuperKMeans-(API)). With the default `sampling_fraction = 1.0`, `AssignTrainingPoints()` reuses the trained state. 
