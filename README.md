<<<<<<< HEAD
# ATSFormer
=======
# ATSFormer
A Token-Pruning Framework Enables Efficient Representation of the Human Genome for RNA Modification Analysis
![](docs/ATSFormer.png)
![](docs/adaptive_token_sampling.png)

# Introduction
Modeling long genomic sequences remains challenging due to extreme sequence length, high redundancy, and the need for biological interpretability. Although Transformer-based architectures perform well across genomic tasks, their high computational cost and reliance on fixed tokenization limit scalability. To address this, we propose ATSFormer, a token-pruning Transformer framework featuring a differentiable, parameter-free Adaptive Token Sampling (ATS) module for efficient and biologically informed sequence modeling. ATS introduces no learnable parameters and integrates seamlessly into Transformer layers, reducing FLOPs and memory usage without additional training. Guided by attention-derived importance scores, ATS dynamically retains informative tokens while probabilistically discarding redundant ones, effectively shortening sequences without sacrificing performance. Crucially, preserved tokens correspond to key contributors to the model’s predictions, highlighting biologically meaningful sites and motifs. We evaluate ATSFormer on four benchmark RNA modification datasets derived from RMVar 2.0, covering A-to-I, m1A, m5C, and m7G. Experiments demonstrate that ATSFormer consistently outperforms state-of-the-art methods while achieving substantial computational savings. Structural analysis via AlphaFold3 further confirms the biological relevance of the motifs identified.
# Installation
**Base environment installation**

It is recommended to use conda to manage Python dependencies. Since this project relies on CUDA 12 libraries, please ensure that your CUDA version is compatible (you can check it using `nvidia-smi` or `nvcc -V`).
You should install Python 3.12 or later. You can install Python using conda.
```  
conda create -n myenv python=3.12 -y
# activate the installed environment
conda activate ATSFormer
```

# Usage
### Input   
* fasta file

### Run and reproduce   
**1.Use `train_5fold_cv.py` to reproduce the benchmark results of ATSFormer (multinomial–based adaptive sampling) under the five-fold cross-validation training strategy.**
```  
$ python train_5fold_cv.py
```
**2.Use `train_independent_split.py` to reproduce the benchmark results of ATSFormer (multinomial-based adaptive sampling) under an independent train/validation/test split training strategy.**
```  
$ python train_independent_split.py
```
**3.Use `train_inverse_transform_sampling.py` in the `ATSFormer_inverse_transform_sampling` directory to implement ATSFormer-IT with inverse transform–based adaptive sampling.**
```  
$ train_inverse_transform_sampling.py
```

### Output
The Output will be saved in the following forms:
* **.pth file:** saved model to reproduce results.
* **.log file:** saved model's performance, including ACC, SE, SP, MCC, AUC and so on.

# Contact 
If you have any questions, you can contact me from the email: <gaowj@mail.sdu.edu.cn>.
>>>>>>> 0aef996 (first commit)
