# CUDA Matrix Multiplier
![nVIDIA](https://img.shields.io/badge/cuda-000000.svg?style=for-the-badge&logo=nVIDIA&logoColor=green)
![C](https://img.shields.io/badge/c-%2300599C.svg?style=for-the-badge&logo=c&logoColor=white)

A robust, GPU-accelerated matrix multiplication program written in CUDA C. This program populates matrices of any user-specified dimensions with random double-precision floating-point numbers, transfers them to the GPU for parallel computation, and retrieves the results back to the CPU.

## Features

* **Dynamic Matrix Dimensions:** Specify the exact rows and columns for both matrices via command-line arguments.
* **Customizable Execution Configuration:** Manually define the number of CUDA blocks to use for the computation to optimize for your specific hardware.
* **Automatic Matrix Population:** Matrices are automatically filled with random double-precision values (between 0.0 and 10.0) for immediate testing and benchmarking.
* **Robust Error Handling:** 
  * Prevents execution if matrix dimensions are mathematically incompatible for multiplication (`col1 != row2`).
  * Checks against maximum CUDA hardware limits, ensuring threads per block do not exceed 1024.
  * **GPU Out-Of-Memory (OOM) Protection:** Gracefully catches `cudaMalloc` failures for massive matrices, preventing silent crashes or garbage data returns.
* **Smart Output Display:** Automatically truncates matrix console output to a 5x5 sub-matrix if the dimensions are too large, preventing your terminal from being flooded with data.

## Prerequisites

To compile and run this project, you will need:
* An NVIDIA GPU with CUDA architecture support.
* The [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) installed (specifically the `nvcc` compiler).
* A C compiler compatible with your CUDA Toolkit (e.g., GCC for Linux, MSVC for Windows).

## Installation & Compilation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Afzaal-Ahmad-Durrani/cuda-matrix-multiplier.git
   cd cuda-matrix-multiplier
   ```

2. **Compile the CUDA code using <code>nvcc</code>:**
    ```bash
    nvcc cuda-matrix-multiplication.cu -o cuda_mat_mul
    ```

## Usage

The program requires exactly 5 command-line arguments to execute successfully.
```bash
./cuda_mat_mul <block_count> <row1> <col1> <row2> <col2>
```

### Prameters:
- <code>block_count</code>: The number of thread blocks to allocate in the 1D CUDA grid.

- <code>row1</code>: Number of rows in Matrix A.

- <code>col1</code>: Number of columns in Matrix A.

- <code>row2</code>: Number of rows in Matrix B.

- <code>col2</code>: Number of columns in Matrix B.

### Example Run:
Multiply a 1000x500 matrix with a 500x800 matrix using 782 execution blocks:
```bash
./cuda_mat_mul 782 1000 500 500 800
```

## Architecture and Workflow

1. **Initialization:** The CPU validates user inputs, calculates the necessary threads per block based on the total elements, and allocates host memory.

2. **Data Generation:** Matrix A and Matrix B are populated with <code>random</code> double numbers.

3. **Memory Transfer (Host to Device):** Memory is allocated on the GPU using <code>cudaMalloc</code>. The program actively checks for <code>cudaSuccess</code>. If successful, matrices are copied to the GPU via <code>cudaMemcpy</code>.

4. **Kernel Execution:** A 1D flat grid of blocks and threads is launched. Each thread calculates a specific element of the resulting Matrix C using a standard row-by-column dot product.

5. **Memory Retrieval (Device to Host):** After calling <code>cudaDeviceSynchronize()</code>, the resulting Matrix C is copied back to the main system memory.

6. **Cleanup:** Both CPU memory (<code>free()</code>) and GPU memory (<code>cudaFree()</code>) are wiped clean to prevent memory leaks.


## Debugging Notes

During the development of this program, testing with extremely large dimensions (e.g, <code>./cuda_mat_mul 976563 1000 1000 1000 1000000</code>)
resulted in silent failures where the output matrix contained all zeros.

This issue was identified as the GPU running out of VRAM during the intial memory allocation phase. To fix this, explicit error handling using <code>cudaErro_t</code> was implemented around all <code>cudaMalloc</code> calls. The program now actively catches these states and safely exits with descriptive error messages when VRAM capacity is exceeded.