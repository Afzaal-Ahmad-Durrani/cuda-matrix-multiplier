/*
    Problem Statement:
        Cuda program for matrix multiplication. two cmd arguments should be passed.
        First one for number of blocks and the other for matrix size.
*/

/*
    ==========MY SOLUTION==========
    -   Implemented a program that can mutiply any order matrices if multiplication is possible.
    -   The matrices are populated with random double data.
    -   The program first checks if multiplication is possibel then
        moves the data to the GPU and perform multiplication. Then the the result is returned to the CPU.
    -   i have used some of the code from my previous programs for matrix mutliplication
        such as matrix filling with random doubles and displaying of matrices.
    -   Usage : <program> <number of blocks> <rows of matrixA> <columns of matrixA> <rows of matrixB> <columns of matrixB>
*/


#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>


// this function returns a random double between the given range
double get_random_number(double min, double max)
{
    double number = (double)rand() / (double)RAND_MAX;
    return min + number * (max - min);
}

// This is kernel that is executed by the GPU
__global__ void multiplyKernel(double* matrixA, double* matrixB, double* matrixC, int row1, int col1, int col2)
{
    // I will be arranging the blocks in 1D flat grid
    // also the threads will also be arranged in 1D flat
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;          // global ID for each thread

    int row = thread_id / col2;    // row of result matrix
    int col = thread_id % col2;    // column of the result matrix


    // multiplication logic
    if(row < row1 && col < col2)
    {
        double sum =  0;
        for(int i=0; i<col1 ; i++)
        {
            sum += matrixA[row * col1 + i] * matrixB[i * col2 + col];
        }
        matrixC[row * col2 + col] = sum;
    }
}

int main(int argc, char* argv[])
{
    // what if users enter invalid arrguments for the program
    if (argc != 6)
    {
        printf("Enter all the arguments for the program\n");
        printf("Usage: %s <block_count> <row1> <col1> <row2> <col2>\n", argv[0]);
        return 1;
    }

    // Seed for the random number generator
    srand(time(NULL));

    // initializing the values for the block count and dimensions of the matrices
    int block_count =atoi(argv[1]);
    int row1 = atoi(argv[2]);
    int col1 = atoi(argv[3]);
    int row2 = atoi(argv[4]);
    int col2 = atoi(argv[5]);

    int total_elements = row1 * col2;  // totalnumber of elements to be calculated for the result matrix
    int thread_per_block = (total_elements + block_count - 1) / block_count;  // count opf thread per block

    // check for the multiplication
    if (col1 != row2)
    {
        printf("Dimension Error!!!!!!!\n");
        printf("Cannot multiply these two matrices\n");
        return 1;
    }

    // as Maximum number of thread per block can only 1024 or less
    if (thread_per_block > 1024)
    {
        printf("Error!!! Cannot have more that 1024 threads per block.\nIncrease the number of Blocks!\n");
        int blocks = total_elements / 1024;
        printf("Number of blocks should be greather than %d for this matrix mutilplication\n",blocks);
        return 1;
    }


    // Allocating memory for the matrices
    double* matrixA = (double*)malloc(row1 * col1 * sizeof(double));
    double* matrixB = (double*)malloc(row2 * col2 * sizeof(double));
    double* matrixC = (double*)malloc(row1 * col2 * sizeof(double));


    // Populating the matrices with random numbers
    // first matrix
    for (int i = 0; i < row1; i++)
    {
        for (int j = 0; j < col1; j++)
        {
            matrixA[i * col1 + j] = get_random_number(0.0, 10.0);
        }
    }
    // second matrix
    for (int i = 0; i < row2; i++)
    {
        for (int j = 0; j < col2; j++)
        {
            matrixB[i * col2 + j] = get_random_number(0.0, 10.0);
        }
    }


    // below code was use to test the matrix data
    //  If the matrices are two large a=only top 5 x 5 submatrix will be shown
    int r, c;
    printf("First Matrix------\n");

    if (row1 > 5 || col1 > 5)
    {
        printf("(Only showing up to top 5x5 submatrix)\n");
    }
    r = (row1 > 5) ? 5 : row1;
    c = (col1 > 5) ? 5 : col1;

    for (int i = 0; i < r; i++)
    {
        for (int j = 0; j < c; j++)
        {
            printf("%lf\t", matrixA[i * col1 + j]);
        }
        printf("\n");
    }


    printf("\n\nSecond Matrix------\n");
    if (row2 > 5 || col2 > 5)
    {
        printf("(Only showing up to top 5x5 submatrix)\n");
    }
    r = (row2 > 5) ? 5 : row2;
    c = (col2 > 5) ? 5 : col2;

    for (int i = 0; i < r; i++)
    {
        for (int j = 0; j < c; j++)
        {
            printf("%lf\t", matrixB[i * col2 + j]);
        }
        printf("\n");
    }

    double* matrixA_d;
    double* matrixB_d;
    double* matrixC_d;


    // If i run the program ./bin/cuda_mat_mul 976563 1000 1000 1000 1000000 it gives me
    // all zeros in result matrix. Why???
    // Debugging time!!!!!!

/*
    // comment out the memory allocation code
    cudaMalloc((void**)&matrixA_d, row1 * col1 * sizeof(double));
    cudaMemcpy(matrixA_d, matrixA , row1 * col1 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMalloc((void**)&matrixB_d, row2 * col2 * sizeof(double));
    cudaMemcpy(matrixB_d, matrixB, row2 * col2 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMalloc((void**)&matrixC_d, row1 * col2 * sizeof(double));
*/
    // Aghhh , milgya . when i run the program for matrices of 1000 1000 1000 1000000 i ran out of gpu memory. so the matrix is not allocated any memory.
    // and just returns all zero (uninitialized values)
    // Now i add error handling to tackle such situation.


    // allocating memory on the GPU and also checking for any errors during allocation
    cudaError_t error;
    error = cudaMalloc((void**)&matrixA_d, row1 * col1 * sizeof(double));
    if(error != cudaSuccess)
    {
        printf("Error allocating momory on GPU for matrixA_d: %s\n",cudaGetErrorString(error));
        return 1;
    }
    cudaMemcpy(matrixA_d, matrixA , row1 * col1 * sizeof(double), cudaMemcpyHostToDevice);

    error = cudaMalloc((void**)&matrixB_d, row1 * col2 * sizeof(double));
    if(error != cudaSuccess)
    {
        printf("Error allocating momory on GPU for matrixB_d: %s\n",cudaGetErrorString(error));
        return 1;
    }
    cudaMemcpy(matrixB_d, matrixB, row2 * col2 * sizeof(double), cudaMemcpyHostToDevice);

    error = cudaMalloc((void**)&matrixC_d, row1 * col2 * sizeof(double));
    if(error != cudaSuccess)
    {
        printf("Error allocating momory on GPU for matrixC_d: %s\n",cudaGetErrorString(error));
        return 1;
    }

    // Finally the problem is solved. Now if the GPU run out of memory the program will stop with error message


    // Now launch the kernel with execution configuration
    multiplyKernel<<<block_count,thread_per_block>>>(matrixA_d,matrixB_d,matrixC_d,row1,col1,col2);
    // synchronizing the Cuda Device
    cudaDeviceSynchronize();

    // copying the Result matrix from GPU to CPU
    cudaMemcpy(matrixC,matrixC_d, row1 * col2 * sizeof(double), cudaMemcpyDeviceToHost);

    // Printing the final Matrix after multiplication
    printf("\nFinal Matrix:\n");

    if (row1 > 5 || col2 > 5)
    {
        printf("(Only showing up to top 5x5 submatrix)\n");
    }

    r = (row1 > 5) ? 5 : row1;
    c = (col2 > 5) ? 5 : col2;

    for (int i = 0; i < r ; i++)
    {
        for (int j = 0; j < c; j++)
        {
            printf("%lf\t", matrixC[i * col2 + j]);
        }
        printf("\n");
    }


    // cleanig the allocatd memory from the main memory
    free(matrixA);
    free(matrixB);
    free(matrixC);

    // cleaning the allocated Memory on the GPU
    cudaFree(matrixA_d);
    cudaFree(matrixB_d);
    cudaFree(matrixC_d);

    return 0;
}
