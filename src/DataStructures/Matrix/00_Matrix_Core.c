#include "Matrix_Internal.h"

// Init MatrixPool
_Thread_local MatrixPool current_pool = {0};
_Thread_local MatrixPool *active_pool = NULL;

Matrix* Matrix_Create(const uint32_t rows, const uint32_t cols, float const *restrict data)
{
    CHECK_SHAPE_SIZEMAX(rows, cols);
    CHECK_NOT_ZERO(rows, cols);

    const size_t alloc_size = (size_t)rows * cols * sizeof(float);
    Matrix *M = malloc(sizeof(Matrix));
    if (M == NULL && alloc_size != 0)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Matrix of shape (%u, %u).\n", __FILE__, __LINE__, __func__, rows, cols);
        exit(EXIT_FAILURE);
    }
    M->data = malloc(alloc_size);
    if (M->data == NULL && alloc_size != 0)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Matrix of shape (%u, %u).\n", __FILE__, __LINE__, __func__, rows, cols);
        exit(EXIT_FAILURE);
    }
    M->rows = rows;
    M->cols = cols;
    M->flags = MAT_NONE;

    // If initializer list provided, initialize with values
    // Matrix has ownership of pointer
    if (data != NULL) memcpy(M->data, data, alloc_size);

    _init_flags(M, FLAGOP_SIMPLE);
    return _track_matrix(M);
}

void Matrix_Print(Matrix const *restrict M, bool debug)
{
    CHECK_NULL(M);
    CHECK_UNARY_OP(M, UNARY_MAT_OP_NON_EMPTY);

    const uint32_t M_rows          = M->rows;
    const uint32_t M_cols          = M->cols;
    float const *restrict data_ptr = M->data;

    printf("Matrix %p:\n[[", (void*)M);
    for (uint32_t i = 0; i < M_rows; i++)
    {
        if (i != 0) printf(" [");
        for (uint32_t j = 0; j < M_cols; j++)
        {
            printf("%f", data_ptr[(size_t)i * M_cols + j]);
            if (j != M_cols - 1) printf(", ");
            else if (i != M_rows - 1) printf("],");
        }
        if (i != M_rows - 1) printf("\n");
        else printf("]]\n");
    }

    if (debug)
    {
        const size_t data_bytes = sizeof(float) * (size_t)M_rows * M_cols;
        printf("Shape: (%u, %u) (%s)\n", M_rows, M_cols, M_rows == M_cols ? "Square" : "Non-square");
        printf("Data:  %zu Bytes\n", data_bytes);
        printf("Total: %zu Bytes\n", data_bytes + sizeof(Matrix));
    }
}

#pragma region Internal Helpers

MatrixPool* OPEN_MATRIX_POOL(void)
{
    MatrixPool *pool = malloc(sizeof(MatrixPool));
    if (pool == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for MatrixPool of capacity (%u).\n", __FILE__, __LINE__, __func__, MAX_POOL_SIZE);
        exit(EXIT_FAILURE);
    }
    pool->count = 0;
    pool->prev  = active_pool ? active_pool : &current_pool;
    memset(pool->matrices, 0, sizeof(pool->matrices));

    active_pool = pool;
    return pool;
}

void ENTER_MATRIX_POOL(MatrixPool *restrict pool)
{
    if (pool == NULL) return;
    active_pool = pool;
}

void DRAIN_MATRIX_POOL(MatrixPool *restrict pool)
{
    if (pool == NULL) return;

    for (int i = 0; i < pool->count; ++i)
    {
        Matrix *M = pool->matrices[i];
        if (M)
        {
            free(M->data);
            free(M);
            pool->matrices[i] = NULL;
        }
    }
    pool->count = 0;
}

void DESTROY_MATRIX_POOL(MatrixPool *restrict pool)
{
    DRAIN_MATRIX_POOL(pool);

    // Pop active_pool back to the previous pool
    if (active_pool == pool)
        active_pool = pool->prev ? pool->prev : &current_pool;

    // Only free heap-allocated pools, never the thread-local static current_pool
    if (pool != &current_pool)
        free(pool);
}

Matrix* _track_matrix(Matrix *restrict M)
{
    if (!M) return NULL;
    MatrixPool *pool = active_pool ? active_pool : &current_pool;

    if (pool->count >= MAX_POOL_SIZE)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Matrix pool capacity (%d) exceeded.\n", __FILE__, __LINE__, __func__, MAX_POOL_SIZE);
        exit(EXIT_FAILURE);
    }
    pool->matrices[pool->count++] = M;
    return M;
}

void _col_major_data(Matrix const *restrict M, float *restrict dst)
{
    const uint32_t M_rows          = M->rows;
    const uint32_t M_cols          = M->cols;
    float const *restrict data_ptr = M->data;

    for (uint32_t i = 0; i < M_rows; i++)
    {
        for (uint32_t j = 0; j < M_cols; j++)
        {
            dst[j * M_rows + i] = data_ptr[i * M_cols + j];
        }
    }
}

void _update_check_scalar_flags(Matrix *M)
{
    if (_has_flags(M, (MAT_SCALAR)))
    {
        _set_flags(M, (MAT_DIAGONAL | MAT_SYMMETRIC));
        if (M->data[0] == 0.0f) _set_flags(M, (MAT_ZERO));
        else if (M->data[0] == 1.0f) _set_flags(M, (MAT_IDENTITY));
    }
}

void _init_flags(Matrix *restrict M, FlagRegisterOp op)
{   
    // MAT_NONE Guard
    if (!M || M->rows == 0 || M->cols == 0)
    {
        M->flags = MAT_NONE;
        return;
    }

    const uint32_t M_rows = M->rows;
    const uint32_t M_cols = M->cols;
    uint32_t M_flags      = M->flags;

    // Simple flags
    if (op == FLAGOP_ALL || op == FLAGOP_SIMPLE)
    {
        M_flags &= ~(uint32_t)(MAT_SQUARE | MAT_VECTOR | MAT_SCALAR);
        if (M_rows == M_cols) M_flags |= MAT_SQUARE;
        if (M_rows != 0 && M_cols == 1) M_flags |= MAT_VECTOR;
        if (M_rows == 1 && M_cols == 1) M_flags |= MAT_SCALAR;
    }

    // Complex flags
    if (op == FLAGOP_ALL || op == FLAGOP_COMPLEX)
    {
        // M_flags &= ~(uint32_t)(MAT_SQUARE | MAT_VECTOR | MAT_SCALAR);
        // if (M_rows == M_cols) M_flags |= MAT_SQUARE;
        // if (M_rows != 0 && M_cols == 1) M_flags |= MAT_VECTOR;
        // if (M_rows == 1 && M_cols == 1) M_flags |= MAT_SCALAR;
    }

    // Vector flags
    if (op == FLAGOP_ALL || op == FLAGOP_VECTOR)
    {
        /*VEC_UNIT*/
    }

    M->flags = M_flags;
}

#pragma endregion