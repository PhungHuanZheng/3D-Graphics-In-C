#include "Matrix_Internal.h"

Matrix* Matrix_CreateZeroes(const uint32_t rows, const uint32_t cols)
{
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);

    const size_t alloc_size = (size_t)rows * cols;
    Matrix *M = malloc(sizeof(Matrix));
    if (M == NULL && alloc_size != 0)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Matrix of shape (%u, %u).\n", __FILE__, __LINE__, __func__, rows, cols);
        exit(EXIT_FAILURE);
    }
    M->data = calloc(alloc_size, sizeof(float));
    if (M->data == NULL && alloc_size != 0)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Matrix of shape (%u, %u).\n", __FILE__, __LINE__, __func__, rows, cols);
        exit(EXIT_FAILURE);
    }
    M->rows  = rows;
    M->cols  = cols;
    M->flags = MAT_ZERO;
    
    _init_flags(M, FLAGOP_SIMPLE);
    if (_has_flags(M, (MAT_SQUARE))) _set_flags(M, (MAT_DIAGONAL | MAT_SYMMETRIC));
    return _track_matrix(M);
}   

Matrix* Matrix_CreateFill(const uint32_t rows, const uint32_t cols, const float val)
{
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);

    // If filling with zeroes
    if (val == 0.0f)
        return Matrix_CreateZeroes(rows, cols);

    // If filling non-zeroes
    Matrix *M = Matrix_Create(rows, cols, NULL);
    for (size_t i = 0, n = (size_t)rows * cols; i < n; i++)
        M->data[i] = val;

    if (_has_flags(M, (MAT_SQUARE))) _set_flags(M, (MAT_SYMMETRIC));
    if (_has_flags(M, MAT_SCALAR))
    {
        _set_flags(M, (MAT_DIAGONAL));
        if (val == 1.0f) _set_flags(M, (MAT_IDENTITY));
    }
    return M;
}

Matrix* Matrix_CreateOnes(const uint32_t rows, const uint32_t cols)
{
    Matrix *M = Matrix_CreateFill(rows, cols, 1.0f);
    return M;
}

Matrix* Matrix_CreateIdentity(const uint32_t side_length)
{
    Matrix *M = Matrix_CreateZeroes(side_length, side_length);
    for (size_t i = 0; i < side_length; i++)
        M->data[i * side_length + i] = 1.0f;

    _set_flags(M, (MAT_IDENTITY | MAT_SYMMETRIC | MAT_DIAGONAL));
    _remove_flags(M, MAT_ZERO);
    return M;
}

Matrix* Matrix_CreateRandom(const uint32_t rows, const uint32_t cols, const float min, const float max)
{
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);
    if (max <= min)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): max must be greater than min.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    Matrix *restrict M = Matrix_Create(rows, cols, NULL);
    for (size_t i = 0, n = (size_t)rows * cols; i < n; i++)
    {
        float rand_float = min + ((float)rand() / (float)RAND_MAX) * (max - min);
        M->data[i] = rand_float;
    }

    if (_has_flags(M, MAT_SCALAR)) _set_flags(M, (MAT_DIAGONAL | MAT_SYMMETRIC));
    return M;
}

Matrix* Matrix_CreateNormal(const uint32_t rows, const uint32_t cols, const float mean, const float std)
{
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);
    if (std < 0)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Standard deviation must be a positive number.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // If std is 0
    if (std == 0.0f)
        return Matrix_CreateFill(rows, cols, mean);

    Matrix *restrict M = Matrix_Create(rows, cols, NULL);
    for (size_t i = 0, n = (size_t)rows * cols; i < n; i+=2)
    {
        float u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
        float u2 = (float)rand() / (float)RAND_MAX;
        float mag = sqrtf(-2.0f * logf(u1)) * std;
        float angle = 2.0f * (float)PI * u2;

        M->data[i] = mean + mag * cosf(angle);
        if (i + 1 < n)
            M->data[i + 1] = mean + mag * sinf(angle);
    }

    if (_has_flags(M, MAT_SCALAR)) _set_flags(M, (MAT_DIAGONAL | MAT_SYMMETRIC));
    return M;
}

Matrix* Matrix_DeepCopy(Matrix const *restrict M)
{
    CHECK_NULL(M);
    CHECK_UNARY_OP(M, UNARY_MAT_OP_NON_EMPTY);

    const uint32_t M_rows = M->rows;
    const uint32_t M_cols = M->cols;

    Matrix *M_cpy = Matrix_Create(M_rows, M_cols, NULL);
    memcpy(M_cpy->data, M->data, (size_t)M_rows * M_cols * sizeof(float));
    M_cpy->flags = M->flags;

    return M_cpy;
}