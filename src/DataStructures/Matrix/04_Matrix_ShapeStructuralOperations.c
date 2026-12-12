#include "Matrix_Internal.h"

void Matrix_TransposeInPlace(Matrix *restrict M) 
{
    CHECK_NULL(M);
    CHECK_UNARY_OP(M, UNARY_MAT_OP_NON_EMPTY);

    if (_has_flags(M, (MAT_SCALAR)) || _has_flags(M, (MAT_DIAGONAL)) || _has_flags(M, (MAT_SYMMETRIC)) || _has_flags(M, (MAT_IDENTITY))) return;
    if (_has_flags(M, (MAT_ZERO)))
    {
        uint32_t temp = M->rows;
        M->rows = M->cols;
        M->cols = temp;
        return;
    }

    // Temp buffer for transposed data
    float *buffer = malloc((size_t)M->rows * M->cols * sizeof(float));
    if (buffer == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for temporary buffer.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Transpose temp buffer, free M's previous data and overwrite
    _col_major_data(M, buffer);
    free(M->data);
    M->data = buffer;

    uint32_t temp = M->rows;
    M->rows = M->cols;
    M->cols = temp;

    _init_flags(M, FLAGOP_SIMPLE);
}

Matrix* Matrix_Transpose(Matrix const *restrict M)
{
    CHECK_NULL(M);
    CHECK_UNARY_OP(M, UNARY_MAT_OP_NON_EMPTY);

    Matrix *restrict M_T = Matrix_DeepCopy(M);
    Matrix_TransposeInPlace(M_T);
    return M_T;
}

void Matrix_ReshapeInPlace(Matrix *restrict M, const uint32_t rows, const uint32_t cols)
{
    CHECK_NULL(M);
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);
    if ((size_t)rows * cols != (size_t)M->rows * M->cols)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Cannot reshape matrix of shape (%u, %u)[%u] to (%u, %u)[%u].\n", 
                __FILE__, __LINE__, __func__, M->rows, M->cols, M->rows * M->cols, rows, cols, rows * cols);
        exit(EXIT_FAILURE);
    }

    M->rows = rows;
    M->cols = cols;

    bool zero_cache = _has_flags(M, (MAT_ZERO));
    _remove_flags(M, FLAGOP_ALL);
    _init_flags(M, FLAGOP_SIMPLE);
    if (zero_cache) _set_flags(M, (MAT_ZERO));
}

Matrix* Matrix_Reshape(Matrix const *restrict M, const uint32_t rows, const uint32_t cols)
{
    CHECK_NULL(M);
    CHECK_NOT_ZERO(rows, cols);
    CHECK_SHAPE_SIZEMAX(rows, cols);

    Matrix *restrict M_ret = Matrix_DeepCopy(M);
    Matrix_ReshapeInPlace(M_ret, rows, cols);
    return M_ret;
}

Matrix* Matrix_Slice(Matrix const *restrict M, const uint32_t R_start, const uint32_t R_end, const uint32_t C_start, const uint32_t C_end)
{
    CHECK_NULL(M);
    CHECK_BOUNDS(R_start, 0, R_end, R_end, 1, M->rows + 1);
    CHECK_BOUNDS(C_start, 0, C_end, C_end, 1, M->cols + 1);
    if (R_end <= R_start || C_end <= C_start)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Exclusive end must be greater than inclusive start.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    const uint32_t rows   = R_end - R_start;
    const uint32_t cols   = C_end - C_start;
    const uint32_t M_cols = M->cols;

    Matrix *restrict M_ret = Matrix_Create(rows, cols, NULL);
    for (uint32_t i = 0; i < rows; i++)
    {
        memcpy(M_ret->data + (size_t)i * cols, M->data + ((size_t)R_start + i) * M_cols + C_start, (size_t)cols * sizeof(float));
    }

    _init_flags(M_ret, FLAGOP_SIMPLE);
    if (_has_flags(M, (MAT_ZERO))) _set_flags(M_ret, (MAT_ZERO));
    
    return M_ret;
}

Matrix* Matrix_Concat(Matrix const *restrict M1, Matrix const *restrict M2, const Axis2D axis)
{
    CHECK_NULL(M1, M2);
    switch (axis) {
        case HORIZONTAL: 
            CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_CONCAT_LEFT); 
            CHECK_SHAPE_SIZEMAX(M1->rows, M1->cols + M2->cols);
            break;
        case VERTICAL:   
            CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_CONCAT_DOWN); 
            CHECK_SHAPE_SIZEMAX(M1->rows + M2->rows, M1->cols);
            break;
        default: 
            fprintf(stderr, "[ERROR] %s:%d (%s): Invalid Axis, must be one of [HORIZONTAL, VERTICAL].\n", __FILE__, __LINE__, __func__);
            exit(EXIT_FAILURE);
    }

    Matrix *restrict M = Matrix_DeepCopy(M1);
    const uint32_t new_rows = (axis == HORIZONTAL) ? M1->rows : M1->rows + M2->rows;
    const uint32_t new_cols = (axis == HORIZONTAL) ? M1->cols + M2->cols : M1->cols;

    float *buffer = realloc(M->data, (size_t)new_rows * new_cols * sizeof(float));
    if (buffer == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for Matrix of shape (%u, %u).\n", __FILE__, __LINE__, __func__, new_rows, new_cols);
        exit(EXIT_FAILURE);
    }
    M->data = buffer;

    float *restrict dst_ptr = M->data;
    switch (axis) {
        case HORIZONTAL:
        {
            const uint32_t old_cols = M1->cols;
            const uint32_t add_cols = M2->cols;

            for (uint32_t i = M1->rows; i-- > 0; ) 
            {
                memmove(M->data + (i * new_cols), M->data + (i * old_cols), old_cols * sizeof(float));
                memcpy(M->data + (i * new_cols) + old_cols, M2->data + (i * add_cols), add_cols * sizeof(float));
            }
            break;
        }
        case VERTICAL:
        {
            memcpy(dst_ptr + (size_t)M->rows * M->cols, M2->data, (size_t)M2->rows * M2->cols * sizeof(float));
            break;
        }
        default: break;
    }
    M->rows = new_rows;
    M->cols = new_cols;
    
    _remove_flags(M, FLAGOP_ALL);
    _init_flags(M, FLAGOP_SIMPLE);
    if (_has_flags(M1, (MAT_ZERO)) && _has_flags(M2, (MAT_ZERO))) _set_flags(M, (MAT_ZERO));
    return M;
}

    // Matrix* MatrixBroadcastAdd(Matrix const *restrict M, Matrix const *restrict vec, Axis2D axis);