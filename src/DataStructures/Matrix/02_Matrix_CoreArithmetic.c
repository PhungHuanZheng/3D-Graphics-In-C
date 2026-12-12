#include "Matrix_Internal.h"

static void _update_elementwise_inplace_flags(Matrix *M1, Matrix const *M2, bool keep_diag_symm)
{
    bool diag_cache = false, symm_cache = false;
    if (keep_diag_symm)
    {
        diag_cache = _has_flags(M1, MAT_DIAGONAL) && _has_flags(M2, MAT_DIAGONAL);
        symm_cache = _has_flags(M1, MAT_SYMMETRIC) && _has_flags(M2, MAT_SYMMETRIC);
    }

    _remove_flags(M1, (MAT_ZERO | MAT_IDENTITY | MAT_DIAGONAL | MAT_SYMMETRIC | VEC_UNIT));
    _update_check_scalar_flags(M1);

    if (keep_diag_symm)
    {
        if (diag_cache) _set_flags(M1, MAT_DIAGONAL);
        if (symm_cache) _set_flags(M1, MAT_SYMMETRIC);
    }
}

static void _update_elementwise_outofplace_flags(Matrix const *M1, Matrix const *M2, Matrix *dst)
{
    // Retain diagonal & symmetric flags
    if (_has_flags(M1, (MAT_DIAGONAL)) && _has_flags(M2, (MAT_DIAGONAL))) _set_flags(dst, MAT_DIAGONAL);
    if (_has_flags(M1, (MAT_SYMMETRIC)) && _has_flags(M2, (MAT_SYMMETRIC))) _set_flags(dst, MAT_SYMMETRIC);
    _update_check_scalar_flags(dst);
}

Matrix* Matrix_Add(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    const uint32_t M_rows = M1->rows;
    const uint32_t M_cols = M1->cols;

    // If any are zero
    if (_has_flags(M1, (MAT_ZERO))) return Matrix_DeepCopy(M2);
    if (_has_flags(M2, (MAT_ZERO))) return Matrix_DeepCopy(M1);

    Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
    float8_add_avx(M1->data, M2->data, M->data, (size_t)M_rows * M_cols);

    // Retain diagonal & symmetric flags
    _update_elementwise_outofplace_flags(M1, M2, M);
    return M;
}

void Matrix_AddInPlace(Matrix *M1, Matrix const *M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    // If any are zero
    if (_has_flags(M1, (MAT_ZERO))) 
    {
        memcpy(M1->data, M2->data, (size_t)M1->rows * M1->cols * sizeof(float)); 
        _clear_flags(M1, FLAGOP_COMPLEX);
        _set_flags(M1, M2->flags);
        return;
    }
    if (_has_flags(M2, (MAT_ZERO))) return;

    float8_add_avx(M1->data, M2->data, M1->data, (size_t)M1->rows * M1->cols);
    _update_elementwise_inplace_flags(M1, M2, true);
}

Matrix* Matrix_Sub(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    // If zero
    if (_has_flags(M2, (MAT_ZERO))) return Matrix_DeepCopy(M1);

    const uint32_t M_rows = M1->rows;
    const uint32_t M_cols = M1->cols;

    Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
    float8_sub_avx(M1->data, M2->data, M->data, (size_t)M_rows * M_cols);

    _update_elementwise_outofplace_flags(M1, M2, M);
    return M;
}

void Matrix_SubInPlace(Matrix *M1, Matrix const *M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    if (_has_flags(M2, MAT_ZERO)) return;

    float8_sub_avx(M1->data, M2->data, M1->data, (size_t)M1->rows * M1->cols);

    _update_elementwise_inplace_flags(M1, M2, true);
}

Matrix* Matrix_Hadamard(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    if (_has_flags(M1, MAT_ZERO) || _has_flags(M2, MAT_ZERO)) return Matrix_CreateZeroes(M1->rows, M1->cols);

    const uint32_t M_rows = M1->rows;
    const uint32_t M_cols = M1->cols;
    
    Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
    float8_mul_avx(M1->data, M2->data, M->data, (size_t)M_rows * M_cols);
    
    _update_elementwise_outofplace_flags(M1, M2, M);
    return M;
}

void Matrix_HadamardInPlace(Matrix *M1, Matrix const *M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    if (_has_flags(M1, MAT_ZERO)) return;
    if (_has_flags(M2, MAT_ZERO))
    {
        memset(M1->data, 0, (size_t)M1->rows * M1->cols * sizeof(float));
        _remove_flags(M1, MAT_IDENTITY);
        _set_flags(M1, MAT_ZERO | (_has_flags(M1, MAT_SQUARE) ? (MAT_DIAGONAL | MAT_SYMMETRIC) : MAT_NONE));
        return;
    }

    float8_mul_avx(M1->data, M2->data, M1->data, (size_t)M1->rows * M1->cols);

    _update_elementwise_inplace_flags(M1, M2, true);
}

Matrix* Matrix_Div(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);
    if (_has_flags(M2, MAT_ZERO))
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Division by zero matrix.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    const uint32_t M_rows = M1->rows;
    const uint32_t M_cols = M1->cols;

    Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
    float8_div_avx(M1->data, M2->data, M->data, (size_t)M_rows * M_cols);
    
    _update_elementwise_outofplace_flags(M1, M2, M);
    return M;
}

void Matrix_DivInPlace(Matrix *M1, Matrix const *M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);
    if (_has_flags(M2, MAT_ZERO))
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Division by zero matrix.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    float8_div_avx(M1->data, M2->data, M1->data, (size_t)M1->rows * M1->cols);

    _update_elementwise_inplace_flags(M1, M2, true);
}

// void Matrix_DotInPlace(Matrix *restrict M1, Matrix const *restrict M2)
// {
    
// }

Matrix* Matrix_Dot(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_DOT);
    CHECK_SHAPE_SIZEMAX(M1->rows, M2->cols);

    // Cache stuff
    const uint32_t M_rows = M1->rows;
    const uint32_t M_cols = M2->cols;
    const size_t K        = (size_t)M1->cols;

    // If dot with zero matrix
    if (_has_flags(M1, (MAT_ZERO)) || _has_flags(M2, (MAT_ZERO)))
        return Matrix_CreateZeroes(M1->rows, M2->cols);

    // If dot with identity matrix
    if (_has_flags(M1, MAT_IDENTITY)) return Matrix_DeepCopy(M2);
    if (_has_flags(M2, MAT_IDENTITY)) return Matrix_DeepCopy(M1);

    const bool M1_diag = _has_flags(M1, (MAT_DIAGONAL));
    const bool M2_diag = _has_flags(M2, (MAT_DIAGONAL));
    
    // If both diagonal
    if (M1_diag && M2_diag)
    {
        Matrix *M = Matrix_CreateZeroes(M_rows, M_cols);
        for (size_t i = 0; i < K; i++)
        {
            const size_t diag_idx = i * K + i;
            M->data[diag_idx] = M1->data[diag_idx] * M2->data[diag_idx];
        }

        _remove_flags(M, (MAT_ZERO));
        _set_flags(M, (MAT_DIAGONAL | MAT_SYMMETRIC));
        _update_check_scalar_flags(M);
        return M;
    }

    // If (Diag) . (Non-Diag)
    if (M1_diag)
    {
        Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
        for (size_t i = 0; i < M_rows; i++)
        {
            const float scalar            = M1->data[i * K + i];
            float const *restrict src_row = M2->data + i * M_cols;
            float *restrict dst_row       = M->data + i * M_cols;
            for (size_t j = 0; j < M_cols; j++)
                dst_row[j] = src_row[j] * scalar;
        }
        return M;
    }

    // If (Non-Diag) . (Diag)
    if (M2_diag)
    {
        Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
        for (size_t i = 0; i < M_rows; i++)
        {
            float const *restrict src_row = M1->data + i * K;
            float *restrict dst_row       = M->data + i * M_cols;
            for (size_t j = 0; j < M_cols; j++)
                dst_row[j] = src_row[j] * M2->data[j * M_cols + j];
        }
        return M;
    }

    Matrix *M = Matrix_Create(M_rows, M_cols, NULL);
    float const *restrict LHS = M1->data;
    float *restrict data_ptr = M->data;
    
    // If M2 is a single column or symmetric, no need to transpose
    if (M_cols == 1 || _has_flags(M2, MAT_SYMMETRIC))
    {
        float const *restrict RHS = M2->data;
        for (size_t i = 0, k = 0; i < M_rows; i++)
        {
            float const *restrict LHS_row = LHS + i * K;
            for (size_t j = 0; j < M_cols; j++, k++)
                data_ptr[k] = float8_dot_avx(LHS_row, RHS + j * K, K);
        }

        _update_check_scalar_flags(M);
        return M;
    }

    // Else if non single column M2, allocate contiguous block for RHS and temp
    float *restrict RHS = malloc((size_t)M2->rows * M2->cols * sizeof(float));
    if (RHS == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for temporary buffer.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    // Grab column major data
    _col_major_data(M2, RHS);
    
    // Dot product loop
    for (size_t i = 0, k = 0; i < M_rows; i++)
    {
        float const *restrict LHS_row = LHS + i * K;
        for (size_t j = 0; j < M_cols; j++, k++)
            data_ptr[k] = float8_dot_avx(LHS_row, RHS + j * K, K);
    }
    free(RHS);

    _update_check_scalar_flags(M);
    return M;
}