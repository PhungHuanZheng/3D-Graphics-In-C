#include "Matrix_Internal.h"

float Matrix_Get(Matrix const *restrict M, const uint32_t row, const uint32_t col)
{
    CHECK_NULL(M);
    CHECK_BOUNDS(row, 0, M->rows, col, 0, M->cols);
    
    return M->data[(size_t)row * M->cols + col];
}

void Matrix_Set(Matrix *restrict M, const uint32_t row, const uint32_t col, const float val)
{
    CHECK_NULL(M);
    CHECK_BOUNDS(row, 0, M->rows, col, 0, M->cols);

    M->data[(size_t)row * M->cols + col] = val;

    _remove_flags(M, MAT_ZERO | MAT_IDENTITY | MAT_DIAGONAL | MAT_SYMMETRIC | VEC_UNIT);
    if (_has_flags(M, MAT_SCALAR))
    {
        _set_flags(M, MAT_DIAGONAL | MAT_SYMMETRIC);
        if (val == 0.0f) _set_flags(M, MAT_ZERO);
        if (val == 1.0f) _set_flags(M, MAT_IDENTITY);
    }
}

Matrix* Matrix_GetRow(Matrix const *restrict M, const uint32_t row)
{
    CHECK_NULL(M);
    CHECK_BOUNDS(row, 0, M->rows);

    const uint32_t M_cols = M->cols;

    Matrix *M_RET_row = Matrix_Create(1, M_cols, NULL);
    memcpy(M_RET_row->data, M->data + ((size_t)row * M_cols), (size_t)M_cols * sizeof(float));

    if (_has_flags(M, MAT_ZERO))
    {
        _set_flags(M_RET_row, MAT_ZERO);
        if (_has_flags(M_RET_row, MAT_SCALAR)) _set_flags(M_RET_row, MAT_DIAGONAL | MAT_SYMMETRIC);
    }
    return M_RET_row;
}

Matrix* Matrix_GetCol(Matrix const *restrict M, const uint32_t col)
{
    CHECK_NULL(M);
    CHECK_BOUNDS(col, 0, M->cols);

    const uint32_t M_rows = M->rows;
    const uint32_t M_cols = M->cols;

    Matrix *M_RET_col = Matrix_Create(M_rows, 1, NULL);
    for (uint32_t i = 0; i < M_rows; i++)
        M_RET_col->data[i] = M->data[(size_t)i * M_cols + col];

    if (_has_flags(M, MAT_ZERO))
    {
        _set_flags(M_RET_col, MAT_ZERO);
        if (_has_flags(M_RET_col, MAT_SCALAR)) _set_flags(M_RET_col, MAT_DIAGONAL | MAT_SYMMETRIC);
    }
    return M_RET_col;
}