#include "Matrix_Internal.h"

Matrix* Matrix_Scale(Matrix const *restrict M, const float scale)
{
    CHECK_NULL(M);

    const uint32_t M_rows = M->rows;
    const uint32_t M_cols = M->cols;

    // Fast paths
    if (scale == 0.0f || _has_flags(M, MAT_ZERO)) return Matrix_CreateZeroes(M_rows, M_cols);
    if (scale == 1.0f) return Matrix_DeepCopy(M);

    Matrix *restrict M_ret = Matrix_Create(M_rows, M_cols, NULL);
    float8_scale_avx(M->data, M_ret->data, scale, (size_t)M_rows * M_cols);

    if (_has_flags(M, MAT_DIAGONAL))  _set_flags(M_ret, MAT_DIAGONAL);
    if (_has_flags(M, MAT_SYMMETRIC)) _set_flags(M_ret, MAT_SYMMETRIC);
    _update_check_scalar_flags(M_ret);
    return M_ret;
}

void Matrix_ScaleInPlace(Matrix *M, const float scale)
{
    CHECK_NULL(M);

    const uint32_t M_rows = M->rows;
    const uint32_t M_cols = M->cols;
    
    if (scale == 1.0f || _has_flags(M, (MAT_ZERO))) return;
    if (scale == 0.0f)
    {
        memset(M->data, 0, (size_t)M_rows * M_cols * sizeof(float));
        _remove_flags(M, (MAT_IDENTITY | VEC_UNIT));
        _set_flags(M, MAT_ZERO | (_has_flags(M, MAT_SQUARE) ? (MAT_DIAGONAL | MAT_SYMMETRIC) : MAT_NONE));
        return;
    }

    float8_scale_avx(M->data, M->data, scale, (size_t)M_rows * M_cols);

    _remove_flags(M, (MAT_IDENTITY | VEC_UNIT));
    _update_check_scalar_flags(M);
}

    // Matrix* Matrix_AddScalar(Matrix const *restrict M, const float scalar);
    // Matrix* MatrixNegate(Matrix const *restrict M);
    // Matrix* MatrixPow(Matrix const *restrict M, const float exp);
    // Matrix* MatrixMap(Matrix const *restrict M, float (*func)(float));
    // Matrix* MatrixMapInPlace(Matrix *dst, float (*func)(float));