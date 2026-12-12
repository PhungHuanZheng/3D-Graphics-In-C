#include "Matrix_Internal.h"

float Matrix_Trace(Matrix const *restrict M)
{
    CHECK_NULL(M);
    CHECK_UNARY_OP(M, UNARY_MAT_OP_SQUARE);

    const size_t M_cols = M->cols;
    float const *restrict M_data = M->data;

    float sum = 0;
    for (size_t i = 0, n = M->rows; i < n; i++)
        sum += M_data[i * M_cols + i];
    return sum;
}
    // float   MatrixNorm(Matrix const *restrict M, NormType type);
    // float   MatrixDet(Matrix const *restrict M);
    // Matrix* MatrixInverse(Matrix const *restrict M);
    // Matrix* MatrixSolve(Matrix const *restrict M, Matrix const *restrict b);
    // Matrix* MatrixDiag(Matrix const *restrict M);
    // size_t  MatrixRank(Matrix const *restrict M, float tol);