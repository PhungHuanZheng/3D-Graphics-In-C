#include "Matrix_Internal.h"

#pragma region Constructors

Matrix* MVector_Create2D(const float x, const float y)
{
    Matrix *M = Matrix_Create(2, 1, (float[]){x, y});

    _set_flags(M, (MAT_VECTOR));
    if (x == 0.0f && y == 0.0f) _set_flags(M, (MAT_ZERO));

    return M;
}

Matrix* MVector_Create3D(const float x, const float y, const float z)
{
    Matrix *M = Matrix_Create(3, 1, (float[]){x, y, z});

    _set_flags(M, (MAT_VECTOR));
    if (x == 0.0f && y == 0.0f && z == 0.0f) _set_flags(M, (MAT_ZERO));

    return M;
}

Matrix* MVector_Create4D(const float x, const float y, const float z, const float w)
{
    Matrix *M = Matrix_Create(4, 1, (float[]){x, y, z, w});

    _set_flags(M, (MAT_VECTOR));
    if (x == 0.0f && y == 0.0f && z == 0.0f && w == 0.0f) _set_flags(M, (MAT_ZERO));

    return M;
}

#pragma endregion

#pragma region Core Arithmetic

float MVector_Dot(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_SHAPE(M1, 0, 1);
    CHECK_SHAPE(M2, 0, 1);
    CHECK_BINARY_OP(M1, M2, BINARY_MAT_OP_ELEMENTWISE);

    return float8_dot_avx(M1->data, M2->data, M1->rows);
}

float MVector_Cross2D(Matrix const *restrict M1, Matrix const *restrict M2)
{
    CHECK_NULL(M1, M2);
    CHECK_SHAPE(M1, 2, 1);
    CHECK_SHAPE(M2, 2, 1);

    const float *M1_data = M1->data;
    const float *M2_data = M2->data;

    return M1_data[0] * M2_data[1] - M1_data[1] * M2_data[0];
}

Matrix* MVector_Cross3D(Matrix const *restrict M1, Matrix const *restrict M2, const bool pad)
{
    CHECK_NULL(M1, M2);
    CHECK_SHAPE(M1, 3, 1);
    CHECK_SHAPE(M2, 3, 1);

    const float *M1_data = M1->data;
    const float *M2_data = M2->data;

    if (pad)
        return MVector_Create4D(
            M1_data[1] * M2_data[2] - M1_data[2] * M2_data[1],
            M1_data[2] * M2_data[0] - M1_data[0] * M2_data[2],
            M1_data[0] * M2_data[1] - M1_data[1] * M2_data[0],
            0.0f
        );
    return MVector_Create3D(
        M1_data[1] * M2_data[2] - M1_data[2] * M2_data[1],
        M1_data[2] * M2_data[0] - M1_data[0] * M2_data[2],
        M1_data[0] * M2_data[1] - M1_data[1] * M2_data[0]
    );
}

#pragma endregion

#pragma region Core Functions

float MVector_SqMagnitude(Matrix const *restrict M)
{
    CHECK_NULL(M);
    CHECK_SHAPE(M, 0, 1);

    if (_has_flags(M, (VEC_UNIT))) return 1.0f;

    return float8_dot_avx(M->data, M->data, M->rows);
}

float MVector_Magnitude(Matrix const *restrict M)
{
    return sqrtf(MVector_SqMagnitude(M));
}

void MVector_NormalizeInPlace(Matrix *restrict M)
{
    CHECK_NULL(M);
    CHECK_SHAPE(M, 0, 1);
    if (_has_flags(M, VEC_UNIT)) return;

    float mag = MVector_Magnitude(M);
    if (_has_flags(M, MAT_ZERO) || mag < 1e-6f)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Cannot normalize a zero vector.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }

    float inv_magnitude = 1.0f / mag;
    for (size_t i = 0, n = (size_t)M->rows * M->cols; i < n; i++)
        M->data[i] *= inv_magnitude;
    _set_flags(M, VEC_UNIT);
}

Matrix* MVector_Normalize(Matrix const *restrict M)
{   
    CHECK_NULL(M);
    CHECK_SHAPE(M, 0, 1);
    if (_has_flags(M, (MAT_ZERO)))
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Cannot normalize a zero vector.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
    
    Matrix* M_ret = Matrix_DeepCopy(M);
    if (_has_flags(M, (VEC_UNIT))) return M_ret;

    MVector_NormalizeInPlace(M_ret);
    return M_ret;
}

#pragma endregion

#pragma region Utility

void MVector_PadHomogeneous4DInPlace(Matrix *restrict M, const float value)
{
    CHECK_NULL(M);
    CHECK_SHAPE(M, 3, 1);

    M->rows = 4;
    M->data = realloc(M->data, 4 * sizeof(float));
    if (M->data == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory to pad Vector4x1.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
    M->data[3] = value;
}

Matrix* MVector_PadHomogeneous4D(Matrix const *restrict M, const float value)
{
    Matrix *M_ret = Matrix_DeepCopy(M);
    MVector_PadHomogeneous4DInPlace(M_ret, value);
    return M_ret;
}

void MVector_UnpadHomogeneous4DInPlace(Matrix *restrict M)
{
    CHECK_NULL(M);
    CHECK_SHAPE(M, 4, 1);

    M->rows = 3;
    M->data = realloc(M->data, 3 * sizeof(float));
    if (M->data == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory to unpad Vector4x1.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
}

Matrix* MVector_UnpadHomogeneous4D(Matrix const *restrict M)
{
    Matrix *M_ret = Matrix_DeepCopy(M);
    MVector_UnpadHomogeneous4DInPlace(M_ret);
    return M_ret;
}

#pragma endregion