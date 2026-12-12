#include "Matrix_Internal.h"

Matrix* Matrix_CreateRotate2D(const float angle, const bool pad)
{
    // Cache sin/cos values
    const float sinf_cache = sinf(angle);
    const float cosf_cache = cosf(angle);

    // Build and return 2x2
    if (pad)
        return Matrix_Create(3, 3, (float[]){
            cosf_cache, sinf_cache, 0
            -sinf_cache, cosf_cache, 0,
            0, 0, 1
        });
    else
        return Matrix_Create(2, 2, (float[]){
            cosf_cache, sinf_cache,
            -sinf_cache, cosf_cache
        });
}

Matrix *Matrix_CreateRotate3D(const float angle, const Axis3D axis, const bool pad)
{
    const float sinf_cache = sinf(angle);
    const float cosf_cache = cosf(angle);

    if (pad)
    {
        switch (axis)
        {
        case X_AXIS:
            return Matrix_Create(4, 4, (float[]){1, 0, 0, 0, 0, cosf_cache, -sinf_cache, 0, 0, sinf_cache, cosf_cache, 0, 0, 0, 0, 1});
        case Y_AXIS:
            return Matrix_Create(4, 4, (float[]){cosf_cache, 0, sinf_cache, 0, 0, 1, 0, 0, -sinf_cache, 0, cosf_cache, 0, 0, 0, 0, 1});
        case Z_AXIS:
            return Matrix_Create(4, 4, (float[]){cosf_cache, -sinf_cache, 0, 0, sinf_cache, cosf_cache, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        default:
            fprintf(stderr, "[ERROR] %s:%d (%s): Invalid Axis, must be one of [X_AXIS, Y_AXIS, Z_AXIS].\n", __FILE__, __LINE__, __func__);
            exit(EXIT_FAILURE);
        }
    }

    switch (axis)
    {
    case X_AXIS:
        return Matrix_Create(3, 3, (float[]){1, 0, 0, 0, cosf_cache, -sinf_cache, 0, sinf_cache, cosf_cache});
    case Y_AXIS:
        return Matrix_Create(3, 3, (float[]){cosf_cache, 0, sinf_cache, 0, 1, 0, -sinf_cache, 0, cosf_cache});
    case Z_AXIS:
        return Matrix_Create(3, 3, (float[]){cosf_cache, -sinf_cache, 0, sinf_cache, cosf_cache, 0, 0, 0, 1});
    default:
        fprintf(stderr, "[ERROR] %s:%d (%s): Invalid Axis, must be one of [X_AXIS, Y_AXIS, Z_AXIS].\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
}

Matrix *Matrix_CreateScale2D(const float kX, const float kY, const bool pad)
{
    if (pad)
        return Matrix_Create(3, 3, (float[]){kX, 0, 0, 0, kY, 0, 0, 0, 1});
    return Matrix_Create(2, 2, (float[]){kX, 0, 0, kY});
}

Matrix *Matrix_CreateScale3D(const float kX, const float kY, const float kZ, const bool pad)
{
    if (pad)
        return Matrix_Create(4, 4, (float[]){kX, 0, 0, 0, 0, kY, 0, 0, 0, 0, kZ, 0, 0, 0, 0, 1});
    return Matrix_Create(3, 3, (float[]){kX, 0, 0, 0, kY, 0, 0, 0, kZ});
}

Matrix* Matrix_CreateTranslate2D(const float tX, const float tY)
{
    return Matrix_Create(3, 3, (float[]){1, 0, tX, 0, 1, tY, 0, 0, 1});
}

Matrix* Matrix_CreateTranslate3D(const float tX, const float tY, const float tZ)
{
    return Matrix_Create(4, 4, (float[]){1, 0, 0, tX, 0, 1, 0, tY, 0, 0, 1, tZ, 0, 0, 0, 1});
}

void Matrix_PadHomogeneous4DInPlace(Matrix *restrict M)
{
    CHECK_NULL(M);
    CHECK_SHAPE(M, 3, 3);

    float buffer[16];
    float *M_src = M->data;

    memcpy(buffer, M_src, 3 * sizeof(float)); 
    memcpy(buffer + 4, M_src + 3, 3 * sizeof(float));
    memcpy(buffer + 8, M_src + 6, 3 * sizeof(float));

    buffer[3]  = 0.0f;
    buffer[7]  = 0.0f;
    buffer[11] = 0.0f;
    buffer[12] = 0.0f;
    buffer[13] = 0.0f;
    buffer[14] = 0.0f;
    buffer[15] = 1.0f;

    float *temp = realloc(M->data, 16 * sizeof(float));
    if (temp == NULL)
    {
        fprintf(stderr, "[ERROR] %s:%d (%s): Failed to allocate memory for temporary buffer.\n", __FILE__, __LINE__, __func__);
        exit(EXIT_FAILURE);
    }
    M->data = temp;

    memcpy(M->data, buffer, 16 * sizeof(float));
    M->rows = 4;
    M->cols = 4;
}

Matrix* Matrix_PadHomogeneous4D(Matrix const *restrict M)
{
    Matrix *M_ret = Matrix_DeepCopy(M);
    Matrix_PadHomogeneous4DInPlace(M_ret);
    return M_ret;
}

// void* Matrix_UnpadHomogeneous4DInPlace(Matrix const *restrict M)
// {
//     CHECK_NULL(M);
//     CHECK_SHAPE(M, 4, 4);
// }

// Matrix* Matrix_UnpadHomogeneous4D(Matrix const *restrict M)
// {

// }
