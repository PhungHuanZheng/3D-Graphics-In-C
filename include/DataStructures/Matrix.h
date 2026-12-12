#ifndef MATRIX_H
#define MATRIX_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#include "common.h"

// Forward declares
typedef struct MatrixPool MatrixPool;

// Enums for options
typedef enum Axis2D   { HORIZONTAL, VERTICAL   } Axis2D;
typedef enum Axis3D   { X_AXIS, Y_AXIS, Z_AXIS } Axis3D;
typedef enum NormType { L1, L2, L_INF          } NormType;

typedef struct Matrix {
    float    *data;
    uint32_t rows, cols;
    uint32_t flags;
} Matrix;

#pragma region Core
    nodiscard Matrix* Matrix_Create(const uint32_t rows, const uint32_t cols, float const *restrict data);
    void              Matrix_Print (Matrix const *restrict M, bool debug                                );

    MatrixPool*       OPEN_MATRIX_POOL   (void                     );
    void              ENTER_MATRIX_POOL  (MatrixPool *restrict pool);
    void              DRAIN_MATRIX_POOL  (MatrixPool *restrict pool);
    void              DESTROY_MATRIX_POOL(MatrixPool *restrict pool);
#pragma endregion

#pragma region Getters & Setters
    float             Matrix_Get   (Matrix const *restrict M, const uint32_t row, const uint32_t col           );
    void              Matrix_Set   (Matrix *restrict M, const uint32_t row, const uint32_t col, const float val);
    nodiscard Matrix* Matrix_GetRow(Matrix const *restrict M, const uint32_t row                               );
    nodiscard Matrix* Matrix_GetCol(Matrix const *restrict M, const uint32_t col                               );
#pragma endregion

#pragma region Core Arithmetic
    Matrix* Matrix_Add            (Matrix const *restrict M1, Matrix const *restrict M2);
    void    Matrix_AddInPlace     (Matrix *dst, Matrix const *src                      );
    Matrix* Matrix_Sub            (Matrix const *restrict M1, Matrix const *restrict M2);
    void    Matrix_SubInPlace     (Matrix *dst, Matrix const *src                      );
    Matrix* Matrix_Hadamard       (Matrix const *restrict M1, Matrix const *restrict M2);
    void    Matrix_HadamardInPlace(Matrix *dst, Matrix const *src                      );
    Matrix* Matrix_Div            (Matrix const *restrict M1, Matrix const *restrict M2);
    void    Matrix_DivInPlace     (Matrix *dst, Matrix const *src                      );
    void    Matrix_DotInPlace     (Matrix *restrict M1, Matrix const *restrict M2      );
    Matrix* Matrix_Dot            (Matrix const *restrict M1, Matrix const *restrict M2);
#pragma endregion

#pragma region Scalar & Unary Operations
    Matrix* Matrix_Scale       (Matrix const *restrict M, const float scale   );
    void    Matrix_ScaleInPlace(Matrix *dst, const float scale                );
    Matrix* Matrix_AddScalar   (Matrix const *restrict M, const float scalar  );
    Matrix* Matrix_Negate      (Matrix const *restrict M                      );
    Matrix* Matrix_Pow         (Matrix const *restrict M, const float exp     );
    Matrix* Matrix_Map         (Matrix const *restrict M, float (*func)(float));
    void    Matrix_MapInPlace  (Matrix *dst, float (*func)(float)             );
#pragma endregion

#pragma region Shape & Structural Operations
    void    Matrix_TransposeInPlace(Matrix *restrict M                                                                                                  );
    Matrix* Matrix_Transpose       (Matrix const *restrict M                                                                                            );
    void    Matrix_ReshapeInPlace  (Matrix *restrict M, const uint32_t rows, const uint32_t cols                                                        );
    Matrix* Matrix_Reshape         (Matrix const *restrict M, const uint32_t rows, const uint32_t cols                                                  );
    Matrix* Matrix_Slice           (Matrix const *restrict M, const uint32_t R_start, const uint32_t R_end, const uint32_t C_start, const uint32_t C_end);
    Matrix* Matrix_Concat          (Matrix const *restrict M1, Matrix const *restrict M2, const Axis2D axis                                             );
    Matrix* Matrix_BroadcastAdd    (Matrix const *restrict M, Matrix const *restrict vec, Axis2D axis                                                   );
#pragma endregion

#pragma region Reductions & Statistics
    float   Matrix_Sum    (Matrix const *restrict M             );
    float   Matrix_Mean   (Matrix const *restrict M             );
    float   Matrix_Min    (Matrix const *restrict M             );
    float   Matrix_Max    (Matrix const *restrict M             );
    Matrix* Matrix_ArgMax (Matrix const *restrict M, Axis2D axis);
    Matrix* Matrix_SumAxis(Matrix const *restrict M, Axis2D axis);
#pragma endregion

#pragma region Advanced Linear Algebra
    float    Matrix_Trace  (Matrix const *restrict M                          );
    float    Matrix_Norm   (Matrix const *restrict M, NormType type           );
    float    Matrix_Det    (Matrix const *restrict M                          );
    Matrix*  Matrix_Inverse(Matrix const *restrict M                          );
    Matrix*  Matrix_Solve  (Matrix const *restrict M, Matrix const *restrict b);
    Matrix*  Matrix_Diag   (Matrix const *restrict M                          );
    uint32_t Matrix_Rank   (Matrix const *restrict M, float tol               );
#pragma endregion

#pragma region Constructors & Initializers
    nodiscard Matrix* Matrix_CreateZeroes  (const uint32_t rows, const uint32_t cols                                   );
    nodiscard Matrix* Matrix_CreateFill    (const uint32_t rows, const uint32_t cols, const float val                  );
    nodiscard Matrix* Matrix_CreateOnes    (const uint32_t rows, const uint32_t cols                                   );
    nodiscard Matrix* Matrix_CreateIdentity(const uint32_t side_length                                                 );
    nodiscard Matrix* Matrix_CreateRandom  (const uint32_t rows, const uint32_t cols, const float min, const float max );
    nodiscard Matrix* Matrix_CreateNormal  (const uint32_t rows, const uint32_t cols, const float mean, const float std);
    nodiscard Matrix* Matrix_DeepCopy      (Matrix const *restrict M                                                   );
#pragma endregion

#pragma region Transformation
    nodiscard Matrix* Matrix_CreateRotate2D   (const float angle, const bool pad);
    nodiscard Matrix* Matrix_CreateRotate3D   (const float angle, Axis3D axis, const bool pad);
    nodiscard Matrix* Matrix_CreateScale2D    (const float kX, const float kY, const bool pad);
    nodiscard Matrix* Matrix_CreateScale3D    (const float kX, const float kY, const float kZ, const bool pad);
    nodiscard Matrix* Matrix_CreateTranslate2D(const float tX, const float tY);
    nodiscard Matrix* Matrix_CreateTranslate3D(const float tX, const float tY, const float tZ);

    void Matrix_PadHomogeneous4DInPlace(Matrix *restrict M);
    nodiscard Matrix* Matrix_PadHomogeneous4D(Matrix const *restrict M);
    void Matrix_UnpadHomogeneous4DInPlace(Matrix *restrict M);
    nodiscard Matrix* Matrix_UnpadHomogeneous4D(Matrix const *restrict M);
#pragma endregion

#pragma region Vectors
    nodiscard Matrix* MVector_Create2D(const float x, const float y);
    nodiscard Matrix* MVector_Create3D(const float x, const float y, const float z);
    nodiscard Matrix* MVector_Create4D(const float x, const float y, const float z, const float w);

    float             MVector_Dot(Matrix const *restrict M1, Matrix const *restrict M2);
    float             MVector_Cross2D(Matrix const *restrict M1, Matrix const *restrict M2);
    Matrix*           MVector_Cross3D(Matrix const *restrict M1, Matrix const *restrict M2, const bool pad);
    
    float             MVector_SqMagnitude(Matrix const *restrict M);
    float             MVector_Magnitude(Matrix const *restrict M);
    void              MVector_NormalizeInPlace(Matrix *restrict M);
    Matrix*           MVector_Normalize(Matrix const *restrict M);

    void              MVector_PadHomogeneous4DInPlace(Matrix *restrict M, const float value);
    Matrix*           MVector_PadHomogeneous4D(Matrix const *restrict M, const float value);
    void              MVector_UnpadHomogeneous4DInPlace(Matrix *restrict M);
    Matrix*           MVector_UnpadHomogeneous4D(Matrix const *restrict M);
#pragma endregion

#endif