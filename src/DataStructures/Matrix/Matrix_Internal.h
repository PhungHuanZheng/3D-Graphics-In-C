#ifndef MATRIX_INTERNAL_H
#define MATRIX_INTERNAL_H

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>

#include "DataStructures/Matrix.h"
#include "VectorizedSIMD/float8_avx.h"

#define MAX_POOL_SIZE (16384 * 8)

typedef struct MatrixPool {
    Matrix            *matrices[MAX_POOL_SIZE];
    int                count;
    struct MatrixPool *prev;
} MatrixPool;
extern _Thread_local MatrixPool current_pool;
extern _Thread_local MatrixPool *active_pool;

typedef enum MatrixOpType {
    // Binary operations (2 matrices)
    BINARY_MAT_OP_DOT,
    BINARY_MAT_OP_ELEMENTWISE,
    BINARY_MAT_OP_CONCAT_LEFT,
    BINARY_MAT_OP_CONCAT_DOWN,

    // Unary / single-matrix operations
    UNARY_MAT_OP_SQUARE,
    UNARY_MAT_OP_INVERTIBLE,
    UNARY_MAT_OP_NON_EMPTY,
} MatrixOpType;

typedef enum FlagRegisterOp { FLAGOP_SIMPLE, FLAGOP_COMPLEX, FLAGOP_VECTOR, FLAGOP_ALL } FlagRegisterOp;
typedef enum MatrixFlag {
    // Simple
    MAT_NONE      = 0,
    MAT_SQUARE    = 1 << 0,
    MAT_VECTOR    = 1 << 1,
    MAT_SCALAR    = 1 << 2,

    // Complex
    MAT_ZERO      = 1 << 3,
    MAT_IDENTITY  = 1 << 4,
    MAT_DIAGONAL  = 1 << 5,
    MAT_SYMMETRIC = 1 << 6,
    
    // Vector
    VEC_UNIT      = 1 << 7
} MatrixFlag;


#pragma region Internal Helpers

size_t  _init_pool     (void                                         );
void    _drain_pool    (size_t const *restrict marker                );
Matrix* _track_matrix  (Matrix *restrict M                           );
void    _col_major_data(Matrix const *restrict M, float *restrict dst);

void    _update_check_scalar_flags(Matrix *M);

void _init_flags(Matrix *restrict M, FlagRegisterOp op);
static inline void _clear_flags(Matrix *restrict M, FlagRegisterOp op)
{   
    if (op == FLAGOP_ALL)
        M->flags = MAT_NONE;
    else if (op == FLAGOP_SIMPLE)
        M->flags &= ~(uint32_t)(MAT_SQUARE | MAT_VECTOR | MAT_SCALAR);
    else if (op == FLAGOP_COMPLEX)
        M->flags &= ~(uint32_t)(MAT_ZERO | MAT_IDENTITY | MAT_DIAGONAL | MAT_SYMMETRIC);
    else if (op == FLAGOP_VECTOR)
        M->flags &= ~(uint32_t)(VEC_UNIT);
}
static inline bool _has_flags(Matrix const *restrict M, uint32_t flags)
{
    return (M->flags & flags) == flags;
}
static inline void _set_flags(Matrix *restrict M, uint32_t flags)
{
    M->flags |= flags;
}
static inline void _remove_flags(Matrix *restrict M, uint32_t flags)
{
    M->flags &= ~flags;
}

#pragma endregion

#pragma region Guard Clauses

#ifdef NOCHECK
#define CHECK_NULL(...) do {} while (0)
#define CHECK_NOT_ZERO(...) do {} while (0)
#define CHECK_BOUNDS(...) do {} while (0)
#define CHECK_SHAPE_SIZEMAX(_R, _C) do {} while (0)
#define CHECK_SHAPE(M, R, C) do {} while (0)
#define CHECK_BINARY_OP(M1, M2, op) do {} while (0)
#define CHECK_UNARY_OP(M, op) do {} while (0)
#endif

#ifndef NOCHECK
#define CHECK_NULL(...) do { \
    const Matrix *_matrices[] = {__VA_ARGS__}; \
    size_t _size = sizeof(_matrices) / sizeof(_matrices[0]); \
    for (size_t _i = 0; _i < _size; _i++) { \
        Matrix const *restrict _M = _matrices[_i]; \
        if (!_M) { \
            fprintf(stderr, "[ERROR] %s:%d (%s): Matrix provided was NULL.\n", __FILE__, __LINE__, __func__); \
            exit(EXIT_FAILURE); \
        } \
        if (_M->rows == 0 || _M->cols == 0) { \
            fprintf(stderr, "[ERROR] %s:%d (%s): Matrix provided has a 0 dimension.\n", __FILE__, __LINE__, __func__); \
            exit(EXIT_FAILURE); \
        }} \
} while (0)

#define CHECK_NOT_ZERO(...) do { \
    const uint32_t _dims[] = {__VA_ARGS__}; \
    size_t _size = sizeof(_dims) / sizeof(_dims[0]); \
    for (size_t _i = 0; _i < _size; _i++) { \
        if (_dims[_i] == 0 ) { \
            fprintf(stderr, "[ERROR] %s:%d (%s): Number/dimension provided cannot be 0.\n", __FILE__, __LINE__, __func__); \
            exit(EXIT_FAILURE); }} \
} while (0)

#define CHECK_BOUNDS(...) do { \
    const uint32_t _val_bounds_pairs[] = {__VA_ARGS__}; \
    size_t _size = sizeof(_val_bounds_pairs) / sizeof(_val_bounds_pairs[0]); \
    for (size_t _i = 0; _i < _size; _i += 3) { \
        const uint32_t _val = _val_bounds_pairs[_i]; \
        const uint32_t _min = _val_bounds_pairs[_i + 1]; \
        const uint32_t _max = _val_bounds_pairs[_i + 2]; \
        if (!(_val >= _min && _val < _max)) { \
            fprintf( \
                stderr, \
                "[ERROR] %s:%d (%s): Value %u out of bounds for range (%u, %u).\n", __FILE__, __LINE__, __func__, (_val), (_min), (_max) \
            ); exit(EXIT_FAILURE); }} \
} while (0)

#define CHECK_SHAPE_SIZEMAX(_R, _C) do { \
    if ((_C) != 0 && (_R) > UINT32_MAX / (_C)) { \
        fprintf( \
            stderr, \
            "[ERROR] %s:%d (%s): Size overflow (%u * %u > UINT32_MAX).\n", __FILE__, __LINE__, __func__, (_R), (_C) \
        ); exit(EXIT_FAILURE); } \
} while (0)

#define CHECK_SHAPE(M, R, C) do { \
    const Matrix *const _M = (M); \
    const uint32_t _R = (R); \
    const uint32_t _C = (C); \
    if ((_R != 0 && _M->rows != _R) || (_C != 0 && _M->cols != _C)) { \
        if (_C == 1) { \
            if (_R == 0) { \
                fprintf(stderr, "[ERROR] %s:%d (%s): Operation requires a Vector of shape (n, 1), got (%u, %u).\n", __FILE__, __LINE__, __func__, _M->rows, _M->cols); \
            } else { \
                fprintf(stderr, "[ERROR] %s:%d (%s): Operation requires a Vector of shape (%u, 1), got (%u, %u).\n", __FILE__, __LINE__, __func__, _R, _M->rows, _M->cols); \
            } \
        } else { \
            fprintf(stderr, "[ERROR] %s:%d (%s): Invalid Matrix passed, expected shape (%u, %u), got (%u, %u).\n", __FILE__, __LINE__, __func__, _R, _C, _M->rows, _M->cols); \
        } \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_BINARY_OP(M1, M2, op) do { \
    Matrix const *restrict _M1 = (M1); \
    Matrix const *restrict _M2 = (M2); \
    int _fail = 0; \
    switch (op) { \
        case BINARY_MAT_OP_DOT: _fail = (_M1)->cols != (_M2)->rows; break; \
        case BINARY_MAT_OP_ELEMENTWISE: _fail = ((_M1)->rows != (_M2)->rows) || ((_M1)->cols != (_M2)->cols); break; \
        case BINARY_MAT_OP_CONCAT_LEFT: _fail = (_M1)->rows != (_M2)->rows; break; \
        case BINARY_MAT_OP_CONCAT_DOWN: _fail = (_M1)->cols != (_M2)->cols; break;\
        default: _fail = 1; break; \
    } \
    if (_fail) { fprintf( \
        stderr, \
        "[ERROR] %s:%d (%s): Shape mismatch between (%u, %u) and (%u, %u) for %s.\n", \
        __FILE__, __LINE__, __func__, (_M1)->rows, (_M1)->cols, (_M2)->rows, (_M2)->cols, \
        ((op) == BINARY_MAT_OP_DOT ? "Dot Operation" : \
         (op) == BINARY_MAT_OP_ELEMENTWISE ? "Element-Wise Operation" : \
         (op) == BINARY_MAT_OP_CONCAT_LEFT ? "Column Operation" : \
         (op) == BINARY_MAT_OP_CONCAT_DOWN ? "Row Operation": \
         "Unknown Operation")); exit(EXIT_FAILURE); } \
} while (0)

#define CHECK_UNARY_OP(M, op) do { \
    Matrix const *restrict _M = (M); \
    int _fail = 0; \
    switch (op) { \
        case UNARY_MAT_OP_SQUARE: _fail = (_M)->rows != (_M)->cols; break; \
        case UNARY_MAT_OP_INVERTIBLE: _fail = (_M)->rows != (_M)->cols; /*NOT IMPLEMENTED*/ break; \
        case UNARY_MAT_OP_NON_EMPTY: _fail = (_M)->rows == 0 || (_M)->cols == 0; break; \
        default: _fail = 1; break; \
    } \
    if (_fail) { fprintf( \
        stderr, \
        "[ERROR] %s:%d (%s): Invalid shape (%u, %u) - %s.\n", \
        __FILE__, __LINE__, __func__, (_M)->rows, (_M)->cols, \
        ((op) == UNARY_MAT_OP_SQUARE ? "Operation requires square Matrix" : \
         (op) == UNARY_MAT_OP_INVERTIBLE ? "Matrix is not invertible" : \
         (op) == UNARY_MAT_OP_NON_EMPTY ? "Matrix has a 0 row or column" : \
         "Unknown Operation")); exit(EXIT_FAILURE); } \
} while (0)
#endif

#pragma endregion

#endif // !MATRIX_INTERNAL_H