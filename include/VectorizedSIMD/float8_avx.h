#ifndef FLOAT8_AVX_H
#define FLOAT8_AVX_H

#include <stddef.h>
#include <immintrin.h>

void  float8_add_avx(float const *src1, float const *src2, float *dst, size_t N);
void  float8_sub_avx(float const *src1, float const *src2, float *dst, size_t N);
void  float8_mul_avx(float const *src1, float const *src2, float *dst, size_t N);
void  float8_div_avx(float const *src1, float const *src2, float *dst, size_t N);
float float8_sum_avx(float const *src, size_t N);
void  float8_scale_avx(float const *src, float *dst, const float scale, size_t N);
float float8_dot_avx(float const *src1, float const *src2, size_t N);

#endif // !FLOAT8_AVX_H