#include "VectorizedSIMD/float8_avx.h"

void float8_add_avx(float const *src1, float const *src2, float *dst, size_t N)
{
    size_t i = 0;

    // 8 floats per iteration using 256-bit AVX registers (ymm)
    for (; i + 8 <= N; i += 8)
    {
        __m256 V_src1 = _mm256_loadu_ps(&src1[i]);    // Unaligned load
        __m256 V_src2 = _mm256_loadu_ps(&src2[i]);    // Unaligned load
        __m256 V_sum = _mm256_add_ps(V_src1, V_src2); // Vector addition
        _mm256_storeu_ps(&dst[i], V_sum);             // Unaligned store
    }

    // Scalar tail loop for remaining elements
    for (; i < N; i++)
        dst[i] = src1[i] + src2[i];
}

void float8_sub_avx(float const *src1, float const *src2, float *dst, size_t N)
{
    size_t i = 0;

    // 8 floats per iteration using 256-bit AVX registers (ymm)
    for (; i + 8 <= N; i += 8)
    {
        __m256 V_src1 = _mm256_loadu_ps(&src1[i]);    // Unaligned load
        __m256 V_src2 = _mm256_loadu_ps(&src2[i]);    // Unaligned load
        __m256 V_sum = _mm256_sub_ps(V_src1, V_src2); // Vector subtraction
        _mm256_storeu_ps(&dst[i], V_sum);             // Unaligned store
    }

    // Scalar tail loop for remaining elements
    for (; i < N; i++)
        dst[i] = src1[i] - src2[i];
}

void float8_mul_avx(float const *src1, float const *src2, float *dst, size_t N)
{
    size_t i = 0;

    // 8 floats per iteration using 256-bit AVX registers (ymm)
    for (; i + 8 <= N; i += 8)
    {
        __m256 V_src1 = _mm256_loadu_ps(&src1[i]);    // Unaligned load
        __m256 V_src2 = _mm256_loadu_ps(&src2[i]);    // Unaligned load
        __m256 V_sum = _mm256_mul_ps(V_src1, V_src2); // Vector multiplication
        _mm256_storeu_ps(&dst[i], V_sum);             // Unaligned store
    }

    // Scalar tail loop for remaining elements
    for (; i < N; i++)
        dst[i] = src1[i] * src2[i];
}

void float8_div_avx(float const *src1, float const *src2, float *dst, size_t N)
{
    size_t i = 0;

    // 8 floats per iteration using 256-bit AVX registers (ymm)
    for (; i + 8 <= N; i += 8)
    {
        __m256 V_src1 = _mm256_loadu_ps(&src1[i]);    // Unaligned load
        __m256 V_src2 = _mm256_loadu_ps(&src2[i]);    // Unaligned load
        __m256 V_sum = _mm256_div_ps(V_src1, V_src2); // Vector division
        _mm256_storeu_ps(&dst[i], V_sum);             // Unaligned store
    }

    // Scalar tail loop for remaining elements
    for (; i < N; i++)
        dst[i] = src1[i] / src2[i];
}

float float8_sum_avx(float const *src, size_t N)
{
    // Zero-initialize a 256-bit vector
    __m256 V_sum = _mm256_setzero_ps();
    size_t i = 0;

    // Load and add vectors to V_sum
    for (; i + 8 <= N; i += 8) 
    {
        __m256 vec = _mm256_loadu_ps(src + i);
        V_sum = _mm256_add_ps(V_sum, vec);
    }

    // Fold 256-bit vector down to 128-bit
    __m128 V_low  = _mm256_castps256_ps128(V_sum);      
    __m128 V_high = _mm256_extractf128_ps(V_sum, 1); 
    V_low = _mm_add_ps(V_low, V_high);              

    // Fold 128-bit vector down to 32-bit
    __m128 shuf = _mm_movehdup_ps(V_low);      
    V_low = _mm_add_ps(V_low, shuf);           
    shuf = _mm_movehl_ps(shuf, V_low);         
    V_low = _mm_add_ss(V_low, shuf);           

    float total = _mm_cvtss_f32(V_low);
    for (; i < N; ++i) 
        total += src[i];
    
    return total;
}

void float8_scale_avx(float const *src, float *dst, const float scale, size_t N)
{
    size_t i = 0;

    // 8 floats per iteration using 256-bit AVX registers (ymm)
    for (; i + 8 <= N; i += 8)
    {
        __m256 V_src1 = _mm256_loadu_ps(&src[i]);     // Unaligned load
        __m256 V_src2 = _mm256_set1_ps(scale);        // Fill vector with scale
        __m256 V_sum = _mm256_mul_ps(V_src1, V_src2); // Vector multiplication
        _mm256_storeu_ps(&dst[i], V_sum);             // Unaligned store
    }

    // Scalar tail loop for remaining elements
    for (; i < N; i++)
        dst[i] = src[i] * scale;
}

float float8_dot_avx(float const *src1, float const *src2, size_t N)
{
    // Zero-initialize a 256-bit vector
    __m256 V_dotprod = _mm256_setzero_ps();
    size_t i = 0;

    // Load and add vectors to V_sum
    for (; i + 8 <= N; i += 8) 
    {
        __m256 V_src1 = _mm256_loadu_ps(&src1[i]);    
        __m256 V_src2 = _mm256_loadu_ps(&src2[i]);    
        V_dotprod = _mm256_fmadd_ps(V_src1, V_src2, V_dotprod);
    }

    // Fold 256-bit vector down to 128-bit
    __m128 V_low  = _mm256_castps256_ps128(V_dotprod);      
    __m128 V_high = _mm256_extractf128_ps(V_dotprod, 1); 
    V_low = _mm_add_ps(V_low, V_high);              

    // Fold 128-bit vector down to 32-bit
    __m128 shuf = _mm_movehdup_ps(V_low);      
    V_low = _mm_add_ps(V_low, shuf);           
    shuf = _mm_movehl_ps(shuf, V_low);         
    V_low = _mm_add_ss(V_low, shuf);           

    float total = _mm_cvtss_f32(V_low);
    for (; i < N; ++i) 
        total += src1[i] * src2[i];
    
    return total;
}
