#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cstring>
#include <hip/hip_runtime.h>

using ll = long long;
using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

#define HIP_CHECK(cmd) do { \
    hipError_t e = cmd; \
    if (e != hipSuccess) { \
        std::cerr << "HIP error: " << hipGetErrorString(e) \
                  << " at " << __FILE__ << ":" << __LINE__ << "\\n"; \
        exit(1); \
    } \
} while(0)

/* ============================================================================
   文件 IO
   ============================================================================ */
void fRead(ll *a, ll *b, int *n, ll *p, int input_id) {
    std::string path = "./nttdata/" + std::to_string(input_id) + ".in";
    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "Cannot open " << path << "\\n";
        exit(1);
    }
    fin >> *n >> *p;
    for (int i = 0; i < *n; i++) fin >> a[i];
    for (int i = 0; i < *n; i++) fin >> b[i];
}

void fCheck(ll *ab, int n, int input_id) {
    std::string path = "./nttdata/" + std::to_string(input_id) + ".out";
    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "Cannot open " << path << "\\n";
        return;
    }
    for (int i = 0; i < n * 2 - 1; i++) {
        ll x; fin >> x;
        if (x != ab[i]) {
            std::cout << "FAIL(index=" << i << " exp=" << x << " got=" << ab[i] << ")\\n";
            return;
        }
    }
    std::cout << "OK\\n";
}

void fWrite(ll *ab, int n, int input_id) {
    std::string path = "./files/" + std::to_string(input_id) + ".out";
    std::ofstream fout(path);
    for (int i = 0; i < n * 2 - 1; i++) fout << ab[i] << '\n';
}

/* ============================================================================
   CPU 基础工具
   ============================================================================ */
ll qpow(ll a, ll b, ll mod) {
    ll res = 1; a %= mod;
    while (b) {
        if (b & 1) res = (u128)res * a % mod;
        a = (u128)a * a % mod; b >>= 1;
    }
    return res;
}

/* ============================================================================
   CPU Serial NTT（Baseline）
   ============================================================================ */
template<typename T>
void bit_reverse(T *a, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

template<typename T>
void ntt_serial(T *a, int n, T p, int inv) {
    bit_reverse(a, n);
    for (int len = 2; len <= n; len <<= 1) {
        T wlen = (T)qpow(3, (p - 1) / len, p);
        if (inv == -1) wlen = (T)qpow(wlen, p - 2, p);
        for (int i = 0; i < n; i += len) {
            T w = 1;
            for (int j = 0; j < len / 2; j++) {
                T u = a[i + j];
                T v = (u128)a[i + j + len / 2] * w % p;
                a[i + j] = (u + v < p) ? u + v : u + v - p;
                a[i + j + len / 2] = (u >= v) ? u - v : u - v + p;
                w = (u128)w * wlen % p;
            }
        }
    }
    if (inv == -1) {
        T n_inv = (T)qpow(n, p - 2, p);
        for (int i = 0; i < n; i++) a[i] = (u128)a[i] * n_inv % p;
    }
}

template<typename T>
void poly_serial(T *a, T *b, T *ab, int n, T p) {
    int len = 1; while (len < n * 2) len <<= 1;
    static std::vector<T> tmp_a, tmp_b;
    tmp_a.resize(len); tmp_b.resize(len);
    for (int i = 0; i < len; i++) {
        tmp_a[i] = (i < n) ? a[i] : 0;
        tmp_b[i] = (i < n) ? b[i] : 0;
    }
    ntt_serial(tmp_a.data(), len, p, 1);
    ntt_serial(tmp_b.data(), len, p, 1);
    for (int i = 0; i < len; i++) tmp_a[i] = (u128)tmp_a[i] * tmp_b[i] % p;
    ntt_serial(tmp_a.data(), len, p, -1);
    for (int i = 0; i < n * 2 - 1; i++) ab[i] = tmp_a[i];
}

/* ============================================================================
   GPU 模乘函数（三种：Basic / Barrett / Montgomery）
   ============================================================================ */
__host__ __device__ inline u32 modinv_u32_2pow32(u32 a) {
    u32 x = 1;
    for (int i = 0; i < 5; i++) x = x * (2 - (u64)a * x);
    return x;
}

/* 修正：使用 __uint128_t 避免 u64 溢出，且用 x + m 而非 x - m */
__host__ __device__ inline u32 mont_mul_u32(u32 a, u32 b, u32 p, u32 p_inv) {
    u64 x = (u64)a * b;
    u32 q = (u32)x * p_inv;
    u64 m = (u64)q * p;
    u128 sum = (u128)x + m;
    u32 t = (u32)(sum >> 32);
    if (t >= p) t -= p;
    return t;
}

/* 修正：处理 x < m 的下溢情况 */
__host__ __device__ inline u32 barrett_mul_u32(u32 a, u32 b, u32 p, u64 br) {
    u64 x = (u64)a * b;
    u64 t = (u128)x * br >> 64;
    u64 m = (u64)t * p;
    u32 r;
    if (x >= m) {
        r = (u32)(x - m);
    } else {
        r = p - (u32)(m - x);
    }
    if (r >= p) r -= p;
    return r;
}

/* ============================================================================
   GPU Kernels
   ============================================================================ */
/* 修正：使用 unsigned int 避免符号位问题 */
__device__ inline unsigned int my_brev(unsigned int x) {
    x = ((x >> 1) & 0x55555555U) | ((x & 0x55555555U) << 1);
    x = ((x >> 2) & 0x33333333U) | ((x & 0x33333333U) << 2);
    x = ((x >> 4) & 0x0F0F0F0FU) | ((x & 0x0F0F0F0FU) << 4);
    x = ((x >> 8) & 0x00FF00FFU) | ((x & 0x00FF00FFU) << 8);
    x = (x >> 16) | (x << 16);
    return x;
}

__global__ void bit_reverse_swap_kernel(u32 *a, int n, int bits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int rev = my_brev((unsigned int)i) >> (32 - bits);
    if ((unsigned int)i < rev) {
        u32 t = a[i];
        a[i] = a[rev];
        a[rev] = t;
    }
}

template<int MODE>
__global__ void ntt_stage_kernel(u32 *a, int n, int len,
                                 const u32 *twiddle, int tw_off,
                                 u32 p, u64 br, u32 p_inv, u32 R) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int half = len >> 1;
    int total = n >> 1;
    if (gid >= total) return;

    int i = (gid / half) * len;
    int j = gid % half;

    u32 w = twiddle[tw_off + j];
    u32 u = a[i + j];
    u32 v;

    if (MODE == 0) {
        v = (u64)a[i + j + half] * w % p;
    } else if (MODE == 1) {
        v = barrett_mul_u32(a[i + j + half], w, p, br);
    } else {
        v = mont_mul_u32(a[i + j + half], w, p, p_inv);
    }

    u32 sum = u + v;
    if (sum >= p) sum -= p;
    a[i + j] = sum;

    u32 diff = (u >= v) ? u - v : u + p - v;
    a[i + j + half] = diff;
}

template<int MODE>
__global__ void pointwise_mul_kernel(u32 *a, const u32 *b, int n,
                                     u32 p, u64 br, u32 p_inv, u32 R) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    if (MODE == 0) a[gid] = (u64)a[gid] * b[gid] % p;
    else if (MODE == 1) a[gid] = barrett_mul_u32(a[gid], b[gid], p, br);
    else a[gid] = mont_mul_u32(a[gid], b[gid], p, p_inv);
}

template<int MODE>
__global__ void final_scale_kernel(u32 *a, int n, u32 n_inv, u32 p, u32 p_inv) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    if (MODE == 2) {
        a[gid] = mont_mul_u32(a[gid], n_inv, p, p_inv);
    } else {
        a[gid] = (u64)a[gid] * n_inv % p;
    }
}

/* ============================================================================
   GPU 多项式乘法包装器（MODE: 0=Basic, 1=Barrett, 2=Montgomery）
   ============================================================================ */
template<int MODE>
void poly_gpu(ll *a, ll *b, ll *ab, int n, ll p) {
    if (p > (1ULL << 32)) {
        poly_serial(a, b, ab, n, p);
        return;
    }
    u32 up = (u32)p;
    int len = 1; while (len < n * 2) len <<= 1;

    u32 *d_a, *d_b, *d_ab;
    HIP_CHECK(hipMalloc(&d_a, len * sizeof(u32)));
    HIP_CHECK(hipMalloc(&d_b, len * sizeof(u32)));
    HIP_CHECK(hipMalloc(&d_ab, len * sizeof(u32)));

    std::vector<u32> h_a(len), h_b(len);
    for (int i = 0; i < len; i++) {
        h_a[i] = (i < n) ? (u32)(a[i] % p) : 0;
        h_b[i] = (i < n) ? (u32)(b[i] % p) : 0;
    }

    bit_reverse(h_a.data(), len);
    bit_reverse(h_b.data(), len);

    u32 p_inv = 0, R = 0;
    if (MODE == 2) {
        u32 p_inv_one = modinv_u32_2pow32(up);
        p_inv = -p_inv_one;
        R = ((1ULL << 32) % up);
        u32 R2 = (u64)R * R % up;
        for (int i = 0; i < len; i++) {
            h_a[i] = mont_mul_u32(h_a[i], R2, up, p_inv);
            h_b[i] = mont_mul_u32(h_b[i], R2, up, p_inv);
        }
    }

    HIP_CHECK(hipMemcpy(d_a, h_a.data(), len * sizeof(u32), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, h_b.data(), len * sizeof(u32), hipMemcpyHostToDevice));

    std::vector<u32> tw_f(len * 2), tw_i(len * 2);
    int tf_idx = 0, ti_idx = 0;
    for (int l = 2; l <= len; l <<= 1) {
        u64 wlen = qpow(3, (up - 1) / l, up);
        u64 w = 1;
        for (int j = 0; j < l / 2; j++) {
            tw_f[tf_idx++] = (u32)w;
            w = (u128)w * wlen % up;
        }
        wlen = qpow(wlen, up - 2, up);
        w = 1;
        for (int j = 0; j < l / 2; j++) {
            tw_i[ti_idx++] = (u32)w;
            w = (u128)w * wlen % up;
        }
    }

    if (MODE == 2) {
        u32 R2 = (u64)R * R % up;
        for (int i = 0; i < tf_idx; i++) {
            tw_f[i] = mont_mul_u32(tw_f[i], R2, up, p_inv);
            tw_i[i] = mont_mul_u32(tw_i[i], R2, up, p_inv);
        }
    }

    u32 *d_tw_f, *d_tw_i;
    HIP_CHECK(hipMalloc(&d_tw_f, tf_idx * sizeof(u32)));
    HIP_CHECK(hipMalloc(&d_tw_i, ti_idx * sizeof(u32)));
    HIP_CHECK(hipMemcpy(d_tw_f, tw_f.data(), tf_idx * sizeof(u32), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tw_i, tw_i.data(), ti_idx * sizeof(u32), hipMemcpyHostToDevice));

    u64 br = ((u128)1 << 64) / up;
    const int BLOCK = 256;

    int toff = 0;
    for (int l = 2; l <= len; l <<= 1) {
        int half = l >> 1;
        int total = len >> 1;
        int grid = (total + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(ntt_stage_kernel<MODE>), grid, BLOCK, 0, 0,
            d_a, len, l, d_tw_f, toff, up, br, p_inv, R);
        HIP_CHECK(hipDeviceSynchronize());
        toff += half;
    }

    toff = 0;
    for (int l = 2; l <= len; l <<= 1) {
        int half = l >> 1;
        int total = len >> 1;
        int grid = (total + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(ntt_stage_kernel<MODE>), grid, BLOCK, 0, 0,
            d_b, len, l, d_tw_f, toff, up, br, p_inv, R);
        HIP_CHECK(hipDeviceSynchronize());
        toff += half;
    }

    {
        int grid = (len + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(pointwise_mul_kernel<MODE>), grid, BLOCK, 0, 0,
            d_a, d_b, len, up, br, p_inv, R);
        HIP_CHECK(hipDeviceSynchronize());
    }

    HIP_CHECK(hipMemcpy(d_ab, d_a, len * sizeof(u32), hipMemcpyDeviceToDevice));

    {
        int bits = 0;
        for (int t = len; t > 1; t >>= 1) bits++;
        int grid = (len + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(bit_reverse_swap_kernel, grid, BLOCK, 0, 0, d_ab, len, bits);
        HIP_CHECK(hipDeviceSynchronize());
    }

    toff = 0;
    for (int l = 2; l <= len; l <<= 1) {
        int half = l >> 1;
        int total = len >> 1;
        int grid = (total + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(ntt_stage_kernel<MODE>), grid, BLOCK, 0, 0,
            d_ab, len, l, d_tw_i, toff, up, br, p_inv, R);
        HIP_CHECK(hipDeviceSynchronize());
        toff += half;
    }

    u32 n_inv = (u32)qpow(len, up - 2, up);
    {
        int grid = (len + BLOCK - 1) / BLOCK;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(final_scale_kernel<MODE>), grid, BLOCK, 0, 0,
            d_ab, len, n_inv, up, p_inv);
        HIP_CHECK(hipDeviceSynchronize());
    }

    std::vector<u32> h_ab(len);
    HIP_CHECK(hipMemcpy(h_ab.data(), d_ab, len * sizeof(u32), hipMemcpyDeviceToHost));
    for (int i = 0; i < n * 2 - 1; i++) ab[i] = (ll)h_ab[i];

    HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_ab));
    HIP_CHECK(hipFree(d_tw_f)); HIP_CHECK(hipFree(d_tw_i));
}

/* ============================================================================
   main
   ============================================================================ */
ll global_a[600000], global_b[600000], global_ab[600000];

int main() {
    std::cout << "========================================\\n";
    std::cout << "NTT GPU Experiment (HIP for AMD AUP)\\n";
    std::cout << "========================================\\n";

    std::cout << "\\n==== Correctness Test ====\\n";
    for (int i = 0; i <= 4; ++i) {
        int n_; ll p_;
        fRead(global_a, global_b, &n_, &p_, i);

        memset(global_ab, 0, sizeof(global_ab));
        auto s0 = std::chrono::high_resolution_clock::now();
        poly_serial(global_a, global_b, global_ab, n_, p_);
        auto e0 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> d0 = e0 - s0;
        std::cout << "[Serial         id=" << i << "] "; fCheck(global_ab, n_, i);
        std::cout << "  " << d0.count() << " ms\\n";

        if (p_ <= (1ULL << 32)) {
            memset(global_ab, 0, sizeof(global_ab));
            auto s1 = std::chrono::high_resolution_clock::now();
            poly_gpu<0>(global_a, global_b, global_ab, n_, p_);
            auto e1 = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> d1 = e1 - s1;
            std::cout << "[GPU-Basic      id=" << i << "] "; fCheck(global_ab, n_, i);
            std::cout << "  " << d1.count() << " ms\\n";

            memset(global_ab, 0, sizeof(global_ab));
            auto s2 = std::chrono::high_resolution_clock::now();
            poly_gpu<1>(global_a, global_b, global_ab, n_, p_);
            auto e2 = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> d2 = e2 - s2;
            std::cout << "[GPU-Barrett    id=" << i << "] "; fCheck(global_ab, n_, i);
            std::cout << "  " << d2.count() << " ms\\n";

            if (p_ <= 469762049) {
                memset(global_ab, 0, sizeof(global_ab));
                auto s3 = std::chrono::high_resolution_clock::now();
                poly_gpu<2>(global_a, global_b, global_ab, n_, p_);
                auto e3 = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double, std::milli> d3 = e3 - s3;
                std::cout << "[GPU-Montgomery id=" << i << "] "; fCheck(global_ab, n_, i);
                std::cout << "  " << d3.count() << " ms\\n";
            }
        }
        std::cout << "\\n";
        fWrite(global_ab, n_, i);
    }

    std::cout << "\\n==== Performance Benchmark ====\\n";
    auto bench = [&](int n, ll p) {
        static ll ta[1200000], tb[1200000], ref[1200000], test[1200000];
        for (int i = 0; i < n; i++) { ta[i] = rand() % p; tb[i] = rand() % p; }

        memset(ref, 0, sizeof(ref));
        auto s0 = std::chrono::high_resolution_clock::now();
        poly_serial(ta, tb, ref, n, p);
        auto e0 = std::chrono::high_resolution_clock::now();
        double ts = std::chrono::duration<double, std::milli>(e0 - s0).count();

        std::cout << "\\n-------- n=" << n << " p=" << p << " --------\\n";
        std::cout << "[Serial]         " << std::fixed << std::setprecision(3)
                  << ts << " ms\\n";

        if (p <= (1ULL << 32)) {
            memset(test, 0, sizeof(test));
            auto s1 = std::chrono::high_resolution_clock::now();
            poly_gpu<0>(ta, tb, test, n, p);
            auto e1 = std::chrono::high_resolution_clock::now();
            double t1 = std::chrono::duration<double, std::milli>(e1 - s1).count();
            bool ok1 = true;
            for (int i = 0; i < n * 2 - 1; i++) if (test[i] != ref[i]) { ok1 = false; break; }
            std::cout << "[GPU-Basic]      " << t1 << " ms  sp="
                      << std::setprecision(2) << (ts / t1) << "x  "
                      << (ok1 ? "OK" : "FAIL") << "\\n";

            memset(test, 0, sizeof(test));
            auto s2 = std::chrono::high_resolution_clock::now();
            poly_gpu<1>(ta, tb, test, n, p);
            auto e2 = std::chrono::high_resolution_clock::now();
            double t2 = std::chrono::duration<double, std::milli>(e2 - s2).count();
            bool ok2 = true;
            for (int i = 0; i < n * 2 - 1; i++) if (test[i] != ref[i]) { ok2 = false; break; }
            std::cout << "[GPU-Barrett]    " << t2 << " ms  sp="
                      << (ts / t2) << "x  " << (ok2 ? "OK" : "FAIL") << "\\n";

            if (p <= 469762049) {
                memset(test, 0, sizeof(test));
                auto s3 = std::chrono::high_resolution_clock::now();
                poly_gpu<2>(ta, tb, test, n, p);
                auto e3 = std::chrono::high_resolution_clock::now();
                double t3 = std::chrono::duration<double, std::milli>(e3 - s3).count();
                bool ok3 = true;
                for (int i = 0; i < n * 2 - 1; i++) if (test[i] != ref[i]) { ok3 = false; break; }
                std::cout << "[GPU-Montgomery] " << t3 << " ms  sp="
                          << (ts / t3) << "x  " << (ok3 ? "OK" : "FAIL") << "\\n";
            }
        }
    };

    bench(131072, 7340033);
    bench(65536, 104857601);
    bench(131072, 469762049);

    std::cout << "\\n==== All Tests Finished ====\\n";
    return 0;
}