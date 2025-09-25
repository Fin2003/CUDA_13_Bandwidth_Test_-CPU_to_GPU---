#if defined(_MSC_VER)
#pragma execution_character_set("utf-8")
#endif
#ifdef _WIN32
#include <windows.h>
#endif
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
#include <limits>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",                   \
                         #call, __FILE__, __LINE__, cudaGetErrorString(_e));            \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

struct BandwidthResult {
    std::string label;
    size_t bytes;            // bytes per transfer
    int iterations;          // number of timed iterations
    float ms;                // total milliseconds across iterations

    double gbps() const {
        // total bytes transferred across all iterations divided by total seconds
        double total_bytes = static_cast<double>(bytes) * static_cast<double>(iterations);
        double seconds = static_cast<double>(ms) / 1000.0;
        return (total_bytes / seconds) / 1e9; // GB/s (decimal)
    }
};

static void print_header(const cudaDeviceProp &prop) {
    std::cout << "CUDA Bandwidth Test (CPU <-> GPU)\n";
    std::cout << "device: " << prop.name << " (cc " << prop.major << "." << prop.minor << ")\n";
    std::cout << "Global Memory: " << std::fixed << std::setprecision(1)
              << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    std::cout << std::setprecision(3);
}

static void print_result_row(const BandwidthResult &r) {
    double size_mb = static_cast<double>(r.bytes) / (1024.0 * 1024.0);
    std::cout << std::left << std::setw(18) << r.label
              << std::right << std::setw(10) << std::fixed << std::setprecision(2) << size_mb << " MiB"
              << std::right << std::setw(14) << r.iterations
              << std::right << std::setw(14) << std::setprecision(3) << r.ms << " ms"
              << std::right << std::setw(14) << std::setprecision(2) << r.gbps() << " GB/s\n";
}

static void print_table_header() {
    std::cout << std::left << std::setw(18) << "Transfer"
              << std::right << std::setw(10) << "Size"
              << std::right << std::setw(14) << "Iters"
              << std::right << std::setw(14) << "Time"
              << std::right << std::setw(14) << "BW" << "\n";
    std::cout << std::string(18 + 10 + 14 + 14 + 14, '-') << "\n";
}

static bool preflight_check() {
    int driver = 0, runtime = 0;
    cudaError_t e1 = cudaDriverGetVersion(&driver);
    cudaError_t e2 = cudaRuntimeGetVersion(&runtime);
    int count = 0;
    cudaError_t e3 = cudaGetDeviceCount(&count);

    std::cout << std::setprecision(0);
    if (e1 == cudaSuccess && e2 == cudaSuccess) {
        std::cout << "CUDA Driver: " << (driver / 1000) << "." << ((driver % 1000) / 10)
                  << ", Runtime: " << (runtime / 1000) << "." << ((runtime % 1000) / 10) << "\n";
        if (driver < runtime) {
            std::cout << "Driver is older than runtime. Please update NVIDIA driver to support this CUDA runtime.\n";
        }
    }
    if (e3 == cudaSuccess) {
        std::cout << "Visible CUDA devices: " << count << "\n";
    }
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
        // Continue anyway; detailed error will be shown by CUDA_CHECK later
    }
    return (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && count > 0 && driver >= runtime);
}

static float time_memcpy_sync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, int iterations) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
    }

    CUDA_CHECK(cudaEventRecord(start, 0));
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
    }
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

static float time_memcpy_async(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, int iterations) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ms;
}

struct Options {
    size_t bytes = 256ull * 1024ull * 1024ull; // default 256 MiB
    int iterations = 50;                        // default iterations
    bool use_async = false;                     // timing async memcpy
};

static void print_usage(const char *prog) {
    std::cout << "Usage: " << prog << " [--size <MiB>] [--iters N] [--async]\n";
}

static Options parse_args(int argc, char **argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            double mib = std::stod(argv[++i]);
            if (mib <= 0.0) {
                std::cerr << "--size must be > 0\n";
                std::exit(EXIT_FAILURE);
            }
            opt.bytes = static_cast<size_t>(mib * 1024.0 * 1024.0);
        } else if (arg == "--iters" && i + 1 < argc) {
            opt.iterations = std::stoi(argv[++i]);
            if (opt.iterations <= 0) {
                std::cerr << "--iters must be > 0\n";
                std::exit(EXIT_FAILURE);
            }
        } else if (arg == "--async") {
            opt.use_async = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    return opt;
}

int main(int argc, char **argv) {
    Options opt = parse_args(argc, argv);

#ifdef _WIN32
    // Ensure Windows console uses UTF-8 for proper Chinese output
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    // Preflight: print versions and device count, and hint if driver is too old
    preflight_check();

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    print_header(prop);

    // Allocate device buffer
    void *d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, opt.bytes));

    // Allocate pageable host buffer
    void *h_pageable = std::malloc(opt.bytes);
    if (!h_pageable) {
        std::fprintf(stderr, "Failed to allocate pageable host memory (%zu bytes)\n", opt.bytes);
        return EXIT_FAILURE;
    }

    // Allocate pinned host buffer
    void *h_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, opt.bytes, cudaHostAllocDefault));

    // Initialize buffers with deterministic data
    std::memset(h_pageable, 0xA5, opt.bytes);
    std::memset(h_pinned,   0x5A, opt.bytes);
    CUDA_CHECK(cudaMemset(d_buf, 0xCC, opt.bytes));

    std::vector<BandwidthResult> results;

    // Select timing function
    auto time_copy = [&](void *dst, const void *src, cudaMemcpyKind kind) -> float {
        if (opt.use_async) {
            return time_memcpy_async(dst, src, opt.bytes, kind, opt.iterations);
        } else {
            return time_memcpy_sync(dst, src, opt.bytes, kind, opt.iterations);
        }
    };

    print_table_header();

    // Pageable tests are only meaningful for sync copies; skip when --async
    if (!opt.use_async) {
        // Pageable H2D
        {
            float ms = time_copy(d_buf, h_pageable, cudaMemcpyHostToDevice);
            BandwidthResult r{ "Pageable H2D(主机到显存)", opt.bytes, opt.iterations, ms };
            print_result_row(r);
            results.push_back(r);
        }

        // Pageable D2H
        {
            float ms = time_copy(h_pageable, d_buf, cudaMemcpyDeviceToHost);
            BandwidthResult r{ "Pageable D2H(显存到主机)", opt.bytes, opt.iterations, ms };
            print_result_row(r);
            results.push_back(r);
        }
    }

    // Pinned H2D
    {
        float ms = time_copy(d_buf, h_pinned, cudaMemcpyHostToDevice);
        BandwidthResult r{ opt.use_async ? "Pinned H2D(主机到显存) (A)" : "Pinned H2D(主机到显存)  ", opt.bytes, opt.iterations, ms };
        print_result_row(r);
        results.push_back(r);
    }

    // Pinned D2H
    {
        float ms = time_copy(h_pinned, d_buf, cudaMemcpyDeviceToHost);
        BandwidthResult r{ opt.use_async ? "Pinned D2H(显存到主机) (A)" : "Pinned D2H(显存到主机)  ", opt.bytes, opt.iterations, ms };
        print_result_row(r);
        results.push_back(r);
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    std::free(h_pageable);

    // Summary (best BW)
    double best_h2d = 0.0, best_d2h = 0.0;
    for (const auto &r : results) {
        if (r.label.find("H2D") != std::string::npos) best_h2d = std::max(best_h2d, r.gbps());
        if (r.label.find("D2H") != std::string::npos) best_d2h = std::max(best_d2h, r.gbps());
    }
    std::cout << std::string(18 + 10 + 14 + 14 + 14, '-') << "\n";
    std::cout << "Best H2D: " << std::fixed << std::setprecision(2) << best_h2d << " GB/s, "
              << "Best D2H: " << std::fixed << std::setprecision(2) << best_d2h << " GB/s\n";

    // Auto-pause when launched by double-click (no args)
    if (argc <= 1) {
        std::cout << "\nPress Enter to exit..." << std::flush;
        // flush CUDA output before waiting
        std::cin.clear();
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        std::cin.get();
    }

    return 0;
}
