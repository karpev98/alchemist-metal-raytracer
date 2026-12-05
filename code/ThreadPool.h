#ifndef THREADPOOL_H
#define THREADPOOL_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

inline uint32_t resolveThreadCount(int requested = 0) {
    if (requested > 0) {
        return static_cast<uint32_t>(requested);
    }
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<uint32_t>(hw) : 4u;
}

template <typename TileFn>
void parallelForTiles(int width, int height, int tile_size, int num_threads, TileFn&& fn,
                      bool show_progress = false) {
    if (width <= 0 || height <= 0) return;
    if (tile_size <= 0) tile_size = 16;

    const int tiles_x = (width + tile_size - 1) / tile_size;
    const int tiles_y = (height + tile_size - 1) / tile_size;
    const uint32_t total_tiles = static_cast<uint32_t>(tiles_x * tiles_y);

    uint32_t threads = resolveThreadCount(num_threads);
    threads = std::min(threads, total_tiles);
    if (threads == 0) threads = 1;

    std::atomic<uint32_t> next_tile{0};
    std::atomic<uint32_t> completed_tiles{0};
    std::atomic<int> last_reported_pct{-1};
    std::mutex print_mutex;

    auto worker = [&](uint32_t tid) {
        while (true) {
            uint32_t tile_idx = next_tile.fetch_add(1, std::memory_order_relaxed);
            if (tile_idx >= total_tiles) break;

            int tx = static_cast<int>(tile_idx % static_cast<uint32_t>(tiles_x));
            int ty = static_cast<int>(tile_idx / static_cast<uint32_t>(tiles_x));
            int x0 = tx * tile_size;
            int y0 = ty * tile_size;
            int x1 = std::min(x0 + tile_size, width);
            int y1 = std::min(y0 + tile_size, height);

            fn(x0, y0, x1, y1, tid);

            if (show_progress) {
                uint32_t done = completed_tiles.fetch_add(1, std::memory_order_relaxed) + 1;
                int pct = static_cast<int>((static_cast<uint64_t>(done) * 100ULL) / total_tiles);
                int prev = last_reported_pct.load(std::memory_order_relaxed);
                if (pct == 100 || pct >= prev + 10) {
                    if (last_reported_pct.compare_exchange_strong(prev, pct)) {
                        std::lock_guard<std::mutex> lock(print_mutex);
                        std::cout << "\r  Rendering: " << std::setw(3) << pct << "% ("
                                  << done << "/" << total_tiles << " tiles)" << std::flush;
                    }
                }
            }
        }
    };

    if (threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (uint32_t t = 0; t < threads; ++t) {
            pool.emplace_back(worker, t);
        }
        for (auto& th : pool) {
            th.join();
        }
    }

    if (show_progress) {
        std::cout << std::endl;
    }
}

template <typename ChunkFn>
void parallelForChunks(size_t total_items, int num_threads, ChunkFn&& fn) {
    if (total_items == 0) return;

    uint32_t threads = resolveThreadCount(num_threads);
    if (static_cast<size_t>(threads) > total_items) {
        threads = static_cast<uint32_t>(total_items);
    }
    if (threads <= 1) {
        fn(static_cast<size_t>(0), total_items, 0u);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (uint32_t tid = 0; tid < threads; ++tid) {
        size_t begin_idx = (total_items * tid) / threads;
        size_t end_idx = (total_items * (tid + 1)) / threads;
        pool.emplace_back([&, begin_idx, end_idx, tid]() {
            fn(begin_idx, end_idx, tid);
        });
    }
    for (auto& th : pool) {
        th.join();
    }
}

class WallTimer {
private:
    std::chrono::steady_clock::time_point start_time;

public:
    WallTimer() : start_time(std::chrono::steady_clock::now()) {}

    void reset() {
        start_time = std::chrono::steady_clock::now();
    }

    double elapsedSeconds() const {
        auto now = std::chrono::steady_clock::now();
        std::chrono::duration<double> diff = now - start_time;
        return diff.count();
    }
};

#endif /* THREADPOOL_H */
