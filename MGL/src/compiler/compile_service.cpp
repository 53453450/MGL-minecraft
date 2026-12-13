/* SPDX-License-Identifier: LGPL-3.0-only */
#include "compile_service.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::string cacheFilePath(const std::string& dir, uint64_t key) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx.mglair", static_cast<unsigned long long>(key));
    return dir + "/" + buf;
}

bool readDiskCache(const std::string& dir, uint64_t key, std::vector<uint8_t>& out) {
    if (dir.empty()) return false;
    const std::string path = cacheFilePath(dir, key);
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

bool writeDiskCacheAtomic(const std::string& dir, uint64_t key,
                          const uint8_t* bytes, size_t size,
                          uint64_t tmp_id) {
    if (dir.empty() || !bytes || size == 0) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string final_path = cacheFilePath(dir, key);
    char tmp_suffix[32];
    std::snprintf(tmp_suffix, sizeof(tmp_suffix), ".tmp.%llu",
                  static_cast<unsigned long long>(tmp_id));
    const std::string tmp_path = final_path + tmp_suffix;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(reinterpret_cast<const char*>(bytes), static_cast<std::streamsize>(size));
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    return true;
}

std::optional<uint64_t> evictDiskCacheIfNeeded(const std::string& dir, uint64_t max_bytes) {
    if (dir.empty()) return std::nullopt;
    std::error_code dir_ec;
    struct Entry {
        std::filesystem::path path;
        uint64_t size;
        std::filesystem::file_time_type mtime;
    };
    std::vector<Entry> entries;
    uint64_t total = 0u;
    std::filesystem::directory_iterator it(dir, dir_ec);
    if (dir_ec) return std::nullopt;
    for (const auto& de : it) {
        std::error_code entry_ec;
        if (!de.is_regular_file(entry_ec) || entry_ec) continue;
        if (de.path().extension() != ".mglair") continue;
        const uint64_t sz = de.file_size(entry_ec);
        if (entry_ec) continue;
        const auto mt = de.last_write_time(entry_ec);
        if (entry_ec) continue;
        entries.push_back({de.path(), sz, mt});
        total += sz;
    }
    if (max_bytes == 0u || total <= max_bytes) return total;
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
    for (const auto& e : entries) {
        if (total <= max_bytes) break;
        std::error_code rm_ec;
        if (std::filesystem::remove(e.path, rm_ec) && !rm_ec) {
            total = (total >= e.size) ? (total - e.size) : 0u;
        }
    }
    return total;
}

using SharedBytes = std::shared_ptr<const std::vector<uint8_t>>;

struct JobState {
    MGLCompileTicket     ticket = 0;
    uint64_t             key = 0;
    std::string          source;
    uint32_t             stage = 0;
    uint32_t             flags = 0;
    uint32_t             abi_version = 0;

    std::atomic<bool>    done{false};
    bool                 success = false;
    bool                 from_mem_cache = false;
    bool                 from_disk_cache = false;
    SharedBytes          bytes;
    std::string          error_log;
};

}  // namespace

struct MGLCompileService {
    MGLCompileBackendFn backend_fn = nullptr;
    void               *backend_user = nullptr;
    std::string         cache_dir;

    std::mutex mutex;
    std::condition_variable queue_cv;
    std::condition_variable done_cv;
    std::condition_variable disk_evict_cv;
    bool stop = false;
    uint32_t max_active_workers = 4u;
    uint32_t active_workers = 0u;
    uint64_t max_disk_cache_bytes = 256ull * 1024ull * 1024ull;
    uint64_t disk_cache_bytes = 0u;
    uint64_t disk_bytes_written_during_eviction = 0u;
    bool     disk_cache_bytes_known = false;
    bool     disk_eviction_active = false;

    void driveDiskEviction(bool wait_if_active) {
        std::unique_lock<std::mutex> lk(mutex);
        if (wait_if_active) {
            disk_evict_cv.wait(lk, [this]() { return !disk_eviction_active; });
        } else if (disk_eviction_active) {
            return;
        }
        if (cache_dir.empty() || max_disk_cache_bytes == 0u ||
            (disk_cache_bytes_known && disk_cache_bytes <= max_disk_cache_bytes)) {
            return;
        }
        disk_eviction_active = true;
        while (true) {
            const uint64_t limit = max_disk_cache_bytes;
            const std::string dir = cache_dir;
            disk_bytes_written_during_eviction = 0u;
            lk.unlock();
            const auto remaining = evictDiskCacheIfNeeded(dir, limit);
            lk.lock();
            if (remaining.has_value()) {
                disk_cache_bytes = *remaining + disk_bytes_written_during_eviction;
                disk_cache_bytes_known = true;
            } else {
                disk_cache_bytes_known = false;
                disk_bytes_written_during_eviction = 0u;
                break;
            }
            disk_bytes_written_during_eviction = 0u;
            if (max_disk_cache_bytes == 0u || disk_cache_bytes <= max_disk_cache_bytes) {
                break;
            }
        }
        disk_eviction_active = false;
        lk.unlock();
        disk_evict_cv.notify_all();
    }

    MGLCompileTicket next_ticket = 1;
    std::deque<std::shared_ptr<JobState>> queue;
    std::unordered_map<MGLCompileTicket, std::shared_ptr<JobState>> tickets;
    std::unordered_map<uint64_t, std::shared_ptr<JobState>> in_flight;
    std::unordered_map<uint64_t, SharedBytes> mem_cache;

    std::vector<std::thread> workers;

    std::atomic<uint64_t> jobs_submitted{0};
    std::atomic<uint64_t> jobs_compiled{0};
    std::atomic<uint64_t> mem_cache_hits{0};
    std::atomic<uint64_t> disk_cache_hits{0};
    std::atomic<uint64_t> disk_cache_writes{0};
    std::atomic<uint64_t> compile_failures{0};

    void finishJob(const std::shared_ptr<JobState>& job) {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = in_flight.find(job->key);
        if (it != in_flight.end() && it->second == job) {
            in_flight.erase(it);
        }
        job->done.store(true, std::memory_order_release);
        done_cv.notify_all();
    }

    void executeJob(const std::shared_ptr<JobState>& job) {
        /* 1. Check in-memory cache first */
        {
            std::lock_guard<std::mutex> lk(mutex);
            auto it = mem_cache.find(job->key);
            if (it != mem_cache.end()) {
                job->bytes = it->second;
                job->success = true;
                job->from_mem_cache = true;
                mem_cache_hits.fetch_add(1u, std::memory_order_relaxed);
                auto inf = in_flight.find(job->key);
                if (inf != in_flight.end() && inf->second == job) {
                    in_flight.erase(inf);
                }
                job->done.store(true, std::memory_order_release);
                done_cv.notify_all();
                return;
            }
        }

        /* 2. Check content-addressed disk cache */
        std::vector<uint8_t> disk_bytes;
        if (readDiskCache(cache_dir, job->key, disk_bytes)) {
            SharedBytes shared = std::make_shared<std::vector<uint8_t>>(std::move(disk_bytes));
            job->bytes = shared;
            job->success = true;
            job->from_disk_cache = true;
            disk_cache_hits.fetch_add(1u, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mutex);
                mem_cache[job->key] = shared;
                auto inf = in_flight.find(job->key);
                if (inf != in_flight.end() && inf->second == job) {
                    in_flight.erase(inf);
                }
                job->done.store(true, std::memory_order_release);
                done_cv.notify_all();
            }
            return;
        }

        /* 3. Run backend compiler */
        if (backend_fn) {
            MGLCompileJobDesc desc{};
            desc.source = job->source.c_str();
            desc.source_len = job->source.size();
            desc.stage = job->stage;
            desc.flags = job->flags;
            desc.abi_version = job->abi_version;

            uint8_t* out_bytes = nullptr;
            size_t out_size = 0;
            char* out_err = nullptr;
            int rc = backend_fn(backend_user, &desc, &out_bytes, &out_size, &out_err);
            if (rc == 0 && out_bytes && out_size > 0) {
                SharedBytes shared =
                    std::make_shared<std::vector<uint8_t>>(out_bytes, out_bytes + out_size);
                job->bytes = shared;
                job->success = true;
                jobs_compiled.fetch_add(1u, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(mutex);
                    mem_cache[job->key] = shared;
                }
                if (writeDiskCacheAtomic(cache_dir, job->key,
                                         out_bytes, out_size, job->ticket)) {
                    disk_cache_writes.fetch_add(1u, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(mutex);
                        if (disk_eviction_active) {
                            disk_bytes_written_during_eviction += static_cast<uint64_t>(out_size);
                        } else if (disk_cache_bytes_known) {
                            disk_cache_bytes += static_cast<uint64_t>(out_size);
                        }
                    }
                    driveDiskEviction(false);
                }
            } else {
                job->success = false;
                if (out_err) job->error_log = out_err;
                compile_failures.fetch_add(1u, std::memory_order_relaxed);
            }
            std::free(out_bytes);
            std::free(out_err);
        } else {
            job->success = false;
            job->error_log = "no compile backend configured";
            compile_failures.fetch_add(1u, std::memory_order_relaxed);
        }

        finishJob(job);
    }

    void workerLoop() {
        while (true) {
            std::shared_ptr<JobState> job;
            {
                std::unique_lock<std::mutex> lk(mutex);
                queue_cv.wait(lk, [this]() {
                    return stop || (!queue.empty() && active_workers < max_active_workers);
                });
                if (stop && queue.empty()) break;
                if (queue.empty() || active_workers >= max_active_workers) continue;
                job = std::move(queue.front());
                queue.pop_front();
                ++active_workers;
            }
            if (job) executeJob(job);
            {
                std::lock_guard<std::mutex> lk(mutex);
                if (active_workers > 0u) --active_workers;
            }
            queue_cv.notify_one();
        }
    }
};

uint64_t mglCompileServiceComputeKey(const MGLCompileJobDesc* desc) {
    if (!desc) return 0u;
    /* Bump kCompilerCacheEpoch whenever builtin limits or AIR ABI change. */
    static const uint32_t kCompilerCacheEpoch = 4u;
    uint64_t h = 14695981039346656037ull;
    h = fnv1a64(&kCompilerCacheEpoch, sizeof(kCompilerCacheEpoch), h);
    h = fnv1a64(&desc->stage, sizeof(desc->stage), h);
    h = fnv1a64(&desc->flags, sizeof(desc->flags), h);
    h = fnv1a64(&desc->abi_version, sizeof(desc->abi_version), h);
    if (desc->source && desc->source_len > 0) {
        h = fnv1a64(desc->source, desc->source_len, h);
    }
    return h;
}

MGLCompileService* mglCompileServiceCreate(uint32_t worker_count,
                                           const char* cache_dir,
                                           MGLCompileBackendFn backend_fn,
                                           void* backend_user) {
    auto* svc = new (std::nothrow) MGLCompileService();
    if (!svc) return nullptr;
    svc->backend_fn = backend_fn;
    svc->backend_user = backend_user;
    if (cache_dir && cache_dir[0] != '\0') {
        svc->cache_dir = cache_dir;
    }
    if (worker_count == 0u) worker_count = 2u;
    if (worker_count > 8u) worker_count = 8u;
    svc->max_active_workers = worker_count;
    svc->workers.reserve(worker_count);
    for (uint32_t i = 0; i < worker_count; ++i) {
        svc->workers.emplace_back(&MGLCompileService::workerLoop, svc);
    }
    return svc;
}

void mglCompileServiceDestroy(MGLCompileService* svc) {
    if (!svc) return;
    {
        std::lock_guard<std::mutex> lk(svc->mutex);
        svc->stop = true;
    }
    svc->queue_cv.notify_all();
    for (auto& w : svc->workers) {
        if (w.joinable()) w.join();
    }
    delete svc;
}

MGLCompileTicket mglCompileServiceSubmit(MGLCompileService* svc,
                                         const MGLCompileJobDesc* desc) {
    if (!svc || !desc) return 0u;
    const uint64_t key = mglCompileServiceComputeKey(desc);

    MGLCompileTicket ticket = 0;
    bool enqueue = false;
    {
        std::lock_guard<std::mutex> lk(svc->mutex);
        ticket = svc->next_ticket++;

        auto mc = svc->mem_cache.find(key);
        if (mc != svc->mem_cache.end()) {
            auto hit = std::make_shared<JobState>();
            hit->ticket = ticket;
            hit->key = key;
            hit->bytes = mc->second;
            hit->success = true;
            hit->from_mem_cache = true;
            hit->done.store(true, std::memory_order_release);
            svc->tickets[ticket] = std::move(hit);
            svc->mem_cache_hits.fetch_add(1u, std::memory_order_relaxed);
        } else {
            auto inf = svc->in_flight.find(key);
            if (inf != svc->in_flight.end()) {
                svc->tickets[ticket] = inf->second;
            } else {
                auto job = std::make_shared<JobState>();
                job->ticket = ticket;
                job->key = key;
                if (desc->source && desc->source_len > 0) {
                    job->source.assign(desc->source, desc->source_len);
                }
                job->stage = desc->stage;
                job->flags = desc->flags;
                job->abi_version = desc->abi_version;
                svc->tickets[ticket] = job;
                svc->in_flight[key] = job;
                svc->queue.push_back(std::move(job));
                enqueue = true;
            }
        }
    }
    svc->jobs_submitted.fetch_add(1u, std::memory_order_relaxed);
    if (enqueue) {
        svc->queue_cv.notify_one();
    }
    return ticket;
}

bool mglCompileServiceWait(MGLCompileService* svc,
                           MGLCompileTicket ticket,
                           MGLCompileResult* out) {
    if (!svc || ticket == 0u || !out) return false;
    std::memset(out, 0, sizeof(*out));

    std::shared_ptr<JobState> job;
    {
        std::unique_lock<std::mutex> lk(svc->mutex);
        auto it = svc->tickets.find(ticket);
        if (it == svc->tickets.end()) return false;
        job = it->second;
        svc->done_cv.wait(lk, [&job]() {
            return job->done.load(std::memory_order_acquire);
        });
        svc->tickets.erase(ticket);
    }

    out->success = job->success;
    out->from_mem_cache = job->from_mem_cache;
    out->from_disk_cache = job->from_disk_cache;
    if (job->bytes && !job->bytes->empty()) {
        out->metallib_bytes = static_cast<uint8_t*>(std::malloc(job->bytes->size()));
        if (out->metallib_bytes) {
            std::memcpy(out->metallib_bytes, job->bytes->data(), job->bytes->size());
            out->metallib_size = job->bytes->size();
        }
    }
    if (!job->error_log.empty()) {
        out->error_log = static_cast<char*>(std::malloc(job->error_log.size() + 1u));
        if (out->error_log) {
            std::memcpy(out->error_log, job->error_log.c_str(), job->error_log.size() + 1u);
        }
    }
    return true;
}

void mglCompileResultFree(MGLCompileResult* res) {
    if (!res) return;
    std::free(res->metallib_bytes);
    std::free(res->error_log);
    std::memset(res, 0, sizeof(*res));
}

void mglCompileServiceSetMaxThreads(MGLCompileService* svc, uint32_t max_threads) {
    if (!svc) return;
    {
        std::lock_guard<std::mutex> lk(svc->mutex);
        const uint32_t pool_size = static_cast<uint32_t>(svc->workers.size());
        if (max_threads == 0u || max_threads > pool_size) {
            svc->max_active_workers = pool_size ? pool_size : 1u;
        } else {
            svc->max_active_workers = max_threads;
        }
    }
    svc->queue_cv.notify_all();
}

uint32_t mglCompileServiceGetMaxThreads(const MGLCompileService* svc) {
    if (!svc) return 0u;
    std::lock_guard<std::mutex> lk(const_cast<MGLCompileService*>(svc)->mutex);
    return svc->max_active_workers;
}

void mglCompileServiceSetDiskCacheLimit(MGLCompileService* svc, uint64_t max_bytes) {
    if (!svc) return;
    {
        std::lock_guard<std::mutex> lk(svc->mutex);
        svc->max_disk_cache_bytes = max_bytes;
    }
    if (max_bytes > 0u) {
        svc->driveDiskEviction(true);
    }
}

MGLCompileServiceStats mglCompileServiceGetStats(const MGLCompileService* svc) {
    MGLCompileServiceStats st{};
    if (!svc) return st;
    st.jobs_submitted = svc->jobs_submitted.load(std::memory_order_relaxed);
    st.jobs_compiled = svc->jobs_compiled.load(std::memory_order_relaxed);
    st.mem_cache_hits = svc->mem_cache_hits.load(std::memory_order_relaxed);
    st.disk_cache_hits = svc->disk_cache_hits.load(std::memory_order_relaxed);
    st.disk_cache_writes = svc->disk_cache_writes.load(std::memory_order_relaxed);
    st.compile_failures = svc->compile_failures.load(std::memory_order_relaxed);
    return st;
}
