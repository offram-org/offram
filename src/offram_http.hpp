#ifndef OFFRAM_HTTP_HPP
#define OFFRAM_HTTP_HPP

#include "offram_engine.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace offram {

class OfframHttpServer {
public:
    OfframHttpServer(ServeEngine& engine,
                     std::string model_id,
                     std::string host = "127.0.0.1",
                     uint16_t port = 11435,
                     std::string cors_origin = "",
                     std::string api_key = "");
    ~OfframHttpServer();

    OfframHttpServer(const OfframHttpServer&) = delete;
    OfframHttpServer& operator=(const OfframHttpServer&) = delete;

    bool start();
    void stop();

    uint16_t bound_port() const;
    bool is_running() const;

private:
#ifdef _WIN32
    using SocketHandle = uintptr_t;
    static constexpr SocketHandle kInvalidSocket = ~uintptr_t{0};
#else
    using SocketHandle = int;
    static constexpr SocketHandle kInvalidSocket = -1;
#endif

    struct ClientWorker;

    void accept_loop();
    void handle_client(SocketHandle client_sock);
    void reap_finished_clients_locked();

    ServeEngine& engine_;
    std::string model_id_;
    std::string host_;
    uint16_t requested_port_ = 11435;
    std::string cors_origin_;
    std::string api_key_; // empty = auth disabled
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};

    std::mutex sock_mu_;
    SocketHandle listen_sock_ = kInvalidSocket;
    std::thread accept_thread_;

    std::mutex clients_mu_;
    std::condition_variable clients_cv_;
    size_t active_workers_ = 0;
    std::vector<std::unique_ptr<ClientWorker>> workers_;
};

} // namespace offram

#endif // OFFRAM_HTTP_HPP
