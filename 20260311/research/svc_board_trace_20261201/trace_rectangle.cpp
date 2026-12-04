// Reuse the project's native SVC1 adapter; add observations in a diagnostic build.
#include "svc_trace.hpp"
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#define main unobserved_rectangle_main
#include "../default_packingsolver_20261130/default_rectangle.cpp"
#undef main

// A shared prefix is reserved atomically by this diagnostic entry. Existing
// output names, including dangling symlinks, are rejected while holding it.
struct PrefixReservation {
    std::string path;
    explicit PrefixReservation(const std::string& prefix): path(prefix + ".trace_lock")
    {
        if (::mkdir(path.c_str(), 0700) != 0)
            throw std::runtime_error("output prefix already reserved or inaccessible");
    }
    ~PrefixReservation() { ::rmdir(path.c_str()); }
    PrefixReservation(const PrefixReservation&) = delete;
    PrefixReservation& operator=(const PrefixReservation&) = delete;
};

#ifndef GRADUATE_TRACE_ENTRY_NAME
#define GRADUATE_TRACE_ENTRY_NAME main
#endif
int GRADUATE_TRACE_ENTRY_NAME(int argc, char** argv)
{
    try {
        if (argc != 5)
            throw std::invalid_argument("usage: svc_trace_rectangle instance.json new_output_prefix seconds ON|OFF");
        std::string mode = argv[4];
        if (mode != "ON" && mode != "OFF") throw std::invalid_argument("unknown trace mode");
        std::string prefix = argv[2];
        PrefixReservation reservation(prefix);
        for (const auto& suffix: {".json", ".csv", ".events.json", ".svc_trace.json"}) {
            struct stat info;
            if (::lstat((prefix + suffix).c_str(), &info) == 0)
                throw std::invalid_argument("output already exists");
            if (errno != ENOENT) throw std::runtime_error("cannot check output path");
        }
        std::string trace_path = prefix + ".svc_trace.json";
        graduate_svc_trace::state().enabled = mode == "ON";
        char svc_mode[] = "SVC1";
        char* forwarded[] = {argv[0], argv[1], argv[2], argv[3], svc_mode};
        int code = unobserved_rectangle_main(5, forwarded);
        if (code == 0) graduate_svc_trace::write(trace_path);
        return code;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
