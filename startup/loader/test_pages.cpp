// Host-only probe. The macOS build exercises the POSIX reader's buffered thread pool.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/range_socket.hpp"

#include <cstdio>
#include <string>
#include <unistd.h>

#ifdef __APPLE__
int64_t basalt::platform::pread(int fd, void* dst, size_t n, uint64_t off) {
    return ::pread(fd, dst, n, (off_t) off);
}
#endif

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const std::string endpoint = argv[1];
    if (!basalt::platform::range_plan(endpoint, {{700, 300}, {100, 31}, {131, 47}})) return 2;
    basalt::ngram::PleReader reader;
    std::string err;
    if (!reader.open(argv[2], 53, 80, 16, 0, err, 264, endpoint)) return 3;
    // Unaligned first/last rows, a straddling row, repeated rows and a second ticket.
    const uint32_t ids[] = {79, 15, 0, 15, 1, 49};
    for (int pass = 0; pass < 3; ++pass) {
        uint8_t rows[6 * 264] = {};
        basalt::ngram::PleReader::Ticket first, second;
        if (reader.streaming_rows()) {
            if (pass == 2 || !reader.reserve_prompt(true) || !reader.reserve_prompt(false)) return 7;
            basalt::ngram::PleReader::Window window(reader);
            first = reader.issue(ids, 4, rows);
            second = reader.issue(ids + 4, 2, rows + 4 * 264);
        } else {
            first = reader.issue(ids, 4, rows);
            second = reader.issue(ids + 4, 2, rows + 4 * 264);
        }
        if (!reader.collect(first, err) || !reader.collect(second, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 4;
        }
        if (std::fwrite(rows, 1, sizeof(rows), stdout) != sizeof(rows)) return 5;
        std::fflush(stdout);
        if (pass < 2 && std::getchar() == EOF) return 6;
    }
}
