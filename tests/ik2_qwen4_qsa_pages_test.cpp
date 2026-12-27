// tests/ik2_qwen4_qsa_pages_test.cpp - the page table and the KV pool have to match the KERNEL's paging.
//
// WHY.  The QSA pages its cells by the INDEXER's block (`idx_block`, 4 in the GSQ-RCO), and the kernel
// finds the page of a cell with `table[pos / page_size]`.  The table has to have an entry for every page
// the cells can reach, and the pool has to have a row for every (page, head, slot) the kernel writes.
//
// The bug this test was written for: the table was sized with `kKvPageSize` (256, the OTHER motor's page
// size) while the kernel divided by the indexer's block (4).  With 4096 cells the table had 16 entries
// and the kernel read up to the 1023 - out of bounds, and the crash showed up much later, in
// `kv_append_steps`, as an `illegal memory access` that named the wrong kernel.
//
// It is a HOST test: the numbers are arithmetic, and the failure they cause is a device one that a
// GPU-less CI cannot see.

#include <cstdint>
#include <cstdio>

#include "ik2_qwen4_qsa.cuh"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

/// The QSA's paging: the cells are paged by the indexer's block, and the kernel walks
/// `table[pos / page_size]` and the pool's row `(page * kv_heads + h) * page_size + (pos % page_size)`.
struct Paging {
    int64_t max_cells = 0;
    int64_t page_size = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
};

// la MISMA funcion que usa la carga: una sola formula, para que el test no pueda divergir de ella
int64_t pages_of(const Paging& p) { return ik2::qwen4::qsa_pages(p.max_cells, p.page_size); }
int64_t pool_rows_of(const Paging& p) { return pages_of(p) * p.page_size * p.kv_heads; }

}  // namespace

int main() {
    // ---- la geometria real del GSQ-RCO, con --ctx 4096
    Paging p;
    p.max_cells = 4096;
    p.page_size = 4;      // g.idx_block
    p.kv_heads = 2;       // g.n_head_kv
    p.head_dim = 256;     // g.head_dim

    check(pages_of(p) == 1024, "las paginas son ceil(max_cells / page_size)");
    check(pool_rows_of(p) == 8192, "las filas del pool son pages * page_size * kv_heads");

    // ---- la tabla tiene que cubrir TODA celda: el kernel divide la posicion por el page size
    for (int64_t pos = 0; pos < p.max_cells; ++pos) {
        const int64_t page = pos / p.page_size;
        if (page >= pages_of(p)) {
            std::fprintf(stderr, "FALLO: la celda %lld pide la pagina %lld de %lld\n", (long long)pos,
                         (long long)page, (long long)pages_of(p));
            ++g_failures;
            break;
        }
    }

    // ---- el pool tiene que cubrir TODA fila que el kernel escribe
    int64_t max_row = -1;
    for (int64_t pos = 0; pos < p.max_cells; ++pos) {
        const int64_t page = pos / p.page_size;
        for (int64_t h = 0; h < p.kv_heads; ++h) {
            const int64_t row = (page * p.kv_heads + h) * p.page_size + (pos % p.page_size);
            if (row > max_row) max_row = row;
        }
    }
    check(max_row < pool_rows_of(p), "la ultima fila que escribe el kernel cabe en el pool");
    check(max_row == pool_rows_of(p) - 1, "la ultima fila es la ultima del pool (no sobra ni falta)");

    // ---- el caso que rompia: con la constante del otro motor (256) la tabla se queda 64 veces corta
    {
        Paging q = p;
        q.page_size = 256;  // kKvPageSize: el page size del OTRO motor
        check(pages_of(q) * 64 == pages_of(p) || pages_of(q) < pages_of(p),
              "con el page size equivocado la tabla se queda corta");
        // y el kernel, al dividir por 4, se sale de ella
        const int64_t last = (p.max_cells - 1) / p.page_size;
        check(last >= pages_of(q), "con el page size equivocado el kernel lee fuera de la tabla");
    }

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_qsa_pages_test: OK\n");
    return 0;
}
