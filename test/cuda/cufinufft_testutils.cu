// Host-side unit tests of cuFINUFFT utilities.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

#include <cufinufft.h>
#include <cufinufft/heuristics.hpp>
#include <cufinufft/types.hpp>

using cufinufft::common::cufinufft_setup_binsize;
using cufinufft::common::cufinufft_setup_method3_global;
using cufinufft::common::method3_fits_shared_memory;

cufinufft_opts method3_opts() {
  cufinufft_opts o;
  cufinufft_default_opts(&o);
  o.gpu_method = 3;
  o.upsampfac  = 2.0;
  return o;
}

GpuCapabilities gpu_with_shared_memory(int bytes) {
  GpuCapabilities gpu{};
  gpu.max_smem_per_block_optin = bytes;
  return gpu;
}

int setup_error(const GpuCapabilities &gpu, int dim, int ns, cufinufft_opts o) {
  try {
    cufinufft_setup_binsize<double>(gpu, 1, ns, dim, nullptr, &o);
  } catch (const finufft::exception &e) {
    return e.code();
  }
  return 0;
}

void test_method3_storage() {
  const auto gpu99 = gpu_with_shared_memory(101376); // 99 KB per block
  auto o           = method3_opts();
  // default bins: ns 12 gets bin 5, ns 13 bin 3, ns 15 bin 1, all in shared memory
  auto at12        = o;
  cufinufft_setup_binsize<double>(gpu99, 1, 12, 3, nullptr, &at12);
  assert(at12.gpu_binsizex == 5 && at12.gpu_np == 32);
  assert(method3_fits_shared_memory<double>(gpu99, 3, 13, o));
  auto at13 = o;
  cufinufft_setup_binsize<double>(gpu99, 1, 13, 3, nullptr, &at13);
  assert(at13.gpu_binsizex == 3 && at13.gpu_binsizey == 3 && at13.gpu_binsizez == 3);
  assert(method3_fits_shared_memory<double>(gpu99, 3, 15, o));
  // 64 KB per block: no bin fits at ns 14, so the tile goes to global memory
  const auto gpu64 = gpu_with_shared_memory(65536);
  assert(method3_fits_shared_memory<double>(gpu64, 3, 13, o));
  assert(!method3_fits_shared_memory<double>(gpu64, 3, 14, o));
  auto g = o;
  cufinufft_setup_method3_global<double>(gpu64, 3, 14, &g);
  assert(g.gpu_binsizex == 6 && g.gpu_binsizey == 6 && g.gpu_binsizez == 6);
  assert(g.gpu_np == 32);
  // a user np gets the largest bin that fits next to it (163 KB per block)
  auto np64   = o;
  np64.gpu_np = 64;
  cufinufft_setup_binsize<double>(gpu_with_shared_memory(166912), 1, 15, 3, nullptr,
                                  &np64);
  assert(np64.gpu_binsizex == 4 && np64.gpu_np == 64);
  // a user bin gets the points that fit next to its tile, in steps of 16
  auto bin4         = o;
  bin4.gpu_binsizex = bin4.gpu_binsizey = bin4.gpu_binsizez = 4;
  cufinufft_setup_binsize<double>(gpu99, 1, 13, 3, nullptr, &bin4);
  assert(bin4.gpu_np == 16);
  // a user bin stays shared while it fits
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 2;
  assert(method3_fits_shared_memory<double>(gpu99, 3, 13, o));
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 64;
  assert(!method3_fits_shared_memory<double>(gpu99, 3, 13, o));
  // a tile over INT_MAX bytes must not overflow int
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 1024;
  assert(!method3_fits_shared_memory<double>(gpu99, 3, 13, o));
}

void test_method3_np_alignment() {
  const auto gpu99 = gpu_with_shared_memory(101376);
  auto o           = method3_opts();
  // np that leave the shared memory unaligned are rejected
  for (const int np : {2, 6, 33}) {
    o.gpu_np = np;
    assert(setup_error(gpu99, 3, 13, o) == FINUFFT_ERR_INVALID_ARGUMENT);
  }
  o.gpu_np = 6;
  assert(setup_error(gpu99, 1, 7, o) == FINUFFT_ERR_INVALID_ARGUMENT);
  // np that keep it aligned still work: in 2D double an even np, in 3D a multiple of 4
  assert(setup_error(gpu99, 2, 7, o) == 0);
  o.gpu_np = 4;
  assert(setup_error(gpu99, 3, 13, o) == 0);
  // the global-memory setup checks np too
  o.gpu_np   = 33;
  bool threw = false;
  try {
    cufinufft_setup_method3_global<double>(gpu99, 3, 13, &o);
  } catch (const finufft::exception &e) {
    threw = e.code() == FINUFFT_ERR_INVALID_ARGUMENT;
  }
  assert(threw);
}

int main() {
  test_method3_storage();
  test_method3_np_alignment();
  printf("cufinufft_testutils: all assertions passed\n");
  return 0;
}
