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
using cufinufft::common::method3_uses_global;

namespace {

cufinufft_opts method3_opts() {
  cufinufft_opts o;
  cufinufft_default_opts(&o);
  o.gpu_method = 3;
  o.upsampfac  = 2.0;
  return o;
}

// ---- method 3 storage: shared or global memory ----

void test_method3_storage() {
  GpuCapabilities gpu{};
  gpu.max_smem_per_block_optin = 101376; // 99 KB of shared memory per block
  auto o                       = method3_opts();
  // 3/4 of the default bin 6 is 4.5: ns 12 is capped at 5 (shared), ns 13 at 3 (global)
  assert(!method3_uses_global<double>(gpu, 3, 12, o));
  auto at12 = o;
  cufinufft_setup_binsize<double>(gpu, 1, 12, 3, nullptr, &at12);
  assert(at12.gpu_binsizex == 5 && at12.gpu_np == 32);
  assert(method3_uses_global<double>(gpu, 3, 13, o));
  auto at13 = o;
  cufinufft_setup_binsize<double>(gpu, 1, 13, 3, nullptr, &at13);
  assert(at13.gpu_binsizex == 3 && at13.gpu_binsizey == 3 && at13.gpu_binsizez == 3);
  // a user bin stays shared while it fits
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 2;
  assert(!method3_uses_global<double>(gpu, 3, 13, o));
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 64;
  assert(method3_uses_global<double>(gpu, 3, 13, o));
  // a tile over INT_MAX bytes must not overflow int
  o.gpu_binsizex = o.gpu_binsizey = o.gpu_binsizez = 1024;
  assert(method3_uses_global<double>(gpu, 3, 13, o));
  auto g = method3_opts();
  cufinufft_setup_method3_global<double>(gpu, 3, 13, &g);
  assert(g.gpu_binsizex == 6 && g.gpu_binsizey == 6 && g.gpu_binsizez == 6);
  assert(g.gpu_np == 32);
}

} // namespace

int main() {
  test_method3_storage();
  printf("cufinufft_testutils: all assertions passed\n");
  return 0;
}
