#include "lulesh-runtime.h"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <array>
#include <vector>
#include <algorithm>

#if USE_MPI
#include <mpi.h>

namespace {

struct RuntimeState {
   int rank = 0 ;
   int size = 1 ;
   bool initialized = false ;
   std::optional<DistributedComm> world ;
   std::array<MPI_Request, 6> sbn_recv_req {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL
   } ;
   std::array<MPI_Request, 6> sbn_send_req {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL
   } ;
   std::array<MPI_Request, 6> monoq_recv_req {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL
   } ;
   std::array<MPI_Request, 6> monoq_send_req {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL
   } ;
} ;

auto runtime() -> RuntimeState&
{
   static RuntimeState state ;
   return state ;
}

[[noreturn]] auto RuntimeAbort(const char* message) -> void
{
   std::fprintf(stderr, "LULESH runtime error: %s\n", message) ;
   std::abort() ;
}

auto ToMpiOp(RuntimeReduceOp op) -> MPI_Op
{
   switch (op) {
   case RuntimeReduceOp::sum:
      return MPI_SUM ;
   case RuntimeReduceOp::min:
      return MPI_MIN ;
   case RuntimeReduceOp::max:
      return MPI_MAX ;
   }
   RuntimeAbort("unknown runtime reduction op") ;
}

auto ToMpiTag(RuntimeCommPhase phase) -> int
{
   constexpr int sbnTagBase = 1024 ;
   constexpr int monoqTagBase = 3072 ;
   return phase == RuntimeCommPhase::sbn ? sbnTagBase : monoqTagBase ;
}

auto RequestArray(RuntimeState& state, RuntimeCommPhase phase, bool send)
   -> std::array<MPI_Request, 6>&
{
   if (phase == RuntimeCommPhase::sbn) {
      return send ? state.sbn_send_req : state.sbn_recv_req ;
   }
   return send ? state.monoq_send_req : state.monoq_recv_req ;
}

} // namespace

void InitDistributedRuntime(int& argc, char**& argv)
{
#ifdef _OPENMP
   int thread_support = 0 ;
   MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &thread_support) ;
#else
   MPI_Init(&argc, &argv) ;
#endif

   auto& state = runtime() ;
   state.initialized = true ;
   MPI_Comm_rank(MPI_COMM_WORLD, &state.rank) ;
   MPI_Comm_size(MPI_COMM_WORLD, &state.size) ;
}

void BindWorldCommunicator(const Kokkos::DefaultExecutionSpace& exec)
{
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("BindWorldCommunicator called before InitDistributedRuntime") ;
   }

   state.world = DistributedComm::from_raw(MPI_COMM_WORLD, exec) ;
}

void FinalizeDistributedRuntime()
{
   auto& state = runtime() ;
   state.world.reset() ;
   if (state.initialized) {
      MPI_Finalize() ;
      state.initialized = false ;
   }
}

int DistributedRank()
{
   return runtime().rank ;
}

int DistributedSize()
{
   return runtime().size ;
}

auto WorldComm() -> DistributedComm&
{
   auto& state = runtime() ;
   if (!state.world) {
      RuntimeAbort("World communicator requested before BindWorldCommunicator") ;
   }
   return *state.world ;
}

auto RuntimeSupportsGpuDirect() -> bool
{
#ifdef KOKKOS_ENABLE_CUDA
   return true ;
#else
   return false ;
#endif
}

void AllreduceMinDeviceBuffer(Real_t* device_values, int count)
{
#ifdef KOKKOS_ENABLE_CUDA
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("AllreduceMinDeviceBuffer called before InitDistributedRuntime") ;
   }
   Kokkos::fence() ;
   MPI_Allreduce(MPI_IN_PLACE, device_values, count, MPI_DOUBLE, MPI_MIN,
                 MPI_COMM_WORLD) ;
   Kokkos::fence() ;
#else
   (void)device_values ;
   (void)count ;
   RuntimeAbort("AllreduceMinDeviceBuffer requires CUDA-aware MPI support") ;
#endif
}

void AllreduceHostDoubleBuffer(double* values, int count, RuntimeReduceOp op)
{
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("AllreduceHostDoubleBuffer called before InitDistributedRuntime") ;
   }

   std::vector<double> recv(count, 0.0) ;
   MPI_Allreduce(values, recv.data(), count, MPI_DOUBLE, ToMpiOp(op), MPI_COMM_WORLD) ;
   std::copy(recv.begin(), recv.end(), values) ;
}

auto ReduceHostDoubleToRoot(double value, int root, RuntimeReduceOp op) -> double
{
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("ReduceHostDoubleToRoot called before InitDistributedRuntime") ;
   }

   double reduced = 0.0 ;
   MPI_Reduce(&value, &reduced, 1, MPI_DOUBLE, ToMpiOp(op), root, MPI_COMM_WORLD) ;
   return reduced ;
}

void ResetPhaseRequests(RuntimeCommPhase phase)
{
   auto& state = runtime() ;
   auto& recv = RequestArray(state, phase, false) ;
   auto& send = RequestArray(state, phase, true) ;
   for (auto& req : recv) {
      req = MPI_REQUEST_NULL ;
   }
   for (auto& req : send) {
      req = MPI_REQUEST_NULL ;
   }
}

void PostPhaseRecv(RuntimeCommPhase phase, int face, Real_t* buffer, int count, int srcRank)
{
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("PostPhaseRecv called before InitDistributedRuntime") ;
   }
   auto& reqs = RequestArray(state, phase, false) ;
   MPI_Irecv(buffer, count, MPI_DOUBLE, srcRank, ToMpiTag(phase),
             MPI_COMM_WORLD, &reqs.at(face)) ;
}

void PostPhaseSend(RuntimeCommPhase phase, int face, const Real_t* buffer, int count, int dstRank)
{
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("PostPhaseSend called before InitDistributedRuntime") ;
   }
   auto& reqs = RequestArray(state, phase, true) ;
   MPI_Isend(const_cast<Real_t*>(buffer), count, MPI_DOUBLE, dstRank,
             ToMpiTag(phase), MPI_COMM_WORLD, &reqs.at(face)) ;
}

void WaitPhaseRecv(RuntimeCommPhase phase, int face)
{
   auto& state = runtime() ;
   auto& reqs = RequestArray(state, phase, false) ;
   MPI_Wait(&reqs.at(face), MPI_STATUS_IGNORE) ;
   reqs.at(face) = MPI_REQUEST_NULL ;
}

void WaitPhaseSend(RuntimeCommPhase phase, int face)
{
   auto& state = runtime() ;
   auto& reqs = RequestArray(state, phase, true) ;
   MPI_Wait(&reqs.at(face), MPI_STATUS_IGNORE) ;
   reqs.at(face) = MPI_REQUEST_NULL ;
}

void ResetMonoQDeviceRequests()
{
#ifdef KOKKOS_ENABLE_CUDA
   ResetPhaseRequests(RuntimeCommPhase::monoq) ;
#endif
}

void PostMonoQDeviceRecv(int face, Real_t* device_buffer, int count, int srcRank)
{
#ifdef KOKKOS_ENABLE_CUDA
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("PostMonoQDeviceRecv called before InitDistributedRuntime") ;
   }
   MPI_Irecv(device_buffer, count, MPI_DOUBLE, srcRank, 17, MPI_COMM_WORLD,
             &state.monoq_recv_req.at(face)) ;
#else
   (void)face ;
   (void)device_buffer ;
   (void)count ;
   (void)srcRank ;
   RuntimeAbort("PostMonoQDeviceRecv requires CUDA-aware MPI support") ;
#endif
}

void PostMonoQDeviceSend(int face, const Real_t* device_buffer, int count, int dstRank)
{
#ifdef KOKKOS_ENABLE_CUDA
   auto& state = runtime() ;
   if (!state.initialized) {
      RuntimeAbort("PostMonoQDeviceSend called before InitDistributedRuntime") ;
   }
   MPI_Isend(const_cast<Real_t*>(device_buffer), count, MPI_DOUBLE, dstRank, 17,
             MPI_COMM_WORLD, &state.monoq_send_req.at(face)) ;
#else
   (void)face ;
   (void)device_buffer ;
   (void)count ;
   (void)dstRank ;
   RuntimeAbort("PostMonoQDeviceSend requires CUDA-aware MPI support") ;
#endif
}

void WaitMonoQDeviceRecv(int face)
{
#ifdef KOKKOS_ENABLE_CUDA
   auto& state = runtime() ;
   MPI_Wait(&state.monoq_recv_req.at(face), MPI_STATUS_IGNORE) ;
   state.monoq_recv_req.at(face) = MPI_REQUEST_NULL ;
#else
   (void)face ;
   RuntimeAbort("WaitMonoQDeviceRecv requires CUDA-aware MPI support") ;
#endif
}

void WaitMonoQDeviceSend(int face)
{
#ifdef KOKKOS_ENABLE_CUDA
   auto& state = runtime() ;
   MPI_Wait(&state.monoq_send_req.at(face), MPI_STATUS_IGNORE) ;
   state.monoq_send_req.at(face) = MPI_REQUEST_NULL ;
#else
   (void)face ;
   RuntimeAbort("WaitMonoQDeviceSend requires CUDA-aware MPI support") ;
#endif
}

#else

void InitDistributedRuntime(int& argc, char**& argv)
{
   (void)argc ;
   (void)argv ;
}

void BindWorldCommunicator(const Kokkos::DefaultExecutionSpace& exec)
{
   (void)exec ;
}

void FinalizeDistributedRuntime() {}

int DistributedRank()
{
   return 0 ;
}

int DistributedSize()
{
   return 1 ;
}

auto RuntimeSupportsGpuDirect() -> bool
{
   return false ;
}

void AllreduceMinDeviceBuffer(Real_t* device_values, int count)
{
   (void)device_values ;
   (void)count ;
}

void AllreduceHostDoubleBuffer(double* values, int count, RuntimeReduceOp op)
{
   (void)values ;
   (void)count ;
   (void)op ;
}

auto ReduceHostDoubleToRoot(double value, int root, RuntimeReduceOp op) -> double
{
   (void)root ;
   (void)op ;
   return value ;
}

void ResetPhaseRequests(RuntimeCommPhase phase)
{
   (void)phase ;
}

void PostPhaseRecv(RuntimeCommPhase phase, int face, Real_t* buffer, int count, int srcRank)
{
   (void)phase ;
   (void)face ;
   (void)buffer ;
   (void)count ;
   (void)srcRank ;
}

void PostPhaseSend(RuntimeCommPhase phase, int face, const Real_t* buffer, int count, int dstRank)
{
   (void)phase ;
   (void)face ;
   (void)buffer ;
   (void)count ;
   (void)dstRank ;
}

void WaitPhaseRecv(RuntimeCommPhase phase, int face)
{
   (void)phase ;
   (void)face ;
}

void WaitPhaseSend(RuntimeCommPhase phase, int face)
{
   (void)phase ;
   (void)face ;
}

void ResetMonoQDeviceRequests() {}

void PostMonoQDeviceRecv(int face, Real_t* device_buffer, int count, int srcRank)
{
   (void)face ;
   (void)device_buffer ;
   (void)count ;
   (void)srcRank ;
}

void PostMonoQDeviceSend(int face, const Real_t* device_buffer, int count, int dstRank)
{
   (void)face ;
   (void)device_buffer ;
   (void)count ;
   (void)dstRank ;
}

void WaitMonoQDeviceRecv(int face)
{
   (void)face ;
}

void WaitMonoQDeviceSend(int face)
{
   (void)face ;
}

#endif
