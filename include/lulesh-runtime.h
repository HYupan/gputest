#pragma once

#include "lulesh.h"

#if USE_MPI
#include <KokkosComm/KokkosComm.hpp>

using DistributedComm =
   KokkosComm::Communicator<KokkosComm::MpiSpace, Kokkos::DefaultExecutionSpace> ;
#endif

enum class RuntimeReduceOp {
   sum,
   min,
   max
} ;

enum class RuntimeCommPhase {
   sbn,
   monoq
} ;

void InitDistributedRuntime(int& argc, char**& argv);
void BindWorldCommunicator(const Kokkos::DefaultExecutionSpace& exec);
void FinalizeDistributedRuntime();

int DistributedRank();
int DistributedSize();

#if USE_MPI
auto WorldComm() -> DistributedComm&;
auto RuntimeSupportsGpuDirect() -> bool;
void AllreduceMinDeviceBuffer(Real_t* device_values, int count);
void AllreduceHostDoubleBuffer(double* values, int count, RuntimeReduceOp op);
auto ReduceHostDoubleToRoot(double value, int root, RuntimeReduceOp op) -> double;
void ResetPhaseRequests(RuntimeCommPhase phase);
void PostPhaseRecv(RuntimeCommPhase phase, int face, Real_t* buffer, int count, int srcRank);
void PostPhaseSend(RuntimeCommPhase phase, int face, const Real_t* buffer, int count, int dstRank);
void WaitPhaseRecv(RuntimeCommPhase phase, int face);
void WaitPhaseSend(RuntimeCommPhase phase, int face);
void ResetMonoQDeviceRequests();
void PostMonoQDeviceRecv(int face, Real_t* device_buffer, int count, int srcRank);
void PostMonoQDeviceSend(int face, const Real_t* device_buffer, int count, int dstRank);
void WaitMonoQDeviceRecv(int face);
void WaitMonoQDeviceSend(int face);
#endif
