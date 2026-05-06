#include "lulesh-timestep.h"
#if USE_MPI
#include "lulesh-comm.h"
#include "lulesh-profile.h"
#include "lulesh-runtime.h"  // WorldComm()
#endif

/******************************************/

void TimeIncrement(Domain& domain)
{
   Real_t targetdt = domain.stoptime() - domain.time() ;

   if ((domain.dtfixed() <= Real_t(0.0)) && (domain.cycle() != Int_t(0))) {
      Real_t ratio ;
      Real_t olddt = domain.deltatime() ;

      /* This will require a reduction in parallel */
      Real_t gnewdt = Real_t(1.0e+20) ;
      Real_t newdt ;
      if (domain.dtcourant() < gnewdt) {
         gnewdt = domain.dtcourant() / Real_t(2.0) ;
      }
      if (domain.dthydro() < gnewdt) {
         gnewdt = domain.dthydro() * Real_t(2.0) / Real_t(3.0) ;
      }

      // O-A: dtcourant and dthydro are already global minima from
      // CalcTimeConstraintsForElems — all ranks compute identical gnewdt here.
      // The allreduce was a no-op and has been removed.
      newdt = gnewdt ;

      ratio = newdt / olddt ;
      if (ratio >= Real_t(1.0)) {
         if (ratio < domain.deltatimemultlb()) {
            newdt = olddt ;
         }
         else if (ratio > domain.deltatimemultub()) {
            newdt = olddt*domain.deltatimemultub() ;
         }
      }

      if (newdt > domain.dtmax()) {
         newdt = domain.dtmax() ;
      }
      domain.deltatime() = newdt ;
   }

   /* TRY TO PREVENT VERY SMALL SCALING ON THE NEXT CYCLE */
   if ((targetdt > domain.deltatime()) &&
       (targetdt < (Real_t(4.0) * domain.deltatime() / Real_t(3.0))) ) {
      targetdt = Real_t(2.0) * domain.deltatime() / Real_t(3.0) ;
   }

   if (targetdt < domain.deltatime()) {
      domain.deltatime() = targetdt ;
   }

   domain.time() += domain.deltatime() ;

   ++domain.cycle() ;
}

/******************************************/

void CalcTimeConstraintsForElems(Domain& domain) {

   /* Opt-11: flatten 11 per-region parallel_reduce into one over all numElem.
      All elements are processed identically regardless of region membership.
      Saves (numReg - 1) = 10 barriers per step. */

   const Real_t qqc2    = Real_t(64.0) * domain.qqc() * domain.qqc() ;
   const Real_t dvovmax = domain.dvovmax() ;

   // Extract Views for KOKKOS_LAMBDA capture ([=] requires value-copyable types)
   auto vdov_v   = domain.m_elems.m_vdov ;
   auto ss_v     = domain.m_elems.m_ss ;
   auto arealg_v = domain.m_elems.m_arealg ;

   Real_t dtc = Real_t(1.0e+20) ;
   Real_t dth = Real_t(1.0e+20) ;

   Kokkos::parallel_reduce("CalcTimeConstraintsForElems", domain.numElem(),
      KOKKOS_LAMBDA(Index_t indx, Real_t& lc, Real_t& lh) {
         if (vdov_v(indx) != Real_t(0.)) {
            // Courant constraint
            Real_t dtf = ss_v(indx) * ss_v(indx) ;
            if (vdov_v(indx) < Real_t(0.))
               dtf += qqc2 * arealg_v(indx) * arealg_v(indx)
                           * vdov_v(indx) * vdov_v(indx) ;
            dtf = arealg_v(indx) / Kokkos::sqrt(dtf) ;
            if (dtf < lc) lc = dtf ;
            // Hydro constraint
            Real_t dtdvov = dvovmax / (Kokkos::fabs(vdov_v(indx)) + Real_t(1.e-20)) ;
            if (dtdvov < lh) lh = dtdvov ;
         }
      },
      Kokkos::Min<Real_t>(dtc),
      Kokkos::Min<Real_t>(dth)
   ) ;

   domain.dtcourant() = dtc ;
   domain.dthydro()   = dth ;

#if USE_MPI
   /* Reduce local courant/hydro constraints to global minimum across all ranks.
      Each rank's local domain may have a different limiting element. */
   ProfileScope dtAllreduceTimer(ProfileTimer::dt_allreduce, false) ;
#ifdef KOKKOS_ENABLE_CUDA
   if (RuntimeSupportsGpuDirect()) {
      auto dt_pair_d = g_comm.dt_send_pair_d ;
      Kokkos::parallel_for(
         "StoreDtPairDevice", 1,
         KOKKOS_LAMBDA(const int) {
            dt_pair_d(0) = dtc ;
            dt_pair_d(1) = dth ;
         }
      ) ;
      AllreduceMinDeviceBuffer(dt_pair_d.data(), 2) ;
      auto dt_pair_h =
         Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dt_pair_d) ;
      domain.dtcourant() = dt_pair_h(0) ;
      domain.dthydro()   = dt_pair_h(1) ;
   } else
#endif
   {
      g_comm.dt_send_pair(0) = dtc ;
      g_comm.dt_send_pair(1) = dth ;
      KokkosComm::Experimental::allreduce(WorldComm(), g_comm.dt_send_pair,
                                          g_comm.dt_recv_pair, KokkosComm::Min{}).wait() ;
      domain.dtcourant() = g_comm.dt_recv_pair(0) ;
      domain.dthydro()   = g_comm.dt_recv_pair(1) ;
   }
#endif
}
