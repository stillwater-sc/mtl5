#pragma once
// MTL5 -- operations on a device stream (#1136)
//
//   mtl::device::stream<mtl::runtime::cuda> s;   // a CUDA stream on the current device
//   mtl::mult(W, X, Y, s);                       // enqueues, returns at once
//   mtl::row_rms_norm(Y, gamma, Z, eps, s);      // runs after the mult
//   s.wait();                                    // one synchronization
//
// Each overload here takes a stream as its last argument and runs the
// operation of the same name with its device work enqueued on the stream:
// kernels, library calls, zero fills, copies, and the frees of its
// temporaries, which wait for stream::wait(). Operations on one stream run in
// order. Until wait() returns, the host must not read or write their operands,
// and every operand must outlive it. An enqueueing error throws at the call;
// an error in the work throws from wait().
//
// Operands that live on the host take the host path, which finishes before
// the call returns, as without a stream. The factorizations, solves and
// eigensolvers have no overloads: they read results back (pivots, info), so
// they wait.
//
// The streams: device::stream<runtime::cuda> (cuda_runtime.hpp) and
// device::stream<runtime::hip> (hip_runtime.hpp).

#include <mtl/device/stream_fwd.hpp>
#include <mtl/memory/copy.hpp>
#include <mtl/operation/block_mult.hpp>
#include <mtl/operation/epilogue.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/row_norm.hpp>
#include <mtl/operation/row_softmax.hpp>

namespace mtl {

/// C = A * B, or y = A * x, A dense or a block matrix, on stream s.
template <typename MA, typename MB, typename MC, typename R>
    requires requires(const MA& a, const MB& b, MC& c) { ::mtl::mult(a, b, c); }
void mult(const MA& A, const MB& B, MC& C, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::mult(A, B, C);
}

/// The softmax of each row of X into Y, on stream s.
template <typename MX, typename MY, typename R>
    requires requires(const MX& x, MY& y) { ::mtl::row_softmax(x, y); }
void row_softmax(const MX& X, MY& Y, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::row_softmax(X, Y);
}

/// The causal softmax of each row of X into Y, on stream s.
template <typename MX, typename MY, typename R>
    requires requires(const MX& x, MY& y, causal m) { ::mtl::row_softmax(x, y, m); }
void row_softmax(const MX& X, MY& Y, causal mask, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::row_softmax(X, Y, mask);
}

/// The layer norm of each row of X into Y, on stream s.
template <typename MX, typename VG, typename VB, typename MY, typename R>
    requires requires(const MX& x, const VG& g, const VB& b, MY& y, typename MX::value_type e) {
        ::mtl::row_layer_norm(x, g, b, y, e);
    }
void row_layer_norm(const MX& X, const VG& gamma, const VB& beta, MY& Y, typename MX::value_type eps,
                    device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::row_layer_norm(X, gamma, beta, Y, eps);
}

/// The RMS norm of each row of X into Y, on stream s.
template <typename MX, typename VG, typename MY, typename R>
    requires requires(const MX& x, const VG& g, MY& y, typename MX::value_type e) { ::mtl::row_rms_norm(x, g, y, e); }
void row_rms_norm(const MX& X, const VG& gamma, MY& Y, typename MX::value_type eps, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::row_rms_norm(X, gamma, Y, eps);
}

/// C = act(C + b) + R (or * R with residual_op::mul), on stream s.
template <typename MC, typename VB, typename MR, typename R>
    requires requires(MC& c, const VB& b, activation a, const MR& r, residual_op o) { ::mtl::epilogue(c, b, a, r, o); }
void epilogue(MC& C, const VB& b, activation act, const MR& Res, residual_op rop, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::epilogue(C, b, act, Res, rop);
}

/// C = act(C + b) + R, on stream s.
template <typename MC, typename VB, typename MR, typename R>
    requires requires(MC& c, const VB& b, activation a, const MR& r) { ::mtl::epilogue(c, b, a, r); }
void epilogue(MC& C, const VB& b, activation act, const MR& Res, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::epilogue(C, b, act, Res);
}

/// C = act(C + b), on stream s.
template <typename MC, typename VB, typename R>
    requires requires(MC& c, const VB& b, activation a) { ::mtl::epilogue(c, b, a); }
void epilogue(MC& C, const VB& b, activation act, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::epilogue(C, b, act);
}

/// C = act(C) * R, on stream s.
template <typename MC, typename MR, typename R>
    requires requires(MC& c, activation a, const MR& r) { ::mtl::glu(c, a, r); }
void glu(MC& C, activation act, const MR& Res, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::glu(C, act, Res);
}

/// C(i, j) += b[j], on stream s.
template <typename MC, typename VB, typename R>
    requires requires(MC& c, const VB& b) { ::mtl::bias_add(c, b); }
void bias_add(MC& C, const VB& b, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::bias_add(C, b);
}

/// C += R, on stream s.
template <typename MC, typename MR, typename R>
    requires requires(MC& c, const MR& r) { ::mtl::residual_add(c, r); }
void residual_add(MC& C, const MR& Res, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::residual_add(C, Res);
}

/// C(i, j) *= R(i, j), on stream s.
template <typename MC, typename MR, typename R>
    requires requires(MC& c, const MR& r) { ::mtl::residual_mul(c, r); }
void residual_mul(MC& C, const MR& Res, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::residual_mul(C, Res);
}

/// dst receives src's elements, on stream s: a copy to or from the device is
/// enqueued, and complete at wait(). A pinned host operand is in use until
/// then; a pageable one is done with when the call returns. A copy between
/// host memory, or between overlapping host-accessible views, runs on the
/// host at the call.
template <typename Src, typename Dst, typename R>
    requires requires(const Src& a, Dst& b) { ::mtl::copy(a, b); }
void copy(const Src& src, Dst& dst, device::stream<R>& s) {
    const typename device::stream<R>::scope on(s);
    ::mtl::copy(src, dst);
}

} // namespace mtl
