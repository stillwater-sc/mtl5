#pragma once
// MTL5 -- Optional LAPACK interface for factorizations and eigensolvers
// Port from MTL4: boost/numeric/mtl/interface/lapack.hpp
// Guarded by MTL5_HAS_LAPACK (set by CMake when MTL5_ENABLE_LAPACK=ON)

#ifdef MTL5_HAS_LAPACK

#include <cstddef>
#include <mtl/interface/vendor_threads.hpp>
#include <complex>

// -- Fortran LAPACK declarations ----------------------------------------
extern "C" {

// Cholesky factorization
void spotrf_(const char* uplo, const int* n, float* A, const int* lda, int* info);
void dpotrf_(const char* uplo, const int* n, double* A, const int* lda, int* info);

// LU factorization with partial pivoting
void sgetrf_(const int* m, const int* n, float* A, const int* lda,
             int* ipiv, int* info);
void dgetrf_(const int* m, const int* n, double* A, const int* lda,
             int* ipiv, int* info);

// QR factorization
void sgeqrf_(const int* m, const int* n, float* A, const int* lda,
             float* tau, float* work, const int* lwork, int* info);
void dgeqrf_(const int* m, const int* n, double* A, const int* lda,
             double* tau, double* work, const int* lwork, int* info);

// SVD (divide and conquer)
void sgesdd_(const char* jobz, const int* m, const int* n,
             float* A, const int* lda, float* S,
             float* U, const int* ldu, float* VT, const int* ldvt,
             float* work, const int* lwork, int* iwork, int* info);
void dgesdd_(const char* jobz, const int* m, const int* n,
             double* A, const int* lda, double* S,
             double* U, const int* ldu, double* VT, const int* ldvt,
             double* work, const int* lwork, int* iwork, int* info);

// Symmetric eigenvalue (real symmetric)
void ssyev_(const char* jobz, const char* uplo, const int* n,
            float* A, const int* lda, float* W,
            float* work, const int* lwork, int* info);
void dsyev_(const char* jobz, const char* uplo, const int* n,
            double* A, const int* lda, double* W,
            double* work, const int* lwork, int* info);

// Hermitian eigenvalue (complex Hermitian). Eigenvalues W are REAL; WORK is
// complex and there is an extra REAL rwork array of length max(1, 3n-2).
void cheev_(const char* jobz, const char* uplo, const int* n,
            std::complex<float>* A, const int* lda, float* W,
            std::complex<float>* work, const int* lwork, float* rwork, int* info);
void zheev_(const char* jobz, const char* uplo, const int* n,
            std::complex<double>* A, const int* lda, double* W,
            std::complex<double>* work, const int* lwork, double* rwork, int* info);

// General (non-symmetric) eigenvalue + optional left/right eigenvectors
void sgeev_(const char* jobvl, const char* jobvr, const int* n,
            float* A, const int* lda, float* wr, float* wi,
            float* vl, const int* ldvl, float* vr, const int* ldvr,
            float* work, const int* lwork, int* info);
void dgeev_(const char* jobvl, const char* jobvr, const int* n,
            double* A, const int* lda, double* wr, double* wi,
            double* vl, const int* ldvl, double* vr, const int* ldvr,
            double* work, const int* lwork, int* info);

// Real Schur decomposition with Schur vectors (no eigenvalue ordering here)
using gees_select_s = int (*)(const float*, const float*);
using gees_select_d = int (*)(const double*, const double*);
void sgees_(const char* jobvs, const char* sort, gees_select_s select, const int* n,
            float* A, const int* lda, int* sdim, float* wr, float* wi,
            float* vs, const int* ldvs, float* work, const int* lwork,
            int* bwork, int* info);
void dgees_(const char* jobvs, const char* sort, gees_select_d select, const int* n,
            double* A, const int* lda, int* sdim, double* wr, double* wi,
            double* vs, const int* ldvs, double* work, const int* lwork,
            int* bwork, int* info);
// Complex Schur decomposition with Schur vectors (#650)
using gees_select_c = int (*)(const std::complex<float>*);
using gees_select_z = int (*)(const std::complex<double>*);
void cgees_(const char* jobvs, const char* sort, gees_select_c select, const int* n,
            std::complex<float>* A, const int* lda, int* sdim, std::complex<float>* w,
            std::complex<float>* vs, const int* ldvs, std::complex<float>* work,
            const int* lwork, float* rwork, int* bwork, int* info);
void zgees_(const char* jobvs, const char* sort, gees_select_z select, const int* n,
            std::complex<double>* A, const int* lda, int* sdim, std::complex<double>* w,
            std::complex<double>* vs, const int* ldvs, std::complex<double>* work,
            const int* lwork, double* rwork, int* bwork, int* info);

// Triangular Sylvester equation op(A) X + isgn X op(B) = scale C, with A and B
// upper quasi-triangular (real) or upper triangular (complex)
void strsyl_(const char* trana, const char* tranb, const int* isgn, const int* m, const int* n,
             const float* A, const int* lda, const float* B, const int* ldb,
             float* C, const int* ldc, float* scale, int* info);
void dtrsyl_(const char* trana, const char* tranb, const int* isgn, const int* m, const int* n,
             const double* A, const int* lda, const double* B, const int* ldb,
             double* C, const int* ldc, double* scale, int* info);
void ctrsyl_(const char* trana, const char* tranb, const int* isgn, const int* m, const int* n,
             const std::complex<float>* A, const int* lda, const std::complex<float>* B, const int* ldb,
             std::complex<float>* C, const int* ldc, float* scale, int* info);
void ztrsyl_(const char* trana, const char* tranb, const int* isgn, const int* m, const int* n,
             const std::complex<double>* A, const int* lda, const std::complex<double>* B, const int* ldb,
             std::complex<double>* C, const int* ldc, double* scale, int* info);

// Solve using LU factorization (after getrf)
void sgetrs_(const char* trans, const int* n, const int* nrhs,
             const float* A, const int* lda, const int* ipiv,
             float* B, const int* ldb, int* info);
void dgetrs_(const char* trans, const int* n, const int* nrhs,
             const double* A, const int* lda, const int* ipiv,
             double* B, const int* ldb, int* info);

// Solve using Cholesky factorization (after potrf)
void spotrs_(const char* uplo, const int* n, const int* nrhs,
             const float* A, const int* lda,
             float* B, const int* ldb, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs,
             const double* A, const int* lda,
             double* B, const int* ldb, int* info);

// Generate Q from QR factorization (after geqrf)
void sorgqr_(const int* m, const int* n, const int* k,
             float* A, const int* lda, const float* tau,
             float* work, const int* lwork, int* info);
void dorgqr_(const int* m, const int* n, const int* k,
             double* A, const int* lda, const double* tau,
             double* work, const int* lwork, int* info);

// Triangular solve
void strtrs_(const char* uplo, const char* trans, const char* diag,
             const int* n, const int* nrhs,
             const float* A, const int* lda,
             float* B, const int* ldb, int* info);
void dtrtrs_(const char* uplo, const char* trans, const char* diag,
             const int* n, const int* nrhs,
             const double* A, const int* lda,
             double* B, const int* ldb, int* info);

} // extern "C"

// -- C++ wrapper functions ----------------------------------------------

namespace mtl::interface::lapack {

// -- Cholesky -----------------------------------------------------------

inline int potrf(char uplo, int n, float* A, int lda) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    spotrf_(&uplo, &n, A, &lda, &info);
    return info;
}
inline int potrf(char uplo, int n, double* A, int lda) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dpotrf_(&uplo, &n, A, &lda, &info);
    return info;
}

// -- LU -----------------------------------------------------------------

inline int getrf(int m, int n, float* A, int lda, int* ipiv) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sgetrf_(&m, &n, A, &lda, ipiv, &info);
    return info;
}
inline int getrf(int m, int n, double* A, int lda, int* ipiv) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dgetrf_(&m, &n, A, &lda, ipiv, &info);
    return info;
}

// -- QR -----------------------------------------------------------------

inline int geqrf(int m, int n, float* A, int lda, float* tau,
                 float* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
    return info;
}
inline int geqrf(int m, int n, double* A, int lda, double* tau,
                 double* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
    return info;
}

// -- SVD ----------------------------------------------------------------

inline int gesdd(char jobz, int m, int n, float* A, int lda,
                 float* S, float* U, int ldu, float* VT, int ldvt,
                 float* work, int lwork, int* iwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, VT, &ldvt,
            work, &lwork, iwork, &info);
    return info;
}
inline int gesdd(char jobz, int m, int n, double* A, int lda,
                 double* S, double* U, int ldu, double* VT, int ldvt,
                 double* work, int lwork, int* iwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, VT, &ldvt,
            work, &lwork, iwork, &info);
    return info;
}

// -- Symmetric eigenvalue -----------------------------------------------

inline int syev(char jobz, char uplo, int n, float* A, int lda,
                float* W, float* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    ssyev_(&jobz, &uplo, &n, A, &lda, W, work, &lwork, &info);
    return info;
}
inline int syev(char jobz, char uplo, int n, double* A, int lda,
                double* W, double* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dsyev_(&jobz, &uplo, &n, A, &lda, W, work, &lwork, &info);
    return info;
}

// -- Hermitian eigenvalue (complex) -------------------------------------

inline int heev(char jobz, char uplo, int n, std::complex<float>* A, int lda,
                float* W, std::complex<float>* work, int lwork, float* rwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    cheev_(&jobz, &uplo, &n, A, &lda, W, work, &lwork, rwork, &info);
    return info;
}
inline int heev(char jobz, char uplo, int n, std::complex<double>* A, int lda,
                double* W, std::complex<double>* work, int lwork, double* rwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    zheev_(&jobz, &uplo, &n, A, &lda, W, work, &lwork, rwork, &info);
    return info;
}

// -- General (non-symmetric) eigenvalue ---------------------------------

inline int geev(char jobvl, char jobvr, int n, float* A, int lda,
                float* wr, float* wi, float* vl, int ldvl,
                float* vr, int ldvr, float* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sgeev_(&jobvl, &jobvr, &n, A, &lda, wr, wi, vl, &ldvl, vr, &ldvr,
           work, &lwork, &info);
    return info;
}
inline int geev(char jobvl, char jobvr, int n, double* A, int lda,
                double* wr, double* wi, double* vl, int ldvl,
                double* vr, int ldvr, double* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dgeev_(&jobvl, &jobvr, &n, A, &lda, wr, wi, vl, &ldvl, vr, &ldvr,
           work, &lwork, &info);
    return info;
}

// -- Real Schur decomposition (gees, unsorted) ---------------------------

inline int gees(char jobvs, int n, float* A, int lda, float* wr, float* wi,
                float* vs, int ldvs, float* work, int lwork, int* bwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    const char sort = 'N';
    int sdim = 0, info = 0;
    sgees_(&jobvs, &sort, nullptr, &n, A, &lda, &sdim, wr, wi, vs, &ldvs,
           work, &lwork, bwork, &info);
    return info;
}
inline int gees(char jobvs, int n, double* A, int lda, double* wr, double* wi,
                double* vs, int ldvs, double* work, int lwork, int* bwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    const char sort = 'N';
    int sdim = 0, info = 0;
    dgees_(&jobvs, &sort, nullptr, &n, A, &lda, &sdim, wr, wi, vs, &ldvs,
           work, &lwork, bwork, &info);
    return info;
}

// -- Complex Schur decomposition (gees, unsorted) -------------------------

inline int gees(char jobvs, int n, std::complex<float>* A, int lda, std::complex<float>* w,
                std::complex<float>* vs, int ldvs, std::complex<float>* work, int lwork,
                float* rwork, int* bwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    const char sort = 'N';
    int sdim = 0, info = 0;
    cgees_(&jobvs, &sort, nullptr, &n, A, &lda, &sdim, w, vs, &ldvs, work, &lwork,
           rwork, bwork, &info);
    return info;
}
inline int gees(char jobvs, int n, std::complex<double>* A, int lda, std::complex<double>* w,
                std::complex<double>* vs, int ldvs, std::complex<double>* work, int lwork,
                double* rwork, int* bwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    const char sort = 'N';
    int sdim = 0, info = 0;
    zgees_(&jobvs, &sort, nullptr, &n, A, &lda, &sdim, w, vs, &ldvs, work, &lwork,
           rwork, bwork, &info);
    return info;
}

// -- Triangular Sylvester equation (trsyl) ---------------------------------

inline int trsyl(char trana, char tranb, int isgn, int m, int n, const float* A, int lda,
                 const float* B, int ldb, float* C, int ldc, float* scale) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    strsyl_(&trana, &tranb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, scale, &info);
    return info;
}
inline int trsyl(char trana, char tranb, int isgn, int m, int n, const double* A, int lda,
                 const double* B, int ldb, double* C, int ldc, double* scale) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dtrsyl_(&trana, &tranb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, scale, &info);
    return info;
}
inline int trsyl(char trana, char tranb, int isgn, int m, int n, const std::complex<float>* A,
                 int lda, const std::complex<float>* B, int ldb, std::complex<float>* C, int ldc,
                 float* scale) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    ctrsyl_(&trana, &tranb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, scale, &info);
    return info;
}
inline int trsyl(char trana, char tranb, int isgn, int m, int n, const std::complex<double>* A,
                 int lda, const std::complex<double>* B, int ldb, std::complex<double>* C, int ldc,
                 double* scale) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    ztrsyl_(&trana, &tranb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, scale, &info);
    return info;
}

// -- Solve after LU (getrs) ------------------------------------------------

inline int getrs(char trans, int n, int nrhs, const float* A, int lda,
                 const int* ipiv, float* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
    return info;
}
inline int getrs(char trans, int n, int nrhs, const double* A, int lda,
                 const int* ipiv, double* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dgetrs_(&trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
    return info;
}

// -- Solve after Cholesky (potrs) ------------------------------------------

inline int potrs(char uplo, int n, int nrhs, const float* A, int lda,
                 float* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    spotrs_(&uplo, &n, &nrhs, A, &lda, B, &ldb, &info);
    return info;
}
inline int potrs(char uplo, int n, int nrhs, const double* A, int lda,
                 double* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dpotrs_(&uplo, &n, &nrhs, A, &lda, B, &ldb, &info);
    return info;
}

// -- Generate Q from QR (orgqr) --------------------------------------------

inline int orgqr(int m, int n, int k, float* A, int lda, const float* tau,
                 float* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    sorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
    return info;
}
inline int orgqr(int m, int n, int k, double* A, int lda, const double* tau,
                 double* work, int lwork) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, &info);
    return info;
}

// -- Triangular solve (trtrs) ----------------------------------------------

inline int trtrs(char uplo, char trans, char diag, int n, int nrhs,
                 const float* A, int lda, float* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    strtrs_(&uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info);
    return info;
}
inline int trtrs(char uplo, char trans, char diag, int n, int nrhs,
                 const double* A, int lda, double* B, int ldb) {
    ::mtl::interface::detail::nested_blas_cap cap;
    int info = 0;
    dtrtrs_(&uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info);
    return info;
}

} // namespace mtl::interface::lapack

#endif // MTL5_HAS_LAPACK
