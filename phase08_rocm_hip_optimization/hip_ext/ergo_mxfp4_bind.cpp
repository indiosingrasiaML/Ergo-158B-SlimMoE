/*
 * Pure Python 3.12 C-API Wrapper (METH_FASTCALL, <0.15 us overhead, ZERO PyTorch C++ ABI dependency)
 * for `ergo_hip_mxfp4` (gfx1151 RDNA 3.5 HIP kernels).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

extern "C" int launch_moe_csr_dispatch(
    uint64_t topk_idx_ptr, uint64_t expert_bounds_ptr,
    uint64_t s_tok_ptr, uint64_t s_e_ptr, uint64_t order_ptr, uint64_t inv_order_ptr,
    uint64_t tile_desc_ptr,
    int n_tokens, int k_top, int n_experts, int max_tiles, uint64_t stream_ptr
);

extern "C" int launch_mxfp4_grouped_fwd(
    uint64_t x_ptr, uint64_t w_pk_ptr, uint64_t w_sc_ptr,
    uint64_t bounds_ptr, uint64_t tile_desc_ptr,
    uint64_t y_ptr, uint64_t r_ptr,
    int M_out, int K_in, int max_tiles, int fuse_relu2, uint64_t stream_ptr
);

extern "C" int launch_mxfp4_grouped_bwd(
    uint64_t dy_ptr, uint64_t r_saved_ptr, uint64_t w_pk_ptr, uint64_t w_sc_ptr,
    uint64_t bounds_ptr, uint64_t tile_desc_ptr,
    uint64_t dx_ptr,
    int M_out, int K_in, int max_tiles, int fuse_drelu2, uint64_t stream_ptr
);

extern "C" int launch_post_expert_norm_combine_fwd(
    uint64_t o_sorted_ptr, uint64_t weight_ptr, uint64_t inv_order_ptr,
    uint64_t topk_idx_ptr, uint64_t topk_weights_ptr,
    uint64_t out_ptr, uint64_t inv_rms_ptr,
    int n_tokens, int k_top, int n_experts, int H, float eps, uint64_t stream_ptr
);

extern "C" int launch_post_expert_norm_combine_bwd(
    uint64_t grad_out_ptr, uint64_t o_sorted_ptr, uint64_t inv_rms_ptr,
    uint64_t weight_ptr, uint64_t bounds_ptr, uint64_t s_e_ptr,
    uint64_t order_ptr, uint64_t topk_weights_ptr,
    uint64_t grad_o_ptr, uint64_t grad_w_ptr, uint64_t grad_tkw_ptr,
    int n_tokens, int k_top, int n_experts, int H,
    int need_grad_o, int need_grad_w, int need_grad_tkw, uint64_t stream_ptr
);

extern "C" int launch_int8_w8a16_fwd(
    uint64_t x_ptr, uint64_t w_i8_ptr, uint64_t scale_ptr, uint64_t y_ptr,
    int N, int M_out, int K_in, uint64_t stream_ptr
);

extern "C" int launch_int8_w8a16_bwd(
    uint64_t dy_ptr, uint64_t w_i8_ptr, uint64_t scale_ptr, uint64_t dx_ptr,
    int N, int M_out, int K_in, uint64_t stream_ptr
);

extern "C" int launch_moe_unpermute_sum_bf16(
    uint64_t src_sorted_ptr, uint64_t inv_order_ptr, uint64_t out_ptr,
    int n_tokens, int k_top, int H, uint64_t stream_ptr
);

static PyObject* py_moe_csr_dispatch(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 12) {
        PyErr_SetString(PyExc_TypeError, "moe_csr_dispatch expects 12 arguments");
        return NULL;
    }
    uint64_t topk_ptr   = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t bounds_ptr = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t stok_ptr   = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t se_ptr     = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t ord_ptr    = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t iord_ptr   = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t desc_ptr   = PyLong_AsUnsignedLongLong(args[6]);
    int n_tokens        = (int)PyLong_AsLong(args[7]);
    int k_top           = (int)PyLong_AsLong(args[8]);
    int n_experts       = (int)PyLong_AsLong(args[9]);
    int max_tiles       = (int)PyLong_AsLong(args[10]);
    uint64_t stream_ptr = PyLong_AsUnsignedLongLong(args[11]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_moe_csr_dispatch(
        topk_ptr, bounds_ptr, stok_ptr, se_ptr, ord_ptr, iord_ptr, desc_ptr,
        n_tokens, k_top, n_experts, max_tiles, stream_ptr
    );
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_moe_csr_dispatch HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_mxfp4_grouped_fwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 12) {
        PyErr_SetString(PyExc_TypeError, "mxfp4_grouped_fwd expects 12 arguments");
        return NULL;
    }
    uint64_t x_ptr      = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t wpk_ptr    = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t wsc_ptr    = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t bounds_ptr = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t desc_ptr   = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t y_ptr      = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t r_ptr      = PyLong_AsUnsignedLongLong(args[6]);
    int M_out           = (int)PyLong_AsLong(args[7]);
    int K_in            = (int)PyLong_AsLong(args[8]);
    int max_tiles       = (int)PyLong_AsLong(args[9]);
    int fuse_relu2      = (int)PyLong_AsLong(args[10]);
    uint64_t stream_ptr = PyLong_AsUnsignedLongLong(args[11]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_mxfp4_grouped_fwd(
        x_ptr, wpk_ptr, wsc_ptr, bounds_ptr, desc_ptr, y_ptr, r_ptr,
        M_out, K_in, max_tiles, fuse_relu2, stream_ptr
    );
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_mxfp4_grouped_fwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_mxfp4_grouped_bwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 12) {
        PyErr_SetString(PyExc_TypeError, "mxfp4_grouped_bwd expects 12 arguments");
        return NULL;
    }
    uint64_t dy_ptr     = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t r_ptr      = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t wpk_ptr    = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t wsc_ptr    = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t bounds_ptr = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t desc_ptr   = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t dx_ptr     = PyLong_AsUnsignedLongLong(args[6]);
    int M_out           = (int)PyLong_AsLong(args[7]);
    int K_in            = (int)PyLong_AsLong(args[8]);
    int max_tiles       = (int)PyLong_AsLong(args[9]);
    int fuse_drelu2     = (int)PyLong_AsLong(args[10]);
    uint64_t stream_ptr = PyLong_AsUnsignedLongLong(args[11]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_mxfp4_grouped_bwd(
        dy_ptr, r_ptr, wpk_ptr, wsc_ptr, bounds_ptr, desc_ptr, dx_ptr,
        M_out, K_in, max_tiles, fuse_drelu2, stream_ptr
    );
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_mxfp4_grouped_bwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_post_expert_norm_combine_fwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 13) {
        PyErr_SetString(PyExc_TypeError, "post_expert_norm_combine_fwd expects 13 arguments");
        return NULL;
    }
    uint64_t o_ptr    = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t w_ptr    = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t iord_ptr = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t tidx_ptr = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t tkw_ptr  = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t out_ptr  = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t irms_ptr = PyLong_AsUnsignedLongLong(args[6]);
    int n_tokens      = (int)PyLong_AsLong(args[7]);
    int k_top         = (int)PyLong_AsLong(args[8]);
    int n_experts     = (int)PyLong_AsLong(args[9]);
    int H             = (int)PyLong_AsLong(args[10]);
    float eps         = (float)PyFloat_AsDouble(args[11]);
    uint64_t s_ptr    = PyLong_AsUnsignedLongLong(args[12]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_post_expert_norm_combine_fwd(
        o_ptr, w_ptr, iord_ptr, tidx_ptr, tkw_ptr, out_ptr, irms_ptr,
        n_tokens, k_top, n_experts, H, eps, s_ptr
    );
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_post_expert_norm_combine_fwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_post_expert_norm_combine_bwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 19) {
        PyErr_SetString(PyExc_TypeError, "post_expert_norm_combine_bwd expects 19 arguments");
        return NULL;
    }
    uint64_t go_ptr   = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t o_ptr    = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t irms_ptr = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t w_ptr    = PyLong_AsUnsignedLongLong(args[3]);
    uint64_t bnd_ptr  = PyLong_AsUnsignedLongLong(args[4]);
    uint64_t se_ptr   = PyLong_AsUnsignedLongLong(args[5]);
    uint64_t ord_ptr  = PyLong_AsUnsignedLongLong(args[6]);
    uint64_t tkw_ptr  = PyLong_AsUnsignedLongLong(args[7]);
    uint64_t g_o_ptr  = PyLong_AsUnsignedLongLong(args[8]);
    uint64_t g_w_ptr  = PyLong_AsUnsignedLongLong(args[9]);
    uint64_t g_t_ptr  = PyLong_AsUnsignedLongLong(args[10]);
    int n_tokens      = (int)PyLong_AsLong(args[11]);
    int k_top         = (int)PyLong_AsLong(args[12]);
    int n_experts     = (int)PyLong_AsLong(args[13]);
    int H             = (int)PyLong_AsLong(args[14]);
    int need_o        = (int)PyLong_AsLong(args[15]);
    int need_w        = (int)PyLong_AsLong(args[16]);
    int need_t        = (int)PyLong_AsLong(args[17]);
    uint64_t s_ptr    = PyLong_AsUnsignedLongLong(args[18]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_post_expert_norm_combine_bwd(
        go_ptr, o_ptr, irms_ptr, w_ptr, bnd_ptr, se_ptr, ord_ptr, tkw_ptr,
        g_o_ptr, g_w_ptr, g_t_ptr,
        n_tokens, k_top, n_experts, H, need_o, need_w, need_t, s_ptr
    );
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_post_expert_norm_combine_bwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_int8_w8a16_fwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 8) {
        PyErr_SetString(PyExc_TypeError, "int8_w8a16_fwd expects 8 arguments");
        return NULL;
    }
    uint64_t x_ptr  = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t w_ptr  = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t sc_ptr = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t y_ptr  = PyLong_AsUnsignedLongLong(args[3]);
    int N           = (int)PyLong_AsLong(args[4]);
    int M_out       = (int)PyLong_AsLong(args[5]);
    int K_in        = (int)PyLong_AsLong(args[6]);
    uint64_t s_ptr  = PyLong_AsUnsignedLongLong(args[7]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_int8_w8a16_fwd(x_ptr, w_ptr, sc_ptr, y_ptr, N, M_out, K_in, s_ptr);
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_int8_w8a16_fwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_int8_w8a16_bwd(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 8) {
        PyErr_SetString(PyExc_TypeError, "int8_w8a16_bwd expects 8 arguments");
        return NULL;
    }
    uint64_t dy_ptr = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t w_ptr  = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t sc_ptr = PyLong_AsUnsignedLongLong(args[2]);
    uint64_t dx_ptr = PyLong_AsUnsignedLongLong(args[3]);
    int N           = (int)PyLong_AsLong(args[4]);
    int M_out       = (int)PyLong_AsLong(args[5]);
    int K_in        = (int)PyLong_AsLong(args[6]);
    uint64_t s_ptr  = PyLong_AsUnsignedLongLong(args[7]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_int8_w8a16_bwd(dy_ptr, w_ptr, sc_ptr, dx_ptr, N, M_out, K_in, s_ptr);
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_int8_w8a16_bwd HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_moe_unpermute_sum_bf16(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "moe_unpermute_sum_bf16 expects 7 arguments");
        return NULL;
    }
    uint64_t src_ptr  = PyLong_AsUnsignedLongLong(args[0]);
    uint64_t iord_ptr = PyLong_AsUnsignedLongLong(args[1]);
    uint64_t out_ptr  = PyLong_AsUnsignedLongLong(args[2]);
    int n_tokens      = (int)PyLong_AsLong(args[3]);
    int k_top         = (int)PyLong_AsLong(args[4]);
    int H             = (int)PyLong_AsLong(args[5]);
    uint64_t s_ptr    = PyLong_AsUnsignedLongLong(args[6]);
    if (PyErr_Occurred()) return NULL;

    int err = launch_moe_unpermute_sum_bf16(src_ptr, iord_ptr, out_ptr, n_tokens, k_top, H, s_ptr);
    if (err != 0) {
        PyErr_Format(PyExc_RuntimeError, "launch_moe_unpermute_sum_bf16 HIP error %d", err);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyMethodDef ErgoHipMethods[] = {
    {"moe_csr_dispatch",             (PyCFunction)py_moe_csr_dispatch,             METH_FASTCALL, "1-block GPU MoE CSR dispatch + tile desc"},
    {"mxfp4_grouped_fwd",            (PyCFunction)py_mxfp4_grouped_fwd,            METH_FASTCALL, "1-launch 256-expert OCP MXFP4 WMMA fwd"},
    {"mxfp4_grouped_bwd",            (PyCFunction)py_mxfp4_grouped_bwd,            METH_FASTCALL, "1-launch 256-expert OCP MXFP4 WMMA bwd_x"},
    {"post_expert_norm_combine_fwd", (PyCFunction)py_post_expert_norm_combine_fwd, METH_FASTCALL, "Fused FP32 post_expert_norm + weighted combine fwd"},
    {"post_expert_norm_combine_bwd", (PyCFunction)py_post_expert_norm_combine_bwd, METH_FASTCALL, "Zero-atomic fused post_expert_norm + combine bwd"},
    {"moe_unpermute_sum_bf16",       (PyCFunction)py_moe_unpermute_sum_bf16,       METH_FASTCALL, "Fused zero-atomic token unpermute + FP32 sum"},
    {"int8_w8a16_fwd",               (PyCFunction)py_int8_w8a16_fwd,               METH_FASTCALL, "Dense per-channel INT8 W8A16 WMMA fwd"},
    {"int8_w8a16_bwd",               (PyCFunction)py_int8_w8a16_bwd,               METH_FASTCALL, "Dense per-channel INT8 W8A16 WMMA bwd_x"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ergohipmodule = {
    PyModuleDef_HEAD_INIT,
    "ergo_hip_mxfp4",
    "Native RDNA 3.5 (gfx1151) HIP kernels for Ergo-158B-SlimMoE-v4",
    -1,
    ErgoHipMethods
};

PyMODINIT_FUNC PyInit_ergo_hip_mxfp4(void) {
    PyObject* m = PyModule_Create(&ergohipmodule);
    if (m) {
        PyModule_AddIntConstant(m, "TILE_BN", 32);
    }
    return m;
}
