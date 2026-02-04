#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    ASSERT(out->shape() == gate->shape() && out->shape() == up->shape(), "SwiGLU: shape mismatch.");
    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(), "SwiGLU: contiguous tensors required.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t total = out->numel();
    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto out_p = reinterpret_cast<float *>(out->data());
        auto gate_p = reinterpret_cast<const float *>(gate->data());
        auto up_p = reinterpret_cast<const float *>(up->data());
        for (size_t i = 0; i < total; ++i) {
            float g = gate_p[i];
            float sig = g / (1.0f + std::exp(-g));
            out_p[i] = up_p[i] * sig;
        }
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto out_p = reinterpret_cast<fp16_t *>(out->data());
        auto gate_p = reinterpret_cast<const fp16_t *>(gate->data());
        auto up_p = reinterpret_cast<const fp16_t *>(up->data());
        for (size_t i = 0; i < total; ++i) {
            float g = utils::cast<float>(gate_p[i]);
            float sig = g / (1.0f + std::exp(-g));
            float u = utils::cast<float>(up_p[i]);
            out_p[i] = utils::cast<fp16_t>(u * sig);
        }
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto out_p = reinterpret_cast<bf16_t *>(out->data());
        auto gate_p = reinterpret_cast<const bf16_t *>(gate->data());
        auto up_p = reinterpret_cast<const bf16_t *>(up->data());
        for (size_t i = 0; i < total; ++i) {
            float g = utils::cast<float>(gate_p[i]);
            float sig = g / (1.0f + std::exp(-g));
            float u = utils::cast<float>(up_p[i]);
            out_p[i] = utils::cast<bf16_t>(u * sig);
        }
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
