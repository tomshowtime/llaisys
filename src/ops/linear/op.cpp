#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    if (bias) {
        CHECK_SAME_DEVICE(out, bias);
    }
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (bias) {
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }

    ASSERT(out->ndim() == 2 && in->ndim() == 2 && weight->ndim() == 2, "Linear: tensors must be 2-D.");
    ASSERT(out->shape()[0] == in->shape()[0], "Linear: batch dimension mismatch.");
    ASSERT(out->shape()[1] == weight->shape()[0], "Linear: output feature mismatch.");
    ASSERT(in->shape()[1] == weight->shape()[1], "Linear: input feature mismatch.");
    if (bias) {
        ASSERT(bias->ndim() == 1 && bias->shape()[0] == weight->shape()[0], "Linear: bias shape mismatch.");
    }
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous()
               && (!bias || bias->isContiguous()),
           "Linear: only contiguous tensors are supported.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t batch = out->shape()[0];
    size_t out_features = out->shape()[1];
    size_t in_features = in->shape()[1];

    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto out_p = reinterpret_cast<float *>(out->data());
        auto in_p = reinterpret_cast<const float *>(in->data());
        auto w_p = reinterpret_cast<const float *>(weight->data());
        const float *b_p = bias ? reinterpret_cast<const float *>(bias->data()) : nullptr;

        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                float acc = b_p ? b_p[j] : 0.0f;
                const float *w_row = w_p + j * in_features;
                const float *in_row = in_p + i * in_features;
                for (size_t k = 0; k < in_features; ++k) {
                    acc += in_row[k] * w_row[k];
                }
                out_p[i * out_features + j] = acc;
            }
        }
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto out_p = reinterpret_cast<fp16_t *>(out->data());
        auto in_p = reinterpret_cast<const fp16_t *>(in->data());
        auto w_p = reinterpret_cast<const fp16_t *>(weight->data());
        const fp16_t *b_p = bias ? reinterpret_cast<const fp16_t *>(bias->data()) : nullptr;

        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                float acc = b_p ? utils::cast<float>(b_p[j]) : 0.0f;
                const fp16_t *w_row = w_p + j * in_features;
                const fp16_t *in_row = in_p + i * in_features;
                for (size_t k = 0; k < in_features; ++k) {
                    acc += utils::cast<float>(in_row[k]) * utils::cast<float>(w_row[k]);
                }
                out_p[i * out_features + j] = utils::cast<fp16_t>(acc);
            }
        }
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto out_p = reinterpret_cast<bf16_t *>(out->data());
        auto in_p = reinterpret_cast<const bf16_t *>(in->data());
        auto w_p = reinterpret_cast<const bf16_t *>(weight->data());
        const bf16_t *b_p = bias ? reinterpret_cast<const bf16_t *>(bias->data()) : nullptr;

        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                float acc = b_p ? utils::cast<float>(b_p[j]) : 0.0f;
                const bf16_t *w_row = w_p + j * in_features;
                const bf16_t *in_row = in_p + i * in_features;
                for (size_t k = 0; k < in_features; ++k) {
                    acc += utils::cast<float>(in_row[k]) * utils::cast<float>(w_row[k]);
                }
                out_p[i * out_features + j] = utils::cast<bf16_t>(acc);
            }
        }
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
