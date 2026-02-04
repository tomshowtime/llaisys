#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->ndim() == 2 && in->ndim() == 2, "RMSNorm: input/output must be 2-D.");
    ASSERT(weight->ndim() == 1 && weight->shape()[0] == in->shape()[1], "RMSNorm: weight shape mismatch.");
    ASSERT(out->shape() == in->shape(), "RMSNorm: output shape mismatch.");
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(), "RMSNorm: only contiguous tensors are supported.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t rows = in->shape()[0];
    size_t cols = in->shape()[1];

    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto out_p = reinterpret_cast<float *>(out->data());
        auto in_p = reinterpret_cast<const float *>(in->data());
        auto w_p = reinterpret_cast<const float *>(weight->data());
        for (size_t i = 0; i < rows; ++i) {
            const float *in_row = in_p + i * cols;
            float sum = 0.0f;
            for (size_t j = 0; j < cols; ++j) {
                sum += in_row[j] * in_row[j];
            }
            float denom = 1.0f / std::sqrt(sum / static_cast<float>(cols) + eps);
            float *out_row = out_p + i * cols;
            for (size_t j = 0; j < cols; ++j) {
                out_row[j] = in_row[j] * denom * w_p[j];
            }
        }
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto out_p = reinterpret_cast<fp16_t *>(out->data());
        auto in_p = reinterpret_cast<const fp16_t *>(in->data());
        auto w_p = reinterpret_cast<const fp16_t *>(weight->data());
        for (size_t i = 0; i < rows; ++i) {
            const fp16_t *in_row = in_p + i * cols;
            float sum = 0.0f;
            for (size_t j = 0; j < cols; ++j) {
                float v = utils::cast<float>(in_row[j]);
                sum += v * v;
            }
            float denom = 1.0f / std::sqrt(sum / static_cast<float>(cols) + eps);
            fp16_t *out_row = out_p + i * cols;
            for (size_t j = 0; j < cols; ++j) {
                float v = utils::cast<float>(in_row[j]);
                float w = utils::cast<float>(w_p[j]);
                out_row[j] = utils::cast<fp16_t>(v * denom * w);
            }
        }
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto out_p = reinterpret_cast<bf16_t *>(out->data());
        auto in_p = reinterpret_cast<const bf16_t *>(in->data());
        auto w_p = reinterpret_cast<const bf16_t *>(weight->data());
        for (size_t i = 0; i < rows; ++i) {
            const bf16_t *in_row = in_p + i * cols;
            float sum = 0.0f;
            for (size_t j = 0; j < cols; ++j) {
                float v = utils::cast<float>(in_row[j]);
                sum += v * v;
            }
            float denom = 1.0f / std::sqrt(sum / static_cast<float>(cols) + eps);
            bf16_t *out_row = out_p + i * cols;
            for (size_t j = 0; j < cols; ++j) {
                float v = utils::cast<float>(in_row[j]);
                float w = utils::cast<float>(w_p[j]);
                out_row[j] = utils::cast<bf16_t>(v * denom * w);
            }
        }
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
