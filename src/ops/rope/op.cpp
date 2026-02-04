#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "ROPE: pos_ids must be int64.");
    ASSERT(out->ndim() == 3 && in->ndim() == 3, "ROPE: input/output must be 3-D.");
    ASSERT(out->shape() == in->shape(), "ROPE: output shape must match input.");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "ROPE: tensors must be contiguous.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t seq_len = in->shape()[0];
    size_t n_head = in->shape()[1];
    size_t dim = in->shape()[2];
    ASSERT(dim % 2 == 0, "ROPE: head dimension must be even.");
    size_t half = dim / 2;

    const int64_t *pos_ptr = reinterpret_cast<const int64_t *>(pos_ids->data());

    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto out_p = reinterpret_cast<float *>(out->data());
        auto in_p = reinterpret_cast<const float *>(in->data());
        for (size_t i = 0; i < seq_len; ++i) {
            float position = static_cast<float>(pos_ptr[i]);
            for (size_t h = 0; h < n_head; ++h) {
                size_t base = (i * n_head + h) * dim;
                const float *x_a = in_p + base;
                const float *x_b = in_p + base + half;
                float *y_a = out_p + base;
                float *y_b = out_p + base + half;
                for (size_t j = 0; j < half; ++j) {
                    float exponent = static_cast<float>(2.0 * j) / static_cast<float>(dim);
                    float angle = position / std::pow(theta, exponent);
                    float sinv = std::sin(angle);
                    float cosv = std::cos(angle);
                    float a = x_a[j];
                    float b = x_b[j];
                    y_a[j] = a * cosv - b * sinv;
                    y_b[j] = b * cosv + a * sinv;
                }
            }
        }
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto out_p = reinterpret_cast<fp16_t *>(out->data());
        auto in_p = reinterpret_cast<const fp16_t *>(in->data());
        for (size_t i = 0; i < seq_len; ++i) {
            float position = static_cast<float>(pos_ptr[i]);
            for (size_t h = 0; h < n_head; ++h) {
                size_t base = (i * n_head + h) * dim;
                const fp16_t *x_a = in_p + base;
                const fp16_t *x_b = in_p + base + half;
                fp16_t *y_a = out_p + base;
                fp16_t *y_b = out_p + base + half;
                for (size_t j = 0; j < half; ++j) {
                    float exponent = static_cast<float>(2.0 * j) / static_cast<float>(dim);
                    float angle = position / std::pow(theta, exponent);
                    float sinv = std::sin(angle);
                    float cosv = std::cos(angle);
                    float a = utils::cast<float>(x_a[j]);
                    float b = utils::cast<float>(x_b[j]);
                    y_a[j] = utils::cast<fp16_t>(a * cosv - b * sinv);
                    y_b[j] = utils::cast<fp16_t>(b * cosv + a * sinv);
                }
            }
        }
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto out_p = reinterpret_cast<bf16_t *>(out->data());
        auto in_p = reinterpret_cast<const bf16_t *>(in->data());
        for (size_t i = 0; i < seq_len; ++i) {
            float position = static_cast<float>(pos_ptr[i]);
            for (size_t h = 0; h < n_head; ++h) {
                size_t base = (i * n_head + h) * dim;
                const bf16_t *x_a = in_p + base;
                const bf16_t *x_b = in_p + base + half;
                bf16_t *y_a = out_p + base;
                bf16_t *y_b = out_p + base + half;
                for (size_t j = 0; j < half; ++j) {
                    float exponent = static_cast<float>(2.0 * j) / static_cast<float>(dim);
                    float angle = position / std::pow(theta, exponent);
                    float sinv = std::sin(angle);
                    float cosv = std::cos(angle);
                    float a = utils::cast<float>(x_a[j]);
                    float b = utils::cast<float>(x_b[j]);
                    y_a[j] = utils::cast<bf16_t>(a * cosv - b * sinv);
                    y_b[j] = utils::cast<bf16_t>(b * cosv + a * sinv);
                }
            }
        }
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
