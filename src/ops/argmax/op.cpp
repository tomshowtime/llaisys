#include "op.hpp"

#include "../../utils.hpp"

#include <limits>

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64, "Argmax: max_idx must be int64.");
    ASSERT(vals->ndim() == 1, "Argmax: vals must be a 1-D tensor.");
    ASSERT(max_idx->numel() == 1 && max_val->numel() == 1, "Argmax: output tensors must have one element.");
    ASSERT(vals->isContiguous(), "Argmax: input tensor must be contiguous.");

    if (vals->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t numel = vals->numel();
    auto idx_ptr = reinterpret_cast<int64_t *>(max_idx->data());

    switch (vals->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto data = reinterpret_cast<const float *>(vals->data());
        float max_v = -std::numeric_limits<float>::infinity();
        size_t max_i = 0;
        for (size_t i = 0; i < numel; ++i) {
            if (data[i] > max_v) {
                max_v = data[i];
                max_i = i;
            }
        }
        reinterpret_cast<float *>(max_val->data())[0] = max_v;
        idx_ptr[0] = static_cast<int64_t>(max_i);
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto data = reinterpret_cast<const fp16_t *>(vals->data());
        float max_v = -std::numeric_limits<float>::infinity();
        size_t max_i = 0;
        for (size_t i = 0; i < numel; ++i) {
            float v = utils::cast<float>(data[i]);
            if (v > max_v) {
                max_v = v;
                max_i = i;
            }
        }
        reinterpret_cast<fp16_t *>(max_val->data())[0] = utils::cast<fp16_t>(max_v);
        idx_ptr[0] = static_cast<int64_t>(max_i);
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto data = reinterpret_cast<const bf16_t *>(vals->data());
        float max_v = -std::numeric_limits<float>::infinity();
        size_t max_i = 0;
        for (size_t i = 0; i < numel; ++i) {
            float v = utils::cast<float>(data[i]);
            if (v > max_v) {
                max_v = v;
                max_i = i;
            }
        }
        reinterpret_cast<bf16_t *>(max_val->data())[0] = utils::cast<bf16_t>(max_v);
        idx_ptr[0] = static_cast<int64_t>(max_i);
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals->dtype());
    }
}
} // namespace llaisys::ops
