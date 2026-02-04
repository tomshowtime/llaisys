#include "op.hpp"

#include "../../utils.hpp"

#include <cstring>

namespace llaisys::ops {
void rearrange(tensor_t out, tensor_t in) {
    CHECK_SAME_DEVICE(out, in);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_SAME_SHAPE(out->shape(), in->shape());

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t ndim_ = in->ndim();
    auto shape = in->shape();
    auto in_strides = in->strides();
    auto out_strides = out->strides();
    size_t elem_size = in->elementSize();
    size_t total = in->numel();

    const std::byte *src = in->data();
    std::byte *dst = out->data();

    if (in->isContiguous() && out->isContiguous()) {
        std::memcpy(dst, src, total * elem_size);
        return;
    }

    for (size_t idx = 0; idx < total; ++idx) {
        size_t tmp = idx;
        ptrdiff_t in_off = 0;
        ptrdiff_t out_off = 0;
        for (ptrdiff_t d = static_cast<ptrdiff_t>(ndim_) - 1; d >= 0; --d) {
            size_t coord = tmp % shape[d];
            tmp /= shape[d];
            in_off += coord * in_strides[d];
            out_off += coord * out_strides[d];
        }
        std::memcpy(dst + out_off * elem_size, src + in_off * elem_size, elem_size);
    }
}
} // namespace llaisys::ops
