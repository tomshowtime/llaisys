#include "op.hpp"

#include "../../utils.hpp"

#include <cstring>

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index tensor must be int64.");
    ASSERT(index->ndim() == 1, "Embedding: index must be 1-D.");
    ASSERT(weight->ndim() == 2, "Embedding: weight must be 2-D.");
    ASSERT(out->ndim() == 2, "Embedding: output must be 2-D.");
    ASSERT(out->shape()[0] == index->shape()[0] && out->shape()[1] == weight->shape()[1],
           "Embedding: output shape mismatch.");
    ASSERT(weight->isContiguous() && out->isContiguous() && index->isContiguous(),
           "Embedding: only contiguous tensors are supported.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    const int64_t *idx_ptr = reinterpret_cast<const int64_t *>(index->data());
    size_t embd = weight->shape()[1];
    size_t row_bytes = embd * weight->elementSize();
    const std::byte *weight_ptr = weight->data();
    std::byte *out_ptr = out->data();

    size_t rows = index->shape()[0];
    size_t weight_rows = weight->shape()[0];
    for (size_t i = 0; i < rows; ++i) {
        int64_t row = idx_ptr[i];
        CHECK_ARGUMENT(row >= 0 && static_cast<size_t>(row) < weight_rows, "Embedding: index out of range.");
        const std::byte *src = weight_ptr + static_cast<size_t>(row) * row_bytes;
        std::memcpy(out_ptr + i * row_bytes, src, row_bytes);
    }
}
} // namespace llaisys::ops
