#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: contiguous tensors required.");
    ASSERT(q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3 && attn_val->ndim() == 3,
           "SelfAttention: tensors must be 3-D.");

    size_t qlen = q->shape()[0];
    size_t nh = q->shape()[1];
    size_t d = q->shape()[2];

    size_t kvlen = k->shape()[0];
    size_t nkvh = k->shape()[1];
    size_t kd = k->shape()[2];
    ASSERT(kd == d, "SelfAttention: q and k dimension mismatch.");

    size_t vd = v->shape()[2];
    ASSERT(v->shape()[0] == kvlen && v->shape()[1] == nkvh, "SelfAttention: v shape mismatch.");
    ASSERT(attn_val->shape()[0] == qlen && attn_val->shape()[1] == nh && attn_val->shape()[2] == vd,
           "SelfAttention: output shape mismatch.");

    if (attn_val->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    size_t causal_offset = kvlen - qlen;
    std::vector<float> logits(kvlen);
    std::vector<float> weights(kvlen);

    switch (attn_val->dtype()) {
    case LLAISYS_DTYPE_F32: {
        auto out_p = reinterpret_cast<float *>(attn_val->data());
        auto q_p = reinterpret_cast<const float *>(q->data());
        auto k_p = reinterpret_cast<const float *>(k->data());
        auto v_p = reinterpret_cast<const float *>(v->data());
        for (size_t qi = 0; qi < qlen; ++qi) {
            for (size_t h = 0; h < nh; ++h) {
                size_t khead = h % nkvh;
                size_t q_base = (qi * nh + h) * d;

                float max_logit = -std::numeric_limits<float>::infinity();
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    bool allowed = ki <= qi + causal_offset;
                    if (!allowed) {
                        logits[ki] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    size_t k_base = (ki * nkvh + khead) * d;
                    float dot = 0.0f;
                    for (size_t j = 0; j < d; ++j) {
                        dot += q_p[q_base + j] * k_p[k_base + j];
                    }
                    logits[ki] = dot * scale;
                    if (logits[ki] > max_logit) {
                        max_logit = logits[ki];
                    }
                }

                float denom = 0.0f;
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    if (logits[ki] == -std::numeric_limits<float>::infinity()) {
                        weights[ki] = 0.0f;
                        continue;
                    }
                    float w = std::exp(logits[ki] - max_logit);
                    weights[ki] = w;
                    denom += w;
                }
                if (denom == 0.0f) {
                    denom = 1.0f;
                }

                size_t out_base = (qi * nh + h) * vd;
                for (size_t j = 0; j < vd; ++j) {
                    float acc = 0.0f;
                    for (size_t ki = 0; ki < kvlen; ++ki) {
                        if (weights[ki] == 0.0f) continue;
                        size_t v_base = (ki * nkvh + khead) * vd;
                        acc += weights[ki] * v_p[v_base + j];
                    }
                    out_p[out_base + j] = acc / denom;
                }
            }
        }
        return;
    }
    case LLAISYS_DTYPE_F16: {
        auto out_p = reinterpret_cast<fp16_t *>(attn_val->data());
        auto q_p = reinterpret_cast<const fp16_t *>(q->data());
        auto k_p = reinterpret_cast<const fp16_t *>(k->data());
        auto v_p = reinterpret_cast<const fp16_t *>(v->data());
        for (size_t qi = 0; qi < qlen; ++qi) {
            for (size_t h = 0; h < nh; ++h) {
                size_t khead = h % nkvh;
                size_t q_base = (qi * nh + h) * d;

                float max_logit = -std::numeric_limits<float>::infinity();
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    bool allowed = ki <= qi + causal_offset;
                    if (!allowed) {
                        logits[ki] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    size_t k_base = (ki * nkvh + khead) * d;
                    float dot = 0.0f;
                    for (size_t j = 0; j < d; ++j) {
                        dot += utils::cast<float>(q_p[q_base + j]) * utils::cast<float>(k_p[k_base + j]);
                    }
                    logits[ki] = dot * scale;
                    if (logits[ki] > max_logit) {
                        max_logit = logits[ki];
                    }
                }

                float denom = 0.0f;
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    if (logits[ki] == -std::numeric_limits<float>::infinity()) {
                        weights[ki] = 0.0f;
                        continue;
                    }
                    float w = std::exp(logits[ki] - max_logit);
                    weights[ki] = w;
                    denom += w;
                }
                if (denom == 0.0f) {
                    denom = 1.0f;
                }

                size_t out_base = (qi * nh + h) * vd;
                for (size_t j = 0; j < vd; ++j) {
                    float acc = 0.0f;
                    for (size_t ki = 0; ki < kvlen; ++ki) {
                        if (weights[ki] == 0.0f) continue;
                        size_t v_base = (ki * nkvh + khead) * vd;
                        acc += weights[ki] * utils::cast<float>(v_p[v_base + j]);
                    }
                    out_p[out_base + j] = utils::cast<fp16_t>(acc / denom);
                }
            }
        }
        return;
    }
    case LLAISYS_DTYPE_BF16: {
        auto out_p = reinterpret_cast<bf16_t *>(attn_val->data());
        auto q_p = reinterpret_cast<const bf16_t *>(q->data());
        auto k_p = reinterpret_cast<const bf16_t *>(k->data());
        auto v_p = reinterpret_cast<const bf16_t *>(v->data());
        for (size_t qi = 0; qi < qlen; ++qi) {
            for (size_t h = 0; h < nh; ++h) {
                size_t khead = h % nkvh;
                size_t q_base = (qi * nh + h) * d;

                float max_logit = -std::numeric_limits<float>::infinity();
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    bool allowed = ki <= qi + causal_offset;
                    if (!allowed) {
                        logits[ki] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    size_t k_base = (ki * nkvh + khead) * d;
                    float dot = 0.0f;
                    for (size_t j = 0; j < d; ++j) {
                        dot += utils::cast<float>(q_p[q_base + j]) * utils::cast<float>(k_p[k_base + j]);
                    }
                    logits[ki] = dot * scale;
                    if (logits[ki] > max_logit) {
                        max_logit = logits[ki];
                    }
                }

                float denom = 0.0f;
                for (size_t ki = 0; ki < kvlen; ++ki) {
                    if (logits[ki] == -std::numeric_limits<float>::infinity()) {
                        weights[ki] = 0.0f;
                        continue;
                    }
                    float w = std::exp(logits[ki] - max_logit);
                    weights[ki] = w;
                    denom += w;
                }
                if (denom == 0.0f) {
                    denom = 1.0f;
                }

                size_t out_base = (qi * nh + h) * vd;
                for (size_t j = 0; j < vd; ++j) {
                    float acc = 0.0f;
                    for (size_t ki = 0; ki < kvlen; ++ki) {
                        if (weights[ki] == 0.0f) continue;
                        size_t v_base = (ki * nkvh + khead) * vd;
                        acc += weights[ki] * utils::cast<float>(v_p[v_base + j]);
                    }
                    out_p[out_base + j] = utils::cast<bf16_t>(acc / denom);
                }
            }
        }
        return;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(attn_val->dtype());
    }
}
} // namespace llaisys::ops
