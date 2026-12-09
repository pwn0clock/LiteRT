// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/ir/rotated_linear_parser.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/delegate/composite/rotated_linear_parser.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {
namespace {

using ::litert::ml_drift::BuildRotatedLinearQuantizedFcOpSpec;
using ::litert::ml_drift::ExtractRotatedLinearHostBias;
using ::litert::ml_drift::ExtractRotatedLinearHostWeight;
using ::litert::ml_drift::IsRotatedLinearQuantizedWeightType;
using ::litert::ml_drift::ResolvedRotatedLinearPlan;
using ::litert::ml_drift::ResolveRotatedLinearPlan;
using ::litert::ml_drift::RotatedLinearActQuant;
using ::litert::ml_drift::RotatedLinearQuantizedFcOpSpec;
using ::litert::ml_drift::RotatedLinearWeightSpec;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::Linear;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;
using ::ml_drift::ir::IrTensorId;

IrTensorId MaybeAddInt8QuantizeAndDequantize(IrModel& ir_model,
                                             IrTensorId src_id,
                                             std::optional<float> scale) {
  if (!scale.has_value()) {
    return src_id;
  }
  const IrTensor* src_tensor = ir_model.tensor(src_id);
  const IrTensor* dst_tensor = ir_model.add_tensor(
      src_tensor->desc.GetDataType(), src_tensor->desc.GetBHWCShape());
  IrOp* qdq = ir_model.add_op();
  qdq->name = ToString(OperationType::kQuantizeAndDequantize);
  QuantizeAndDequantizeAttributes attr;
  attr.min = -128.0f * (*scale);
  attr.max = 127.0f * (*scale);
  attr.scale = *scale;
  qdq->attr = attr;
  ir_model.AddConsumer(src_id, qdq->id);
  ir_model.SetProducer(dst_tensor->id, qdq->id);
  return dst_tensor->id;
}

IrTensorId AddReshape(IrModel& ir_model, IrTensorId src_id,
                      const BHWC& new_shape) {
  const IrTensor* src_tensor = ir_model.tensor(src_id);
  if (src_tensor->desc.GetBHWCShape() == new_shape) {
    return src_id;
  }
  const IrTensorId dst_id =
      ir_model.add_tensor(src_tensor->desc.GetDataType(), new_shape)->id;
  IrOp* op = ir_model.add_op();
  op->name = ToString(OperationType::kReshape);
  op->attr = ReshapeAttributes{.new_shape = new_shape};
  ir_model.AddConsumer(src_id, op->id);
  ir_model.SetProducer(dst_id, op->id);
  return dst_id;
}

IrTensorId AddSwapWCTranspose(IrModel& ir_model, IrTensorId src_id) {
  const IrTensor* src_tensor = ir_model.tensor(src_id);
  const BHWC s = src_tensor->desc.GetBHWCShape();
  const BHWC dst_shape(s.b, s.h, s.c, s.w);
  const IrTensorId dst_id =
      ir_model.add_tensor(src_tensor->desc.GetDataType(), dst_shape)->id;
  IrOp* op = ir_model.add_op();
  op->name = ToString(OperationType::kTranspose);
  op->attr = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  ir_model.AddConsumer(src_id, op->id);
  ir_model.SetProducer(dst_id, op->id);
  return dst_id;
}

// Adds a Kronecker input rotation (`Y = rot_outer @ (X @ rot_inner^T)`, or
// 1-stage `Y = X @ rot_inner^T` when `outer_weights` is empty) as a single op
// that preserves the shape of `src_id`.
IrTensorId AddKroneckerRotationOp(IrModel& ir_model, IrTensorId src_id,
                                  int inner_size, int outer_size,
                                  std::vector<float> inner_weights,
                                  std::vector<float> outer_weights) {
  const IrTensor* src_tensor = ir_model.tensor(src_id);
  const IrTensorId dst_id = ir_model
                                .add_tensor(src_tensor->desc.GetDataType(),
                                            src_tensor->desc.GetBHWCShape())
                                ->id;
  IrOp* op = ir_model.add_op();
  op->name = std::string(::litert::ml_drift::kKroneckerRotationType);
  ::litert::ml_drift::KroneckerRotationAttributes attr;
  attr.inner_size = inner_size;
  attr.outer_size = outer_size;
  attr.inner_weights = std::move(inner_weights);
  attr.outer_weights = std::move(outer_weights);
  op->attr = std::move(attr);
  ir_model.AddConsumer(src_id, op->id);
  ir_model.SetProducer(dst_id, op->id);
  return dst_id;
}

void AddHostFloatFcOp(IrModel& ir_model, IrTensorId src_id, IrTensorId dst_id,
                      const RotatedLinearWeightSpec& spec,
                      std::vector<float> host_fallback,
                      std::vector<float> bias = {}) {
  IrOp* op = ir_model.add_op();
  op->name = ToString(OperationType::kFullyConnected);
  ::ml_drift::FullyConnectedAttributes attr;
  attr.weights.shape = spec.shape;
  attr.weights.data = std::move(host_fallback);
  attr.weights.data.resize(
      attr.weights.shape.DimensionsProduct() + XNN_EXTRA_BYTES / sizeof(float),
      0.0f);
  if (!bias.empty()) {
    attr.bias.shape = Linear(static_cast<int>(bias.size()));
    attr.bias.data = std::move(bias);
  }
  op->attr = std::move(attr);
  ir_model.AddConsumer(src_id, op->id);
  ir_model.SetProducer(dst_id, op->id);
}

void AddSharedQuantizedFcOp(IrModel& ir_model, IrTensorId src_id,
                            IrTensorId dst_id, IrTensorId raw_w_id,
                            const RotatedLinearWeightSpec& spec,
                            std::vector<float> bias = {}) {
  IrTensorId w_id = raw_w_id;
  IrTensor* w_tensor = ir_model.GetMutableTensor(w_id);
  const BHWC ohwi_as_bhwc(spec.shape.o, spec.shape.h, spec.shape.w,
                          spec.shape.i);
  if (!w_tensor->consumers.empty()) {
    ::ml_drift::ir::BufferSource buffer_source = w_tensor->buffer_source;
    const DataType w_dtype = w_tensor->desc.GetDataType();
    w_tensor = ir_model.add_tensor(w_dtype, ohwi_as_bhwc);
    w_tensor->buffer_source = buffer_source;
    w_id = w_tensor->id;
  } else {
    w_tensor->desc.SetBHWCShape(ohwi_as_bhwc);
  }
  w_tensor->buffer_source.dequant_forced = false;
  w_tensor->buffer_source.force_linear_layout = false;

  IrOp* op = ir_model.add_op();
  ir_model.AddConsumer(src_id, op->id);
  ir_model.AddConsumer(w_id, op->id);
  RotatedLinearQuantizedFcOpSpec fc_spec =
      BuildRotatedLinearQuantizedFcOpSpec(spec, std::move(bias));
  op->name = std::move(fc_spec.op_type);
  op->attr = std::move(fc_spec.attributes);
  ir_model.SetProducer(dst_id, op->id);
}

absl::Status IsRotatedLinearSupported(const TfLiteContext* context,
                                      const TfLiteNode* node,
                                      const TfLiteRegistration*) {
  if (context == nullptr || node == nullptr) {
    return absl::InvalidArgumentError(
        "Null context or node in odml.rotated_linear.");
  }
  return ResolveRotatedLinearPlan(context->tensors, context->tensors_size,
                                  *node)
      .status();
}

void ConvertRotatedLinear(
    const TfLiteContext& context, const TfLiteNode& node,
    const TfLiteRegistration&,
    const absl::flat_hash_map<int, IrTensorId>& tensor_map,
    const IrModelBuilderOptions&, IrModel& ir_model) {
  const absl::StatusOr<ResolvedRotatedLinearPlan> plan =
      ResolveRotatedLinearPlan(context.tensors, context.tensors_size, node);
  ABSL_CHECK_OK(plan.status());

  IrTensorId cur_id = tensor_map.at(node.inputs->data[0]);
  const IrTensorId out_id = tensor_map.at(node.outputs->data[0]);
  const DataType dtype = ir_model.tensor(cur_id)->desc.GetDataType();
  const BHWC orig_shape = ir_model.tensor(cur_id)->desc.GetBHWCShape();

  // Optional Kronecker input rotation: Y = rot_m @ (X @ rot_d^T).
  if (plan->rot_d_weight.has_value() &&
      ::litert::ml_drift::ShouldUseKroneckerRotationKernels(
          orig_shape, plan->rot_d, plan->rot_m,
          plan->rot_m_weight.has_value())) {
    std::vector<float> outer_weights;
    if (plan->rot_m_weight.has_value()) {
      outer_weights = ExtractRotatedLinearHostWeight(
          context.tensors, context.tensors_size, *plan->rot_m_weight);
    }
    cur_id = AddKroneckerRotationOp(
        ir_model, cur_id, plan->rot_d, plan->rot_m,
        ExtractRotatedLinearHostWeight(context.tensors, context.tensors_size,
                                       *plan->rot_d_weight),
        std::move(outer_weights));
  } else if (plan->rot_d_weight.has_value()) {
    const int tokens = orig_shape.b * orig_shape.h * orig_shape.w;
    if (plan->rot_m > 1) {
      cur_id = AddReshape(ir_model, cur_id,
                          BHWC(1, tokens, plan->rot_m, plan->rot_d));
    }
    const BHWC d_shape = ir_model.tensor(cur_id)->desc.GetBHWCShape();
    const IrTensorId d_out_id = ir_model.add_tensor(dtype, d_shape)->id;
    AddHostFloatFcOp(
        ir_model, cur_id, d_out_id, *plan->rot_d_weight,
        ExtractRotatedLinearHostWeight(context.tensors, context.tensors_size,
                                       *plan->rot_d_weight));
    cur_id = d_out_id;

    if (plan->rot_m_weight.has_value()) {
      cur_id = AddSwapWCTranspose(ir_model, cur_id);
      const BHWC m_shape = ir_model.tensor(cur_id)->desc.GetBHWCShape();
      const IrTensorId m_out_id = ir_model.add_tensor(dtype, m_shape)->id;
      AddHostFloatFcOp(
          ir_model, cur_id, m_out_id, *plan->rot_m_weight,
          ExtractRotatedLinearHostWeight(context.tensors, context.tensors_size,
                                         *plan->rot_m_weight));
      cur_id = AddSwapWCTranspose(ir_model, m_out_id);
    }

    if (plan->rot_m > 1) {
      cur_id = AddReshape(ir_model, cur_id, orig_shape);
    }
  }

  if (plan->attrs.act_quant == RotatedLinearActQuant::kStaticInt8) {
    cur_id = MaybeAddInt8QuantizeAndDequantize(ir_model, cur_id,
                                               plan->attrs.in_scale);
  }

  std::vector<float> bias_data;
  if (plan->bias_tensor_id.has_value()) {
    bias_data =
        ExtractRotatedLinearHostBias(context.tensors, context.tensors_size,
                                     *plan->bias_tensor_id, plan->out_features);
  }

  const IrTensorId fc_dst_id =
      plan->attrs.out_scale.has_value()
          ? ir_model.add_tensor(dtype, plan->output_shape)->id
          : out_id;
  const IrTensorId raw_w_id = tensor_map.at(plan->weight.tensor_id);
  const bool is_shared =
      IsRotatedLinearQuantizedWeightType(plan->weight.type) &&
      ir_model.tensor(raw_w_id)->buffer_source.is_shared;
  if (is_shared) {
    AddSharedQuantizedFcOp(ir_model, cur_id, fc_dst_id, raw_w_id, plan->weight,
                           std::move(bias_data));
  } else {
    AddHostFloatFcOp(ir_model, cur_id, fc_dst_id, plan->weight,
                     ExtractRotatedLinearHostWeight(
                         context.tensors, context.tensors_size, plan->weight),
                     std::move(bias_data));
  }

  if (plan->attrs.out_scale.has_value()) {
    IrOp* qdq = ir_model.add_op();
    qdq->name = ToString(OperationType::kQuantizeAndDequantize);
    QuantizeAndDequantizeAttributes attr;
    attr.min = -128.0f * (*plan->attrs.out_scale);
    attr.max = 127.0f * (*plan->attrs.out_scale);
    attr.scale = *plan->attrs.out_scale;
    qdq->attr = attr;
    ir_model.AddConsumer(fc_dst_id, qdq->id);
    ir_model.SetProducer(out_id, qdq->id);
  }
}

}  // namespace

CustomIrOpParser GetRotatedLinearParser() {
  return CustomIrOpParser{
      .is_supported = IsRotatedLinearSupported,
      .convert = ConvertRotatedLinear,
  };
}

}  // namespace litert::ml_drift::ir
