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

#include "ml_drift_delegate/delegate/composite/rotated_linear_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fp16.h"  // from @FP16
#include "xnnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/model_builder_helper.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"
#include "tflite/kernels/kernel_util.h"
#include "tflite/util.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;

bool IsFloatTensorType(TfLiteType type) {
  return type == kTfLiteFloat16 || type == kTfLiteFloat32;
}

bool IsValidTensorId(int tensor_id, size_t tensors_size) {
  return tensor_id >= 0 && static_cast<size_t>(tensor_id) < tensors_size;
}

void IgnoreTfLiteError(TfLiteContext*, const char*, ...) {}

absl::StatusOr<std::optional<float>> ParseOptionalPositiveFloat(
    const flexbuffers::Map& map, const char* key) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) return std::nullopt;
  if (!ref.IsNumeric()) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be numeric."));
  }
  const float val = ref.AsFloat();
  if (!std::isfinite(val) || val <= 0.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be finite and > 0."));
  }
  return val;
}

absl::StatusOr<std::optional<int>> ParseOptionalSlotIdx(
    const flexbuffers::Map& map, const char* key, int num_inputs) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) return std::nullopt;
  if (!ref.IsInt()) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be an integer."));
  }
  const int64_t idx = ref.AsInt64();
  if (idx < 2 || idx >= num_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, "=", idx,
                     " is out of range [2, ", num_inputs, ")."));
  }
  return static_cast<int>(idx);
}

absl::StatusOr<RotatedLinearAttributes> ParseFlexBufferAttributes(
    const TfLiteNode& tflite_node, int num_inputs) {
  RotatedLinearAttributes attrs;
  const uint8_t* buffer = nullptr;
  size_t length = 0;
  if (tflite_node.custom_initial_data != nullptr &&
      tflite_node.custom_initial_data_size != 0) {
    if (tflite_node.custom_initial_data_size < 0) {
      return absl::InvalidArgumentError(
          "Negative custom_initial_data_size in odml.rotated_linear.");
    }
    buffer = static_cast<const uint8_t*>(tflite_node.custom_initial_data);
    length = static_cast<size_t>(tflite_node.custom_initial_data_size);
  } else if (tflite_node.builtin_data != nullptr) {
    const auto* params = static_cast<const TfLiteStablehloCompositeParams*>(
        tflite_node.builtin_data);
    if (params->attributes != nullptr && params->attributes_size > 0) {
      buffer = static_cast<const uint8_t*>(params->attributes);
      length = params->attributes_size;
    }
  }
  if (buffer == nullptr || length == 0) {
    return attrs;
  }

  constexpr size_t kMaxAttrBufferBytes = 1 << 20;
  if (length > kMaxAttrBufferBytes ||
      !flexbuffers::VerifyBuffer(buffer, length)) {
    return absl::InvalidArgumentError(
        "Malformed FlexBuffers attribute buffer in odml.rotated_linear.");
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(buffer, length);
  if (!root.IsMap()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear attributes must be a FlexBuffers map.");
  }
  const flexbuffers::Map map = root.AsMap();

  const flexbuffers::Reference act_quant_ref = map["act_quant"];
  if (!act_quant_ref.IsNull()) {
    if (!act_quant_ref.IsString()) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear act_quant must be a string.");
    }
    const absl::string_view mode = act_quant_ref.AsString().c_str();
    if (mode == "none") {
      attrs.act_quant = RotatedLinearActQuant::kNone;
    } else if (mode == "dynamic_int8") {
      attrs.act_quant = RotatedLinearActQuant::kDynamicInt8;
    } else if (mode == "static_int8") {
      attrs.act_quant = RotatedLinearActQuant::kStaticInt8;
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported odml.rotated_linear act_quant: ", mode));
    }
  }

  ABSL_ASSIGN_OR_RETURN(attrs.in_scale,
                        ParseOptionalPositiveFloat(map, "in_scale"));
  ABSL_ASSIGN_OR_RETURN(attrs.out_scale,
                        ParseOptionalPositiveFloat(map, "out_scale"));
  ABSL_ASSIGN_OR_RETURN(attrs.bias_idx,
                        ParseOptionalSlotIdx(map, "bias_idx", num_inputs));
  ABSL_ASSIGN_OR_RETURN(attrs.rot_d_idx,
                        ParseOptionalSlotIdx(map, "rot_d_idx", num_inputs));
  ABSL_ASSIGN_OR_RETURN(attrs.rot_m_idx,
                        ParseOptionalSlotIdx(map, "rot_m_idx", num_inputs));

  if (attrs.act_quant == RotatedLinearActQuant::kStaticInt8 &&
      !attrs.in_scale.has_value()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear static_int8 requires positive in_scale.");
  }
  if (attrs.rot_m_idx.has_value() && !attrs.rot_d_idx.has_value()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear rot_m_idx requires rot_d_idx.");
  }
  absl::flat_hash_set<int> used_slots;
  for (const std::optional<int> slot :
       {attrs.bias_idx, attrs.rot_d_idx, attrs.rot_m_idx}) {
    if (slot.has_value() && !used_slots.insert(*slot).second) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear optional operand indices must be distinct.");
    }
  }
  return attrs;
}

absl::StatusOr<size_t> ComputeRequiredWeightBytes(TfLiteType type,
                                                  const OHWI& shape) {
  if (!IsFloatTensorType(type) && !IsRotatedLinearQuantizedWeightType(type)) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported odml.rotated_linear weight type: ",
                     TfLiteTypeGetName(type)));
  }
  const int dims[4] = {shape.o, shape.h, shape.w, shape.i};
  int num_elements = 0;
  if (tflite::CheckedNumElements(dims, num_elements) != kTfLiteOk) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight element count overflows int32.");
  }
  TfLiteContext stub_context{};
  stub_context.ReportError = IgnoreTfLiteError;
  size_t required_bytes = 0;
  if (tflite::BytesRequired(type, dims, /*dims_size=*/4, &required_bytes,
                            &stub_context) != kTfLiteOk) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight byte size overflows.");
  }
  return required_bytes;
}

absl::Status ValidateWeightBuffer(const TfLiteTensor& tensor,
                                  const OHWI& expected_ohwi,
                                  bool allow_null_host_data) {
  ABSL_ASSIGN_OR_RETURN(const size_t required_bytes,
                        ComputeRequiredWeightBytes(tensor.type, expected_ohwi));
  if (tensor.data.raw_const == nullptr) {
    if (!allow_null_host_data) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear weight tensor has null host data.");
    }
    if (tensor.bytes != 0 && tensor.bytes < required_bytes) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear weight tensor buffer is too small.");
    }
    return absl::OkStatus();
  }
  if (tensor.bytes < required_bytes) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight tensor buffer is too small.");
  }
  return absl::OkStatus();
}

absl::StatusOr<RotatedLinearWeightSpec> ValidateAndBuildWeightSpec(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteNode& tflite_node, int node_input_index,
    bool allow_null_host_data) {
  const int tensor_id = tflite_node.inputs->data[node_input_index];
  if (!IsValidTensorId(tensor_id, tensors_size)) {
    return absl::InvalidArgumentError("Invalid weight tensor index.");
  }
  const TfLiteTensor& tensor = tensors[tensor_id];
  if (!tflite::IsConstantTensor(&tensor)) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires constant weight tensors.");
  }
  if (tensor.dims == nullptr || tensor.dims->size != 2 ||
      tensor.dims->data[0] <= 0 || tensor.dims->data[1] <= 0) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight tensors must be 2-D with positive dims.");
  }
  const OHWI expected_ohwi(tensor.dims->data[0], 1, 1, tensor.dims->data[1]);

  RotatedLinearWeightSpec spec;
  spec.node_input_index = node_input_index;
  spec.tensor_id = tensor_id;
  spec.type = tensor.type;
  spec.quant_type = tensor.quantization.type;
  spec.shape = expected_ohwi;

  if (IsFloatTensorType(tensor.type)) {
    if (tensor.quantization.type != kTfLiteNoQuantization) {
      return absl::UnimplementedError(
          "Unexpected quantization parameters on float weight tensor.");
    }
    ABSL_RETURN_IF_ERROR(ValidateWeightBuffer(tensor, expected_ohwi,
                                              /*allow_null_host_data=*/false));
    return spec;
  }

  if (!IsRotatedLinearQuantizedWeightType(tensor.type)) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported odml.rotated_linear weight type: ",
                     TfLiteTypeGetName(tensor.type)));
  }

  if (tensor.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    ABSL_ASSIGN_OR_RETURN(const BlockwiseV2Params params,
                          GetBlockwiseV2Params(tensors, tensors_size, tensor));
    BlockwiseV2WeightsInfo info;
    ABSL_RETURN_IF_ERROR(GetBlockwiseV2WeightsInfo(tensor, params, &info));
    if (info.weights_shape != expected_ohwi) {
      return absl::InvalidArgumentError(
          "BlockwiseV2 weight shape does not match resolved OHWI shape.");
    }
    ABSL_RETURN_IF_ERROR(
        ValidateWeightBuffer(tensor, expected_ohwi, allow_null_host_data));
    spec.scale_shape = info.scale_shape;
    spec.has_zero_point = info.has_zero_point;
    return spec;
  }

  if (tensor.quantization.type == kTfLiteAffineQuantization &&
      tensor.quantization.params != nullptr) {
    const auto* q = static_cast<const TfLiteAffineQuantization*>(
        tensor.quantization.params);
    if (q->quantized_dimension != 0) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require quantized_dimension == 0.");
    }
    if (q->scale == nullptr ||
        (q->scale->size != 1 && q->scale->size != expected_ohwi.o)) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require scalar or per-channel scales.");
    }
    if (q->zero_point == nullptr ||
        (q->zero_point->size != 1 && q->zero_point->size != q->scale->size)) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require scalar or per-channel zero "
          "points.");
    }
    ABSL_RETURN_IF_ERROR(
        ValidateWeightBuffer(tensor, expected_ohwi, allow_null_host_data));
    spec.scale_shape = OHWI(q->scale->size, 1, 1, 1);
    spec.has_zero_point = true;
    return spec;
  }

  return absl::UnimplementedError(
      "Unsupported quantization type on odml.rotated_linear weight tensor.");
}

absl::Status ValidateBiasTensor(const TfLiteTensor& tensor, int out_features) {
  if (!tflite::IsConstantTensor(&tensor)) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires constant bias tensor.");
  }
  if (!IsFloatTensorType(tensor.type)) {
    return absl::UnimplementedError(
        "odml.rotated_linear bias tensor must be float32 or float16.");
  }
  if (tensor.dims == nullptr || tensor.dims->size != 1 ||
      tensor.dims->data[0] != out_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor must have shape [O].");
  }
  if (tensor.data.raw_const == nullptr) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor has null host data.");
  }
  const size_t elem_size = tensor.type == kTfLiteFloat16 ? 2 : 4;
  if (tensor.bytes < static_cast<size_t>(out_features) * elem_size) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor buffer is too small.");
  }
  return absl::OkStatus();
}

template <typename FcAttrT, DataType kWeightType>
RotatedLinearQuantizedFcOpSpec MakeQuantizedFcOpSpec(
    OperationType op_type, const RotatedLinearWeightSpec& spec,
    std::vector<float> bias) {
  FcAttrT attr;
  ::ml_drift::Tensor<OHWI, kWeightType> weights;
  weights.shape = spec.shape;
  attr.weights = std::move(weights);
  attr.scale.shape = spec.scale_shape;
  if (spec.has_zero_point) {
    attr.zero_point.shape = spec.scale_shape;
  }
  if (!bias.empty()) {
    attr.bias.shape = Linear(static_cast<int>(bias.size()));
    attr.bias.data = std::move(bias);
  }
  return RotatedLinearQuantizedFcOpSpec{
      .op_type = ToString(op_type),
      .attributes = std::move(attr),
  };
}

struct PreparedWeight {
  RotatedLinearWeightSpec spec;
  bool is_shared = false;
  int preferred_global_id = -1;
  std::vector<float> host_fallback;
};

PreparedWeight PrepareWeight(absl::Span<const TfLiteTensor> tensors,
                             ObjectReader* reader,
                             const RotatedLinearWeightSpec& spec,
                             bool allow_sharing) {
  PreparedWeight prepared;
  prepared.spec = spec;
  if (allow_sharing && IsRotatedLinearQuantizedWeightType(spec.type)) {
    reader->AllowSharingInput(spec.node_input_index);
    const ObjectReader::ConstantInputSharingInfo share =
        reader->GetSharingInfoByNodeInputIndex(spec.node_input_index);
    if (share.IsShared()) {
      prepared.is_shared = true;
      prepared.preferred_global_id = share.PreferredId();
    }
  }
  if (!prepared.is_shared) {
    prepared.host_fallback =
        ExtractRotatedLinearHostWeight(tensors.data(), tensors.size(), spec);
  }
  return prepared;
}

Value* BuildIntermediateValue(GraphFloat32* graph, DataType type,
                              const BHWC& shape) {
  Value* v = graph->NewValue();
  v->tensor.type = type;
  v->tensor.shape = shape;
  return v;
}

Value* MaybeAddInt8QuantizeAndDequantize(GraphFloat32* graph, Value* src,
                                         std::optional<float> scale) {
  if (!scale.has_value()) {
    return src;
  }
  Value* dst =
      BuildIntermediateValue(graph, src->tensor.type, src->tensor.shape);
  Node* qdq = graph->NewNode();
  qdq->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  QuantizeAndDequantizeAttributes attr;
  attr.min = -128.0f * (*scale);
  attr.max = 127.0f * (*scale);
  attr.scale = *scale;
  qdq->operation.attributes = attr;
  graph->AddConsumer(qdq->id, src->id);
  graph->SetProducer(qdq->id, dst->id);
  return dst;
}

Value* AddReshape(GraphFloat32* graph, Value* src, const BHWC& new_shape) {
  if (src->tensor.shape == new_shape) {
    return src;
  }
  Value* dst = BuildIntermediateValue(graph, src->tensor.type, new_shape);
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kReshape);
  node->operation.attributes = ReshapeAttributes{.new_shape = new_shape};
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

Value* AddSwapWCTranspose(GraphFloat32* graph, Value* src) {
  const BHWC& s = src->tensor.shape;
  const BHWC dst_shape(s.b, s.h, s.c, s.w);
  Value* dst = BuildIntermediateValue(graph, src->tensor.type, dst_shape);
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kTranspose);
  node->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

// Adds a Kronecker input rotation (`Y = rot_outer @ (X @ rot_inner^T)`, or
// 1-stage `Y = X @ rot_inner^T` when `outer_weights` is empty) as a single node
// that preserves the shape of `src`.
Value* AddKroneckerRotationNode(GraphFloat32* graph, Value* src, int inner_size,
                                int outer_size,
                                std::vector<float> inner_weights,
                                std::vector<float> outer_weights) {
  Value* dst =
      BuildIntermediateValue(graph, src->tensor.type, src->tensor.shape);
  Node* node = graph->NewNode();
  node->operation.type = std::string(kKroneckerRotationType);
  KroneckerRotationAttributes attr;
  attr.inner_size = inner_size;
  attr.outer_size = outer_size;
  attr.inner_weights = std::move(inner_weights);
  attr.outer_weights = std::move(outer_weights);
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

void AddHostFloatFcOp(GraphFloat32* graph, Value* src, Value* dst,
                      const RotatedLinearWeightSpec& spec,
                      std::vector<float> host_fallback,
                      std::vector<float> bias = {}) {
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kFullyConnected);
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
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
}

void AddSharedQuantizedFcOp(GraphFloat32* graph, ObjectReader* reader,
                            Value* src, Value* dst,
                            const RotatedLinearWeightSpec& spec,
                            int preferred_global_id,
                            std::vector<float> bias = {}) {
  Node* node = graph->NewNode();
  graph->AddConsumer(node->id, src->id);
  Value* weights = nullptr;
  reader->ReadQuantizedValueByTensorIdx(
      spec.tensor_id,
      BHWC(spec.shape.o, spec.shape.h, spec.shape.w, spec.shape.i), &weights);
  graph->AddConsumer(node->id, weights->id);
  reader->SetSharedTensor(weights->id, preferred_global_id, spec.tensor_id,
                          /*dequant_forced=*/false, /*layout=*/std::nullopt,
                          /*oi_transposed=*/false);
  RotatedLinearQuantizedFcOpSpec fc_spec =
      BuildRotatedLinearQuantizedFcOpSpec(spec, std::move(bias));
  node->operation.type = std::move(fc_spec.op_type);
  node->operation.attributes = std::move(fc_spec.attributes);
  graph->SetProducer(node->id, dst->id);
}

}  // namespace

bool IsRotatedLinearQuantizedWeightType(TfLiteType type) {
  return type == kTfLiteInt2 || type == kTfLiteInt4 || type == kTfLiteInt8;
}

absl::StatusOr<ResolvedRotatedLinearPlan> ResolveRotatedLinearPlan(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteNode& tflite_node) {
  if (tensors == nullptr || tflite_node.inputs == nullptr ||
      tflite_node.outputs == nullptr) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear has null tensors, inputs, or outputs.");
  }
  if (tflite_node.inputs->size < 2 || tflite_node.outputs->size != 1) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear expects >= 2 inputs and 1 output.");
  }
  const int x_id = tflite_node.inputs->data[0];
  const int out_id = tflite_node.outputs->data[0];
  if (!IsValidTensorId(x_id, tensors_size) ||
      !IsValidTensorId(out_id, tensors_size)) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear input or output tensor index out of range.");
  }
  const TfLiteTensor& x_tensor = tensors[x_id];
  const TfLiteTensor& out_tensor = tensors[out_id];
  if (!IsFloatTensorType(x_tensor.type) ||
      !IsFloatTensorType(out_tensor.type)) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires float32 or float16 activations.");
  }

  if (x_tensor.dims == nullptr || x_tensor.dims->size < 1 ||
      x_tensor.dims->size > 4 || out_tensor.dims == nullptr ||
      out_tensor.dims->size < 1 || out_tensor.dims->size > 4) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear activations must have rank 1..4.");
  }

  ResolvedRotatedLinearPlan plan;
  plan.input_shape = ExtractTensorShape(&x_tensor);
  plan.output_shape = ExtractTensorShape(&out_tensor);
  ABSL_ASSIGN_OR_RETURN(plan.attrs, ParseFlexBufferAttributes(
                                        tflite_node, tflite_node.inputs->size));

  ABSL_ASSIGN_OR_RETURN(plan.weight, ValidateAndBuildWeightSpec(
                                         tensors, tensors_size, tflite_node,
                                         /*node_input_index=*/1,
                                         /*allow_null_host_data=*/true));
  plan.out_features = plan.weight.shape.o;
  plan.in_features = plan.weight.shape.i;

  if (plan.input_shape.c != plan.in_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear input channels do not match weight input dim.");
  }
  if (plan.output_shape.b != plan.input_shape.b ||
      plan.output_shape.h != plan.input_shape.h ||
      plan.output_shape.w != plan.input_shape.w ||
      plan.output_shape.c != plan.out_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear output shape does not match input/weight dims.");
  }

  if (plan.attrs.bias_idx.has_value()) {
    const int bias_id = tflite_node.inputs->data[*plan.attrs.bias_idx];
    if (!IsValidTensorId(bias_id, tensors_size)) {
      return absl::InvalidArgumentError("Invalid bias tensor index.");
    }
    ABSL_RETURN_IF_ERROR(
        ValidateBiasTensor(tensors[bias_id], plan.out_features));
    plan.bias_tensor_id = bias_id;
  }

  if (plan.attrs.rot_d_idx.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        RotatedLinearWeightSpec rot_d_spec,
        ValidateAndBuildWeightSpec(tensors, tensors_size, tflite_node,
                                   *plan.attrs.rot_d_idx,
                                   /*allow_null_host_data=*/false));
    if (rot_d_spec.shape.o != rot_d_spec.shape.i) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear rot_d must be square [d, d].");
    }
    const int d = rot_d_spec.shape.i;
    if (plan.in_features % d != 0) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear input features must be divisible by d.");
    }
    plan.rot_d = d;
    plan.rot_m = plan.in_features / d;
    plan.rot_d_weight = std::move(rot_d_spec);
  }

  if (plan.attrs.rot_m_idx.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        RotatedLinearWeightSpec rot_m_spec,
        ValidateAndBuildWeightSpec(tensors, tensors_size, tflite_node,
                                   *plan.attrs.rot_m_idx,
                                   /*allow_null_host_data=*/false));
    if (rot_m_spec.shape.o != plan.rot_m || rot_m_spec.shape.i != plan.rot_m) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear rot_m must have shape [m, m] where m = I / d.");
    }
    plan.rot_m_weight = std::move(rot_m_spec);
  }

  return plan;
}

std::vector<float> ExtractRotatedLinearHostWeight(
    const TfLiteTensor* tensors, size_t tensors_size,
    const RotatedLinearWeightSpec& spec) {
  ABSL_CHECK(tensors != nullptr);
  ABSL_CHECK_GE(spec.tensor_id, 0);
  ABSL_CHECK_LT(static_cast<size_t>(spec.tensor_id), tensors_size);
  const TfLiteTensor& tensor = tensors[spec.tensor_id];
  ABSL_CHECK(tensor.data.raw_const != nullptr)
      << "odml.rotated_linear host weight requires non-null host data.";
  const size_t total = spec.shape.DimensionsProduct();
  if (tensor.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    const absl::StatusOr<BlockwiseV2Params> params =
        GetBlockwiseV2Params(tensors, tensors_size, tensor);
    ABSL_CHECK_OK(params.status());
    std::vector<float> raw(total);
    DequantizeBlockwiseV2(tensor, *params, raw.data());
    return raw;
  }

  const absl::StatusOr<size_t> required_bytes =
      ComputeRequiredWeightBytes(tensor.type, spec.shape);
  ABSL_CHECK_OK(required_bytes.status());
  ABSL_CHECK_GE(tensor.bytes, *required_bytes);
  if (tensor.type == kTfLiteFloat32) {
    const float* src = tensor.data.f;
    return std::vector<float>(src, src + total);
  }
  std::vector<float> raw(total);
  if (tensor.type == kTfLiteFloat16) {
    const uint16_t* src =
        reinterpret_cast<const uint16_t*>(tensor.data.raw_const);
    for (size_t i = 0; i < total; ++i) {
      raw[i] = fp16_ieee_to_fp32_value(src[i]);
    }
    return raw;
  }
  if (tensor.quantization.type == kTfLiteAffineQuantization) {
    const auto* q = static_cast<const TfLiteAffineQuantization*>(
        tensor.quantization.params);
    ABSL_CHECK(q != nullptr && q->scale != nullptr);
    const int8_t* quantized = tensor.data.int8;
    std::vector<int8_t> unpacked;
    if (tensor.type != kTfLiteInt8) {
      ABSL_CHECK(tensor.type == kTfLiteInt4 || tensor.type == kTfLiteInt2);
      ABSL_CHECK_LE(total,
                    static_cast<size_t>(std::numeric_limits<int>::max()));
      unpacked.resize(total);
      tflite::tensor_utils::UnpackPackedIntToInt8(
          tensor.data.int8, static_cast<int>(total),
          /*bit_width=*/tensor.type == kTfLiteInt2 ? 2 : 4, unpacked.data());
      quantized = unpacked.data();
    }
    const int O = spec.shape.o;
    const int I = spec.shape.i;
    for (int o = 0; o < O; ++o) {
      const float sc =
          q->scale->size == 1 ? q->scale->data[0] : q->scale->data[o];
      const float zp = (q->zero_point != nullptr && q->zero_point->size > 0)
                           ? static_cast<float>(q->zero_point->size == 1
                                                    ? q->zero_point->data[0]
                                                    : q->zero_point->data[o])
                           : 0.0f;
      for (int i = 0; i < I; ++i) {
        const size_t idx = static_cast<size_t>(o) * I + i;
        raw[idx] = sc * (static_cast<float>(quantized[idx]) - zp);
      }
    }
    return raw;
  }
  ABSL_LOG(FATAL) << "Unsupported host quantization type "
                  << tensor.quantization.type << " for weight type "
                  << TfLiteTypeGetName(tensor.type);
}

std::vector<float> ExtractRotatedLinearHostBias(const TfLiteTensor* tensors,
                                                size_t tensors_size,
                                                int bias_tensor_id,
                                                int out_features) {
  ABSL_CHECK(tensors != nullptr);
  ABSL_CHECK_GE(bias_tensor_id, 0);
  ABSL_CHECK_LT(static_cast<size_t>(bias_tensor_id), tensors_size);
  const TfLiteTensor& tensor = tensors[bias_tensor_id];
  ABSL_CHECK(tensor.data.raw_const != nullptr);
  if (tensor.type == kTfLiteFloat32) {
    return std::vector<float>(tensor.data.f, tensor.data.f + out_features);
  }
  ABSL_CHECK_EQ(tensor.type, kTfLiteFloat16);
  const uint16_t* src =
      reinterpret_cast<const uint16_t*>(tensor.data.raw_const);
  std::vector<float> out(out_features);
  for (int i = 0; i < out_features; ++i) {
    out[i] = fp16_ieee_to_fp32_value(src[i]);
  }
  return out;
}

RotatedLinearQuantizedFcOpSpec BuildRotatedLinearQuantizedFcOpSpec(
    const RotatedLinearWeightSpec& spec, std::vector<float> bias) {
  switch (spec.type) {
    case kTfLiteInt8:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt8Attributes,
                                   DataType::kInt8>(
          OperationType::kFullyConnectedInt8, spec, std::move(bias));
    case kTfLiteInt4:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt4Attributes,
                                   DataType::kInt4>(
          OperationType::kFullyConnectedInt4, spec, std::move(bias));
    case kTfLiteInt2:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt2Attributes,
                                   DataType::kInt2>(
          OperationType::kFullyConnectedInt2, spec, std::move(bias));
    default:
      ABSL_LOG(FATAL) << "Unsupported quantized FullyConnected weight type: "
                      << TfLiteTypeGetName(spec.type);
  }
}

absl::Status RotatedLinearOperationParser::IsSupported(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration*) {
  ABSL_RETURN_IF_ERROR(PreCheckReadValue(context, tflite_node, 0));
  ABSL_RETURN_IF_ERROR(PreCheckOutputs(context, tflite_node));
  return ResolveRotatedLinearPlan(context->tensors, context->tensors_size,
                                  *tflite_node)
      .status();
}

void RotatedLinearOperationParser::Parse(const TfLiteNode* tflite_node,
                                         const TfLiteRegistration*,
                                         GraphFloat32* graph,
                                         ObjectReader* reader) {
  const absl::Span<const TfLiteTensor> tensors = reader->GetTensors();
  const absl::StatusOr<ResolvedRotatedLinearPlan> plan =
      ResolveRotatedLinearPlan(tensors.data(), tensors.size(), *tflite_node);
  ABSL_CHECK_OK(plan.status());

  PreparedWeight main_weight =
      PrepareWeight(tensors, reader, plan->weight, /*allow_sharing=*/true);
  std::vector<float> bias_data;
  if (plan->bias_tensor_id.has_value()) {
    bias_data =
        ExtractRotatedLinearHostBias(tensors.data(), tensors.size(),
                                     *plan->bias_tensor_id, plan->out_features);
  }
  std::optional<PreparedWeight> rot_d_prepared;
  if (plan->rot_d_weight.has_value()) {
    rot_d_prepared = PrepareWeight(tensors, reader, *plan->rot_d_weight,
                                   /*allow_sharing=*/false);
  }
  std::optional<PreparedWeight> rot_m_prepared;
  if (plan->rot_m_weight.has_value()) {
    rot_m_prepared = PrepareWeight(tensors, reader, *plan->rot_m_weight,
                                   /*allow_sharing=*/false);
  }

  Value* cur = reader->ReadValue(0);
  Value* out_val = reader->ReadValueByTensorIdx(tflite_node->outputs->data[0]);
  const DataType dtype = cur->tensor.type;
  const BHWC orig_shape = cur->tensor.shape;

  // Optional Kronecker input rotation: Y = rot_m @ (X @ rot_d^T).
  if (rot_d_prepared.has_value() &&
      ShouldUseKroneckerRotationKernels(orig_shape, plan->rot_d, plan->rot_m,
                                        rot_m_prepared.has_value())) {
    std::vector<float> outer_weights;
    if (rot_m_prepared.has_value()) {
      outer_weights = std::move(rot_m_prepared->host_fallback);
    }
    cur = AddKroneckerRotationNode(graph, cur, plan->rot_d, plan->rot_m,
                                   std::move(rot_d_prepared->host_fallback),
                                   std::move(outer_weights));
  } else if (rot_d_prepared.has_value()) {
    const int tokens = orig_shape.b * orig_shape.h * orig_shape.w;
    if (plan->rot_m > 1) {
      cur = AddReshape(graph, cur, BHWC(1, tokens, plan->rot_m, plan->rot_d));
    }
    Value* d_out = BuildIntermediateValue(graph, dtype, cur->tensor.shape);
    AddHostFloatFcOp(graph, cur, d_out, rot_d_prepared->spec,
                     std::move(rot_d_prepared->host_fallback));
    cur = d_out;

    if (rot_m_prepared.has_value()) {
      cur = AddSwapWCTranspose(graph, cur);
      Value* m_out = BuildIntermediateValue(graph, dtype, cur->tensor.shape);
      AddHostFloatFcOp(graph, cur, m_out, rot_m_prepared->spec,
                       std::move(rot_m_prepared->host_fallback));
      cur = AddSwapWCTranspose(graph, m_out);
    }

    if (plan->rot_m > 1) {
      cur = AddReshape(graph, cur, orig_shape);
    }
  }

  if (plan->attrs.act_quant == RotatedLinearActQuant::kStaticInt8) {
    cur = MaybeAddInt8QuantizeAndDequantize(graph, cur, plan->attrs.in_scale);
  }

  Value* fc_dst = plan->attrs.out_scale.has_value()
                      ? BuildIntermediateValue(graph, dtype, plan->output_shape)
                      : out_val;
  if (main_weight.is_shared) {
    AddSharedQuantizedFcOp(graph, reader, cur, fc_dst, main_weight.spec,
                           main_weight.preferred_global_id,
                           std::move(bias_data));
  } else {
    AddHostFloatFcOp(graph, cur, fc_dst, main_weight.spec,
                     std::move(main_weight.host_fallback),
                     std::move(bias_data));
  }

  if (plan->attrs.out_scale.has_value()) {
    Node* qdq = graph->NewNode();
    qdq->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    QuantizeAndDequantizeAttributes attr;
    attr.min = -128.0f * (*plan->attrs.out_scale);
    attr.max = 127.0f * (*plan->attrs.out_scale);
    attr.scale = *plan->attrs.out_scale;
    qdq->operation.attributes = attr;
    graph->AddConsumer(qdq->id, fc_dst->id);
    graph->SetProducer(qdq->id, out_val->id);
  }
}

}  // namespace litert::ml_drift
