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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROTATED_LINEAR_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROTATED_LINEAR_PARSER_H_

#include <any>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

// StableHLO composite name for rotated / quantized linear layers.
inline constexpr absl::string_view kRotatedLinearCompositeName =
    "odml.rotated_linear";

// Activation quantization mode declared in `odml.rotated_linear` FlexBuffers.
enum class RotatedLinearActQuant {
  kNone,
  kDynamicInt8,
  kStaticInt8,
};

// Parsed FlexBuffers attributes for an `odml.rotated_linear` composite op.
struct RotatedLinearAttributes {
  RotatedLinearActQuant act_quant = RotatedLinearActQuant::kNone;
  std::optional<float> in_scale;
  std::optional<float> out_scale;
  std::optional<int> bias_idx;
  std::optional<int> rot_d_idx;
  std::optional<int> rot_m_idx;
};

// Validated tensor metadata for a 2-D weight or rotation factor operand.
struct RotatedLinearWeightSpec {
  // Positional index in `tflite_node.inputs`.
  int node_input_index = -1;
  // TFLite subgraph tensor index in `TfLiteContext::tensors`.
  int tensor_id = -1;
  TfLiteType type = kTfLiteNoType;
  TfLiteQuantizationType quant_type = kTfLiteNoQuantization;
  // Canonical 2-D weight shape `(O, 1, 1, I)`.
  ::ml_drift::OHWI shape;
  // Canonical quantization scale shape in OHWI layout.
  ::ml_drift::OHWI scale_shape;
  // Whether quantization parameters include an explicit zero-point tensor.
  bool has_zero_point = false;
};

// Resolved shapes, attributes, and validated operand specs for an
// `odml.rotated_linear` composite node.
struct ResolvedRotatedLinearPlan {
  ::ml_drift::BHWC input_shape;
  ::ml_drift::BHWC output_shape;
  int in_features = 0;
  int out_features = 0;
  // Kronecker rotation dimensions (`m * d == in_features`) when `rot_d` is
  // present; zero otherwise.
  int rot_d = 0;
  int rot_m = 0;
  RotatedLinearAttributes attrs;
  RotatedLinearWeightSpec weight;
  std::optional<int> bias_tensor_id;
  std::optional<RotatedLinearWeightSpec> rot_d_weight;
  std::optional<RotatedLinearWeightSpec> rot_m_weight;
};

// Returns true if `type` is a supported quantized weight dtype
// (INT2/INT4/INT8).
bool IsRotatedLinearQuantizedWeightType(TfLiteType type);

// Validates and resolves shapes, attributes, and operand specs for an
// `odml.rotated_linear` composite node.
absl::StatusOr<ResolvedRotatedLinearPlan> ResolveRotatedLinearPlan(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteNode& tflite_node);

// Extracts a host-side float32 `[O, I]` buffer for a non-shared weight or
// rotation factor operand (float or host-dequantized quantized tensor).
std::vector<float> ExtractRotatedLinearHostWeight(
    const TfLiteTensor* tensors, size_t tensors_size,
    const RotatedLinearWeightSpec& spec);

// Extracts a host-side float32 `[O]` bias vector from `bias_tensor_id`.
std::vector<float> ExtractRotatedLinearHostBias(const TfLiteTensor* tensors,
                                                size_t tensors_size,
                                                int bias_tensor_id,
                                                int out_features);

// Operation type and attributes for a shared quantized FullyConnected op
// (INT2/INT4/INT8) emitted by both the GraphFloat32 and IrModel parsers.
struct RotatedLinearQuantizedFcOpSpec {
  std::string op_type;
  std::any attributes;
};

// Builds the ML Drift quantized FullyConnected op type and attributes for a
// shared INT2/INT4/INT8 weight operand (with optional float32 bias).
RotatedLinearQuantizedFcOpSpec BuildRotatedLinearQuantizedFcOpSpec(
    const RotatedLinearWeightSpec& spec, std::vector<float> bias = {});

// GraphFloat32 operation parser for `odml.rotated_linear` StableHLO composite
// ops.
class RotatedLinearOperationParser : public TFLiteOperationParser {
 public:
  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration* registration) final;
  void Parse(const TfLiteNode* tflite_node,
             const TfLiteRegistration* registration,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROTATED_LINEAR_PARSER_H_
