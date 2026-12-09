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

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_parsers.h"
#include "ml_drift_delegate/delegate/composite/ir/custom_parsers.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::OperationType;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrTensorId;
using ::testing::ElementsAre;

struct IntArrayHolder {
  IntArrayHolder(std::initializer_list<int> vals) {
    ptr = TfLiteIntArrayCreate(vals.size());
    int i = 0;
    for (int v : vals) ptr->data[i++] = v;
  }
  explicit IntArrayHolder(const std::vector<int>& vals) {
    ptr = TfLiteIntArrayCreate(vals.size());
    for (int i = 0; i < static_cast<int>(vals.size()); ++i) {
      ptr->data[i] = vals[i];
    }
  }
  ~IntArrayHolder() { TfLiteIntArrayFree(ptr); }
  IntArrayHolder(const IntArrayHolder&) = delete;
  IntArrayHolder& operator=(const IntArrayHolder&) = delete;
  IntArrayHolder(IntArrayHolder&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }
  TfLiteIntArray* ptr = nullptr;
};

struct FloatArrayHolder {
  explicit FloatArrayHolder(const std::vector<float>& vals) {
    ptr = TfLiteFloatArrayCreate(vals.size());
    for (int i = 0; i < static_cast<int>(vals.size()); ++i) {
      ptr->data[i] = vals[i];
    }
  }
  ~FloatArrayHolder() { TfLiteFloatArrayFree(ptr); }
  FloatArrayHolder(const FloatArrayHolder&) = delete;
  FloatArrayHolder& operator=(const FloatArrayHolder&) = delete;
  FloatArrayHolder(FloatArrayHolder&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }
  TfLiteFloatArray* ptr = nullptr;
};

std::vector<uint8_t> BuildAttrs(const std::string& act_quant,
                                std::optional<float> in_scale = std::nullopt,
                                std::optional<float> out_scale = std::nullopt,
                                std::optional<int> bias_idx = std::nullopt,
                                std::optional<int> rot_d_idx = std::nullopt,
                                std::optional<int> rot_m_idx = std::nullopt) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.String("act_quant", act_quant);
    if (in_scale.has_value()) fbb.Float("in_scale", *in_scale);
    if (out_scale.has_value()) fbb.Float("out_scale", *out_scale);
    if (bias_idx.has_value()) fbb.Int("bias_idx", *bias_idx);
    if (rot_d_idx.has_value()) fbb.Int("rot_d_idx", *rot_d_idx);
    if (rot_m_idx.has_value()) fbb.Int("rot_m_idx", *rot_m_idx);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

struct TestFixture {
  std::vector<TfLiteTensor> tensors;
  std::vector<std::unique_ptr<IntArrayHolder>> dims;
  std::vector<std::unique_ptr<FloatArrayHolder>> scales;
  std::vector<std::unique_ptr<IntArrayHolder>> zps;
  std::vector<std::unique_ptr<TfLiteAffineQuantization>> quants;
  std::vector<std::vector<float>> float_bufs;
  std::vector<std::vector<int8_t>> int8_bufs;

  int AddActivation(std::initializer_list<int> shape) {
    TfLiteTensor t{};
    t.type = kTfLiteFloat32;
    t.allocation_type = kTfLiteArenaRw;
    dims.push_back(std::make_unique<IntArrayHolder>(shape));
    t.dims = dims.back()->ptr;
    t.quantization.type = kTfLiteNoQuantization;
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }

  int AddFloatConst(std::initializer_list<int> shape, std::vector<float> data) {
    TfLiteTensor t{};
    t.type = kTfLiteFloat32;
    t.allocation_type = kTfLiteMmapRo;
    dims.push_back(std::make_unique<IntArrayHolder>(shape));
    t.dims = dims.back()->ptr;
    float_bufs.push_back(std::move(data));
    t.data.f = float_bufs.back().data();
    t.bytes = float_bufs.back().size() * sizeof(float);
    t.quantization.type = kTfLiteNoQuantization;
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }

  int AddAffineInt4Weight(int O, int I, bool null_host_data = false) {
    TfLiteTensor t{};
    t.type = kTfLiteInt4;
    t.allocation_type = kTfLiteMmapRo;
    dims.push_back(
        std::make_unique<IntArrayHolder>(std::initializer_list<int>{O, I}));
    t.dims = dims.back()->ptr;
    if (!null_host_data) {
      int8_bufs.emplace_back((O * I + 1) / 2, 0x11);
      t.data.int8 = int8_bufs.back().data();
      t.bytes = int8_bufs.back().size();
    } else {
      t.data.raw_const = nullptr;
      t.bytes = 0;
    }
    scales.push_back(
        std::make_unique<FloatArrayHolder>(std::vector<float>(O, 0.25f)));
    zps.push_back(std::make_unique<IntArrayHolder>(std::vector<int>(O, 0)));
    auto q = std::make_unique<TfLiteAffineQuantization>();
    q->scale = scales.back()->ptr;
    q->zero_point = zps.back()->ptr;
    q->quantized_dimension = 0;
    t.quantization.type = kTfLiteAffineQuantization;
    t.quantization.params = q.get();
    quants.push_back(std::move(q));
    int id = static_cast<int>(tensors.size());
    tensors.push_back(t);
    return id;
  }
};

TEST(RotatedLinearParserTest, CustomParserFactoryRegistersOp) {
  ::ml_drift::GpuInfo gpu_info;
  CustomOperationParserFactory factory(&gpu_info);
  EXPECT_TRUE(factory.SupportsIntegerTypes(kRotatedLinearCompositeName));
  EXPECT_NE(factory.Create(kRotatedLinearCompositeName), nullptr);

  auto ir_parsers = ir::GetCustomParsers();
  EXPECT_TRUE(ir_parsers.contains("odml.rotated_linear"));
}

TEST(RotatedLinearParserTest, RejectsInvalidAttributes) {
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16);
  const int out_id = fx.AddActivation({1, 2, 8});

  IntArrayHolder inputs({x_id, w_id});
  IntArrayHolder outputs({out_id});

  // Missing in_scale for static_int8.
  {
    auto attr_buf = BuildAttrs("static_int8");
    TfLiteStablehloCompositeParams params{};
    params.name = "odml.rotated_linear";
    params.attributes = attr_buf.data();
    params.attributes_size = attr_buf.size();
    TfLiteNode node{};
    node.inputs = inputs.ptr;
    node.outputs = outputs.ptr;
    node.builtin_data = &params;
    EXPECT_THAT(
        ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(), node),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // rot_m_idx without rot_d_idx.
  {
    const int rot_m_id = fx.AddFloatConst({2, 2}, std::vector<float>(4, 1.0f));
    IntArrayHolder inputs3({x_id, w_id, rot_m_id});
    auto attr_buf = BuildAttrs("dynamic_int8", std::nullopt, std::nullopt,
                               std::nullopt, std::nullopt, /*rot_m_idx=*/2);
    TfLiteStablehloCompositeParams params{};
    params.name = "odml.rotated_linear";
    params.attributes = attr_buf.data();
    params.attributes_size = attr_buf.size();
    TfLiteNode node{};
    node.inputs = inputs3.ptr;
    node.outputs = outputs.ptr;
    node.builtin_data = &params;
    EXPECT_THAT(
        ResolveRotatedLinearPlan(fx.tensors.data(), fx.tensors.size(), node),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

struct ParsedOpTypes {
  std::vector<std::string> graph_float32;
  std::vector<std::string> ir_model;
};

// Parses an `odml.rotated_linear` node on both paths and returns the op types
// that each of them emitted. x: [1, 2, 16], weight: [8, 16] INT4
// (shared/externalized), bias: [8], rot_d: [d, d], rot_m: [16 / d, 16 / d],
// static_int8 + out_scale.
ParsedOpTypes ParseR2RotatedSharedInt4(int d) {
  const int m = 16 / d;
  TestFixture fx;
  const int x_id = fx.AddActivation({1, 2, 16});
  const int w_id = fx.AddAffineInt4Weight(8, 16, /*null_host_data=*/true);
  const int bias_id = fx.AddFloatConst({8}, std::vector<float>(8, 0.5f));
  const int rot_d_id =
      fx.AddFloatConst({d, d}, std::vector<float>(d * d, 0.25f));
  const int rot_m_id =
      fx.AddFloatConst({m, m}, std::vector<float>(m * m, 0.25f));
  const int out_id = fx.AddActivation({1, 2, 8});

  IntArrayHolder inputs({x_id, w_id, bias_id, rot_d_id, rot_m_id});
  IntArrayHolder outputs({out_id});
  auto attr_buf = BuildAttrs("static_int8", /*in_scale=*/0.05f,
                             /*out_scale=*/0.1f, /*bias_idx=*/2,
                             /*rot_d_idx=*/3, /*rot_m_idx=*/4);
  TfLiteStablehloCompositeParams params{};
  params.name = "odml.rotated_linear";
  params.attributes = attr_buf.data();
  params.attributes_size = attr_buf.size();
  TfLiteNode node{};
  node.inputs = inputs.ptr;
  node.outputs = outputs.ptr;
  node.builtin_data = &params;

  TfLiteContext ctx{};
  ctx.tensors = fx.tensors.data();
  ctx.tensors_size = fx.tensors.size();
  TfLiteRegistration reg{};

  ParsedOpTypes result;

  // GraphFloat32 path.
  RotatedLinearOperationParser parser;
  EXPECT_OK(parser.IsSupported(&ctx, &node, &reg));

  GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  SharedConstTensorsMap shared_tensors;
  TensorIndexToExternalBufferIdMap external_buffer_ids = {
      {static_cast<size_t>(w_id), 42}};
  ObjectReader reader(&graph, &ctx, &node, &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr, &external_buffer_ids,
                      &shared_tensors);
  parser.Parse(&node, &reg, &graph, &reader);
  for (const auto* n : graph.nodes()) {
    result.graph_float32.push_back(n->operation.type);
  }

  // IrModel path.
  auto ir_parsers = ir::GetCustomParsers();
  const auto& ir_parser = ir_parsers.at("odml.rotated_linear");
  EXPECT_OK(ir_parser.is_supported(&ctx, &node, &reg));

  IrModel ir_model;
  absl::flat_hash_map<int, IrTensorId> tensor_map;
  tensor_map[x_id] =
      ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 16))->id;
  auto* w_ir = ir_model.add_tensor(DataType::kInt4, BHWC(8, 1, 1, 16));
  w_ir->buffer_source.is_shared = true;
  tensor_map[w_id] = w_ir->id;
  tensor_map[out_id] =
      ir_model.add_tensor(DataType::kFloat32, BHWC(1, 1, 2, 8))->id;

  ir::IrModelBuilderOptions ir_options;
  ir_parser.convert(ctx, node, reg, tensor_map, ir_options, ir_model);
  for (const auto& op : ir_model.ops()) {
    result.ir_model.push_back(op->name);
  }
  return result;
}

TEST(RotatedLinearParserTest, ParsesR2RotatedSharedInt4OnGraphFloat32AndIr) {
  // d = 4 and m = 4 start on slice boundaries: single fused rotation op.
  const ParsedOpTypes ops = ParseR2RotatedSharedInt4(/*d=*/4);
  const auto expected =
      ElementsAre(std::string(kKroneckerRotationType),
                  ToString(OperationType::kQuantizeAndDequantize),
                  ToString(OperationType::kFullyConnectedInt4),
                  ToString(OperationType::kQuantizeAndDequantize));
  EXPECT_THAT(ops.graph_float32, expected);
  EXPECT_THAT(ops.ir_model, expected);
}

TEST(RotatedLinearParserTest,
     FallsBackToGenericChainWhenBlocksAreNotSliceAligned) {
  // d = 2 does not start on slice boundaries: generic operation chain.
  const ParsedOpTypes ops = ParseR2RotatedSharedInt4(/*d=*/2);
  const auto expected = ElementsAre(
      ToString(OperationType::kReshape),
      ToString(OperationType::kFullyConnected),
      ToString(OperationType::kTranspose),
      ToString(OperationType::kFullyConnected),
      ToString(OperationType::kTranspose), ToString(OperationType::kReshape),
      ToString(OperationType::kQuantizeAndDequantize),
      ToString(OperationType::kFullyConnectedInt4),
      ToString(OperationType::kQuantizeAndDequantize));
  EXPECT_THAT(ops.graph_float32, expected);
  EXPECT_THAT(ops.ir_model, expected);
}

}  // namespace
}  // namespace litert::ml_drift
