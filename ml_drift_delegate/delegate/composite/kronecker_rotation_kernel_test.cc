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

#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::OHWI;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

MATCHER_P2(FloatNearWithRelativeTolerance, abs_tolerance, rel_tolerance,
           absl::StrCat("is within ", abs_tolerance, " + ", rel_tolerance,
                        " * |expected| of expected")) {
  const float actual = std::get<0>(arg);
  const float expected = std::get<1>(arg);
  const float diff = std::abs(actual - expected);
  *result_listener << "which is " << diff << " from " << expected;
  return diff <= abs_tolerance + rel_tolerance * std::abs(expected);
}

std::vector<float> FillSin(size_t size, float scale, float freq) {
  std::vector<float> data(size);
  for (size_t i = 0; i < size; ++i) {
    data[i] = scale * std::sin(freq * static_cast<float>(i + 1));
  }
  return data;
}

// out[t, o, i'] = sum_i weights[i', i] * in[t, o, i].
std::vector<float> ReferenceInner(const std::vector<float>& in, int tokens,
                                  int outer_size, int inner_size,
                                  const std::vector<float>& weights) {
  std::vector<float> out(in.size());
  for (int t = 0; t < tokens; ++t) {
    for (int o = 0; o < outer_size; ++o) {
      const size_t base =
          (static_cast<size_t>(t) * outer_size + o) * inner_size;
      for (int i_out = 0; i_out < inner_size; ++i_out) {
        double acc = 0.0;
        for (int i = 0; i < inner_size; ++i) {
          acc += static_cast<double>(weights[i_out * inner_size + i]) *
                 in[base + i];
        }
        out[base + i_out] = static_cast<float>(acc);
      }
    }
  }
  return out;
}

// out[t, o', i] = sum_o weights[o', o] * in[t, o, i].
std::vector<float> ReferenceOuter(const std::vector<float>& in, int tokens,
                                  int outer_size, int inner_size,
                                  const std::vector<float>& weights) {
  std::vector<float> out(in.size());
  for (int t = 0; t < tokens; ++t) {
    const size_t token_base = static_cast<size_t>(t) * outer_size * inner_size;
    for (int o_out = 0; o_out < outer_size; ++o_out) {
      for (int i = 0; i < inner_size; ++i) {
        double acc = 0.0;
        for (int o = 0; o < outer_size; ++o) {
          acc += static_cast<double>(weights[o_out * outer_size + o]) *
                 in[token_base + static_cast<size_t>(o) * inner_size + i];
        }
        out[token_base + static_cast<size_t>(o_out) * inner_size + i] =
            static_cast<float>(acc);
      }
    }
  }
  return out;
}

KroneckerRotationAttributes MakeAttr(int inner_size, int outer_size,
                                     std::vector<float> inner_weights,
                                     std::vector<float> outer_weights) {
  KroneckerRotationAttributes attr;
  attr.inner_size = inner_size;
  attr.outer_size = outer_size;
  attr.inner_weights = std::move(inner_weights);
  attr.outer_weights = std::move(outer_weights);
  return attr;
}

// Tolerance of the comparison against the CPU reference. The kernels
// accumulate in FP32, so in FP32 they match it to rounding.
float ReferenceTolerance(CalculationsPrecision precision) {
  return precision == CalculationsPrecision::kF16 ? 2e-2f : 1e-5f;
}

// Tolerance of the comparison against the generic operation chain.
float ChainTolerance(CalculationsPrecision precision) {
  return precision == CalculationsPrecision::kF16 ? 2e-2f : 1e-5f;
}

// The `Reshape -> FullyConnected -> Transpose -> FullyConnected -> Transpose ->
// Reshape` chain that the kernel replaces.
GpuModelBuilder::TensorHandle AddReferenceLowering(
    GpuModelBuilder* builder, const GpuModelBuilder::TensorHandle& src,
    int inner_size, int outer_size, const std::vector<float>& inner_weights,
    const std::vector<float>& outer_weights) {
  const BHWC shape = src.tensor_desc.GetBHWCShape();
  const int tokens = shape.b * shape.h * shape.w;
  // `FullyConnected` weights carry trailing padding for the weight packing.
  constexpr size_t kWeightPadding = 16;
  auto fc = [&](const GpuModelBuilder::TensorHandle& x, int n,
                const std::vector<float>& weights) {
    ::ml_drift::FullyConnectedAttributes attr;
    attr.weights.shape = OHWI(n, 1, 1, n);
    attr.weights.data = weights;
    attr.weights.data.resize(weights.size() + kWeightPadding, 0.0f);
    return builder->FullyConnected(x, attr);
  };
  auto x = builder->Reshape(src, BHWC(1, 1, tokens * outer_size, inner_size));
  x = fc(x, inner_size, inner_weights);
  if (!outer_weights.empty()) {
    x = builder->Reshape(x, BHWC(1, tokens, outer_size, inner_size));
    x = builder->Transpose(x, BHWC(0, 1, 3, 2));
    x = builder->Reshape(x, BHWC(1, 1, tokens * inner_size, outer_size));
    x = fc(x, outer_size, outer_weights);
    x = builder->Reshape(x, BHWC(1, tokens, inner_size, outer_size));
    x = builder->Transpose(x, BHWC(0, 1, 3, 2));
  }
  return builder->Reshape(x, shape);
}

class KroneckerRotationKernelTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<
          std::tuple<CalculationsPrecision, TensorStorageType>> {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }

 protected:
  CalculationsPrecision precision() const { return std::get<0>(GetParam()); }
  TensorStorageType storage() const { return std::get<1>(GetParam()); }

  // Runs the Kronecker rotation kernel on a tensor of `shape`, verifies that a
  // single GPU node is emitted, and checks the result against the CPU
  // reference and against the generic operation chain.
  absl::Status RunRotationTest(const BHWC& shape, int inner_size,
                               int outer_size, bool with_outer_stage = true) {
    const ::ml_drift::GpuInfo& gpu_info = exec_env->GetGpuInfo();
    GpuModelBuilder builder(gpu_info, {}, precision(), storage());
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    const int tokens = shape.b * shape.h * shape.w;
    const bool has_outer = with_outer_stage;

    const std::vector<float> inner_weights =
        FillSin(static_cast<size_t>(inner_size) * inner_size, 0.25f, 0.37f);
    const std::vector<float> outer_weights =
        has_outer ? FillSin(static_cast<size_t>(outer_size) * outer_size, 0.25f,
                            0.53f)
                  : std::vector<float>();

    auto src = builder.AddTensor(shape, data_type);
    ABSL_ASSIGN_OR_RETURN(
        auto rotated,
        AddKroneckerRotation(
            &builder, src,
            MakeAttr(inner_size, outer_size, inner_weights, outer_weights)));
    auto lowered = AddReferenceLowering(&builder, src, inner_size, outer_size,
                                        inner_weights, outer_weights);

    GpuModel gpu_model;
    ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
        {{src.id, 0}}, {{rotated.id, 0}, {lowered.id, 1}}, &gpu_model));

    int rotation_nodes = 0;
    for (const auto& node : gpu_model.nodes) {
      if (absl::StrContains(node.name, "kronecker_rotation")) {
        ++rotation_nodes;
      }
    }
    EXPECT_EQ(rotation_nodes, 1);

    TensorFloat32 src_cpu;
    src_cpu.shape = shape;
    src_cpu.data = FillSin(shape.DimensionsProduct(), 0.5f, 0.13f);
    std::vector<float> expected = ReferenceInner(
        src_cpu.data, tokens, outer_size, inner_size, inner_weights);
    if (has_outer) {
      expected = ReferenceOuter(expected, tokens, outer_size, inner_size,
                                outer_weights);
    }

    TensorFloat32 rotated_cpu;
    TensorFloat32 lowered_cpu;
    rotated_cpu.shape = shape;
    rotated_cpu.data.resize(shape.DimensionsProduct(), 0.0f);
    lowered_cpu.shape = shape;
    lowered_cpu.data.resize(shape.DimensionsProduct(), 0.0f);
    std::vector<TensorFloat32*> dst_cpu = {&rotated_cpu, &lowered_cpu};
    ABSL_RETURN_IF_ERROR(
        exec_env->ExecuteGpuModel({src_cpu}, dst_cpu, &gpu_model));

    const float reference_tol = ReferenceTolerance(precision());
    EXPECT_THAT(rotated_cpu.data,
                ::testing::Pointwise(FloatNearWithRelativeTolerance(
                                         reference_tol, reference_tol),
                                     expected))
        << "kernel vs. CPU reference";
    const float chain_tol = ChainTolerance(precision());
    EXPECT_THAT(rotated_cpu.data,
                ::testing::Pointwise(
                    FloatNearWithRelativeTolerance(chain_tol, chain_tol),
                    lowered_cpu.data))
        << "kernel vs. generic operation chain";
    return absl::OkStatus();
  }
};

TEST_P(KroneckerRotationKernelTest, DecodeSingleToken2048) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 64 * 32), /*inner_size=*/64,
                            /*outer_size=*/32));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleToken8192) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 128 * 64), /*inner_size=*/128,
                            /*outer_size=*/64));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleTokenSquareBlocks) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 16 * 16), /*inner_size=*/16,
                            /*outer_size=*/16));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleTokenInnerLargerThanOuter) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 32 * 8), /*inner_size=*/32,
                            /*outer_size=*/8));
}

TEST_P(KroneckerRotationKernelTest, InnerStageOnly) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 32), /*inner_size=*/32,
                            /*outer_size=*/1, /*with_outer_stage=*/false));
}

TEST_P(KroneckerRotationKernelTest, InnerStageOnlyMultiTokenOddTail) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 11, 16 * 3), /*inner_size=*/16,
                            /*outer_size=*/3, /*with_outer_stage=*/false));
}

TEST_P(KroneckerRotationKernelTest, MultipleTokensOddTail) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 13, 16 * 8), /*inner_size=*/16,
                            /*outer_size=*/8));
}

TEST_P(KroneckerRotationKernelTest, PrefillTokenTiled64x32) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 32, 64 * 32), /*inner_size=*/64,
                            /*outer_size=*/32));
}

TEST_P(KroneckerRotationKernelTest, PrefillTokenTiled128x64) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 16, 128 * 64), /*inner_size=*/128,
                            /*outer_size=*/64));
}

TEST_P(KroneckerRotationKernelTest, MultipleTokensAlongHeightAndWidth) {
  ASSERT_OK(RunRotationTest(BHWC(1, 3, 5, 8 * 4), /*inner_size=*/8,
                            /*outer_size=*/4));
}

TEST_P(KroneckerRotationKernelTest, BatchedTokens) {
  ASSERT_OK(RunRotationTest(BHWC(3, 2, 3, 8 * 4), /*inner_size=*/8,
                            /*outer_size=*/4));
}

TEST(KroneckerRotationSupportTest, RequiresBlocksAlignedToSlices) {
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 2048), 64, 32,
                                           /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1024, 8192), 128, 64,
                                           /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 32), 32, 1,
                                           /*has_outer_stage=*/false));
  // Inner block is not a multiple of 4 channels.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 60), 6, 10,
                                            /*has_outer_stage=*/false));
  // The outer stage needs a number of blocks that is a multiple of 4; the
  // inner stage alone does not.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 48), 16, 3,
                                            /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 48), 16, 3,
                                           /*has_outer_stage=*/false));
  // Channels do not match outer_size * inner_size.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 100), 16, 4,
                                            /*has_outer_stage=*/true));
}

INSTANTIATE_TEST_SUITE_P(
    KroneckerRotationKernelTestSuite, KroneckerRotationKernelTest,
    Combine(
        ValuesIn({CalculationsPrecision::kF32, CalculationsPrecision::kF16}),
        ValuesIn({TensorStorageType::kBuffer, TensorStorageType::kTexture2D})),
    [](const TestParamInfo<KroneckerRotationKernelTest::ParamType>& info) {
      std::string name =
          absl::StrCat(::ml_drift::ToString(std::get<0>(info.param)), "_",
                       ::ml_drift::ToString(std::get<1>(info.param)));
      return absl::StrReplaceAll(name, {{":", ""}});
    });

}  // namespace
}  // namespace litert::ml_drift
