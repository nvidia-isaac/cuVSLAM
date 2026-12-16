/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * NVIDIA software released under the NVIDIA Community License is intended to be used to enable
 * the further development of AI and robotics technologies. Such software has been designed, tested,
 * and optimized for use with NVIDIA hardware, and this License grants permission to use the software
 * solely with such hardware.
 * Subject to the terms of this License, NVIDIA confirms that you are free to commercially use,
 * modify, and distribute the software with NVIDIA hardware. NVIDIA does not claim ownership of any
 * outputs generated using the software or derivative works thereof. Any code contributions that you
 * share with NVIDIA are licensed to NVIDIA as feedback under this License and may be incorporated
 * in future releases without notice or attribution.
 * By using, reproducing, modifying, distributing, performing, or displaying any portion or element
 * of the software or derivative works thereof, you agree to be bound by this License.
 */

#pragma once

// The command line of a C++ tool, without gflags. A tool declares its options as a struct with a params table, so
// every option is typed, has a default and a doc, and --help lists them:
//
//   struct Options {
//     std::string edex;
//     int32_t start_frame = 0;
//     bool use_gpu = true;
//   };
//   inline constexpr params::FieldInfo kOptionsFields[] = {
//       params::Field<&Options::edex>("edex").Doc("Path to the .edex file"), ...};
//
//   Options options;
//   params::CommandLine params;
//   if (const std::optional<int> exit_code =
//           params::ParseCommandLine(argc, argv, "Usage: tool --edex FILE", kOptionsFields, &options, &params,
//                                    cuvslam::GetParamHelp)) {
//     return *exit_code;
//   }

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "params/field.h"
#include "params/registry.h"

namespace cuvslam::params {

// What a command line holds besides the tool's options: the library parameter flags --profile FILE and
// --set key=value, both repeatable, in order, and the arguments that are not flags.
struct CommandLine {
  std::vector<std::string> profiles;
  std::vector<std::string> sets;
  std::vector<std::string> arguments;
};

// Describes the library parameters whose keys start with `subtree`, for --help-params.
using ParamsHelpFn = std::string (*)(std::string_view subtree);

// Parses the command line of a tool.
//
// The tool's options are the fields of `options`, described by `fields`. Each is a flag named by its key: --key=value
// or --key value, with one or two dashes; a bool flag alone means true. The fields of a group with an empty key are
// flags of their own, so a tool can include a table it shares with other tools. --help prints `usage` and every
// option with its default: the value `options` holds before the call.
//
// With `params`, the arguments that are not flags go to params->arguments; without it they are errors. With
// `params_help` too, the tool also takes the library parameter flags: --profile FILE and --set key=value, which go
// to `params`, and --help-params [SUBTREE], which prints params_help(SUBTREE).
//
// Returns std::nullopt to run the tool, or the code to exit with: 0 after --help or --help-params, 1 after an error,
// which it prints to stderr: an unknown flag, a missing value or a value that doesn't parse.
std::optional<int> ParseCommandLine(int argc, const char* const* argv, std::string_view usage, const FieldInfo* fields,
                                    size_t count, void* options, CommandLine* params, ParamsHelpFn params_help);

template <size_t N, class Options>
std::optional<int> ParseCommandLine(int argc, const char* const* argv, std::string_view usage,
                                    const FieldInfo (&fields)[N], Options* options, CommandLine* params = nullptr,
                                    ParamsHelpFn params_help = nullptr) {
  return ParseCommandLine(argc, argv, usage, fields, N, options, params, params_help);
}

// The text --help prints for the options described by `fields`, with the defaults that `defaults` holds.
std::string OptionsHelp(const FieldInfo* fields, size_t count, const void* defaults);

// One settings struct that receives parameters: its table and the object.
struct Target {
  const FieldInfo* fields;
  void* object;
};

// Resolves the --profile and --set values of `params` against `index`, and stores them into the targets, one per root
// of `index`. Returns false and sets `error` at the first file, key or value that fails.
bool ApplyCommandLine(const Index& index, const CommandLine& params, const std::vector<Target>& targets,
                      std::string* error);

}  // namespace cuvslam::params
