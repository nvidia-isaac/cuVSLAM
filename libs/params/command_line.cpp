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

#include "params/command_line.h"

#include <iostream>
#include <sstream>
#include <utility>

#include "params/registry.h"
#include "params/resolver.h"
#include "params/schema.h"
#include "params/value_set.h"

namespace cuvslam::params {

namespace {

// The internal component of a tool's options; the keys of the flags drop it.
constexpr std::string_view kComponent = "option";

Catalog OptionsCatalog(const FieldInfo* fields, size_t count, const void* defaults) {
  return Catalog{Root{kComponent, fields, count, defaults}};
}

std::string FullKey(std::string_view name) { return std::string(kComponent) + "." + std::string(name); }

// The flag name and inline value without the leading dashes, or false if `arg` is not a flag.
bool SplitFlag(std::string_view arg, std::string_view* name, std::optional<std::string_view>* value) {
  size_t dashes = 0;
  while (dashes < arg.size() && dashes < 2 && arg[dashes] == '-') {
    ++dashes;
  }
  if (dashes == 0 || dashes == arg.size()) {
    return false;
  }
  const std::string_view body = arg.substr(dashes);
  const size_t equals = body.find('=');
  *name = body.substr(0, equals);
  *value = equals == std::string_view::npos ? std::nullopt : std::optional<std::string_view>(body.substr(equals + 1));
  return true;
}

bool IsFlag(const char* arg) {
  std::string_view name;
  std::optional<std::string_view> value;
  return SplitFlag(arg, &name, &value);
}

std::string ParamsFlagsHelp() {
  return "Library parameters:\n"
         "  --profile FILE\n"
         "      JSON profile of parameter values, flat or nested; repeatable, applied in order\n"
         "  --set KEY=VALUE\n"
         "      Parameter value, such as odometry.sof.num_desired_tracks=600; repeatable, applied after the profiles\n"
         "  --help-params [SUBTREE]\n"
         "      List the parameters, or those whose keys start with SUBTREE\n";
}

}  // namespace

std::string OptionsHelp(const FieldInfo* fields, size_t count, const void* defaults) {
  const Json::Value schema = ExportSchema(OptionsCatalog(fields, count, defaults));
  std::ostringstream text;
  for (const std::string& key : schema.getMemberNames()) {
    const Json::Value& info = schema[key];
    text << "  --" << key.substr(kComponent.size() + 1) << " (" << info["type"].asString() << ", default "
         << WriteJson(info["default"]);
    if (info.isMember("min") && info.isMember("max")) {
      text << ", range [" << WriteJson(info["min"]) << ", " << WriteJson(info["max"]) << "]";
    }
    if (info.isMember("values")) {
      text << ", one of " << WriteJson(info["values"]);
    }
    text << ")\n";
    if (!info["doc"].asString().empty()) {
      text << "      " << info["doc"].asString() << "\n";
    }
  }
  return text.str();
}

std::optional<int> ParseCommandLine(int argc, const char* const* argv, std::string_view usage, const FieldInfo* fields,
                                    size_t count, void* options, CommandLine* params, ParamsHelpFn params_help) {
  const bool takes_params = params != nullptr && params_help != nullptr;

  // Help comes first, while `options` still holds the defaults.
  for (int i = 1; i < argc; ++i) {
    std::string_view name;
    std::optional<std::string_view> value;
    if (!SplitFlag(argv[i], &name, &value)) {
      continue;
    }
    if (name == "help") {
      std::cout << usage << "\n\nOptions:\n" << OptionsHelp(fields, count, options);
      if (takes_params) {
        std::cout << "\n" << ParamsFlagsHelp();
      }
      return 0;
    }
    if (takes_params && (name == "help-params" || name == "help_params")) {
      std::string subtree;
      if (value) {
        subtree = std::string(*value);
      } else if (i + 1 < argc && !IsFlag(argv[i + 1])) {
        subtree = argv[i + 1];
      }
      std::cout << params_help(subtree);
      return 0;
    }
  }

  const Index index(OptionsCatalog(fields, count, options));
  const auto fail = [&](const std::string& message) {
    std::cerr << message << "\nRun with --help for the options.\n";
    return std::optional<int>(1);
  };

  for (int i = 1; i < argc; ++i) {
    std::string_view name;
    std::optional<std::string_view> inline_value;
    if (!SplitFlag(argv[i], &name, &inline_value)) {
      if (params == nullptr) {
        return fail("Unexpected argument " + std::string(argv[i]) + "; options are flags such as --key=value.");
      }
      params->arguments.emplace_back(argv[i]);
      continue;
    }
    const std::string flag = "--" + std::string(name);

    if (takes_params && (name == "profile" || name == "set")) {
      std::string value;
      if (inline_value) {
        value = std::string(*inline_value);
      } else if (i + 1 < argc) {
        value = argv[++i];
      } else {
        return fail(flag + " needs a value.");
      }
      (name == "profile" ? params->profiles : params->sets).push_back(std::move(value));
      continue;
    }

    const std::string key = FullKey(name);
    const Entry* entry = FindEntry(index.Entries(), key);
    if (entry == nullptr) {
      return fail("Unknown option " + flag + ".");
    }
    const Type type = entry->field->type;
    std::string raw;
    if (inline_value) {
      raw = std::string(*inline_value);
    } else if (type == Type::kBool) {
      // --flag alone is true; --flag true and --flag false take the value that follows.
      raw = "true";
      if (i + 1 < argc && (std::string_view(argv[i + 1]) == "true" || std::string_view(argv[i + 1]) == "false")) {
        raw = argv[++i];
      }
    } else if (i + 1 < argc) {
      raw = argv[++i];
    } else {
      return fail(flag + " needs a value.");
    }

    Json::Value value;
    std::string error;
    if (type == Type::kString || type == Type::kEnum) {
      value = Json::Value(raw);
    } else if (!ParseJson(raw, &value, &error)) {
      return fail(flag + ": " + raw + " is not a " + std::string(TypeName(*entry->field)) + ".");
    }
    const SetResult result = Set(index, fields, options, {{key, value}}, Stage::kCreate);
    if (!result.error.empty()) {
      // The registry names the internal key; the user typed the flag.
      return fail(flag + result.error.substr(key.size()));
    }
  }
  return std::nullopt;
}

bool ApplyCommandLine(const Index& index, const CommandLine& params, const std::vector<Target>& targets,
                      std::string* error) {
  ValueSet values;
  if (!Resolve(index.GetCatalog(), {"", "", params.profiles, params.sets}, &values, error)) {
    return false;
  }
  for (const Target& target : targets) {
    const SetResult result = Set(index, target.fields, target.object, values, Stage::kCreate);
    if (!result.error.empty()) {
      *error = Describe(result);
      return false;
    }
  }
  return true;
}

}  // namespace cuvslam::params
