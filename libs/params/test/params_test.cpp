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

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/include_gtest.h"
#include "params/command_line.h"
#include "params/field.h"
#include "params/registry.h"
#include "params/resolver.h"
#include "params/schema.h"
#include "params/value_set.h"

namespace {

// Counts heap allocations while `counting` is set, to show that reading a dynamic parameter allocates nothing.
std::atomic<bool> counting{false};
std::atomic<int> allocations{0};

}  // namespace

void* operator new(std::size_t size) {
  if (counting.load()) {
    ++allocations;
  }
  void* p = std::malloc(size);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

// The replacement operator new above allocates with malloc, so free is the matching release.
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace test::params {

using namespace cuvslam::params;

enum class Color { kRed, kGreen };

inline constexpr EnumName kColorNames[] = {
    {"red", static_cast<int64_t>(Color::kRed)},
    {"green", static_cast<int64_t>(Color::kGreen)},
};

struct Inner {
  Param<float> scale = 0.5f;
  std::string name = "a";
};

inline constexpr FieldInfo kInnerFields[] = {
    Field<&Inner::scale>("scale").Range(0, 1).Tier(Tier::kFineTunable).Doc("Scale."),
    Field<&Inner::name>("name").Doc("Name."),
};
static_assert(FieldCount<Inner>() == std::size(kInnerFields));

struct Outer {
  Param<int32_t> count = 450;
  bool flag = false;
  Color color = Color::kRed;
  std::vector<int32_t> ids;
  uint32_t size = 3;
  Param<int64_t> period_ns = 5'000'000'000;
  Inner inner;
  int derived = 7;
};

inline constexpr FieldInfo kOuterFields[] = {
    Field<&Outer::count>("count").Range(50, 2000).Recommended(200, 1000).Tier(Tier::kPublic).Doc("Tracks."),
    Field<&Outer::flag>("flag").Doc("Flag.").Tier(Tier::kFineTunable),  // the calls come in any order
    Field<&Outer::color>("color").Names(kColorNames).Doc("Color."),
    Field<&Outer::ids>("ids").Doc("Ids."),
    Field<&Outer::size>("size").Unit("frames").Effect("Bigger: slower.").Doc("Size."),
    Field<&Outer::period_ns>("period_ns").Doc("Period."),
    Group<&Outer::inner>("inner", kInnerFields),
    Derived<&Outer::derived>("Comes from the rig."),
};
static_assert(FieldCount<Outer>() == std::size(kOuterFields), "the table lists every member");
static_assert(kOuterFields[0].dynamic && !kOuterFields[1].dynamic, "the C++ type says whether a field is dynamic");
static_assert(kOuterFields[1].tier == Tier::kFineTunable, "the calls after Field() apply in any order");

struct Other {
  Param<int32_t> level = 1;
};

inline constexpr FieldInfo kOtherFields[] = {
    Field<&Other::level>("level").Doc("Level."),
};

const Outer kOuterDefaults{};
const Other kOtherDefaults{};

Catalog TestCatalog() {
  return {MakeRoot("test", kOuterFields, &kOuterDefaults), MakeRoot("other", kOtherFields, &kOtherDefaults)};
}

Json::Value J(std::string_view text) {
  Json::Value value;
  std::string error;
  EXPECT_TRUE(ParseJson(text, &value, &error)) << error;
  return value;
}

class RegistryTest : public ::testing::Test {
protected:
  SetResult Store(const ValueSet& values, Stage stage) { return Set(index_, kOuterFields, &outer_, values, stage); }
  ValueSet Load(bool non_default_only) const { return Get(index_, kOuterFields, &outer_, non_default_only); }

  Outer outer_;
  const Index index_{TestCatalog()};
};

TEST_F(RegistryTest, SetsEveryKindOfFieldAtCreation) {
  const SetResult result = Store({{"test.count", J("600")},
                                  {"test.flag", J("true")},
                                  {"test.color", J("\"green\"")},
                                  {"test.ids", J("[1, 2]")},
                                  {"test.size", J("4")},
                                  {"test.period_ns", J("6000000000")},
                                  {"test.inner.scale", J("0.25")},
                                  {"test.inner.name", J("\"b\"")}},
                                 Stage::kCreate);
  ASSERT_TRUE(result.error.empty()) << result.error;
  EXPECT_EQ(outer_.count.Get(), 600);
  EXPECT_TRUE(outer_.flag);
  EXPECT_EQ(outer_.color, Color::kGreen);
  EXPECT_EQ(outer_.ids, (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(outer_.size, 4u);
  EXPECT_EQ(outer_.period_ns.Get(), 6'000'000'000);
  EXPECT_FLOAT_EQ(outer_.inner.scale.Get(), 0.25f);
  EXPECT_EQ(outer_.inner.name, "b");
  EXPECT_EQ(result.applied.size(), 8u);
}

TEST_F(RegistryTest, StopsAtTheFirstInvalidKeyAndKeepsTheKeysBeforeIt) {
  const SetResult result =
      Store({{"test.count", J("600")}, {"test.size", J("-1")}, {"test.flag", J("true")}}, Stage::kCreate);
  EXPECT_EQ(result.error, "test.size: must be a non-negative integer");
  EXPECT_EQ(result.applied, std::vector<std::string>{"test.count"});
  EXPECT_EQ(outer_.count.Get(), 600);
  EXPECT_FALSE(outer_.flag);
  EXPECT_EQ(Describe(result), "test.size: must be a non-negative integer. Applied before it: test.count");
}

TEST_F(RegistryTest, RejectsBadValues) {
  const std::pair<const char*, const char*> cases[] = {
      {"test.count", "3000"},       // out of its range
      {"test.count", "1.5"},        // not an integer
      {"test.count", "\"600\""},    // a string, not a number
      {"test.flag", "1"},           // not a bool
      {"test.color", "\"blue\""},   // not a name of the enum
      {"test.ids", "[1, \"x\"]"},   // not all integers
      {"test.inner.scale", "2"},    // out of its range
      {"test.size", "5000000000"},  // does not fit uint32_t
  };
  for (const auto& [key, value] : cases) {
    const SetResult result = Store({{key, J(value)}}, Stage::kCreate);
    EXPECT_FALSE(result.error.empty()) << key << " = " << value;
  }
  EXPECT_EQ(outer_.count.Get(), 450);
}

TEST_F(RegistryTest, RejectsUnknownKeysEverywhere) {
  EXPECT_EQ(Store({{"test.counts", J("600")}}, Stage::kCreate).error, "test.counts: unknown key");
  EXPECT_EQ(Store({{"tset.count", J("600")}}, Stage::kCreate).error, "tset.count: unknown key");
  EXPECT_EQ(Store({{"count", J("600")}}, Stage::kCreate).error, "count: unknown key");
  EXPECT_EQ(Store({{"test.derived", J("1")}}, Stage::kCreate).error, "test.derived: unknown key");
}

TEST_F(RegistryTest, AllowsOnlyDynamicKeysWhileRunning) {
  EXPECT_TRUE(Store({{"test.count", J("700")}}, Stage::kRunning).error.empty());
  EXPECT_EQ(outer_.count.Get(), 700);
  EXPECT_EQ(Store({{"test.flag", J("true")}}, Stage::kRunning).error,
            "test.flag: set at start; it cannot change while the object runs");
  EXPECT_FALSE(outer_.flag);
}

TEST_F(RegistryTest, SkipsOtherComponentsAtCreationAndRejectsThemWhileRunning) {
  const SetResult created = Store({{"other.level", J("2")}, {"test.count", J("600")}}, Stage::kCreate);
  EXPECT_TRUE(created.error.empty());
  EXPECT_EQ(created.skipped, std::vector<std::string>{"other.level"});
  EXPECT_EQ(created.applied, std::vector<std::string>{"test.count"});
  EXPECT_EQ(Store({{"other.level", J("2")}}, Stage::kRunning).error,
            "other.level: belongs to other, not to this object");
  // A misspelled key of another component is still caught.
  EXPECT_EQ(Store({{"other.levl", J("2")}}, Stage::kCreate).error, "other.levl: unknown key");
}

TEST_F(RegistryTest, GetsLiveValuesAndNonDefaults) {
  ASSERT_TRUE(Store({{"test.count", J("600")}, {"test.inner.scale", J("0.02")}}, Stage::kCreate).error.empty());
  const ValueSet all = Load(false);
  EXPECT_EQ(all.size(), 8u);  // only this object's root; other.level belongs to another component
  const ValueSet changed = Load(true);
  ASSERT_EQ(changed.size(), 2u);
  EXPECT_EQ(changed[0].first, "test.count");
  EXPECT_EQ(changed[1].first, "test.inner.scale");
  EXPECT_EQ(WriteJson(changed[1].second), "0.02");  // a float reads back as written, not 0.0199999995
}

TEST_F(RegistryTest, FloatsReadBackAsWritten) {
  ASSERT_TRUE(Store({{"test.inner.scale", J("0.68")}}, Stage::kCreate).error.empty());
  for (const auto& [key, value] : Load(false)) {
    if (key == "test.inner.scale") {
      EXPECT_EQ(WriteJson(value), "0.68");  // not 0.68000000000000005
    }
  }
}

TEST_F(RegistryTest, ReadersSeeWholeValuesWhileAWriterChangesThem) {
  std::atomic<bool> stop{false};
  std::atomic<bool> bad{false};
  std::thread reader([&] {
    while (!stop.load()) {
      const int64_t period = outer_.period_ns.Get();
      if (period != 5'000'000'000 && period != 7'000'000'000) {
        bad = true;
      }
    }
  });
  for (int i = 0; i < 2000; ++i) {
    const char* value = i % 2 == 0 ? "7000000000" : "5000000000";
    ASSERT_TRUE(Store({{"test.period_ns", J(value)}}, Stage::kRunning).error.empty());
  }
  stop = true;
  reader.join();
  EXPECT_FALSE(bad.load());
}

TEST(ParamTest, ReadingAllocatesNothing) {
  const Outer outer;
  allocations = 0;
  counting = true;
  int64_t sum = 0;
  for (int i = 0; i < 1000; ++i) {
    sum += outer.count.Get() + outer.period_ns.Get();
  }
  counting = false;
  EXPECT_EQ(allocations.load(), 0);
  EXPECT_GT(sum, 0);
}

TEST(IndexTest, RejectsDuplicateKeys) {
  const Catalog catalog = {MakeRoot("test", kOuterFields, &kOuterDefaults),
                           MakeRoot("test", kOuterFields, &kOuterDefaults)};
  EXPECT_THROW(BuildIndex(catalog), std::logic_error);
}

TEST(ValueSetTest, FlattensNestedAndFlatJson) {
  ValueSet nested;
  ValueSet flat;
  std::string error;
  ASSERT_TRUE(Flatten(J(R"({"test": {"count": 600, "inner": {"name": "b"}}})"), &nested, &error)) << error;
  ASSERT_TRUE(Flatten(J(R"({"test.count": 600, "test.inner.name": "b"})"), &flat, &error)) << error;
  EXPECT_EQ(nested, flat);
  EXPECT_FALSE(Flatten(J("[1]"), &flat, &error));
}

TEST(ValueSetTest, LaterLayersWin) {
  ValueSet values = {{"a", Json::Value(1)}, {"b", Json::Value(2)}};
  Merge(&values, {{"b", Json::Value(3)}, {"c", Json::Value(4)}});
  const ValueSet expected = {{"a", Json::Value(1)}, {"b", Json::Value(3)}, {"c", Json::Value(4)}};
  EXPECT_EQ(values, expected);
  EXPECT_EQ(WriteJson(ToFlatJson(values)), R"({"a":1,"b":3,"c":4})");
}

TEST(ResolverTest, ParsesSetValuesByTheKeysType) {
  const std::vector<Entry> index = BuildIndex(TestCatalog());
  std::string key;
  Json::Value value;
  std::string error;
  ASSERT_TRUE(ParseSet(index, "test.color=green", &key, &value, &error)) << error;
  EXPECT_EQ(value, Json::Value("green"));
  ASSERT_TRUE(ParseSet(index, "test.inner.name=x y", &key, &value, &error)) << error;
  EXPECT_EQ(value, Json::Value("x y"));
  ASSERT_TRUE(ParseSet(index, "test.count=600", &key, &value, &error)) << error;
  EXPECT_EQ(value, Json::Value(600));
  ASSERT_TRUE(ParseSet(index, "test.flag=true", &key, &value, &error)) << error;
  EXPECT_EQ(value, Json::Value(true));
  EXPECT_FALSE(ParseSet(index, "test.nope=1", &key, &value, &error));
  EXPECT_FALSE(ParseSet(index, "test.count", &key, &value, &error));
  // A typo after a value is an error, not the value before it.
  EXPECT_FALSE(ParseSet(index, "test.flag=truee", &key, &value, &error));
  EXPECT_FALSE(ParseSet(index, "test.count=1 2", &key, &value, &error));
  ASSERT_TRUE(ParseSet(index, "test.count= 7 ", &key, &value, &error)) << error;
  EXPECT_EQ(value, Json::Value(7));
}

TEST(ResolverTest, AppliesEveryLayerInOrder) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "cuvslam_params_resolver_test";
  std::filesystem::create_directories(dir);
  const auto write = [&](const char* name, const char* text) {
    std::ofstream(dir / name) << text;
    return (dir / name).string();
  };
  Sources sources;
  sources.edex = write("seq.edex", R"([{"version": "0.9", "params": {"test": {"count": 100, "size": 5}}}])");
  sources.cfg = write("seq.cfg", R"({"use_cuda": false, "params": {"test.count": 200, "test.flag": true}})");
  sources.profiles = {write("a.json", R"({"test.count": 300})"), write("b.json", R"({"test": {"size": 6}})")};
  sources.sets = {"test.count=400", "test.color=green"};

  ValueSet values;
  std::string error;
  ASSERT_TRUE(Resolve(TestCatalog(), sources, &values, &error)) << error;
  const ValueSet expected = {{"test.count", Json::Value(400)},
                             {"test.size", Json::Value(6)},
                             {"test.flag", Json::Value(true)},
                             {"test.color", Json::Value("green")}};
  EXPECT_EQ(values, expected);

  sources.profiles.push_back(write("bad.json", R"({"test.cont": 1})"));
  EXPECT_FALSE(Resolve(TestCatalog(), sources, &values, &error));
  EXPECT_NE(error.find("test.cont: unknown key"), std::string::npos) << error;
  std::filesystem::remove_all(dir);
}

struct SharedOptions {
  bool use_gpu = true;
  int32_t start_frame = 0;
};
inline constexpr FieldInfo kSharedOptionsFields[] = {
    Field<&SharedOptions::use_gpu>("use_gpu").Doc("Use the GPU"),
    Field<&SharedOptions::start_frame>("start_frame").Range(0, 1000000).Doc("First frame"),
};

struct ToolOptions {
  std::string edex;
  double max_fps = 0;
  bool verbose = false;
  SharedOptions shared;
};
inline constexpr FieldInfo kToolOptionsFields[] = {
    Field<&ToolOptions::edex>("edex").Doc("Input file"),
    Field<&ToolOptions::max_fps>("max_fps").Doc("Throttle"),
    Field<&ToolOptions::verbose>("verbose").Doc("Print more"),
    Group<&ToolOptions::shared>("", kSharedOptionsFields),
};
static_assert(FieldCount<ToolOptions>() == std::size(kToolOptionsFields));

std::string Help(std::string_view subtree) { return "params of " + std::string(subtree); }

// Parses `args` after the program name.
std::optional<int> Parse(std::vector<std::string> args, ToolOptions* options, CommandLine* params,
                         ParamsHelpFn params_help = Help) {
  args.insert(args.begin(), "tool");
  std::vector<const char*> argv;
  for (const std::string& arg : args) {
    argv.push_back(arg.c_str());
  }
  return ParseCommandLine(static_cast<int>(argv.size()), argv.data(), "Usage: tool", kToolOptionsFields, options,
                          params, params_help);
}

TEST(CommandLineTest, ParsesOptionsAndParameterFlags) {
  ToolOptions options;
  CommandLine params;
  EXPECT_EQ(Parse({"--edex", "x.edex", "-max_fps=30.5", "--verbose", "--use_gpu=false", "-start_frame", "-0",
                   "--profile", "a.json", "--set=test.count=600", "-set", "test.flag=true"},
                  &options, &params),
            std::nullopt);
  EXPECT_EQ(options.edex, "x.edex");
  EXPECT_EQ(options.max_fps, 30.5);
  EXPECT_TRUE(options.verbose);
  EXPECT_FALSE(options.shared.use_gpu);
  EXPECT_EQ(options.shared.start_frame, 0);
  EXPECT_EQ(params.profiles, std::vector<std::string>{"a.json"});
  EXPECT_EQ(params.sets, (std::vector<std::string>{"test.count=600", "test.flag=true"}));
}

TEST(CommandLineTest, RejectsWhatItCannotParse) {
  for (const std::vector<std::string>& args :
       std::vector<std::vector<std::string>>{{"--edx=x"}, {"--max_fps", "fast"}, {"--start_frame=-1"}, {"--edex"}}) {
    ToolOptions options;
    CommandLine params;
    EXPECT_EQ(Parse(args, &options, &params), std::optional<int>(1)) << args[0];
  }
  // Arguments that are not flags are the tool's to check; without a CommandLine they are errors. A bool flag takes a
  // true or false that follows it, so that is not an argument.
  ToolOptions with_arguments;
  CommandLine arguments;
  EXPECT_EQ(Parse({"x.edex", "--verbose", "false", "y"}, &with_arguments, &arguments), std::nullopt);
  EXPECT_EQ(arguments.arguments, (std::vector<std::string>{"x.edex", "y"}));
  EXPECT_FALSE(with_arguments.verbose);
  EXPECT_EQ(Parse({"--verbose", "x.edex"}, &with_arguments, &arguments), std::nullopt);
  EXPECT_TRUE(with_arguments.verbose);
  ToolOptions without_arguments;
  EXPECT_EQ(Parse({"x.edex"}, &without_arguments, nullptr, nullptr), std::optional<int>(1));
  // Without a help function the tool takes no library parameters.
  ToolOptions options;
  CommandLine params;
  EXPECT_EQ(Parse({"--set", "test.count=1"}, &options, &params, nullptr), std::optional<int>(1));
}

TEST(CommandLineTest, HelpListsTheDefaults) {
  ToolOptions options;
  options.shared.start_frame = 7;
  CommandLine params;
  EXPECT_EQ(Parse({"--edex=x", "--help"}, &options, &params), std::optional<int>(0));
  EXPECT_EQ(options.edex, "");  // --help returns before any option is stored
  const std::string help = OptionsHelp(kToolOptionsFields, std::size(kToolOptionsFields), &options);
  EXPECT_NE(help.find("--start_frame (int, default 7, range [0, 1000000])"), std::string::npos) << help;
  EXPECT_NE(help.find("--use_gpu (bool, default true)"), std::string::npos) << help;
  EXPECT_EQ(Parse({"--help-params", "odometry.sof"}, &options, &params), std::optional<int>(0));
}

TEST(SchemaTest, DescribesEveryParameter) {
  const Json::Value schema = ExportSchema(TestCatalog());
  EXPECT_EQ(schema.size(), 9u);  // 8 keys of Outer, 1 of Other; the derived fields are not keys
  const Json::Value& count = schema["test.count"];
  EXPECT_EQ(count["type"], Json::Value("int"));
  EXPECT_EQ(count["default"], Json::Value(450));
  EXPECT_EQ(count["min"], Json::Value(50));
  EXPECT_EQ(count["max"], Json::Value(2000));
  EXPECT_EQ(WriteJson(count["recommended"]), "[200,1000]");
  EXPECT_EQ(count["tier"], Json::Value("public"));
  EXPECT_EQ(count["dynamic"], Json::Value(true));
  EXPECT_EQ(count["doc"], Json::Value("Tracks."));
  EXPECT_EQ(schema["test.flag"]["type"], Json::Value("bool"));
  EXPECT_EQ(schema["test.flag"]["dynamic"], Json::Value(false));
  EXPECT_FALSE(schema["test.flag"].isMember("min"));
  EXPECT_EQ(WriteJson(schema["test.color"]["values"]), R"(["red","green"])");
  EXPECT_EQ(schema["test.size"]["unit"], Json::Value("frames"));
  EXPECT_EQ(schema["test.size"]["effect"], Json::Value("Bigger: slower."));
  EXPECT_EQ(schema["test.inner.scale"]["type"], Json::Value("float"));
  EXPECT_FALSE(schema.isMember("test.derived"));
  EXPECT_NE(HelpText(TestCatalog(), "test.inner").find("test.inner.scale (float, default 0.5"), std::string::npos);
}

}  // namespace test::params
