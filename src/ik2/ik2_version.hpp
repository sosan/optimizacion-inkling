// src/ik2/ik2_version.hpp - what the engine reports about itself.
//
// The revision is injected by CMake (git rev-parse of the checkout the binary was built from), so a
// run on a GPU box can be tied to a commit without asking "which build is this again?".  The release
// ships a build-info.txt with the same value next to the binary.
//
// The qwen4 port version is the one a user has to read: the revision changes with every commit (docs,
// refactors), but the port version changes when the qwen4 half gains or loses a feature.  Bump it
// when that happens.
#ifndef IK2_BUILD_REVISION
#define IK2_BUILD_REVISION "unknown"
#endif

#include <string>

namespace ik2 {

/// The revision the binary was built from ("unknown" when the source was not a git checkout).
inline const char* build_revision() { return IK2_BUILD_REVISION; }

/// The qwen4 port's own version.  Bump when the port gains or loses a feature.
inline const char* qwen4_port_version() { return "0.9.0"; }

/// The one-line identity of a build: name, revision and the qwen4 port's own version.
inline std::string version_line() {
    return std::string("inkling-custom-engine ") + IK2_BUILD_REVISION + " (qwen4 port v" + qwen4_port_version() + ")";
}

}  // namespace ik2
