#pragma once

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "auth_config.h"
#include "secure_dir.h"

namespace biopass {

// Maximum size of a single newline-delimited JSON message from the UI peer.
inline constexpr size_t kMaxUiMessageBytes = 4096;

// Protocol version advertised on every helper -> UI event.
inline constexpr int kUiIpcProtocolVersion = 1;

// Default connect and non-blocking write timeouts so a stalled UI can never
// hang PAM authentication.
inline constexpr std::chrono::milliseconds kDefaultUiConnectTimeout{200};
inline constexpr std::chrono::milliseconds kDefaultUiWriteTimeout{100};

// Where the helper looks for the user's desktop UI socket:
//
//   /run/biopass/            0755 root:root (owned by root_owner, not g/o writable)
//   /run/biopass/<uid>/      0700 <uid>     (owned by target uid, not g/o writable)
//   /run/biopass/<uid>/ui.sock  Unix stream socket owned by <uid>
//
// Parameterized so unit tests can point at a temporary directory.
struct UiIpcRoot {
  std::string base = "/";
  std::string rel = "run/biopass";
  uid_t root_owner = 0;
  std::string socket_name = "ui.sock";
};

enum class UiConnectResult {
  Connected,
  // Runtime directory or socket is absent, or nobody is listening (ECONNREFUSED /
  // connect timeout). Normal in SSH, TTY, or headless sessions.
  Unavailable,
  // Ownership, permission, symlink, inode type, or SO_PEERCRED check failed.
  Rejected
};

enum class UiAction { Activate, Skip, Cancel, Timeout, Disconnected, Invalid };

enum class UiGateDecision { Proceed, Skip };

struct UiGateOutcome {
  UiGateDecision decision = UiGateDecision::Proceed;
  // Populated when decision == Skip ("user_skip", "timeout", "disconnected",
  // "no_ui", "rejected").
  std::string reason;
};

// Parses a single NDJSON command line from the UI peer (e.g.
// {"action":"activate"}). Exposed for unit tests.
UiAction parseUiAction(const std::string& line);

// Escapes a UTF-8 string for inclusion inside a JSON string literal.
std::string jsonEscape(const std::string& s);

// Root-safe Unix domain socket client for the user's desktop HUD plugin.
//
// Security invariants:
// - Never reads paths from $HOME or environment variables.
// - Walks /run/biopass -> <uid> without following symlinks and verifies directory
//   ownership/permissions at every step.
// - Pins ui.sock via openat(O_PATH | O_NOFOLLOW) + fstat(S_ISSOCK && uid == target)
//   and connects through /proc/self/fd/<opath_fd>, then verifies SO_PEERCRED.uid
//   == target_uid before sending or reading any bytes.
// - Non-blocking writes with MSG_NOSIGNAL and short timeouts: a wedged or dead UI
//   can never stall or kill biopass-helper.
class UiIpcClient {
 public:
  UiIpcClient() = default;
  ~UiIpcClient();

  UiIpcClient(const UiIpcClient&) = delete;
  UiIpcClient& operator=(const UiIpcClient&) = delete;

  UiConnectResult connect(uid_t target_uid, const UiIpcRoot& root = {},
                          std::chrono::milliseconds connect_timeout = kDefaultUiConnectTimeout);

  bool isConnected() const { return sock_fd_.ok() && !send_failed_.load(); }
  bool cancelRequested() const { return cancel_requested_.load(); }

  // Closes the connection after stopping any active cancel watcher thread.
  void close();

  // Sends one NDJSON line. Thread-safe; never blocks beyond `write_timeout`.
  bool sendLine(const std::string& json_line,
                std::chrono::milliseconds write_timeout = kDefaultUiWriteTimeout);

  bool sendPending(uid_t uid, const std::string& username, const std::string& service,
                   const std::vector<std::string>& methods, bool require_trigger,
                   uint32_t timeout_ms);
  bool sendScanning(const std::string& service, const std::vector<std::string>& methods);
  bool sendStatus(const std::string& level, const std::string& message);
  bool sendSuccess(const std::string& username, const std::string& service);
  bool sendFailure(const std::string& service, const std::string& reason);
  bool sendCancelled(const std::string& service, const std::string& reason);

  // Blocks until the UI sends an action, disconnects, or `deadline` passes.
  // Must not be called while startCancelWatch() is active.
  UiAction waitForAction(std::chrono::steady_clock::time_point deadline);

  // Watches the socket on a background thread during authentication. If the UI
  // sends {"action":"cancel"} or {"action":"skip"}, sets `cancel_flag` to true
  // and records cancelRequested(). A UI disconnect without an explicit cancel
  // does not abort an already-activated scan.
  void startCancelWatch(std::atomic<bool>& cancel_flag);
  void stopCancelWatch();

 private:
  UniqueFd sock_fd_;
  std::mutex send_mutex_;
  std::atomic<bool> send_failed_{false};
  std::atomic<bool> cancel_requested_{false};
  std::string read_buf_;

  int wake_pipe_[2] = {-1, -1};
  std::thread watch_thread_;
};

// Runs the pre-camera UI gate before any biometric hardware or AI model is
// opened. When `gate.enable` is false this is a no-op returning Proceed.
UiGateOutcome runUiGate(UiIpcClient& client, const UiGateConfig& gate, uid_t target_uid,
                        const std::string& username, const std::string& service,
                        const std::vector<std::string>& methods,
                        std::chrono::steady_clock::time_point auth_deadline,
                        const UiIpcRoot& root = {});

}  // namespace biopass
