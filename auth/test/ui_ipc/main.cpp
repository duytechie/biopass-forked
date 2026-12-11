// Unit tests for core/ui_ipc.{h,cc}: Unix socket security checks (symlink,
// ownership, permissions, inode type, SO_PEERCRED), fast missing-UI fallback,
// pre-camera gate actions (activate / skip / timeout / disconnect), service
// routing, JSON escaping/parsing, and mid-scan cancel watching.

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "auth_config.h"
#include "status_reporter.h"
#include "ui_ipc.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

void expect(bool cond, const std::string& what) {
  std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", what.c_str());
  if (!cond) {
    g_failures++;
  }
}

long long msSince(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

struct TempDir {
  fs::path path;
  TempDir() {
    std::string tmpl = "/tmp/biopass_ui_ipc_test_XXXXXX";
    char* created = mkdtemp(tmpl.data());
    if (created != nullptr) {
      path = created;
      chmod(path.c_str(), 0755);
    }
  }
  ~TempDir() {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};

struct UnixServer {
  int fd = -1;
  std::string path;

  bool bindAndListen(const fs::path& sock_path) {
    path = sock_path.string();
    fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      return false;
    }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
      close();
      return false;
    }
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 4) != 0) {
      close();
      return false;
    }
    return true;
  }

  int acceptWithTimeout(int timeout_ms) const {
    struct pollfd pfd{fd, POLLIN, 0};
    if (::poll(&pfd, 1, timeout_ms) <= 0) {
      return -1;
    }
    return ::accept4(fd, nullptr, nullptr, SOCK_CLOEXEC);
  }

  void close() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  ~UnixServer() { close(); }
};

std::string readLineWithTimeout(int fd, int timeout_ms) {
  std::string out;
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  while (Clock::now() < deadline) {
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) {
      break;
    }
    struct pollfd pfd{fd, POLLIN, 0};
    const int pr = ::poll(&pfd, 1, static_cast<int>(left));
    if (pr <= 0) {
      break;
    }
    char ch = 0;
    const ssize_t n = ::recv(fd, &ch, 1, 0);
    if (n <= 0) {
      break;
    }
    if (ch == '\n') {
      return out;
    }
    out.push_back(ch);
  }
  return out;
}

bool writeAll(int fd, const std::string& data) {
  const char* p = data.data();
  size_t left = data.size();
  while (left > 0) {
    const ssize_t n = ::send(fd, p, left, MSG_NOSIGNAL);
    if (n <= 0) {
      return false;
    }
    p += n;
    left -= static_cast<size_t>(n);
  }
  return true;
}

biopass::UiIpcRoot makeRoot(const fs::path& base, uid_t owner) {
  biopass::UiIpcRoot root;
  root.base = base.string();
  root.rel = "biopass";
  root.root_owner = owner;
  root.socket_name = "ui.sock";
  return root;
}

void checkJsonHelpers() {
  expect(biopass::jsonEscape("a\"b\\c\nd\te") == "a\\\"b\\\\c\\nd\\te",
         "jsonEscape escapes quotes, backslashes, and control chars");
  expect(biopass::parseUiAction("{\"action\":\"activate\"}") == biopass::UiAction::Activate,
         "parseUiAction: activate");
  expect(biopass::parseUiAction(" { \"extra\" : [1, {\"k\":\"v\"}] , \"action\" : \"skip\" } ") ==
             biopass::UiAction::Skip,
         "parseUiAction: skip with extra fields and whitespace");
  expect(biopass::parseUiAction("{\"action\":\"cancel\"}") == biopass::UiAction::Cancel,
         "parseUiAction: cancel");
  expect(biopass::parseUiAction("{\"action\":\"unknown\"}") == biopass::UiAction::Invalid,
         "parseUiAction: unknown action -> Invalid");
  expect(biopass::parseUiAction("{\"other\":\"activate\"}") == biopass::UiAction::Invalid,
         "parseUiAction: missing action -> Invalid");
  expect(biopass::parseUiAction("not json") == biopass::UiAction::Invalid,
         "parseUiAction: non-json -> Invalid");
  expect(biopass::parseUiAction("{\"action\":\"activate\"} trailing") == biopass::UiAction::Invalid,
         "parseUiAction: trailing garbage -> Invalid");
}

void checkSecurityRejections() {
  const uid_t uid = geteuid();
  const std::string uid_str = std::to_string(uid);

  // Missing runtime dir -> Unavailable quickly.
  {
    TempDir tmp;
    biopass::UiIpcClient client;
    const auto start = Clock::now();
    const auto res = client.connect(uid, makeRoot(tmp.path, uid));
    expect(res == biopass::UiConnectResult::Unavailable, "missing runtime dir -> Unavailable");
    expect(msSince(start) < 200, "missing runtime dir fails fast");
  }

  // Group-writable user dir -> Rejected.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0770);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind server for perm test");
    biopass::UiIpcClient client;
    expect(client.connect(uid, makeRoot(tmp.path, uid)) == biopass::UiConnectResult::Rejected,
           "group-writable user dir -> Rejected");
  }

  // Symlink for ui.sock -> Rejected.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    const fs::path real_sock = tmp.path / "real.sock";
    expect(srv.bindAndListen(real_sock), "setup: bind target socket for symlink test");
    fs::create_symlink(real_sock, udir / "ui.sock");
    biopass::UiIpcClient client;
    expect(client.connect(uid, makeRoot(tmp.path, uid)) == biopass::UiConnectResult::Rejected,
           "symlink ui.sock -> Rejected");
  }

  // Symlink for <uid> directory -> Rejected.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path real_dir = tmp.path / "real_uid";
    fs::create_directories(bp);
    fs::create_directories(real_dir);
    chmod(bp.c_str(), 0755);
    chmod(real_dir.c_str(), 0700);
    fs::create_symlink(real_dir, bp / uid_str);
    UnixServer srv;
    expect(srv.bindAndListen(real_dir / "ui.sock"), "setup: bind in symlinked dir");
    biopass::UiIpcClient client;
    expect(client.connect(uid, makeRoot(tmp.path, uid)) == biopass::UiConnectResult::Rejected,
           "symlink <uid> dir -> Rejected");
  }

  // Regular file instead of socket -> Rejected.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    const int fd = open((udir / "ui.sock").c_str(), O_CREAT | O_WRONLY, 0600);
    if (fd >= 0) {
      close(fd);
    }
    biopass::UiIpcClient client;
    expect(client.connect(uid, makeRoot(tmp.path, uid)) == biopass::UiConnectResult::Rejected,
           "regular file ui.sock -> Rejected");
  }

  // Stale socket (nobody listening) -> Unavailable.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    {
      UnixServer srv;
      expect(srv.bindAndListen(udir / "ui.sock"), "setup: create then close socket");
    }
    biopass::UiIpcClient client;
    expect(client.connect(uid, makeRoot(tmp.path, uid)) == biopass::UiConnectResult::Unavailable,
           "stale socket with no listener -> Unavailable");
  }
}

void checkGateFlows() {
  const uid_t uid = geteuid();
  const std::string uid_str = std::to_string(uid);

  // Disabled gate does nothing.
  {
    biopass::UiGateConfig gate;
    gate.enable = false;
    biopass::UiIpcClient client;
    const auto out = biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                                        Clock::now() + std::chrono::seconds(5));
    expect(out.decision == biopass::UiGateDecision::Proceed && !client.isConnected(),
           "disabled gate -> Proceed without connecting");
  }

  // No-UI fallback: Ignore vs AutoStart vs Rejected.
  {
    TempDir tmp;
    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    gate.no_ui_fallback = biopass::UiGateFallback::Ignore;
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    expect(out.decision == biopass::UiGateDecision::Skip && out.reason == "no_ui",
           "no UI + Ignore fallback -> Skip(no_ui)");

    gate.no_ui_fallback = biopass::UiGateFallback::AutoStart;
    const auto out2 =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    expect(out2.decision == biopass::UiGateDecision::Proceed,
           "no UI + AutoStart fallback -> Proceed");

    // Unsafe dir must still Skip even when no_ui_fallback == AutoStart.
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0777);
    const auto out3 =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    expect(out3.decision == biopass::UiGateDecision::Skip && out3.reason == "rejected",
           "unsafe runtime dir + AutoStart fallback -> Skip(rejected)");
  }

  // Full activate flow + scanning + status observer + success.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind activate server");

    std::string pending_line;
    std::string scanning_line;
    std::string status_line;
    std::string success_line;
    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      pending_line = readLineWithTimeout(peer, 2000);
      writeAll(peer, "{\"action\":\"activate\"}\n");
      scanning_line = readLineWithTimeout(peer, 2000);
      status_line = readLineWithTimeout(peer, 2000);
      success_line = readLineWithTimeout(peer, 2000);
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    gate.timeout_ms = 5000;
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice\"1", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    expect(out.decision == biopass::UiGateDecision::Proceed && client.isConnected(),
           "activate flow -> Proceed + connected");
    client.sendScanning("sudo", {"face"});
    biopass::setStatusObserver([&client](const char* kind, const std::string& msg) {
      client.sendStatus(std::string(kind) == "ERROR" ? "error" : "info", msg);
    });
    biopass::reportInfo("Looking for you...");
    biopass::setStatusObserver(nullptr);
    client.sendSuccess("alice\"1", "sudo");
    client.close();
    server_thread.join();

    expect(pending_line.find("\"event\":\"pending\"") != std::string::npos &&
               pending_line.find("\"require_trigger\":true") != std::string::npos &&
               pending_line.find("\"username\":\"alice\\\"1\"") != std::string::npos &&
               pending_line.find("\"service\":\"sudo\"") != std::string::npos &&
               pending_line.find("\"methods\":[\"face\"]") != std::string::npos,
           "activate flow: pending event JSON");
    expect(scanning_line.find("\"event\":\"scanning\"") != std::string::npos,
           "activate flow: scanning event JSON");
    expect(status_line.find("\"event\":\"status\"") != std::string::npos &&
               status_line.find("\"message\":\"Looking for you...\"") != std::string::npos,
           "activate flow: status observer mirrored to UI");
    expect(success_line.find("\"event\":\"success\"") != std::string::npos,
           "activate flow: success event JSON");
  }

  // Skip flow.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind skip server");

    std::string cancelled_line;
    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      writeAll(peer, "{\"action\":\"skip\"}\n");
      cancelled_line = readLineWithTimeout(peer, 2000);
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"*"};
    gate.timeout_ms = 5000;
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "polkit-1", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    server_thread.join();
    expect(out.decision == biopass::UiGateDecision::Skip && out.reason == "user_skip",
           "skip flow -> Skip(user_skip)");
    expect(cancelled_line.find("\"event\":\"cancelled\"") != std::string::npos &&
               cancelled_line.find("\"reason\":\"user_skip\"") != std::string::npos,
           "skip flow: cancelled event sent");
  }

  // Timeout flow (bounded by auth_deadline for quick test).
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind timeout server");

    std::string cancelled_line;
    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      cancelled_line = readLineWithTimeout(peer, 2000);
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    gate.timeout_ms = 5000;
    biopass::UiIpcClient client;
    const auto start = Clock::now();
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           start + std::chrono::milliseconds(150), makeRoot(tmp.path, uid));
    const long long took = msSince(start);
    server_thread.join();
    expect(out.decision == biopass::UiGateDecision::Skip && out.reason == "timeout",
           "timeout flow -> Skip(timeout)");
    expect(took < 1000, "timeout flow returns promptly (" + std::to_string(took) + " ms)");
    expect(cancelled_line.find("\"reason\":\"timeout\"") != std::string::npos,
           "timeout flow: cancelled(timeout) sent");
  }

  // Disconnect & oversized message during pending.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind disconnect server");

    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    server_thread.join();
    expect(out.decision == biopass::UiGateDecision::Skip && out.reason == "disconnected",
           "peer disconnect during pending -> Skip(disconnected)");
  }

  // Oversized message without newline during pending -> Skip(disconnected).
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind oversized-line server");

    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      const std::string junk(biopass::kMaxUiMessageBytes + 128, 'A');
      writeAll(peer, junk);
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    server_thread.join();
    expect(out.decision == biopass::UiGateDecision::Skip && out.reason == "disconnected",
           "oversized line during pending -> Skip(disconnected)");
  }

  // Non-trigger service: sends pending(require_trigger=false) and proceeds without waiting.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind hud-only server");

    std::string pending_line;
    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      pending_line = readLineWithTimeout(peer, 2000);
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    biopass::UiIpcClient client;
    const auto start = Clock::now();
    const auto out = biopass::runUiGate(client, gate, uid, "alice", "gdm-password", {"face"},
                                        start + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    client.close();
    server_thread.join();
    expect(out.decision == biopass::UiGateDecision::Proceed && msSince(start) < 500,
           "non-trigger service proceeds immediately");
    expect(pending_line.find("\"require_trigger\":false") != std::string::npos &&
               pending_line.find("\"timeout_ms\":0") != std::string::npos,
           "non-trigger service sends pending with require_trigger=false");
  }
}

void checkCancelWatch() {
  const uid_t uid = geteuid();
  const std::string uid_str = std::to_string(uid);

  // Explicit cancel during scan sets cancel flag promptly.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind cancel-watch server");

    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      writeAll(peer, "{\"action\":\"activate\"}\n");
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      writeAll(peer, "{\"action\":\"cancel\"}\n");
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    biopass::UiIpcClient client;
    const auto out =
        biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                           Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    expect(out.decision == biopass::UiGateDecision::Proceed, "cancel watch: activated");

    std::atomic<bool> cancel{false};
    client.startCancelWatch(cancel);
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    while (!cancel.load() && Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    client.stopCancelWatch();
    server_thread.join();
    expect(cancel.load() && client.cancelRequested(),
           "cancel watch: mid-scan cancel sets flag and cancelRequested");
  }

  // Disconnect during scan does NOT set cancel flag.
  {
    TempDir tmp;
    const fs::path bp = tmp.path / "biopass";
    const fs::path udir = bp / uid_str;
    fs::create_directories(udir);
    chmod(bp.c_str(), 0755);
    chmod(udir.c_str(), 0700);
    UnixServer srv;
    expect(srv.bindAndListen(udir / "ui.sock"), "setup: bind disconnect-watch server");

    std::thread server_thread([&]() {
      const int peer = srv.acceptWithTimeout(2000);
      if (peer < 0) {
        return;
      }
      (void)readLineWithTimeout(peer, 2000);
      writeAll(peer, "{\"action\":\"activate\"}\n");
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      ::close(peer);
    });

    biopass::UiGateConfig gate;
    gate.enable = true;
    gate.trigger_services = {"sudo"};
    biopass::UiIpcClient client;
    (void)biopass::runUiGate(client, gate, uid, "alice", "sudo", {"face"},
                             Clock::now() + std::chrono::seconds(5), makeRoot(tmp.path, uid));
    std::atomic<bool> cancel{false};
    client.startCancelWatch(cancel);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    client.stopCancelWatch();
    server_thread.join();
    expect(!cancel.load() && !client.cancelRequested(),
           "cancel watch: peer disconnect mid-scan does not abort active scan");
  }
}

}  // namespace

int main() {
  checkJsonHelpers();
  checkSecurityRejections();
  checkGateFlows();
  checkCancelWatch();

  if (g_failures != 0) {
    std::printf("%d FAILED\n", g_failures);
    return 1;
  }
  std::printf("ALL PASS\n");
  return 0;
}
