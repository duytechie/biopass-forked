#include "ui_ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spdlog/spdlog.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace biopass {

namespace {

using Clock = std::chrono::steady_clock;

int msUntil(Clock::time_point deadline) {
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
  if (left.count() <= 0) {
    return 0;
  }
  return static_cast<int>(std::min<std::chrono::milliseconds::rep>(left.count(), 60000));
}

std::string jsonStringArray(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    out.push_back('"');
    out += jsonEscape(items[i]);
    out.push_back('"');
  }
  out.push_back(']');
  return out;
}

void skipWs(const std::string& s, size_t& pos) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
    ++pos;
  }
}

// Reads a JSON string starting at `pos` (pointing at '"') into `out`.
bool readJsonString(const std::string& s, size_t& pos, std::string& out) {
  if (pos >= s.size() || s[pos] != '"') {
    return false;
  }
  ++pos;
  out.clear();
  while (pos < s.size()) {
    const char c = s[pos++];
    if (c == '"') {
      return true;
    }
    if (c == '\\') {
      if (pos >= s.size()) {
        return false;
      }
      const char esc = s[pos++];
      switch (esc) {
        case '"':
        case '\\':
        case '/':
          out.push_back(esc);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u':
          if (pos + 4 > s.size()) {
            return false;
          }
          pos += 4;
          out.push_back('?');
          break;
        default:
          return false;
      }
      continue;
    }
    if (static_cast<unsigned char>(c) < 0x20) {
      return false;
    }
    out.push_back(c);
  }
  return false;
}

// Skips one flat JSON scalar, string, array, or object value (depth-limited).
bool skipJsonValue(const std::string& s, size_t& pos, int depth) {
  if (depth > 8) {
    return false;
  }
  skipWs(s, pos);
  if (pos >= s.size()) {
    return false;
  }
  const char c = s[pos];
  if (c == '"') {
    std::string ignored;
    return readJsonString(s, pos, ignored);
  }
  if (c == '{') {
    ++pos;
    skipWs(s, pos);
    if (pos < s.size() && s[pos] == '}') {
      ++pos;
      return true;
    }
    while (pos < s.size()) {
      skipWs(s, pos);
      std::string key;
      if (!readJsonString(s, pos, key)) {
        return false;
      }
      skipWs(s, pos);
      if (pos >= s.size() || s[pos] != ':') {
        return false;
      }
      ++pos;
      if (!skipJsonValue(s, pos, depth + 1)) {
        return false;
      }
      skipWs(s, pos);
      if (pos >= s.size()) {
        return false;
      }
      if (s[pos] == '}') {
        ++pos;
        return true;
      }
      if (s[pos] != ',') {
        return false;
      }
      ++pos;
    }
    return false;
  }
  if (c == '[') {
    ++pos;
    skipWs(s, pos);
    if (pos < s.size() && s[pos] == ']') {
      ++pos;
      return true;
    }
    while (pos < s.size()) {
      if (!skipJsonValue(s, pos, depth + 1)) {
        return false;
      }
      skipWs(s, pos);
      if (pos >= s.size()) {
        return false;
      }
      if (s[pos] == ']') {
        ++pos;
        return true;
      }
      if (s[pos] != ',') {
        return false;
      }
      ++pos;
    }
    return false;
  }
  // Literal (true/false/null) or number.
  const size_t start = pos;
  while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && s[pos] != ' ' &&
         s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') {
    ++pos;
  }
  return pos > start;
}

bool extractLine(std::string& buf, std::string& line) {
  const size_t nl = buf.find('\n');
  if (nl == std::string::npos) {
    return false;
  }
  line = buf.substr(0, nl);
  buf.erase(0, nl + 1);
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  return true;
}

}  // namespace

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char hex[7];
          std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
          out += hex;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

UiAction parseUiAction(const std::string& line) {
  size_t pos = 0;
  skipWs(line, pos);
  if (pos >= line.size() || line[pos] != '{') {
    return UiAction::Invalid;
  }
  ++pos;
  skipWs(line, pos);
  if (pos >= line.size() || line[pos] == '}') {
    return UiAction::Invalid;
  }

  std::string action;
  bool found_action = false;
  while (pos < line.size()) {
    skipWs(line, pos);
    std::string key;
    if (!readJsonString(line, pos, key)) {
      return UiAction::Invalid;
    }
    skipWs(line, pos);
    if (pos >= line.size() || line[pos] != ':') {
      return UiAction::Invalid;
    }
    ++pos;
    skipWs(line, pos);
    if (key == "action") {
      if (!readJsonString(line, pos, action)) {
        return UiAction::Invalid;
      }
      found_action = true;
    } else {
      if (!skipJsonValue(line, pos, 0)) {
        return UiAction::Invalid;
      }
    }
    skipWs(line, pos);
    if (pos >= line.size()) {
      return UiAction::Invalid;
    }
    if (line[pos] == '}') {
      ++pos;
      break;
    }
    if (line[pos] != ',') {
      return UiAction::Invalid;
    }
    ++pos;
  }
  skipWs(line, pos);
  if (pos != line.size() || !found_action) {
    return UiAction::Invalid;
  }

  if (action == "activate") {
    return UiAction::Activate;
  }
  if (action == "skip") {
    return UiAction::Skip;
  }
  if (action == "cancel") {
    return UiAction::Cancel;
  }
  return UiAction::Invalid;
}

UiIpcClient::~UiIpcClient() { close(); }

void UiIpcClient::close() {
  stopCancelWatch();
  std::lock_guard<std::mutex> lock(send_mutex_);
  sock_fd_.reset();
  send_failed_.store(false);
  read_buf_.clear();
}

UiConnectResult UiIpcClient::connect(uid_t target_uid, const UiIpcRoot& root,
                                     std::chrono::milliseconds connect_timeout) {
  close();
  cancel_requested_.store(false);
  signal(SIGPIPE, SIG_IGN);

  if (root.socket_name.empty() || root.socket_name.find('/') != std::string::npos ||
      root.socket_name == "." || root.socket_name == "..") {
    return UiConnectResult::Rejected;
  }

  // 1. Verify root-owned /run/biopass (and every parent from root.base down).
  UniqueFd base_dir(openOwnedPath(root.base, root.rel, root.root_owner, /*create_last=*/0));
  if (!base_dir.ok()) {
    const int err = errno;
    if (err == ENOENT) {
      return UiConnectResult::Unavailable;
    }
    spdlog::warn("UiIpc: rejected runtime directory {}/{}: errno={}", root.base, root.rel, err);
    return UiConnectResult::Rejected;
  }

  // 2. Verify /run/biopass/<uid> is a non-symlink directory owned by target_uid
  //    and not group/other writable. Note: on Linux, O_DIRECTORY | O_NOFOLLOW
  //    on a symlink returns ENOTDIR (or ELOOP), so only ENOENT is Unavailable.
  UniqueFd user_dir(
      openDirAt(base_dir.get(), std::to_string(target_uid), /*create=*/false, 0700, target_uid));
  if (!user_dir.ok()) {
    const int err = errno;
    if (err == ENOENT) {
      return UiConnectResult::Unavailable;
    }
    spdlog::warn("UiIpc: rejected user runtime directory for uid {}: errno={}", target_uid, err);
    return UiConnectResult::Rejected;
  }

  // 3. Pin ui.sock without following symlinks and verify inode type + owner.
  UniqueFd sock_inode(
      openat(user_dir.get(), root.socket_name.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC));
  if (!sock_inode.ok()) {
    const int err = errno;
    if (err == ENOENT) {
      return UiConnectResult::Unavailable;
    }
    spdlog::warn("UiIpc: rejected socket path for uid {}: errno={}", target_uid, err);
    return UiConnectResult::Rejected;
  }
  struct stat st{};
  if (fstat(sock_inode.get(), &st) != 0 || !S_ISSOCK(st.st_mode) || st.st_uid != target_uid) {
    spdlog::warn("UiIpc: socket inode check failed for uid {}", target_uid);
    return UiConnectResult::Rejected;
  }

  // 4. Connect to the pinned socket inode through /proc/self/fd/<opath_fd>.
  UniqueFd sock(::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
  if (!sock.ok()) {
    return UiConnectResult::Unavailable;
  }

  const std::string proc_path = "/proc/self/fd/" + std::to_string(sock_inode.get());
  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (proc_path.size() >= sizeof(addr.sun_path)) {
    return UiConnectResult::Rejected;
  }
  std::memcpy(addr.sun_path, proc_path.c_str(), proc_path.size() + 1);

  int rc = ::connect(sock.get(), reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr));
  if (rc < 0 && errno == EINPROGRESS) {
    const auto deadline = Clock::now() + connect_timeout;
    for (;;) {
      const int left = msUntil(deadline);
      struct pollfd pfd{sock.get(), POLLOUT, 0};
      const int pr = ::poll(&pfd, 1, left);
      if (pr < 0 && errno == EINTR) {
        continue;
      }
      if (pr <= 0) {
        return UiConnectResult::Unavailable;
      }
      int so_err = 0;
      socklen_t so_len = sizeof(so_err);
      if (getsockopt(sock.get(), SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
        return UiConnectResult::Unavailable;
      }
      rc = 0;
      break;
    }
  }
  if (rc < 0) {
    return UiConnectResult::Unavailable;
  }

  // 5. Kernel-verified listener UID check (defense in depth).
  struct ucred cred{};
  socklen_t cred_len = sizeof(cred);
  if (getsockopt(sock.get(), SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
      cred_len != sizeof(cred) || cred.uid != target_uid) {
    spdlog::warn("UiIpc: peer credential mismatch (expected uid {}, got {})", target_uid, cred.uid);
    return UiConnectResult::Rejected;
  }

  sock_fd_ = std::move(sock);
  return UiConnectResult::Connected;
}

bool UiIpcClient::sendLine(const std::string& json_line, std::chrono::milliseconds write_timeout) {
  std::lock_guard<std::mutex> lock(send_mutex_);
  if (!sock_fd_.ok() || send_failed_.load()) {
    return false;
  }

  std::string payload;
  payload.reserve(json_line.size() + 1);
  for (char c : json_line) {
    if (c != '\n' && c != '\r') {
      payload.push_back(c);
    }
  }
  payload.push_back('\n');

  const auto deadline = Clock::now() + write_timeout;
  const char* p = payload.data();
  size_t remaining = payload.size();
  while (remaining > 0) {
    const ssize_t n = ::send(sock_fd_.get(), p, remaining, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (n > 0) {
      p += n;
      remaining -= static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      const int left = msUntil(deadline);
      if (left <= 0) {
        send_failed_.store(true);
        return false;
      }
      struct pollfd pfd{sock_fd_.get(), POLLOUT, 0};
      const int pr = ::poll(&pfd, 1, left);
      if (pr < 0 && errno == EINTR) {
        continue;
      }
      if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        send_failed_.store(true);
        return false;
      }
      continue;
    }
    send_failed_.store(true);
    return false;
  }
  return true;
}

bool UiIpcClient::sendPending(uid_t uid, const std::string& username, const std::string& service,
                              const std::vector<std::string>& methods, bool require_trigger,
                              uint32_t timeout_ms) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"pending\",\"uid\":" + std::to_string(uid) + ",\"username\":\"" +
                    jsonEscape(username) + "\",\"service\":\"" + jsonEscape(service) +
                    "\",\"methods\":" + jsonStringArray(methods) +
                    ",\"require_trigger\":" + (require_trigger ? "true" : "false") +
                    ",\"timeout_ms\":" + std::to_string(timeout_ms) + "}";
  return sendLine(msg);
}

bool UiIpcClient::sendScanning(const std::string& service,
                               const std::vector<std::string>& methods) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"scanning\",\"service\":\"" + jsonEscape(service) +
                    "\",\"methods\":" + jsonStringArray(methods) + "}";
  return sendLine(msg);
}

bool UiIpcClient::sendStatus(const std::string& level, const std::string& message) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"status\",\"level\":\"" + jsonEscape(level) + "\",\"message\":\"" +
                    jsonEscape(message) + "\"}";
  return sendLine(msg);
}

bool UiIpcClient::sendSuccess(const std::string& username, const std::string& service) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"success\",\"username\":\"" + jsonEscape(username) +
                    "\",\"service\":\"" + jsonEscape(service) + "\"}";
  return sendLine(msg);
}

bool UiIpcClient::sendFailure(const std::string& service, const std::string& reason) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"failure\",\"service\":\"" + jsonEscape(service) +
                    "\",\"reason\":\"" + jsonEscape(reason) + "\"}";
  return sendLine(msg);
}

bool UiIpcClient::sendCancelled(const std::string& service, const std::string& reason) {
  std::string msg = "{\"version\":" + std::to_string(kUiIpcProtocolVersion) +
                    ",\"event\":\"cancelled\",\"service\":\"" + jsonEscape(service) +
                    "\",\"reason\":\"" + jsonEscape(reason) + "\"}";
  return sendLine(msg);
}

UiAction UiIpcClient::waitForAction(Clock::time_point deadline) {
  if (!sock_fd_.ok()) {
    return UiAction::Disconnected;
  }

  for (;;) {
    std::string line;
    while (extractLine(read_buf_, line)) {
      if (line.empty()) {
        continue;
      }
      const UiAction action = parseUiAction(line);
      if (action != UiAction::Invalid) {
        return action;
      }
      return UiAction::Invalid;
    }

    const int left = msUntil(deadline);
    if (left <= 0) {
      return UiAction::Timeout;
    }

    struct pollfd pfd{sock_fd_.get(), POLLIN, 0};
    const int pr = ::poll(&pfd, 1, left);
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      return UiAction::Disconnected;
    }
    if (pr == 0) {
      return UiAction::Timeout;
    }

    if ((pfd.revents & POLLIN) != 0) {
      char chunk[512];
      const ssize_t n = ::recv(sock_fd_.get(), chunk, sizeof(chunk), MSG_DONTWAIT);
      if (n > 0) {
        if (read_buf_.size() + static_cast<size_t>(n) > kMaxUiMessageBytes) {
          spdlog::warn("UiIpc: peer exceeded maximum line length");
          return UiAction::Disconnected;
        }
        read_buf_.append(chunk, static_cast<size_t>(n));
        continue;
      }
      if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
        continue;
      }
      return UiAction::Disconnected;
    }

    if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
      return UiAction::Disconnected;
    }
  }
}

void UiIpcClient::startCancelWatch(std::atomic<bool>& cancel_flag) {
  stopCancelWatch();
  if (!sock_fd_.ok()) {
    return;
  }
  if (::pipe2(wake_pipe_, O_NONBLOCK | O_CLOEXEC) != 0) {
    wake_pipe_[0] = -1;
    wake_pipe_[1] = -1;
    return;
  }

  const int sock = sock_fd_.get();
  const int wake_rd = wake_pipe_[0];
  watch_thread_ = std::thread([this, sock, wake_rd, &cancel_flag]() {
    auto handleBuffered = [&]() -> bool {
      std::string line;
      while (extractLine(read_buf_, line)) {
        if (line.empty()) {
          continue;
        }
        const UiAction action = parseUiAction(line);
        if (action == UiAction::Cancel || action == UiAction::Skip) {
          cancel_requested_.store(true);
          cancel_flag.store(true);
          return true;
        }
      }
      return false;
    };

    if (handleBuffered()) {
      return;
    }

    for (;;) {
      struct pollfd pfds[2] = {
          {sock, POLLIN, 0},
          {wake_rd, POLLIN, 0},
      };
      const int pr = ::poll(pfds, 2, -1);
      if (pr < 0) {
        if (errno == EINTR) {
          continue;
        }
        return;
      }
      if ((pfds[1].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
        return;
      }
      if ((pfds[0].revents & POLLIN) != 0) {
        char chunk[512];
        const ssize_t n = ::recv(sock, chunk, sizeof(chunk), MSG_DONTWAIT);
        if (n > 0) {
          if (read_buf_.size() + static_cast<size_t>(n) > kMaxUiMessageBytes) {
            return;
          }
          read_buf_.append(chunk, static_cast<size_t>(n));
          if (handleBuffered()) {
            return;
          }
          continue;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
          continue;
        }
        return;
      }
      if ((pfds[0].revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
        return;
      }
    }
  });
}

void UiIpcClient::stopCancelWatch() {
  if (wake_pipe_[1] >= 0) {
    const char byte = 'x';
    const ssize_t ignored = ::write(wake_pipe_[1], &byte, 1);
    (void)ignored;
  }
  if (watch_thread_.joinable()) {
    watch_thread_.join();
  }
  for (int& fd : wake_pipe_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
}

UiGateOutcome runUiGate(UiIpcClient& client, const UiGateConfig& gate, uid_t target_uid,
                        const std::string& username, const std::string& service,
                        const std::vector<std::string>& methods, Clock::time_point auth_deadline,
                        const UiIpcRoot& root) {
  if (!gate.enable) {
    return {UiGateDecision::Proceed, ""};
  }

  const bool require_trigger = serviceRequiresUiTrigger(gate, service);
  const UiConnectResult conn = client.connect(target_uid, root);
  if (conn != UiConnectResult::Connected) {
    if (!require_trigger) {
      return {UiGateDecision::Proceed, ""};
    }
    if (conn == UiConnectResult::Rejected) {
      return {UiGateDecision::Skip, "rejected"};
    }
    if (gate.no_ui_fallback == UiGateFallback::AutoStart) {
      spdlog::debug("UiGate: no UI listener attached, falling back to auto_start");
      return {UiGateDecision::Proceed, ""};
    }
    spdlog::debug("UiGate: no UI listener attached, returning PAM_IGNORE");
    return {UiGateDecision::Skip, "no_ui"};
  }

  const uint32_t wait_timeout_ms = require_trigger ? gate.timeout_ms : 0;
  if (!client.sendPending(target_uid, username, service, methods, require_trigger,
                          wait_timeout_ms)) {
    client.close();
    if (!require_trigger) {
      return {UiGateDecision::Proceed, ""};
    }
    return {UiGateDecision::Skip, "disconnected"};
  }

  if (!require_trigger) {
    return {UiGateDecision::Proceed, ""};
  }

  const Clock::time_point gate_deadline =
      std::min(auth_deadline, Clock::now() + std::chrono::milliseconds(gate.timeout_ms));
  const UiAction action = client.waitForAction(gate_deadline);
  switch (action) {
    case UiAction::Activate:
      return {UiGateDecision::Proceed, ""};
    case UiAction::Skip:
    case UiAction::Cancel:
      client.sendCancelled(service, "user_skip");
      client.close();
      return {UiGateDecision::Skip, "user_skip"};
    case UiAction::Timeout:
      client.sendCancelled(service, "timeout");
      client.close();
      return {UiGateDecision::Skip, "timeout"};
    case UiAction::Disconnected:
    case UiAction::Invalid:
      client.close();
      return {UiGateDecision::Skip, "disconnected"};
  }
  client.close();
  return {UiGateDecision::Skip, "disconnected"};
}

}  // namespace biopass
