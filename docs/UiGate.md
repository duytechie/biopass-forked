# UI Gate & Desktop HUD IPC Protocol

When enabled, `biopass-helper` pauses **before** opening the camera or loading AI models and performs a newline-delimited JSON (NDJSON) handshake over a Unix domain socket with a desktop UI listener (such as an Omarchy Face Unlock plugin).

This lets the user explicitly confirm authentication (for example by pressing `Space` to scan or `Esc` to fall back to a password immediately), preventing accidental authorization while looking at the screen and keeping the camera LED off until requested.

## Socket Layout & Security

```text
/run/biopass/               0755 root:root
/run/biopass/<uid>/         0700 <uid>:<gid>
/run/biopass/<uid>/ui.sock  Unix stream socket owned by <uid>
```

Because `biopass-helper` runs as `root` with a stripped environment (no `HOME` or `XDG_RUNTIME_DIR`), it never follows paths under `$HOME`:

1. `/`, `/run`, and `/run/biopass` must be non-symlink directories owned by `root` and not group- or world-writable.
2. `/run/biopass/<uid>` must be a non-symlink directory owned by the authenticating user's UID and not group- or world-writable.
3. `ui.sock` is pinned via `openat(O_PATH | O_NOFOLLOW)`, checked with `fstat` (`S_ISSOCK` and `st_uid == target_uid`), connected through `/proc/self/fd/<fd>`, and verified via kernel `SO_PEERCRED` (`cred.uid == target_uid`) before any byte is exchanged.

### Creating `/run/biopass/<uid>` with `tmpfiles.d`

Example `/etc/tmpfiles.d/biopass-ui.conf` (replace `1000` / `dtt` with your UID and username):

```text
d /run/biopass 0755 root root -
d /run/biopass/1000 0700 dtt dtt -
```

Apply immediately with:

```bash
sudo systemd-tmpfiles --create /etc/tmpfiles.d/biopass-ui.conf
```

### Polkit Sandbox Override

If Polkit prompts also use the UI gate, add `ReadWritePaths=-/run/biopass` to your `polkit-agent-helper@.service` drop-in (e.g. `/etc/systemd/system/polkit-agent-helper@.service.d/biopass.conf`, see [Polkit.md](Polkit.md)):

```ini
[Service]
ReadWritePaths=-/run/biopass
```

Then reload systemd and restart Polkit:

```bash
sudo systemctl daemon-reload
sudo systemctl restart polkit.service
```

### Installing the Rebuilt Helper Locally

After `make build-auth`, atomically install the helper binary without disturbing running PAM sessions:

```bash
sudo install -m 0755 -o root -g root auth/build/pam/biopass-helper /usr/bin/biopass-helper.new
sudo mv -f /usr/bin/biopass-helper.new /usr/bin/biopass-helper
```

When editing `/var/lib/biopass/users/<uid>/config.yaml` directly as root, update it in place so its `root:root` ownership and per-user read POSIX ACL (`user:<name>:r--`) remain intact.

## Configuration (`config.yaml`)

Under `strategy:` in `/var/lib/biopass/users/<uid>/config.yaml`:

```yaml
strategy:
  ui_gate:
    enable: true
    trigger_services:
      - sudo
      - polkit-1
      - pkexec
    timeout_ms: 15000
    no_ui_fallback: ignore
```

| Field | Default | Meaning |
| --- | --- | --- |
| `enable` | `false` | Enables connecting to `/run/biopass/<uid>/ui.sock`. When `false`, the helper never touches the socket. |
| `trigger_services` | `["sudo", "polkit-1", "pkexec"]` | Services that pause before opening the camera until the UI sends `activate`. `"*"` matches every non-ignored service; `[]` notifies the UI without pausing. |
| `timeout_ms` | `15000` | Wait limit (clamped to `1000..25000` ms) before emitting `cancelled(timeout)` and returning `PAM_IGNORE`. |
| `no_ui_fallback` | `ignore` | Behavior when a service requires a trigger but no UI listener is attached (`ENOENT`/`ECONNREFUSED`, e.g. SSH or TTY): `ignore` returns `PAM_IGNORE` immediately; `auto_start` proceeds directly to biometric auth. Unsafe directory/symlink/peer rejections always return `PAM_IGNORE`. |

## NDJSON Protocol (v1)

Every message is a single UTF-8 JSON object followed by `\n` (maximum incoming line size: 4096 bytes).

### Helper -> UI Events

1. **Pending** (sent immediately after connect):
   ```json
   {"version":1,"event":"pending","uid":1000,"username":"dtt","service":"sudo","methods":["face"],"require_trigger":true,"timeout_ms":15000}
   ```
2. **Scanning** (sent once the gate allows auth to proceed):
   ```json
   {"version":1,"event":"scanning","service":"sudo","methods":["face"]}
   ```
3. **Status** (live mirror of PAM status lines while scanning):
   ```json
   {"version":1,"event":"status","level":"info","message":"Looking for you..."}
   ```
4. **Terminal events** (one sent before closing the socket):
   - `{"version":1,"event":"success","username":"dtt","service":"sudo"}`
   - `{"version":1,"event":"failure","service":"sudo","reason":"no_match"}`
   - `{"version":1,"event":"cancelled","service":"sudo","reason":"user_skip"}`
     (`reason` is one of `user_skip`, `user_cancel`, `timeout`, `unavailable`).

### UI -> Helper Commands

- While `pending` (`require_trigger: true`):
  - `{"action":"activate"}\n` — open camera / start biometric authentication.
  - `{"action":"skip"}\n` (or `{"action":"cancel"}\n`) — exit immediately with `PAM_IGNORE` without touching the camera.
- While `scanning`:
  - `{"action":"cancel"}\n` (or `{"action":"skip"}\n`) — abort the in-flight scan immediately. Disconnecting the socket mid-scan without sending `cancel` does **not** abort an already-activated scan.
