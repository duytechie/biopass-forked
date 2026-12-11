# Apple Silicon (`apple-isp`) & 2D AI Anti-Spoofing Guide

Apple Silicon Macs running Linux (Asahi / Arch ARM) expose the FaceTime HD camera through the `apple-isp` V4L2 driver and have no IR camera. Biopass supports `apple-isp` directly over V4L2 and hardens 2D-only face unlock with multi-scale AI anti-spoofing and passive liveness checks.

## 1. Camera (`apple-isp`)

`apple-isp` is a platform ISP that outputs single-planar NV12/YUV frames and is not always enumerated by `libcamera`. Biopass handles this automatically:

- **Direct V4L2 fallback**: when `libcamera` reports no cameras or fails to start (for example inside a restricted `polkit-agent-helper` sandbox), Biopass opens the `apple-isp` `/dev/video*` capture node directly via V4L2 with NV12/NV21/YUV420 and Rec. 709 color conversion.
- **720p ISP capture**: non-USB platform/PCIe ISPs lift the USB 2.0 640×480 uncompressed cap to **1280×720**, preserving screen moiré and print-texture detail for 2D anti-spoofing.

Verify the camera node and supported formats:

```bash
v4l2-ctl --list-devices
camera_capture_test --list-devices
```

In Biopass **Configuration → Face → Camera Profiles**, select the `FaceTime HD Camera` device (saved by its stable `/dev/v4l/by-path/…` link) and set **IR Camera** to **None**.

## 2. 2D AI Anti-Spoofing (SilentFAS Ensemble + Passive Liveness)

Without an IR sensor, enable AI anti-spoofing using a two-model **Silent-Face-Anti-Spoofing** ensemble (`silentfas_2_7` + `silentfas_4_0`), which combines a tight face crop (2.7×) with a wide background/bezel crop (4.0×).

### Add the models

In **Models → Add model**, add two custom ONNX anti-spoofing models (Minivision 80×80 BGR 3-class models):

| Model | Type | Architecture |
| :--- | :--- | :--- |
| MiniFASNetV2 (2.7× crop) | `Anti-Spoofing` | `SilentFAS MiniFASNetV2 (2.7×)` (`silentfas_2_7`) |
| MiniFASNetV1SE (4.0× crop) | `Anti-Spoofing` | `SilentFAS MiniFASNetV1SE (4.0×)` (`silentfas_4_0`) |

### Configure the ensemble

In **Configuration → Face → Anti-Spoofing**:

1. Set **AI Model** to your `2.7×` model.
2. Set **Secondary (Ensemble) AI Model** to your `4.0×` model (stored in `methods.face.anti_spoofing.model.extra_model_ids`).
3. Set **Threshold** (lower = stricter; `0.40`–`0.55` is a typical starting range for SilentFAS ensembles, since spoof probability is `1 - P(real)`).
4. Save your configuration.

Equivalent `config.yaml` snippet:

```yaml
methods:
  face:
    anti_spoofing:
      enable: true
      model:
        model_id: silentfas-2-7
        extra_model_ids:
          - silentfas-4-0
        threshold: 0.5
```

### What runs in 2D-only mode

When AI anti-spoofing is enabled without an IR camera, Biopass automatically enforces:

- **Minimum face size**: at least 16% of frame height (and ≥64×80 px on real frames), rejecting distant phone-screen photos.
- **Multi-scale ensemble fusion**: fails closed if half or more models vote spoof, the mean spoof score reaches `threshold`, or any single scale spikes to `min(0.95, threshold + 0.15)`.
- **3-frame passive burst**: captures 3 frames spaced 80 ms apart, checks multi-frame consensus, and rejects frozen/static-image feeds when consecutive aligned face crops differ by less than `0.35` luma levels.

> **Tip (tuning):** enable **Debug Mode** in Configuration to log per-attempt `mean`, `max`, `diff`, and `static` values to `/var/log/biopass` and save rejected spoof crops for inspection.

> **Security note:** 2D RGB anti-spoofing significantly raises the bar against printed photos and phone-screen replays, but cannot match hardware IR depth/reflectance checks. Keep `pkexec` and `polkit-1` ignored unless you explicitly want face unlock for privileged prompts.

## 3. Arch Linux PAM & Polkit Setup

### PAM (`/etc/pam.d/system-auth`)

Arch configures PAM manually. Keep a root terminal open while editing `/etc/pam.d/system-auth`, place `libbiopass_pam.so` below `pam_systemd_home.so`, and bump `pam_systemd_home.so`'s `success=` jump count from `2` to `3` so it does not land on `pam_faillock.so authfail`:

```pam
auth       required                    pam_faillock.so      preauth
-auth      [success=3 default=ignore]  pam_systemd_home.so
auth       [success=2 default=ignore]  libbiopass_pam.so    authtok
auth       [success=1 default=bad]     pam_unix.so          try_first_pass nullok
auth       [default=die]               pam_faillock.so      authfail
```

Test in a new terminal with `sudo -k && sudo true`. See [PAM.md](PAM.md#arch-linux) for full details and keyring sync.

### Polkit (`polkit-agent-helper@.service`)

Polkit runs `polkit-agent-helper` in a restricted systemd sandbox that blocks `/dev/video*` and `libcamera` device access. To allow Biopass in desktop Polkit dialogs:

1. Create a systemd drop-in:
    ```bash
    sudo systemctl edit 'polkit-agent-helper@.service'
    ```
2. Add the device permissions (and optional debug log path):
    ```ini
    [Service]
    PrivateDevices=no
    DevicePolicy=auto
    DeviceAllow=char-video4linux rw
    DeviceAllow=char-media rw
    DeviceAllow=char-drm rw
    DeviceAllow=/dev/uinput rw

    # Optional: only needed when Debug Mode is enabled
    ReadWritePaths=-/var/log/biopass

    # Optional: only needed when strategy.ui_gate.enable is true (see docs/UiGate.md)
    ReadWritePaths=-/run/biopass
    ```
3. Reload systemd and restart Polkit:
    ```bash
    sudo systemctl daemon-reload
    sudo systemctl restart polkit.service
    ```
4. Remove `polkit-1` and `pkexec` from **Ignored Services** in Biopass only if you want face unlock for Polkit prompts, then verify with `pkexec id`.

See [Polkit.md](Polkit.md) for the security tradeoffs of allowing Biopass on Polkit actions.
