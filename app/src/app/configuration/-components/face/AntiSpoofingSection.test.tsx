import { expect, test } from "bun:test";
import { renderToStaticMarkup } from "react-dom/server";
import { FormProvider, useForm } from "react-hook-form";
import type { BiopassConfig, Model } from "@/types/config";
import { AntiSpoofingSection } from "./AntiSpoofingSection";

const MODELS: Model[] = [
  {
    id: "silentfas-2-7",
    name: "SilentFAS 2.7x",
    task: "anti_spoofing",
    architecture: "silentfas_2_7",
    sha256: "a".repeat(64),
    source: "user",
    installed: true,
  },
  {
    id: "silentfas-4-0",
    name: "SilentFAS 4.0x",
    task: "anti_spoofing",
    architecture: "silentfas_4_0",
    sha256: "b".repeat(64),
    source: "user",
    installed: true,
  },
];

function makeConfig(enable: boolean, extraModelIds?: string[]): BiopassConfig {
  return {
    schema_version: 2,
    strategy: {
      debug: false,
      execution_mode: "parallel",
      order: ["face", "fingerprint"],
      ignore_services: ["polkit-1", "pkexec"],
      ui_gate: {
        enable: false,
        trigger_services: ["sudo", "polkit-1", "pkexec"],
        timeout_ms: 15000,
        no_ui_fallback: "ignore",
      },
    },
    methods: {
      face: {
        enable: true,
        retries: 5,
        retry_delay: 200,
        camera: null,
        camera_profiles: [],
        detection: { model_id: "yolov8n-face", threshold: 0.5 },
        recognition: { model_id: "edgeface-s-gamma-05", threshold: 0.5 },
        anti_spoofing: {
          enable,
          model: {
            model_id: "silentfas-2-7",
            extra_model_ids: extraModelIds,
            threshold: 0.5,
          },
          ir_camera: null,
          ir_warmup_delay_ms: 300,
          ir_presence_timeout_ms: 1500,
        },
      },
      fingerprint: { enable: false, retries: 1, timeout: 5000 },
    },
  };
}

function Harness({ config }: { config: BiopassConfig }) {
  const form = useForm<BiopassConfig>({ defaultValues: config });
  return (
    <FormProvider {...form}>
      <AntiSpoofingSection antiSpoofModels={MODELS} />
    </FormProvider>
  );
}

test("hides the secondary ensemble dropdown when AI anti-spoofing is disabled", () => {
  const html = renderToStaticMarkup(
    <Harness config={makeConfig(false, ["silentfas-4-0"])} />,
  );
  expect(html).not.toContain("Secondary (Ensemble) AI Model");
});

test("shows the secondary ensemble dropdown when AI anti-spoofing is enabled", () => {
  const html = renderToStaticMarkup(
    <Harness config={makeConfig(true, ["silentfas-4-0"])} />,
  );
  expect(html).toContain("Secondary (Ensemble) AI Model");
  expect(html).toContain("anti-spoofing-secondary-model");
});
