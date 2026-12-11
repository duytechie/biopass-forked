import { useFormContext, useWatch } from "react-hook-form";
import { ModelStatus } from "@/app/-components/ModelStatus";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { BiopassConfig, Model } from "@/types/config";
import { Threshold } from "../methods/shared/Threshold";
import {
  cleanExtraAntiSpoofIds,
  DISABLED_OPTION,
  secondaryAntiSpoofId,
  selectValueFor,
  updateExtraAntiSpoofIds,
} from "./selectValue";

const UNAVAILABLE_AI_MODEL_OPTION = "__unavailable_ai_model__";
const UNAVAILABLE_SECONDARY_MODEL_OPTION = "__unavailable_secondary_model__";

interface Props {
  antiSpoofModels: Model[];
}

/**
 * AI anti-spoofing model, optional secondary ensemble model, and shared
 * threshold, inside FaceModelsSection's card. IR cameras are per profile.
 */
export function AntiSpoofingSection({ antiSpoofModels }: Props) {
  const {
    formState: { errors },
    setValue,
  } = useFormContext<BiopassConfig>();
  const antiSpoofing = useWatch<BiopassConfig, "methods.face.anti_spoofing">({
    name: "methods.face.anti_spoofing",
  });
  const primaryModelId = antiSpoofing.model.model_id;
  const aiModelValue = selectValueFor(
    antiSpoofing.enable ? primaryModelId : null,
    antiSpoofModels.map((model) => model.id),
    UNAVAILABLE_AI_MODEL_OPTION,
  );

  const secondaryModels = antiSpoofModels.filter(
    (model) => model.id !== primaryModelId,
  );
  const cleanExtraIds = cleanExtraAntiSpoofIds(
    primaryModelId,
    antiSpoofing.model.extra_model_ids,
  );
  const secondaryModelId = secondaryAntiSpoofId(primaryModelId, cleanExtraIds);
  const additionalExtraIds = cleanExtraIds.slice(1);
  const secondaryModelValue = selectValueFor(
    secondaryModelId,
    secondaryModels.map((model) => model.id),
    UNAVAILABLE_SECONDARY_MODEL_OPTION,
  );

  return (
    <>
      <h4 className="font-medium my-3 text-sm">Anti-Spoofing</h4>
      <div className="flex gap-6 items-end">
        <div className="grid flex-1 min-w-0 gap-2">
          <Label
            htmlFor="anti-spoofing-method"
            className="text-xs text-muted-foreground"
          >
            AI Model
          </Label>
          <Select
            value={aiModelValue}
            onValueChange={(value) => {
              if (value === DISABLED_OPTION) {
                setValue("methods.face.anti_spoofing.enable", false, {
                  shouldDirty: true,
                  shouldValidate: true,
                });
                return;
              }

              setValue("methods.face.anti_spoofing.enable", true, {
                shouldDirty: true,
                shouldValidate: true,
              });
              setValue("methods.face.anti_spoofing.model.model_id", value, {
                shouldDirty: true,
                shouldValidate: true,
              });
              if ((antiSpoofing.model.extra_model_ids ?? []).includes(value)) {
                setValue(
                  "methods.face.anti_spoofing.model.extra_model_ids",
                  cleanExtraAntiSpoofIds(
                    value,
                    antiSpoofing.model.extra_model_ids,
                  ),
                  {
                    shouldDirty: true,
                    shouldValidate: true,
                  },
                );
              }
            }}
          >
            <SelectTrigger id="anti-spoofing-method" className="h-10 w-full">
              <SelectValue placeholder="Select AI anti-spoofing method" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DISABLED_OPTION}>Disable</SelectItem>
              {aiModelValue === UNAVAILABLE_AI_MODEL_OPTION && (
                <SelectItem value={UNAVAILABLE_AI_MODEL_OPTION} disabled>
                  Selected anti-spoofing model unavailable
                </SelectItem>
              )}
              {antiSpoofModels.length > 0 ? (
                antiSpoofModels.map((model) => (
                  <SelectItem key={model.id} value={model.id}>
                    <div className="flex items-center gap-3 pr-6">
                      <span className="truncate">{model.name}</span>
                      <ModelStatus
                        status={model.installed}
                        size="sm"
                        className="h-4"
                      />
                    </div>
                  </SelectItem>
                ))
              ) : (
                <SelectItem value="__no_ai_models__" disabled>
                  No anti-spoofing models available
                </SelectItem>
              )}
            </SelectContent>
          </Select>
          {errors.methods?.face?.anti_spoofing?.model?.model_id && (
            <p className="text-xs text-destructive">
              {errors.methods.face.anti_spoofing.model.model_id.message}
            </p>
          )}
        </div>

        {antiSpoofing.enable && (
          <div className="w-48 shrink-0">
            <Threshold
              label="Threshold"
              value={antiSpoofing.model.threshold}
              onChange={(threshold) =>
                setValue(
                  "methods.face.anti_spoofing.model.threshold",
                  threshold,
                  {
                    shouldDirty: true,
                    shouldValidate: true,
                  },
                )
              }
            />
          </div>
        )}
      </div>

      {antiSpoofing.enable && (
        <div className="mt-3 grid gap-2">
          <Label
            htmlFor="anti-spoofing-secondary-model"
            className="text-xs text-muted-foreground"
          >
            Secondary (Ensemble) AI Model
          </Label>
          <Select
            value={secondaryModelValue}
            onValueChange={(value) => {
              const nextExtraIds = updateExtraAntiSpoofIds(
                primaryModelId,
                antiSpoofing.model.extra_model_ids,
                value === DISABLED_OPTION ? null : value,
              );
              setValue(
                "methods.face.anti_spoofing.model.extra_model_ids",
                nextExtraIds,
                {
                  shouldDirty: true,
                  shouldValidate: true,
                },
              );
            }}
          >
            <SelectTrigger
              id="anti-spoofing-secondary-model"
              className="h-10 w-full"
            >
              <SelectValue placeholder="Select secondary AI model (optional)" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DISABLED_OPTION}>None</SelectItem>
              {secondaryModelValue === UNAVAILABLE_SECONDARY_MODEL_OPTION && (
                <SelectItem value={UNAVAILABLE_SECONDARY_MODEL_OPTION} disabled>
                  Selected secondary anti-spoofing model unavailable
                </SelectItem>
              )}
              {secondaryModels.length > 0 ? (
                secondaryModels.map((model) => (
                  <SelectItem key={model.id} value={model.id}>
                    <div className="flex items-center gap-3 pr-6">
                      <span className="truncate">{model.name}</span>
                      <ModelStatus
                        status={model.installed}
                        size="sm"
                        className="h-4"
                      />
                    </div>
                  </SelectItem>
                ))
              ) : (
                <SelectItem value="__no_secondary_ai_models__" disabled>
                  No other anti-spoofing models available
                </SelectItem>
              )}
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">
            Optional second model fused with the primary model (for example
            SilentFAS 2.7× + 4.0×).
            {additionalExtraIds.length > 0 &&
              ` Additional models from config.yaml kept: ${additionalExtraIds.join(", ")}.`}
          </p>
          {errors.methods?.face?.anti_spoofing?.model?.extra_model_ids && (
            <p className="text-xs text-destructive">
              {errors.methods.face.anti_spoofing.model.extra_model_ids.message}
            </p>
          )}
        </div>
      )}
    </>
  );
}
