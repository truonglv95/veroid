import type { CameraTelemetry } from "@veroid/web-sdk-types";

const KNOWN_VIRTUAL_CAMERA_SIGNATURES: readonly RegExp[] = [
  /obs\s*virtual/i,
  /manycam/i,
  /splitcam/i,
  /snap\s*camera/i,
  /xsplit/i,
  /camtwist/i,
  /youcam/i,
  /fake\s*video/i,
  /v4l2loopback/i,
  /droidcam\s*virtual/i,
  /unity\s*video\s*capture/i,
  /altercam/i,
  /sparkocam/i,
];

/**
 * Verifies that critical browser Media & Canvas APIs have not been monkey-patched
 * by stream injection scripts or browser extensions.
 */
export function isNativeMediaPipelineIntact(): boolean {
  try {
    const fnToString = Function.prototype.toString;
    if (!/\[native code\]/.test(fnToString.call(fnToString))) {
      return false;
    }
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      return false;
    }
    const gumSource = fnToString.call(navigator.mediaDevices.getUserMedia);
    const canvasToBlobSource = fnToString.call(HTMLCanvasElement.prototype.toBlob);
    const canvasToDataUrlSource = fnToString.call(HTMLCanvasElement.prototype.toDataURL);

    return (
      /\[native code\]/.test(gumSource) &&
      /\[native code\]/.test(canvasToBlobSource) &&
      /\[native code\]/.test(canvasToDataUrlSource)
    );
  } catch {
    return false;
  }
}

export function detectWebGlRenderer(): string {
  try {
    const canvas = document.createElement("canvas");
    const gl =
      (canvas.getContext("webgl") as WebGLRenderingContext | null) ||
      (canvas.getContext("experimental-webgl") as WebGLRenderingContext | null);
    if (!gl) return "unavailable";
    const debugInfo = gl.getExtension("WEBGL_debug_renderer_info");
    if (!debugInfo) return "masked";
    return String(gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) || "unknown");
  } catch {
    return "error";
  }
}

/**
 * Inspects active WebRTC video track hardware metadata, native API integrity,
 * and software renderer indicators to block Virtual Camera / Deepfake stream injection.
 */
export function inspectCameraStreamSecurity(
  stream: MediaStream,
  measuredFpsJitterMs = 0,
  temporalSensorNoiseStddev = 2.4
): CameraTelemetry {
  const track = stream.getVideoTracks()[0];
  const label = track?.label || "unknown_camera";
  const settings = track?.getSettings?.() ?? {};
  const capabilities = (track as MediaStreamTrack & { getCapabilities?: () => Record<string, unknown> })
    ?.getCapabilities?.() ?? {};

  const nativeIntact = isNativeMediaPipelineIntact();
  const webglRenderer = detectWebGlRenderer();

  const labelMatchesVirtual = KNOWN_VIRTUAL_CAMERA_SIGNATURES.some((pattern) =>
    pattern.test(label)
  );
  const softwareHeadlessRenderer = /swiftshader|llvmpipe|virtualbox/i.test(webglRenderer);
  const hasHardwareExposureCaps =
    "exposureMode" in capabilities ||
    "whiteBalanceMode" in capabilities ||
    "focusMode" in capabilities ||
    "facingMode" in capabilities;

  const suspectedVirtual =
    labelMatchesVirtual || softwareHeadlessRenderer || !nativeIntact;

  return {
    device_label: label,
    width: Number(settings.width || 1280),
    height: Number(settings.height || 720),
    reported_fps: Number(settings.frameRate || 30),
    measured_fps_jitter_ms: measuredFpsJitterMs,
    has_hardware_exposure_caps: hasHardwareExposureCaps,
    get_user_media_native_intact: nativeIntact,
    webgl_renderer: webglRenderer,
    suspected_virtual_camera: suspectedVirtual,
    temporal_sensor_noise_stddev: temporalSensorNoiseStddev,
  };
}
