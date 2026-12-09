/**
 * Compressed WebM/MP4 Audit Trail Recorder for Banking / Securities Regulatory Compliance.
 */
export class AuditVideoRecorder {
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];

  start(stream: MediaStream): void {
    if (typeof MediaRecorder === "undefined") return;
    this.chunks = [];
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4",
    ];
    const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
    try {
      this.recorder = new MediaRecorder(stream, {
        ...(mimeType ? { mimeType } : {}),
        videoBitsPerSecond: 320_000,
      });
      this.recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) this.chunks.push(ev.data);
      };
      this.recorder.start(250);
    } catch {
      this.recorder = null;
    }
  }

  async stopAndEncodeBase64(): Promise<string | null> {
    if (!this.recorder || this.recorder.state === "inactive") return null;
    const rec = this.recorder;
    this.recorder = null;

    await new Promise<void>((resolve) => {
      rec.onstop = () => resolve();
      rec.stop();
    });

    if (this.chunks.length === 0) return null;
    const blob = new Blob(this.chunks, { type: rec.mimeType || "video/webm" });
    const buf = await blob.arrayBuffer();
    let binary = "";
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bytes.byteLength; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
  }
}
