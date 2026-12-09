import type { SupportedLocale } from "@veroid/web-sdk-types";

/**
 * Zero-bundle-bloat bilingual Voice Guidance using Web Speech Synthesis (`vi-VN` / `en-US`)
 * with automatic cooldown debouncing.
 */
export class VoiceGuide {
  private lastSpokenKey = "";
  private lastSpokenAt = 0;
  public enabled = false;

  speak(key: string, text: string, locale: SupportedLocale): void {
    if (!this.enabled || typeof window === "undefined" || !("speechSynthesis" in window)) {
      return;
    }
    const now = Date.now();
    if (key === this.lastSpokenKey && now - this.lastSpokenAt < 4500) {
      return;
    }
    this.lastSpokenKey = key;
    this.lastSpokenAt = now;

    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = locale === "vi" ? "vi-VN" : "en-US";
      utter.rate = 1.05;
      window.speechSynthesis.speak(utter);
    } catch {
      // Ignore synthesis autoplay restrictions on strict mobile webviews
    }
  }
}
