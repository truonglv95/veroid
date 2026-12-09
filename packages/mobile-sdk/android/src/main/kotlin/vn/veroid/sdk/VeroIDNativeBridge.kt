package vn.veroid.sdk

import android.net.Uri
import android.nfc.tech.IsoDep
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

data class VeroIDHandoffPayload(
    val sessionId: String,
    val handoffToken: String,
    val gatewayUrl: String
)

/**
 * Android Kotlin Native SDK bridging `libveroid_mobile_ffi.so` via JNI
 * and reading Vietnamese e-ID (CCCD gắn chip) via Android `IsoDep` (ISO 14443-4 / ICAO 9303).
 */
class VeroIDNativeBridge {
    companion object {
        init {
            try {
                System.loadLibrary("veroid_mobile_ffi")
            } catch (_: UnsatisfiedLinkError) {
                // Allows JVM unit tests without native .so loaded
            }
        }

        // ICAO 9303 eMRTD AID: A0 00 00 02 47 10 01
        val EMRTD_AID = byteArrayOf(
            0x00.toByte(), 0xA4.toByte(), 0x04.toByte(), 0x0C.toByte(), 0x07.toByte(),
            0xA0.toByte(), 0x00.toByte(), 0x00.toByte(), 0x02.toByte(), 0x47.toByte(),
            0x10.toByte(), 0x01.toByte()
        )
    }

    external fun veroidFfiVersion(): String
    external fun veroidFfiDeriveIcaoBacKeys(docNumber: String, dobYymmdd: String, expiryYymmdd: String): String
    external fun veroidFfiSealEcdhBundle(sessionId: String, serverPkHex: String, payloadJson: String): String

    fun parseQrHandoffUri(uriString: String): VeroIDHandoffPayload? {
        val uri = Uri.parse(uriString)
        val sid = uri.getQueryParameter("sid") ?: return null
        val token = uri.getQueryParameter("token") ?: return null
        val gw = uri.getQueryParameter("gateway") ?: return null
        return VeroIDHandoffPayload(sid, token, gw)
    }

    fun selectEmrtdApplication(isoDep: IsoDep): ByteArray {
        if (!isoDep.isConnected) {
            isoDep.connect()
        }
        isoDep.timeout = 5000
        return isoDep.transceive(EMRTD_AID)
    }

    fun postNfcVerificationJson(gatewayUrl: String, jsonBody: String): Pair<Int, String> {
        val url = URL("$gatewayUrl/v1/kyc/nfc/verify")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            setRequestProperty("Content-Type", "application/json")
            doOutput = true
        }
        OutputStreamWriter(conn.outputStream).use { it.write(jsonBody) }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val body = stream?.bufferedReader()?.readText() ?: ""
        return Pair(code, body)
    }
}
