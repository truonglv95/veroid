import Foundation
#if canImport(CoreNFC)
import CoreNFC
#endif

public struct VeroIDHandoffPayload: Codable, Sendable {
    public let sessionId: String
    public let handoffToken: String
    public let gatewayUrl: String
}

public struct VeroIDNfcChipData: Codable, Sendable {
    public let session_id: String
    public let handoff_token: String?
    public let dg1_mrz_b64: String
    public let dg2_face_jpeg_b64: String
    public let dg13_vn_citizen_json: [String: String]?
    public let sod_pkcs7_b64: String
    public let bac_or_pace_protocol: String
    public let device_platform: String
}

/// Swift wrapper bridging `libveroid_mobile_ffi.a` (`veroid_mobile.h`) and Apple CoreNFC ISO7816.
public final class VeroIDNativeBridge {
    public static let sdkVersion = "1.0.0-ios"

    public init() {}

    /// Parses deep-link QR payload `veroid://handoff?sid=...&token=...&gateway=...`
    public func parseQrHandoffUri(_ uriString: String) -> VeroIDHandoffPayload? {
        guard let components = URLComponents(string: uriString),
              let items = components.queryItems else { return nil }
        let dict = Dictionary(uniqueKeysWithValues: items.compactMap { item in
            item.value.map { (item.name, $0) }
        })
        guard let sid = dict["sid"], let token = dict["token"], let gw = dict["gateway"] else {
            return nil
        }
        return VeroIDHandoffPayload(sessionId: sid, handoffToken: token, gatewayUrl: gw)
    }

    /// Submits scanned ICAO 9303 DG1/DG2/DG13/SOD chip data to the VeroID API Gateway.
    public func submitNfcChipAndCompleteHandoff(
        gatewayUrl: String,
        chipData: VeroIDNfcChipData
    ) async throws -> Data {
        guard let url = URL(string: "\(gatewayUrl)/v1/kyc/nfc/verify") else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(chipData)

        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return data
    }
}
