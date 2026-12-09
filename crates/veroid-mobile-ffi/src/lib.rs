use std::ffi::{CStr, CString};
use std::os::raw::c_char;

use rand::Rng;
use serde::{Deserialize, Serialize};
use veroid_edge_core::card_detector::detect_id_card_quad_rgba;
use veroid_edge_core::{BoundingBox, QualityThresholds, analyze_frame_rgba};
use veroid_protocol::seal_bundle_ecdh;

#[derive(Debug, Serialize, Deserialize)]
pub struct IcaoBacKeys {
    pub mrz_information: String,
    pub k_seed_hex: String,
    pub k_enc_hex: String,
    pub k_mac_hex: String,
}

fn cstr_to_str<'a>(ptr: *const c_char) -> Result<&'a str, &'static str> {
    if ptr.is_null() {
        return Err("null_pointer");
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| "invalid_utf8")
}

fn into_raw_c_string(val: String) -> *mut c_char {
    CString::new(val)
        .unwrap_or_else(|_| CString::new(r#"{"error":"cstring_nul_byte"}"#).unwrap())
        .into_raw()
}

fn json_err(code: &str, detail: &str) -> *mut c_char {
    into_raw_c_string(
        serde_json::json!({ "error": code, "detail": detail }).to_string(),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_version() -> *const c_char {
    c"veroid-mobile-ffi/1.0.0".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_evaluate_face_quality(
    rgba_ptr: *const u8,
    width: u32,
    height: u32,
    bbox_json: *const c_char,
) -> *mut c_char {
    if rgba_ptr.is_null() || width == 0 || height == 0 {
        return json_err("invalid_image_buffer", "rgba_ptr null or zero dimensions");
    }
    let bbox_str = match cstr_to_str(bbox_json) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_bbox_json", e),
    };
    let bbox: Option<BoundingBox> = if bbox_str.trim().is_empty() || bbox_str.trim() == "null" {
        None
    } else {
        match serde_json::from_str(bbox_str) {
            Ok(b) => Some(b),
            Err(e) => return json_err("bbox_parse_error", &e.to_string()),
        }
    };

    let len = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    let rgba = unsafe { std::slice::from_raw_parts(rgba_ptr, len) };
    let report = analyze_frame_rgba(rgba, width, height, bbox, QualityThresholds::default());
    into_raw_c_string(serde_json::to_string(&report).unwrap_or_else(|_| "{}".into()))
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_detect_id_card_quad(
    rgba_ptr: *const u8,
    width: u32,
    height: u32,
) -> *mut c_char {
    if rgba_ptr.is_null() || width == 0 || height == 0 {
        return json_err("invalid_image_buffer", "rgba_ptr null or zero dimensions");
    }
    let len = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    let rgba = unsafe { std::slice::from_raw_parts(rgba_ptr, len) };
    let quad = detect_id_card_quad_rgba(rgba, width, height);
    into_raw_c_string(serde_json::to_string(&quad).unwrap_or_else(|_| "{}".into()))
}

#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_seal_ecdh_bundle(
    session_id: *const c_char,
    server_pk_hex: *const c_char,
    payload_json: *const c_char,
) -> *mut c_char {
    let sid = match cstr_to_str(session_id) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_session_id", e),
    };
    let pk_hex = match cstr_to_str(server_pk_hex) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_server_pk", e),
    };
    let payload_str = match cstr_to_str(payload_json) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_payload", e),
    };
    let payload_val: serde_json::Value = match serde_json::from_str(payload_str) {
        Ok(v) => v,
        Err(e) => return json_err("payload_parse_error", &e.to_string()),
    };

    let pk_vec = match hex::decode(pk_hex.trim()) {
        Ok(v) if v.len() == 32 => v,
        _ => return json_err("invalid_server_pk", "Expected 64-char hex X25519 public key"),
    };
    let server_pk: [u8; 32] = pk_vec.try_into().unwrap();
    let mut client_sk = [0u8; 32];
    let mut nonce = [0u8; 12];
    let mut rng = rand::rng();
    rng.fill_bytes(&mut client_sk);
    rng.fill_bytes(&mut nonce);

    match seal_bundle_ecdh(&client_sk, &server_pk, &nonce, sid, &payload_val) {
        Ok(env) => into_raw_c_string(serde_json::to_string(&env).unwrap_or_else(|_| "{}".into())),
        Err(e) => json_err("ecdh_seal_failed", &e.to_string()),
    }
}

/// Derives ICAO 9303 Doc 9303 Part 11 BAC K_enc and K_mac 16-byte 3DES keys with odd parity.
#[unsafe(no_mangle)]
pub extern "C" fn veroid_ffi_derive_icao_bac_keys(
    doc_number: *const c_char,
    dob_yymmdd: *const c_char,
    expiry_yymmdd: *const c_char,
) -> *mut c_char {
    let doc = match cstr_to_str(doc_number) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_doc_number", e),
    };
    let dob = match cstr_to_str(dob_yymmdd) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_dob", e),
    };
    let exp = match cstr_to_str(expiry_yymmdd) {
        Ok(s) => s,
        Err(e) => return json_err("invalid_expiry", e),
    };

    let keys = derive_icao_bac_keys_rust(doc, dob, exp);
    into_raw_c_string(serde_json::to_string(&keys).unwrap_or_else(|_| "{}".into()))
}

pub fn derive_icao_bac_keys_rust(doc_number: &str, dob_yymmdd: &str, expiry_yymmdd: &str) -> IcaoBacKeys {
    let mut doc_padded = doc_number.trim().to_ascii_uppercase();
    while doc_padded.len() < 9 {
        doc_padded.push('<');
    }
    let doc_9 = &doc_padded[..9];
    let doc_cd = icao_check_digit(doc_9);
    let dob_cd = icao_check_digit(dob_yymmdd);
    let exp_cd = icao_check_digit(expiry_yymmdd);

    let mrz_info = format!("{doc_9}{doc_cd}{dob_yymmdd}{dob_cd}{expiry_yymmdd}{exp_cd}");
    let h_mrz = sha1_digest(mrz_info.as_bytes());
    let k_seed = &h_mrz[0..16];

    let k_enc = derive_des_key(k_seed, [0x00, 0x00, 0x00, 0x01]);
    let k_mac = derive_des_key(k_seed, [0x00, 0x00, 0x00, 0x02]);

    IcaoBacKeys {
        mrz_information: mrz_info,
        k_seed_hex: hex::encode(k_seed),
        k_enc_hex: hex::encode(k_enc),
        k_mac_hex: hex::encode(k_mac),
    }
}

fn derive_des_key(k_seed: &[u8], counter: [u8; 4]) -> [u8; 16] {
    let mut d = [0u8; 20];
    d[0..16].copy_from_slice(k_seed);
    d[16..20].copy_from_slice(&counter);
    let h = sha1_digest(&d);
    let mut key = [0u8; 16];
    for i in 0..16 {
        key[i] = adjust_odd_parity(h[i]);
    }
    key
}

fn adjust_odd_parity(byte: u8) -> u8 {
    let b7 = byte & 0xFE;
    if b7.count_ones().is_multiple_of(2) {
        b7 | 0x01
    } else {
        b7
    }
}

pub fn icao_check_digit(input: &str) -> char {
    const WEIGHTS: [u32; 3] = [7, 3, 1];
    let mut sum = 0u32;
    for (idx, ch) in input.chars().enumerate() {
        let val = match ch {
            '0'..='9' => (ch as u32) - ('0' as u32),
            'A'..='Z' => (ch as u32) - ('A' as u32) + 10,
            '<' => 0,
            _ => 0,
        };
        sum += val * WEIGHTS[idx % 3];
    }
    char::from_digit(sum % 10, 10).unwrap_or('0')
}

/// FIPS 180-4 SHA-1 used exclusively for legacy ICAO 9303 Doc 9303 BAC key derivation.
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icao_9303_appendix_d1_bac_key_derivation_matches_standard() {
        // Official ICAO Doc 9303 Part 11 Appendix D.1 test vector:
        // Document: L898902C<, DOB: 690806, Expiry: 940623
        let keys = derive_icao_bac_keys_rust("L898902C", "690806", "940623");
        assert_eq!(keys.mrz_information, "L898902C<369080619406236");
        assert_eq!(keys.k_seed_hex, "239ab9cb282daf66231dc5a4df6bfbae");
        assert_eq!(keys.k_enc_hex, "ab94fdecf2674fdfb9b391f85d7f76f2");
        assert_eq!(keys.k_mac_hex, "7962d9ece03d1acd4c76089dce131543");
    }

    #[test]
    fn ffi_c_abi_roundtrip_sealing_and_free() {
        let sid = CString::new("vrd_ffi_test_1").unwrap();
        let sk = [0x42u8; 32];
        let pk_hex = hex::encode(veroid_protocol::x25519_public_from_secret(&sk));
        let pk_c = CString::new(pk_hex).unwrap();
        let payload = CString::new(r#"{"hello":"mobile_sdk"}"#).unwrap();

        let sealed_ptr = veroid_ffi_seal_ecdh_bundle(sid.as_ptr(), pk_c.as_ptr(), payload.as_ptr());
        assert!(!sealed_ptr.is_null());
        let sealed_json = unsafe { CStr::from_ptr(sealed_ptr) }.to_str().unwrap().to_string();
        veroid_ffi_free_string(sealed_ptr);

        assert!(sealed_json.contains("ciphertext_b64"));
        assert!(sealed_json.contains("vrd_ffi_test_1"));
    }
}
