#ifndef VEROID_MOBILE_H
#define VEROID_MOBILE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* veroid_ffi_version(void);
void veroid_ffi_free_string(char* ptr);

char* veroid_ffi_evaluate_face_quality(
    const uint8_t* rgba_ptr,
    uint32_t width,
    uint32_t height,
    const char* bbox_json
);

char* veroid_ffi_detect_id_card_quad(
    const uint8_t* rgba_ptr,
    uint32_t width,
    uint32_t height
);

char* veroid_ffi_seal_ecdh_bundle(
    const char* session_id,
    const char* server_pk_hex,
    const char* payload_json
);

char* veroid_ffi_derive_icao_bac_keys(
    const char* doc_number,
    const char* dob_yymmdd,
    const char* expiry_yymmdd
);

#ifdef __cplusplus
}
#endif

#endif /* VEROID_MOBILE_H */
