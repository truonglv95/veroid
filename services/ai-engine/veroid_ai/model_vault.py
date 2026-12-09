from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any, Optional

MAGIC_HEADER = b"VRDVAULT1"


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 64) -> bytes:
    """RFC 5869 HKDF-SHA256 key derivation for On-Premise Encrypted Model Vault."""
    prk = hmac.new(salt if salt else b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


def _xor_sha256_ctr(key32: bytes, nonce16: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    block_idx = 0
    offset = 0
    while offset < len(data):
        ks = hashlib.sha256(key32 + nonce16 + block_idx.to_bytes(8, "big")).digest()
        chunk_len = min(32, len(data) - offset)
        for i in range(chunk_len):
            out[offset + i] = data[offset + i] ^ ks[i]
        offset += chunk_len
        block_idx += 1
    return bytes(out)


class EncryptedModelVault:
    """
    Protects proprietary VeroID `.onnx` / `.plan` AI weights in On-Premise Bank Data Centers.
    Decrypts authenticated `.onnx.vrd` archives directly in RAM so plaintext weights never touch disk.
    """

    def __init__(self, master_secret: bytes, license_salt_hex: str = "aa55") -> None:
        salt = bytes.fromhex(license_salt_hex) if license_salt_hex else b"veroid-salt"
        derived = hkdf_sha256(master_secret, salt, b"veroid-onprem-model-vault-v1", 64)
        self._enc_key = derived[:32]
        self._mac_key = derived[32:64]

    def encrypt_model_bytes(self, plaintext_onnx: bytes, nonce16: Optional[bytes] = None) -> bytes:
        nonce = nonce16 if (nonce16 and len(nonce16) == 16) else os.urandom(16)
        ciphertext = _xor_sha256_ctr(self._enc_key, nonce, plaintext_onnx)
        tag = hmac.new(self._mac_key, MAGIC_HEADER + nonce + ciphertext, hashlib.sha256).digest()
        return MAGIC_HEADER + nonce + tag + ciphertext

    def decrypt_model_bytes_in_ram(self, vault_blob: bytes) -> bytes:
        header_len = len(MAGIC_HEADER)
        if len(vault_blob) < header_len + 16 + 32 or vault_blob[:header_len] != MAGIC_HEADER:
            raise ValueError("Invalid VeroID encrypted model vault header")

        nonce = vault_blob[header_len : header_len + 16]
        expected_tag = vault_blob[header_len + 16 : header_len + 48]
        ciphertext = vault_blob[header_len + 48 :]

        actual_tag = hmac.new(
            self._mac_key, MAGIC_HEADER + nonce + ciphertext, hashlib.sha256
        ).digest()
        if not hmac.compare_digest(expected_tag, actual_tag):
            raise PermissionError("Model vault authentication tag mismatch (invalid license key)")

        return _xor_sha256_ctr(self._enc_key, nonce, ciphertext)

    def load_onnx_session_from_vault(self, vault_file_path: str) -> Optional[Any]:
        """Loads `onnxruntime.InferenceSession` directly from in-memory decrypted bytes."""
        if not os.path.exists(vault_file_path):
            return None
        with open(vault_file_path, "rb") as f:
            encrypted = f.read()
        model_bytes = self.decrypt_model_bytes_in_ram(encrypted)
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            return ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
        except ImportError:
            return None
