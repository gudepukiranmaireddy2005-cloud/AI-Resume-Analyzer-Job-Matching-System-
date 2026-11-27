import os
import base64
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

KEY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "secret.key")

def get_or_create_cipher():
    """Generates or loads AES-256 Fernet encryption key."""
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "rb") as f:
            key = f.read().strip()
    else:
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
    return Fernet(key)

CIPHER = get_or_create_cipher()

def encrypt_data(plain_text: str) -> str:
    """Encrypts plaintext string into AES-256 Fernet ciphertext."""
    if not plain_text:
        return ""
    try:
        return CIPHER.encrypt(plain_text.encode("utf-8")).decode("utf-8")
    except Exception:
        return plain_text

def decrypt_data(cipher_text: str) -> str:
    """Decrypts ciphertext into plaintext."""
    if not cipher_text:
        return ""
    try:
        return CIPHER.decrypt(cipher_text.encode("utf-8")).decode("utf-8")
    except Exception:
        # If not encrypted (legacy records), return as is
        return cipher_text
