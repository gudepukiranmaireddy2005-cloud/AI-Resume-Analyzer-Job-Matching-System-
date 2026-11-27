import re
import time

FAILED_ATTEMPTS = {}
LOCKOUT_DURATION_SECONDS = 300  # 5 minutes lockout
MAX_ATTEMPTS = 5

def validate_password_strength(password: str) -> tuple:
    """
    User-friendly password validation:
    - Minimum 4 characters
    """
    if not password or len(password) < 4:
        return False, "Password must be at least 4 characters long."
    return True, "Password accepted."

def check_rate_limit(username: str) -> tuple:
    """Checks if the user account is temporarily locked due to too many failed attempts."""
    now = time.time()
    record = FAILED_ATTEMPTS.get(username)
    if record:
        count, lock_time = record
        if lock_time and (now - lock_time) < LOCKOUT_DURATION_SECONDS:
            rem = int(LOCKOUT_DURATION_SECONDS - (now - lock_time))
            return False, f"Account temporarily locked for security due to multiple failed attempts. Please retry in {rem} seconds."
        elif lock_time and (now - lock_time) >= LOCKOUT_DURATION_SECONDS:
            FAILED_ATTEMPTS.pop(username, None)
    return True, ""

def record_login_attempt(username: str, success: bool):
    """Tracks failed login attempts and applies lockout if threshold exceeded."""
    now = time.time()
    if success:
        FAILED_ATTEMPTS.pop(username, None)
    else:
        record = FAILED_ATTEMPTS.get(username, [0, None])
        count = record[0] + 1
        lock_time = now if count >= MAX_ATTEMPTS else None
        FAILED_ATTEMPTS[username] = [count, lock_time]
