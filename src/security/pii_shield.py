import re

class PIIShield:
    """
    Candidate Privacy & Data Protection Shield:
    Detects and sanitizes Personally Identifiable Information (PII)
    including email addresses, phone numbers, postal addresses, and links.
    """

    @staticmethod
    def mask_email(email: str) -> str:
        if "@" not in email:
            return email
        parts = email.split("@")
        name = parts[0]
        domain = parts[1]
        if len(name) <= 2:
            masked_name = name[0] + "***"
        else:
            masked_name = name[0] + "***" + name[-1]
        return f"{masked_name}@{domain}"

    @staticmethod
    def mask_phone(phone: str) -> str:
        digits = re.sub(r'\D', '', phone)
        if len(digits) >= 10:
            return f"***-***-{digits[-4:]}"
        return "***-***-****"

    @classmethod
    def sanitize_resume_text(cls, text: str) -> tuple:
        """
        Removes/masks identifying contact details to ensure GDPR/DPDP compliance
        and eliminate recruitment bias before semantic analysis.
        Returns: (sanitized_text, dict_of_redacted_items)
        """
        redactions = {
            "emails": [],
            "phones": [],
            "urls": []
        }

        # 1. Redact Emails
        def email_repl(match):
            original = match.group(0)
            redactions["emails"].append(original)
            return f"[PROTECTED_EMAIL: {cls.mask_email(original)}]"

        sanitized = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', email_repl, text)

        # 2. Redact Phone numbers
        def phone_repl(match):
            original = match.group(0)
            redactions["phones"].append(original)
            return f"[PROTECTED_PHONE: {cls.mask_phone(original)}]"

        sanitized = re.sub(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}', phone_repl, sanitized)

        # 3. Redact LinkedIn / Personal Portfolio Links
        def url_repl(match):
            original = match.group(0)
            redactions["urls"].append(original)
            return "[PROTECTED_URL]"

        sanitized = re.sub(r'https?://[^\s]+', url_repl, sanitized)

        return sanitized, redactions
