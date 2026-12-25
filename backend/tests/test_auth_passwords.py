"""Unit tests for password hashing in the auth module.

Regression coverage for the passlib -> direct-bcrypt migration
(e3dd87f): passlib 1.7.4 broke signup on bcrypt >= 4.1, and CI stayed
green through that breakage because no test exercised password
hashing. These tests pin the behaviours that migration introduced:

- hash/verify roundtrip and wrong-password rejection
- passwords over bcrypt's 72-byte limit are SHA-256 pre-hashed for new
  hashes, so two long passwords sharing a 72-byte prefix do NOT verify
  against each other's hash (no silent truncation)
- legacy hashes made from the truncated 72-byte prefix (passlib /
  bcrypt < 4.1 era) still verify, so existing accounts keep working
- a malformed stored hash fails closed (False) instead of raising

Run: `cd backend && python -m unittest discover -s tests -v`
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bcrypt  # noqa: E402

import auth  # noqa: E402


class TestPasswordHashing(unittest.TestCase):
    def test_roundtrip_and_wrong_password(self):
        hashed = auth.hash_password("correct horse battery staple")
        self.assertTrue(hashed.startswith("$2b$"))
        self.assertTrue(auth.verify_password("correct horse battery staple", hashed))
        self.assertFalse(auth.verify_password("correct horse battery staple!", hashed))
        self.assertFalse(auth.verify_password("", hashed))

    def test_long_password_not_silently_truncated(self):
        prefix = "a" * 72
        hashed = auth.hash_password(prefix + "-first-suffix")
        self.assertTrue(auth.verify_password(prefix + "-first-suffix", hashed))
        # Same 72-byte prefix, different suffix: must not verify. Under
        # the old truncation behaviour this incorrectly returned True.
        self.assertFalse(auth.verify_password(prefix + "-other-suffix", hashed))
        self.assertFalse(auth.verify_password(prefix, hashed))

    def test_long_unicode_password_roundtrip(self):
        # 40 x U+00E9 = 80 UTF-8 bytes, over the 72-byte bcrypt limit.
        password = "é" * 40
        hashed = auth.hash_password(password)
        self.assertTrue(auth.verify_password(password, hashed))
        self.assertFalse(auth.verify_password("é" * 39 + "è", hashed))

    def test_legacy_truncated_hash_still_verifies(self):
        password = "b" * 72 + "-legacy-suffix"
        legacy_hash = bcrypt.hashpw(
            password.encode("utf-8")[:72], bcrypt.gensalt()
        ).decode("ascii")
        self.assertTrue(auth.verify_password(password, legacy_hash))
        self.assertFalse(auth.verify_password("c" * 72 + "-legacy-suffix", legacy_hash))

    def test_malformed_stored_hash_fails_closed(self):
        for stored in ("not-a-hash", "", "$2b$12$tooshort", "héllo"):
            with self.subTest(stored=stored):
                self.assertFalse(auth.verify_password("whatever", stored))
        self.assertFalse(auth.verify_password("whatever", None))


if __name__ == "__main__":
    unittest.main()
