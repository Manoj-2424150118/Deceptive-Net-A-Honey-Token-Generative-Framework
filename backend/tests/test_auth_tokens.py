"""Unit tests for access-token expiry in the auth module.

Regression coverage for replacing the deprecated naive
``datetime.utcnow()`` (DeprecationWarning on Python 3.12+) with the
timezone-aware ``datetime.now(timezone.utc)``: the ``exp`` claim must
still land at now + the requested lifetime in UTC epoch seconds, and
an already-expired token must be rejected on decode.

Run: `cd backend && python -m unittest discover -s tests -v`
"""

import sys
import unittest
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jwt  # noqa: E402

import auth  # noqa: E402


def _decode(token):
    return jwt.decode(token, auth.SECRET_KEY, algorithms=[auth.ALGORITHM])


class TestAccessTokenExpiry(unittest.TestCase):
    def test_exp_matches_requested_lifetime_without_deprecation(self):
        before = datetime.now(timezone.utc)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            token = auth.create_access_token(
                {"sub": "alice"}, expires_delta=timedelta(minutes=30)
            )
        after = datetime.now(timezone.utc)
        self.assertEqual(
            [w for w in caught if issubclass(w.category, DeprecationWarning)],
            [],
        )
        payload = _decode(token)
        self.assertEqual(payload["sub"], "alice")
        exp = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
        # PyJWT stores exp as whole epoch seconds, so allow 1s truncation.
        self.assertGreaterEqual(exp, before + timedelta(minutes=30) - timedelta(seconds=1))
        self.assertLessEqual(exp, after + timedelta(minutes=30))

    def test_default_lifetime_uses_configured_minutes(self):
        before = datetime.now(timezone.utc)
        token = auth.create_access_token({"sub": "bob"})
        exp = datetime.fromtimestamp(_decode(token)["exp"], tz=timezone.utc)
        self.assertGreaterEqual(
            exp, before + timedelta(minutes=auth.ACCESS_TOKEN_EXPIRE_MINUTES) - timedelta(seconds=1)
        )

    def test_expired_token_is_rejected(self):
        token = auth.create_access_token(
            {"sub": "carol"}, expires_delta=timedelta(minutes=-5)
        )
        with self.assertRaises(jwt.ExpiredSignatureError):
            _decode(token)


if __name__ == "__main__":
    unittest.main()
