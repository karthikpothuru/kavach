from secrets import token_hex

import pytest

from kavach.domain import BusinessError
from kavach.review_auth import ReviewerAuth


def test_reviewer_auth_expiry_rotation_logout_and_throttle():
    settings = [None]
    now = [0]
    auth = ReviewerAuth(read_key=lambda: settings[0], clock=lambda: now[0], idle=5, lifetime=10)
    with pytest.raises(BusinessError, match="Sign-in failed"):
        auth.login("unconfigured")
    settings[0] = token_hex(20)
    for _ in range(4):
        with pytest.raises(BusinessError, match="Sign-in failed"):
            auth.login("incorrect")
    with pytest.raises(BusinessError, match="Sign-in failed"):
        auth.login(settings[0])
    now[0] = 31
    first = auth.login(settings[0])
    second = auth.login(settings[0])
    assert first != second and auth.require(first) == "synthetic-reviewer"
    assert settings[0] not in repr(auth.sessions)
    auth.logout(first)
    with pytest.raises(BusinessError, match="Sign in"):
        auth.require(first)
    now[0] = 35
    auth.require(second)
    now[0] = 39
    auth.require(second)
    now[0] = 41
    with pytest.raises(BusinessError, match="Sign in"):
        auth.require(second)
    expired = auth.login(settings[0])
    now[0] = 46
    with pytest.raises(BusinessError, match="Sign in"):
        auth.require(expired)
    rotated = auth.login(settings[0])
    settings[0] = token_hex(20)
    with pytest.raises(BusinessError, match="Sign in"):
        auth.require(rotated)
    with pytest.raises(BusinessError, match="Sign in"):
        auth.require(None)
