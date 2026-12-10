"""Keep automated tests away from the user's system credential store."""

import keyring
import pytest


@pytest.fixture(autouse=True)
def isolated_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide per-test credentials in memory without accessing macOS Keychain."""
    passwords: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(
        keyring, "get_password", lambda service, username: passwords.get((service, username))
    )
    monkeypatch.setattr(
        keyring, "set_password",
        lambda service, username, password: passwords.__setitem__((service, username), password),
    )
    monkeypatch.setattr(
        keyring, "delete_password",
        lambda service, username: passwords.pop((service, username), None),
    )
