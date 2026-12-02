"""
Validate that our settings functions work
"""

import importlib
import os
import re
import sys
import tomllib
from unittest import mock

import pytest
from django.conf import settings
from django.core import mail
from django.core.exceptions import ImproperlyConfigured
from django.test import TestCase

REQUIRED_SETTINGS = {
    "MAILGUN_SENDER_DOMAIN": "mailgun.fake.domain",
    "MAILGUN_KEY": "fake_mailgun_key",
    "MITOL_COOKIE_NAME": "cookie_monster",
    "MITOL_COOKIE_DOMAIN": "od.fake.domain",
    "MITOL_APP_BASE_URL": "http:localhost:8001/",
}


class TestSettings(TestCase):
    """Validate that settings work as expected."""

    def reload_settings(self):
        """
        Reload settings module with cleanup to restore it.

        Returns:
            dict: dictionary of the newly reloaded settings ``vars``
        """
        importlib.reload(sys.modules["main.settings"])
        # Restore settings to original settings after test
        self.addCleanup(importlib.reload, sys.modules["main.settings"])
        return vars(sys.modules["main.settings"])

    def test_admin_settings(self):
        """Verify that we configure email with environment variable"""

        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "MITOL_ADMIN_EMAIL": ""},
            clear=True,
        ):
            settings_vars = self.reload_settings()
            assert not settings_vars.get("ADMINS", False)

        test_admin_email = "cuddle_bunnies@example.com"
        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "MITOL_ADMIN_EMAIL": test_admin_email},
            clear=True,
        ):
            settings_vars = self.reload_settings()
            assert (("Admins", test_admin_email),) == settings_vars["ADMINS"]
        # Manually set ADMIN to our test setting and verify e-mail
        # goes where we expect
        settings.ADMINS = (("Admins", test_admin_email),)
        mail.mail_admins("Test", "message")
        assert test_admin_email in mail.outbox[0].to

    def test_db_ssl_enable(self):
        """Verify that we can enable/disable database SSL with a var"""

        # Check default state is SSL on
        with mock.patch.dict("os.environ", REQUIRED_SETTINGS, clear=True):
            settings_vars = self.reload_settings()
            assert settings_vars["DATABASES"]["default"]["OPTIONS"] == {
                "sslmode": "require"
            }

        # Check enabling the setting explicitly
        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "MITOL_DB_DISABLE_SSL": "True"},
            clear=True,
        ):
            settings_vars = self.reload_settings()
            assert settings_vars["DATABASES"]["default"]["OPTIONS"] == {}

        # Disable it
        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "MITOL_DB_DISABLE_SSL": "False"},
            clear=True,
        ):
            settings_vars = self.reload_settings()
            assert settings_vars["DATABASES"]["default"]["OPTIONS"] == {
                "sslmode": "require"
            }

    @pytest.mark.skip(
        reason="The version format does not yet match until the Concourse pipeline takes over from Doof"
    )
    def test_bump_my_version_format(self):
        """Verify VERSION is in sync with pyproject.toml and matches a version format."""
        with open("pyproject.toml", "rb") as f:  # noqa: PTH123
            pyproject = tomllib.load(f)
        version_pattern = pyproject["tool"]["bumpversion"]["parse"]
        package_version = pyproject["project"]["version"]
        assert package_version == settings.VERSION
        semver_pattern = r"[0-9]+\.[0-9]+\.[0-9]+"
        assert re.fullmatch(version_pattern, settings.VERSION) or re.fullmatch(
            semver_pattern, settings.VERSION
        ), f'VERSION "{settings.VERSION}" does not match calver or semver format'

    def test_required_settings(self):
        """
        Assert that an exception is raised if any of the required settings are missing
        """
        for key in REQUIRED_SETTINGS:
            required_settings = {**REQUIRED_SETTINGS}
            del required_settings[key]
            with (
                mock.patch.dict("os.environ", required_settings, clear=True),
                pytest.raises(ImproperlyConfigured),
            ):
                self.reload_settings()

    def test_opik_sentry_disabled_by_default(self):
        """OPIK_SENTRY_ENABLE defaults to false so importing opik doesn't
        replace our Sentry client with Comet's (see opik/__init__.py's
        setup_sentry_error_tracker, gated on this var).
        """
        with mock.patch.dict("os.environ", REQUIRED_SETTINGS, clear=True):
            self.reload_settings()
            assert os.environ["OPIK_SENTRY_ENABLE"] == "false"

    def test_opik_sentry_enable_respects_explicit_value(self):
        """An operator can still opt back into Opik's own Sentry reporting."""
        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "OPIK_SENTRY_ENABLE": "true"},
            clear=True,
        ):
            self.reload_settings()
            assert os.environ["OPIK_SENTRY_ENABLE"] == "true"

    def test_ai_tutor_engine_defaults_to_open_learning(self):
        """AI_TUTOR_ENGINE is open_learning unless explicitly overridden."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AI_TUTOR_ENGINE", None)
            settings_vars = self.reload_settings()
        assert settings_vars["AI_TUTOR_ENGINE"] == "open_learning"

    def test_ai_tutor_engine_env_override(self):
        """AI_TUTOR_ENGINE can be switched to asktim via the environment."""
        with mock.patch.dict(os.environ, {"AI_TUTOR_ENGINE": "asktim"}):
            settings_vars = self.reload_settings()
        assert settings_vars["AI_TUTOR_ENGINE"] == "asktim"

    def test_opik_analytics_disabled_by_default(self):
        """OPIK_ANALYTICS_ENABLE defaults to false so the Opik SDK doesn't send
        usage events to Comet's stats collector.
        """
        with mock.patch.dict("os.environ", REQUIRED_SETTINGS, clear=True):
            self.reload_settings()
            assert os.environ["OPIK_ANALYTICS_ENABLE"] == "false"

    def test_server_side_cursors_enabled(self):
        """DISABLE_SERVER_SIDE_CURSORS should be false if MITOL_DB_DISABLE_SS_CURSORS is false"""
        with mock.patch.dict(
            "os.environ",
            {**REQUIRED_SETTINGS, "MITOL_DB_DISABLE_SS_CURSORS": "False"},
        ):
            settings_vars = self.reload_settings()
            assert (
                settings_vars["DEFAULT_DATABASE_CONFIG"]["DISABLE_SERVER_SIDE_CURSORS"]
                is False
            )
