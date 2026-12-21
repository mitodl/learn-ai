"""User fixtures"""

# pylint: disable=unused-argument, redefined-outer-name

import pytest
from rest_framework.test import APIClient

from main.factories import UserFactory


@pytest.fixture
def user(db):  # noqa: ARG001
    """Create a user"""
    return UserFactory.create()


@pytest.fixture
def staff_user(db):  # noqa: ARG001
    """Create a staff user"""
    return UserFactory.create(is_staff=True)


@pytest.fixture
def index_user(db):  # noqa: ARG001
    """Create a user to be used for indexing"""
    return UserFactory.create(is_staff=True)


@pytest.fixture
def logged_in_user(client, user):
    """Log the user in and yield the user object"""
    client.force_login(user)
    return user


@pytest.fixture
def logged_in_profile(client):
    """Add a Profile and logged-in User"""
    user = UserFactory.create(username="george")
    client.force_login(user)
    return user.profile


@pytest.fixture
def client(db):  # noqa: ARG001
    """
    Similar to the builtin client but this provides the DRF client instead of the Django test client.
    """  # noqa: E501
    return APIClient()


@pytest.fixture
def user_client(client, user):
    """Version of the client that is authenticated with the user"""
    client.force_login(user)
    return client


@pytest.fixture
def staff_client(client, staff_user):
    """Version of the client that is authenticated with the staff_user"""
    client.force_login(staff_user)
    return client
