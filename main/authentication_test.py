"""Tests for authentication"""

from main.auth_utils import get_encoded_and_signed_subscription_token
from main.authentication import StatelessTokenAuthentication


def test_stateless_token_authentication_expired(rf):
    """Tests that StatelessTokenAuthentication returns None if token is expired"""
    token = "MDFDNEZBV1dFOTc1VDFLRk4wQ0RZNllLUFo6MWVvRTlrOi05V2VacjYxWm9aR25wdTdVUlY2RGFQUXRRSQ=="  # noqa: S105
    request = rf.get("index", HTTP_AUTHORIZATION=f"Token {token}")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) is None


def test_stateless_token_authentication_invalid(rf):
    """Tests that StatelessTokenAuthentication returns None if token is invalid"""
    token = "can i haz index page?"  # noqa: S105
    request = rf.get("index", HTTP_AUTHORIZATION=f"Token {token}")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) is None


def test_stateless_token_authentication_valid(rf, user):
    """Tests that StatelessTokenAuthentication returns a user if token is still valid"""
    token = get_encoded_and_signed_subscription_token(user)
    request = rf.get("index", HTTP_AUTHORIZATION=f"Token {token}")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) == (user, None)


def test_stateless_token_authentication_wrong_prefix(rf, user):
    """Tests that StatelessTokenAuthentication nothing if the prefix is different"""
    token = get_encoded_and_signed_subscription_token(user)
    request = rf.get("index", HTTP_AUTHORIZATION=f"OAuth {token}")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) is None


def test_stateless_token_authentication_no_header(rf):
    """Tests that StatelessTokenAuthentication returns nothing if no auth header is present"""
    request = rf.get("index")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) is None


def test_stateless_token_authentication_no_user(rf, user):
    """Tests that StatelessTokenAuthentication returns nothing if user doesn't exist"""
    token = get_encoded_and_signed_subscription_token(user)
    user.delete()
    request = rf.get("index", HTTP_AUTHORIZATION=f"Token {token}")
    authentication = StatelessTokenAuthentication()
    assert authentication.authenticate(request) is None
