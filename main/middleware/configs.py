import logging

from django.conf import settings
from mitol.apigateway.middleware_channels import ApisixAuthMiddlewareStack
from starlette.middleware.cors import CORSMiddleware

log = logging.getLogger(__name__)


def cors_middleware(app):
    """
    Return application with CORS middleware applied.
    """

    return CORSMiddleware(
        app,
        allow_origins=settings.CORS_ALLOW_ORIGINS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
    )


HTTP_MIDDLEWARE = [cors_middleware, ApisixAuthMiddlewareStack]
