import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from czechtutor.bootstrap import Application
from czechtutor.interfaces.api.app  import create_app

class TestHealthEndpoint(unittest.TestCase):

    def test_health(self):
        application = Mock(spec=Application)

        factory = Mock(return_value=application)

        app = create_app(factory)

        factory.assert_not_called()

        with TestClient(app) as client:
            response = client.get("health")

            self.assertEqual(response.status_code, 200)

            self.assertEqual(response.json(), {"status": "ok"})

            factory.assert_called_once_with()

            self.assertIs(app.state.application, application)

            factory.assert_called_once_with()

            application.close.assert_not_called()

        application.close.assert_called_once_with()

        self.assertFalse(
            hasattr(app.state, "application")
        )
