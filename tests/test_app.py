import unittest
import app


class AppTests(unittest.TestCase):
    def test_model_loads(self):
        app.load_model()
        self.assertIsNotNone(app.model)


if __name__ == "__main__":
    unittest.main()
