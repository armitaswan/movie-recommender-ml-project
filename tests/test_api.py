import unittest
from fastapi.testclient import TestClient
from app.app import app

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app)
    def test_home(self):
        page=self.client.get("/")
        self.assertEqual(page.status_code,200)
        self.assertIn("CineScope",page.text)
    def test_catalog_search(self):
        data=self.client.get("/api/catalog?q=Europa").json()
        self.assertEqual(data["dataset"],"synthetic_demo")
        self.assertEqual(data["movies"][0]["movieId"],1)
    def test_recommend(self):
        response=self.client.post("/api/recommend",json={"favorites":[1],"k":5})
        self.assertEqual(response.status_code,200)
        films=response.json()["results"]
        self.assertEqual(len(films),5)
        self.assertNotIn(1,[x["movieId"] for x in films])
    def test_validation(self):
        for body in ({"k":0},{"favorites":[9999]},{"method":"invalid"},{"user_id":99999}):
            self.assertIn(self.client.post("/api/recommend",json=body).status_code,[400,422])
