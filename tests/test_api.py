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

    def test_real_aggregate_benchmark(self):
        result=self.client.get("/api/benchmark/real")
        self.assertEqual(result.status_code,200)
        data=result.json()
        self.assertTrue(data["available"])
        self.assertEqual(data["report"]["interactions"],100000)
        self.assertEqual(data["report"]["catalog_items"],1682)
        self.assertEqual(data["report"]["eligible_test_users"],212)
        self.assertEqual(data["report"]["test_cold_users"],155)
        self.assertEqual(len(data["metrics"]),120)
        self.assertFalse(any("userId" in row for row in data["metrics"]))

    def test_robustness_aggregate(self):
        result=self.client.get("/api/benchmark/robustness")
        self.assertEqual(result.status_code,200)
        data=result.json()
        self.assertTrue(data["available"])
        self.assertEqual(len(data["sensitivity"]),45)
        self.assertEqual(len(data["paired"]),9)
        self.assertFalse(any("userId" in row for row in data["paired"]))
