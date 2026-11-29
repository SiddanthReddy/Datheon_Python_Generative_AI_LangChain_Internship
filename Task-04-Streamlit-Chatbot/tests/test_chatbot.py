import unittest
from unittest import mock

# Import the chatbot wrapper module. The import adds the Task‑02 path and creates a singleton.
from src import chatbot as cb_module

class TestChatbotWrapper(unittest.TestCase):
    def setUp(self):
        # Patch the underlying DocumentRAG instance used by the singleton.
        self.patcher = mock.patch.object(cb_module.chatbot, "rag")
        self.mock_rag = self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_successful_response(self):
        fake_response = {
            "answer": "The policy allows 20 days of annual leave.",
            "sources": [{"source": "policy.pdf", "page": 3}],
            "retrieved_docs": []
        }
        self.mock_rag.answer_question.return_value = fake_response
        result = cb_module.chatbot.answer_question("How many days of annual leave are provided?")
        self.assertEqual(result, fake_response)
        self.mock_rag.answer_question.assert_called_once_with("How many days of annual leave are provided?")

    def test_response_structure(self):
        fake_response = {
            "answer": "Equipment reimbursement limit is $500.",
            "sources": [
                {"source": "handbook.pdf", "page": 7},
                {"source": "policy.txt", "page": 1}
            ],
            "retrieved_docs": []
        }
        self.mock_rag.answer_question.return_value = fake_response
        result = cb_module.chatbot.answer_question("What is the equipment reimbursement limit?")
        self.assertIn("answer", result)
        self.assertIsInstance(result["answer"], str)
        self.assertIn("sources", result)
        self.assertIsInstance(result["sources"], list)
        for src in result["sources"]:
            self.assertIn("source", src)
            self.assertIn("page", src)
            self.assertIsInstance(src["source"], str)
            self.assertIsInstance(src["page"], int)

    def test_error_handling(self):
        self.mock_rag.answer_question.side_effect = RuntimeError("backend failure")
        result = cb_module.chatbot.answer_question("any query")
        self.assertIn("error occurred", result["answer"].lower())
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["retrieved_docs"], [])

    def test_empty_query(self):
        fake_response = {"answer": "", "sources": [], "retrieved_docs": []}
        self.mock_rag.answer_question.return_value = fake_response
        result = cb_module.chatbot.answer_question("")
        self.assertEqual(result, fake_response)
        self.mock_rag.answer_question.assert_called_once_with("")

if __name__ == "__main__":
    unittest.main()
