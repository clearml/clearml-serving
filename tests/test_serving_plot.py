from unittest import TestCase
from unittest.mock import Mock

from clearml_serving.serving.endpoints import ModelEndpoint
from clearml_serving.serving.model_request_processor import ModelRequestProcessor


class TestServingPlot(TestCase):
    def test_auto_update_endpoint_weights(self):
        processor = ModelRequestProcessor.__new__(ModelRequestProcessor)
        processor._task = Mock()
        processor._task._get_app_server.return_value = "https://example.test"
        processor._instance_task = Mock()
        processor._model_monitoring = {}
        processor._canary_endpoints = {}
        processor._model_monitoring_endpoints = {
            "auto/1": ModelEndpoint(engine_type="custom", serving_url="auto", version="1", model_id="one")
        }
        processor._endpoints = {}
        logger = processor._instance_task.get_logger.return_value

        processor._update_serving_plot()
        graph = logger.report_plotly.call_args[1]["figure"]["data"][0]
        self.assertEqual(graph["link"]["value"], [1.0])

        processor._endpoints["fixed"] = ModelEndpoint(engine_type="custom", serving_url="fixed", model_id="two")
        processor._update_serving_plot()
        graph = logger.report_plotly.call_args[1]["figure"]["data"][0]
        self.assertEqual(graph["link"]["value"], [0.5, 0.5])
