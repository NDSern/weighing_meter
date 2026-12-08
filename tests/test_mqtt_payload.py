import json
import sys
import unittest
from unittest.mock import Mock, patch

try:
    import paho.mqtt.client  # noqa: F401
except ModuleNotFoundError:
    sys.modules.setdefault("paho", Mock())
    sys.modules.setdefault("paho.mqtt", Mock())
    sys.modules.setdefault("paho.mqtt.client", Mock())

from mqtt_service import MqttService, build_weighbridge_payload, serialize_weighbridge_payload


class MqttPayloadTests(unittest.TestCase):
    def test_builds_canonical_identity_and_timestamp(self):
        with patch("mqtt_service.WEIGHBRIDGE_ID", "07ad7452-a66f-442b-9029-3d7abd2443f5"):
            payload = build_weighbridge_payload({
                "offline_event_id": "session-001",
                "timestamp": "2026-08-22T10:15:30.123+00:00",
                "official_plate": "15C-123.45",
                "stable_weight": 28500,
                "photos": [{"url": "/storage/photo.jpg"}],
            })

        self.assertEqual(payload["edge_event_id"], "session-001")
        self.assertNotIn("event_id", payload)
        self.assertEqual(payload["weighbridge_id"], "07ad7452-a66f-442b-9029-3d7abd2443f5")
        self.assertEqual(payload["timestamp"], "2026-08-22T10:15:30.123Z")
        self.assertEqual(payload["gross_weight_kg"], 28500)

    def test_hp1_guide_payload_with_real_tare(self):
        with patch("mqtt_service.WEIGHBRIDGE_ID", "07ad7452-a66f-442b-9029-3d7abd2443f5"):
            payload = build_weighbridge_payload({
                "offline_event_id": "hp1-20260824-110000-000001",
                "timestamp": "2026-08-24T11:00:00.000+07:00",
                "official_plate": "15C-240.84",
                "stable_weight": 28400,
                "tare_weight_kg": 8500,
            }, "gate_in")

        self.assertEqual(payload, {
            "edge_event_id": "hp1-20260824-110000-000001",
            "weighbridge_id": "07ad7452-a66f-442b-9029-3d7abd2443f5",
            "timestamp": "2026-08-24T04:00:00.000Z",
            "vehicle_plate": "15C-240.84",
            "transaction_type": "gate_in",
            "gross_weight_kg": 28400,
            "ocr_plate_read": "15C-240.84",
            "photos": [],
            "tare_weight_kg": 8500,
        })

    def test_hp2_guide_payload_with_real_tare(self):
        with patch("mqtt_service.WEIGHBRIDGE_ID", "a095b1a9-65a8-4802-a9dc-a617412e96f1"):
            payload = build_weighbridge_payload({
                "offline_event_id": "hp2-20260824-110500-000001",
                "timestamp": "2026-08-24T11:05:00.000+07:00",
                "official_plate": "15C-326.77",
                "stable_weight": 28500,
                "tare_weight_kg": 9000,
            }, "gate_out")

        self.assertEqual(payload["weighbridge_id"], "a095b1a9-65a8-4802-a9dc-a617412e96f1")
        self.assertEqual(payload["transaction_type"], "gate_out")
        self.assertEqual(payload["tare_weight_kg"], 9000)

    def test_builds_weight_event_when_plate_is_unreadable(self):
        with patch("mqtt_service.WEIGHBRIDGE_ID", "100ecc11-dbcb-4c23-8e89-d41ccefcda37"):
            payload = build_weighbridge_payload({
                "offline_event_id": "session-no-plate",
                "timestamp": "2026-08-24T15:20:37.532+00:00",
                "official_plate": "UNKNOWN",
                "ocr_plate_read": None,
                "stable_weight": 39220,
                "metadata": {
                    "plate_status": "unreadable",
                    "lpr_classification": "no_plate_detection",
                },
            })

        self.assertEqual(payload["vehicle_plate"], "UNKNOWN")
        self.assertIsNone(payload["ocr_plate_read"])
        self.assertEqual(payload["gross_weight_kg"], 39220)
        self.assertEqual(payload["metadata"]["plate_status"], "unreadable")

    def test_serializes_strict_raw_utf8_json(self):
        payload = {
            "weighbridge_id": "07ad7452-a66f-442b-9029-3d7abd2443f5",
            "edge_event_id": "event-001",
            "vehicle_plate": "15C-240.84",
            "gross_weight_kg": 28400,
            "remarks": "Cân tự động",
        }

        serialized = serialize_weighbridge_payload(payload)

        self.assertEqual(json.loads(serialized), payload)
        self.assertIn("Cân tự động", serialized)
        self.assertNotIn("NaN", serialized)

    def test_rejects_non_json_number(self):
        with self.assertRaises(ValueError):
            serialize_weighbridge_payload({"gross_weight_kg": float("nan")})

    def test_publish_explicitly_disables_retain(self):
        info = Mock(rc=0)
        info.is_published.return_value = True
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.publish.return_value = info
        service._log = Mock()

        with patch("mqtt_service.mqtt.MQTT_ERR_SUCCESS", 0), patch(
            "mqtt_service.MQTT_TOPIC", "smartport/weighbridge/test/events",
        ), patch("mqtt_service.MQTT_QOS", 1):
            result = service.publish_weighbridge_event({
                "offline_event_id": "event-002",
                "timestamp": "2026-08-24T11:00:00.000+07:00",
                "official_plate": "15C-240.84",
                "stable_weight": 28400,
            })

        self.assertTrue(result)
        _, kwargs = service._client.publish.call_args
        self.assertEqual(kwargs, {"qos": 1, "retain": False})
        self.assertEqual(json.loads(service._client.publish.call_args.args[1])["edge_event_id"], "event-002")

    def test_publish_rejection_returns_false(self):
        info = Mock(rc=4)
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.publish.return_value = info
        service._log = Mock()

        with patch("mqtt_service.mqtt.MQTT_ERR_SUCCESS", 0):
            result = service.publish_weighbridge_event({
                "offline_event_id": "event-rejected",
                "official_plate": "15C-240.84",
                "stable_weight": 28400,
            })

        self.assertFalse(result)
        self.assertIn("rejected rc=4", service._log.call_args.args[1])

    def _rejecting_service(self, rc):
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.publish.return_value = Mock(rc=rc)
        service._log = Mock()
        return service

    def _publish(self, service):
        with patch("mqtt_service.mqtt.MQTT_ERR_SUCCESS", 0), patch("mqtt_service.mqtt.MQTT_ERR_NO_CONN", 4):
            return service.publish_weighbridge_event({
                "offline_event_id": "event-retry",
                "official_plate": "15C-240.84",
                "stable_weight": 28400,
            })

    def test_not_connected_rejection_logged_once_per_disconnect(self):
        service = self._rejecting_service(4)

        results = [self._publish(service) for _ in range(5)]

        self.assertEqual(results, [False] * 5)
        self.assertEqual([c.args[0] for c in service._log.call_args_list], ["WARNING"])

        service._on_connect(None, None, None, 0, None)
        summary = service._log.call_args_list[-1].args[1]
        self.assertIn("4 further not-connected rejections", summary)

        service._log.reset_mock()
        self._publish(service)
        self.assertEqual([c.args[0] for c in service._log.call_args_list], ["WARNING"])

    def test_other_rejection_codes_still_log_each_error(self):
        service = self._rejecting_service(5)

        for _ in range(3):
            self._publish(service)

        self.assertEqual([c.args[0] for c in service._log.call_args_list], ["ERROR"] * 3)

    def test_publish_ack_timeout_returns_false(self):
        info = Mock(rc=0, mid=42)
        info.is_published.return_value = False
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.publish.return_value = info
        service._log = Mock()

        with patch("mqtt_service.mqtt.MQTT_ERR_SUCCESS", 0):
            result = service.publish_weighbridge_event({
                "offline_event_id": "event-timeout",
                "official_plate": "15C-240.84",
                "stable_weight": 28400,
            }, wait_for_ack=True, timeout=0.25)

        self.assertFalse(result)
        info.wait_for_publish.assert_called_once_with(timeout=0.25)
        self.assertIn("ack timeout", service._log.call_args.args[1])

    def test_publish_exception_returns_false(self):
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.publish.side_effect = RuntimeError("socket failed")
        service._log = Mock()

        result = service.publish_weighbridge_event({
            "offline_event_id": "event-exception",
            "official_plate": "15C-240.84",
            "stable_weight": 28400,
        })

        self.assertFalse(result)
        self.assertIn("socket failed", service._log.call_args.args[1])

    def test_start_propagates_synchronous_connection_failure(self):
        service = MqttService.__new__(MqttService)
        service._client = Mock()
        service._client.connect_async.side_effect = RuntimeError("bad broker config")
        service._log = Mock()

        with self.assertRaisesRegex(RuntimeError, "bad broker config"):
            service.start()

        service._client.loop_start.assert_not_called()

    def test_legacy_local_end_timestamp_is_normalized(self):
        payload = build_weighbridge_payload({
            "offline_event_id": "session-002",
            "end": "2026-08-22 17:15:30",
            "official_plate": "15C-123.45",
            "stable_weight": 28500,
        })

        self.assertRegex(payload["timestamp"], r"^2026-08-22T\d{2}:15:30\.000Z$")

    def test_rejects_nonpositive_weight(self):
        with self.assertRaises(ValueError):
            build_weighbridge_payload({
                "offline_event_id": "session-003",
                "official_plate": "15C-123.45",
                "stable_weight": 0,
            })

    def test_rejects_blank_plate(self):
        for plate in ("", "   ", "none", "NONE"):
            with self.subTest(plate=plate), self.assertRaises(ValueError):
                build_weighbridge_payload({
                    "offline_event_id": "session-004",
                    "official_plate": plate,
                    "stable_weight": 28500,
                })


class MqttCallbackApiTests(unittest.TestCase):
    def _service(self):
        with patch("mqtt_service.mqtt") as fake:
            fake.CallbackAPIVersion.VERSION2 = "v2"
            service = MqttService()
        return service, fake

    def test_client_is_built_with_callback_api_v2(self):
        _, fake = self._service()
        self.assertEqual(fake.Client.call_args.kwargs["callback_api_version"], "v2")

    def test_v2_connect_callback_marks_connected_only_on_success(self):
        service, _ = self._service()
        service._on_connect(Mock(), None, {}, 0, Mock())
        self.assertTrue(service.connected)
        service._on_connect(Mock(), None, {}, 5, Mock())
        self.assertFalse(service.connected)

    def test_v2_disconnect_callback_clears_connected(self):
        service, _ = self._service()
        service._connected = True
        service._on_disconnect(Mock(), None, Mock(), 0, Mock())
        self.assertFalse(service.connected)

    def test_reason_code_objects_are_understood(self):
        service, _ = self._service()
        reason = Mock()
        reason.value = 0
        service._on_connect(Mock(), None, {}, reason, Mock())
        self.assertTrue(service.connected)


if __name__ == "__main__":
    unittest.main()
