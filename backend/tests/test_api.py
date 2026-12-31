import unittest

from backend.app.main import (
    SCENARIO_PRESETS,
    TelemetryInput,
    WorkOrderPayload,
    delete_work_order,
    get_presets,
    health,
    list_work_orders,
    optimize_setpoint,
    predict,
    save_work_order,
)


class TestTwinPulseAPI(unittest.TestCase):
    def test_health_and_calibrated_metrics(self):
        res = health()
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["model_loaded"])
        self.assertGreater(res["metrics"]["binary_roc_auc"], 0.95)
        self.assertIn("brier_score", res["metrics"])

    def test_all_fault_presets_and_hydraulics(self):
        presets = get_presets()
        for key, preset in presets.items():
            inp = TelemetryInput(**{k: v for k, v in preset.items() if k != "label"})
            pred = predict(inp)
            self.assertEqual(pred["fault_mode"], key)
            phys = pred["derived_physics"]
            for field in (
                "power_kw",
                "flow_m3h",
                "head_m",
                "npsh_margin_m",
                "hydraulic_eff_pct",
                "vibration_mm_s",
                "iso_10816_zone",
            ):
                self.assertIn(field, phys)
            self.assertEqual(len(pred["top_drivers"]), 3)
            self.assertIn("shap_pp", pred["top_drivers"][0])

    def test_process_optimizer_reduces_risk(self):
        presets = get_presets()
        for key in ("Bearing_Wear", "Cavitation_Torque", "Thermal_Overload"):
            preset = presets[key]
            inp = TelemetryInput(**{k: v for k, v in preset.items() if k != "label"})
            opt = optimize_setpoint(inp)
            self.assertLess(opt["after"]["risk_pct"], opt["before"]["risk_pct"])
            self.assertGreaterEqual(opt["after"]["rul_hours"], opt["before"]["rul_hours"])
            self.assertIn("roi", opt)
            self.assertGreaterEqual(opt["roi"]["rul_gain_hours"], 0)

    def test_work_order_persistence(self):
        wo_id = "WO-TEST-001"
        payload = {"asset": "PUMP-SKID-01", "test": True}
        saved = save_work_order(
            WorkOrderPayload(
                work_order_id=wo_id,
                fault_mode="Cavitation_Torque",
                risk_pct=62.7,
                rul_hours=72,
                payload=payload,
            )
        )
        self.assertTrue(saved["saved"])
        orders = list_work_orders()
        matched = [o for o in orders if o["id"] == wo_id]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["payload"]["asset"], "PUMP-SKID-01")
        deleted = delete_work_order(wo_id)
        self.assertTrue(deleted["deleted"])


if __name__ == "__main__":
    unittest.main()
