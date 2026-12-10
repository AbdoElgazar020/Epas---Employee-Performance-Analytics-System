"""
EPAS — Production AI Inference & Rule-Based Weakness Module
Loads `epas_ai_bundle.joblib` and provides single-record and batch inference
ready for Django REST Framework or FastAPI deployment.
"""
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


class EPASPredictor:
    def __init__(self, bundle_path: str | None = None):
        if bundle_path is None:
            bundle_path = os.path.join(os.path.dirname(__file__), "epas_ai_bundle.joblib")
        self.bundle = joblib.load(bundle_path)
        self.model_version = self.bundle["model_version"]
        self.feature_cols = self.bundle["feature_cols"]
        self.level_names = self.bundle["level_names"]
        self.outlook_names = self.bundle["outlook_names"]
        self.human_labels = self.bundle["human_feature_labels"]
        self.level_clf = self.bundle["level_classifier"]
        self.outlook_clf = self.bundle["outlook_classifier"]
        self.booster_level = self.bundle["xgb_shap_level"].get_booster()
        self.booster_outlook = self.bundle["xgb_shap_outlook"].get_booster()

    @staticmethod
    def evaluate_weaknesses(record: dict) -> dict:
        dims = {
            "Achievement": float(record["achievement_score"]),
            "Task Quality": float(record["quality_score"]),
            "Manager Evaluation": float(record["evaluation_score"]),
            "Attendance": float(record["attendance_score"]),
            "Commitment": float(record["commitment_score"]),
        }
        below_70 = sorted([(k, v) for k, v in dims.items() if v < 70.0], key=lambda x: x[1])
        if not below_70:
            return {
                "primary_weakness": "None",
                "primary_training_level": "None",
                "secondary_weakness": "None",
                "secondary_training_level": "None",
            }
        p_name, p_val = below_70[0]
        p_lvl = "Foundation" if p_val < 50.0 else "Standard"
        if len(below_70) >= 2:
            s_name, s_val = below_70[1]
            s_lvl = "Foundation" if s_val < 50.0 else "Standard"
            sec_str = f"{s_name} ({s_val:.1f}/100)"
        else:
            sec_str, s_lvl = "None", "None"
        return {
            "primary_weakness": f"{p_name} ({p_val:.1f}/100)",
            "primary_training_level": p_lvl,
            "secondary_weakness": sec_str,
            "secondary_training_level": s_lvl,
        }

    def predict(self, record: dict) -> dict:
        x_df = pd.DataFrame([record])[self.feature_cols]
        kpi_val = round(
            0.30 * float(record["achievement_score"])
            + 0.25 * float(record["quality_score"])
            + 0.20 * float(record["evaluation_score"])
            + 0.15 * float(record["attendance_score"])
            + 0.10 * float(record["commitment_score"]),
            1,
        )

        p1_proba = self.level_clf.predict_proba(x_df)[0]
        p1_idx = int(np.argmax(p1_proba))
        p1_conf = round(float(p1_proba[p1_idx] * 100), 1)

        p2_proba = self.outlook_clf.predict_proba(x_df)[0]
        p2_idx = int(np.argmax(p2_proba))
        p2_conf = round(float(p2_proba[p2_idx] * 100), 1)

        dm = xgb.DMatrix(x_df, feature_names=self.feature_cols)
        s1 = self.booster_level.predict(dm, pred_contribs=True)[0, p1_idx, :-1]
        s2 = self.booster_outlook.predict(dm, pred_contribs=True)[0, p2_idx, :-1]

        top1 = np.argsort(s1)[::-1][:2]
        top2 = np.argsort(s2)[::-1][:2]

        return {
            "model_version": self.model_version,
            "formula_kpi_value": kpi_val,
            "performance_level_id": p1_idx + 1,
            "performance_level": self.level_names[p1_idx],
            "level_confidence_pct": p1_conf,
            "borderline_review_flag": bool(p1_conf < 65.0),
            "next_quarter_outlook_id": p2_idx,
            "next_quarter_outlook": self.outlook_names[p2_idx],
            "outlook_confidence_pct": p2_conf,
            "ai_level_drivers": [
                f"{self.human_labels[self.feature_cols[i]]} ({record[self.feature_cols[i]]})"
                for i in top1
            ],
            "ai_outlook_drivers": [
                f"{self.human_labels[self.feature_cols[i]]} ({record[self.feature_cols[i]]})"
                for i in top2
            ],
            "weakness_recommendations": self.evaluate_weaknesses(record),
        }


if __name__ == "__main__":
    import json

    predictor = EPASPredictor()
    print(f"Loaded EPAS AI Bundle successfully -> Version: {predictor.model_version}\n")

    # تقدر تعدل أرقام أي موظف هنا وتجرب الموديل مباشرة
    test_cases = {
        "1) موظف سريع بس جودته ضعيفة وبيرجعله شغل كتير (Masking Case - KPI ~74.6)": {
            "achievement_score": 90.4,
            "quality_score": 58.2,
            "evaluation_score": 64.0,
            "attendance_score": 88.0,
            "commitment_score": 74.0,
            "points_assigned": 52,
            "large_tasks_ratio": 0.55,
            "first_time_acceptance_pct": 52.0,
            "avg_return_count": 1.69,
            "overdue_tasks_count": 3,
            "eval_criteria_std": 1.15,
            "quarter_absences": 1,
            "quarter_late_days": 3,
            "conduct_warnings_count": 0,
            "prev_quarter_kpi": 76.0,
            "kpi_delta": -1.4,
            "attended_training": 0,
        },
        "2) موظف ملتزم حضر التدريب ومستواه بيتطور (Rising / Improving)": {
            "achievement_score": 82.0,
            "quality_score": 79.5,
            "evaluation_score": 78.0,
            "attendance_score": 94.0,
            "commitment_score": 85.0,
            "points_assigned": 34,
            "large_tasks_ratio": 0.50,
            "first_time_acceptance_pct": 86.0,
            "avg_return_count": 0.30,
            "overdue_tasks_count": 0,
            "eval_criteria_std": 0.35,
            "quarter_absences": 0,
            "quarter_late_days": 3,
            "conduct_warnings_count": 0,
            "prev_quarter_kpi": 73.5,
            "kpi_delta": 8.8,
            "attended_training": 1,
        },
        "3) موظف ممتاز ومستقر (Exceeds Performer)": {
            "achievement_score": 95.0,
            "quality_score": 92.0,
            "evaluation_score": 90.0,
            "attendance_score": 98.0,
            "commitment_score": 94.0,
            "points_assigned": 38,
            "large_tasks_ratio": 0.65,
            "first_time_acceptance_pct": 93.0,
            "avg_return_count": 0.12,
            "overdue_tasks_count": 0,
            "eval_criteria_std": 0.25,
            "quarter_absences": 0,
            "quarter_late_days": 1,
            "conduct_warnings_count": 0,
            "prev_quarter_kpi": 91.5,
            "kpi_delta": 2.2,
            "attended_training": 0,
        },
    }

    for title, sample_employee in test_cases.items():
        print("=" * 72)
        print(title)
        print("=" * 72)
        result = predictor.predict(sample_employee)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print()

