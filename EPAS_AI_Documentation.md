# توثيق نظام الذكاء الاصطناعي — مشروع EPAS
## Employee Performance Analytics System — AI & Machine Learning Module Documentation

**إصدار الموديل:** `epas-dual-ensemble-v1.0`  
**الهدف:** التوثيق الهندسي والعلمي الكامل لجزء الـ AI والـ Dataset وطريقة التدريب والاختبار والربط بالباك إند والتحضير لمناقشة مشروع التخرج.

---

## 1. هيكل ملفات جزء الـ AI في المشروع

```text
ML_Graduation/
├── EPAS_Graduation_Presentation_Final.pptx   # عرض المشروع الرئيسي
├── EPAS_Fair_Quarterly_Dataset.xlsx          # الداتا المعتمدة (3 شيتات: ML_Ready + Full_System + Data_Dictionary)
├── EPAS_ML_Ready.csv                         # نسخة CSV صافية (17 مدخل + 2 مخرج) للتدريب السريع أو Colab
├── EPAS_AI_Performance_Modeling.ipynb        # النوتبوك الكاملة (25 خلية منفذة بالرسومات والمقارنات)
├── EPAS_AI_Documentation.md                  # هذا الملف (التوثيق الشامل للموديل)
└── models/
    ├── epas_ai_bundle.joblib                 # حزمة الموديلات المدربة ومفسرات TreeSHAP الجاهزة للإنتاج
    ├── epas_predictor.py                     # كلاس التشغيل الجاهز للربط بالباك إند + حالات اختبار جاهزة
    └── model_card.json                       # ملخص مقاييس الأداء الرسمية بصيغة JSON
```

---

## 2. الدور المعماري للذكاء الاصطناعي في نظام EPAS

### لماذا نحتاج AI بجانب معادلة الـ KPI؟
نظام **EPAS** يحسب أولاً درجة رقمية موحدة (`kpi_value` من `0` إلى `100`) بمعادلة الأوزان الخماسية الثابتة:
* **Achievement (30%)** + **Task Quality (25%)** + **Manager Evaluation (20%)** + **Attendance (15%)** + **Commitment (10%)**.

لكن الاعتماد على تقطيع رقم الـ KPI بحدود ثابتة (`if-else` عند `50 / 70 / 85`) يعاني من **3 قصور جوهرية**:
1. **ظاهرة التغطية (Masking Effect / Sloppy Sprinter):** موظف يُنجز عدداً ضخماً من المهام بسرعة (`Achievement = 92%`) لكن بجودة ضعيفة (`Quality = 54%`) ومعدل إرجاع مرتفع للتعديل (`avg_return_count = 1.7`). المعادلة التجميعية تعطيه `KPI ≈ 74` (يظهر ظاهرياً كـ `Fully Meets`!) بينما أداؤه الفعلي يتطلب `Needs Improvement`.
2. **غياب الرؤية المستقبلية (No Early Warning):** المعادلة تصف الماضي فقط، ولا تكتشف الموظف الكفء الذي يتعرض لضغط مهام مفرط (`Overload`) وبدأ يتأخر في التسليم قبل انهيار أدائه في الربع التالي.
3. **غياب معامل الثقة وتفسير القرار:** الحدود الصماء تعامل درجة `70.1` مثل `84.9` دون تمييز الحالات الحدية (`Borderline`) التي تحتاج مراجعة الـ HR.

### الحل المعماري المعتمد (Dual-Task AI + TreeSHAP + Deterministic Weakness Engine)

```mermaid
flowchart LR
    DB[("PostgreSQL DB\n(TASK, EVALUATION,\nHR_RECORD, TRAINING)")] --> FE["17 Work-Based\nClean Features (X)"]
    FE --> M1["Task 1: Soft-Voting Ensemble\nCurrent Level Classifier"]
    FE --> M2["Task 2: Soft-Voting Ensemble\nNext-Quarter Predictor"]
    FE --> SHAP["Native TreeSHAP\nRoot-Cause Explainer"]
    FE --> WEAK["Rule-Based Engine\nWeakness & Training (< 70)"]

    M1 --> OUT["Unified JSON Output\n• performance_level + confidence\n• next_quarter_outlook + confidence\n• ai_level_drivers & ai_outlook_drivers\n• primary/secondary weakness & course level"]
    M2 --> OUT
    SHAP --> OUT
    WEAK --> OUT
```

عند قفل الربع السنوي (**`Close Quarter`**)، يقوم محرك الذكاء الاصطناعي بـ **4 مهام متكاملة**:
1. **المهمة الأولى (`Task 1 — Current Performance Level`):** تصنيف سياقي ذكي لمستوى الأداء الحالي إلى 4 فئات (`PIP`, `Needs Improvement`, `Fully Meets`, `Exceeds`) مع حساب نسبة الثقة `level_confidence_pct` وتحديد علامة المراجعة الحدية `borderline_review_flag` إذا قلت الثقة عن `65%`.
2. **المهمة الثانية (`Task 2 — Next-Quarter Outlook`):** إنذار مبكر يتنبأ بمسار الموظف في الربع القادم (`High Risk of Drop`, `Stable`, `Improving`) مع نسبة الثقة `outlook_confidence_pct`.
3. **تفسير القرار (`Explainable AI — TreeSHAP`):** استخراج أهم عاملين أثرا فعلياً في قرار الموديل لكل موظف على حدة (`ai_level_drivers` و `ai_outlook_drivers`).
4. **تحديد نقاط الضعف وترشيح التدريب (`Rule-Based Weakness Recommender`):** تحديد أقل بُعدين تحت درجة `70/100` بدقة رياضية **100%** وترشيح مستوى التدريب (`Foundation` للدرجة `< 50`، و `Standard` للدرجة `50–69`).

---

## 3. مواصفات الداتا المعتمدة (`EPAS_Fair_Quarterly_Dataset.xlsx`)

* **حجم البيانات:** `2,852` سجل ربع سنوي لـ `750` موظف على مدار 4 أرباع متتالية (`2025-Q4`, `2026-Q1`, `2026-Q2`, `2026-Q3`).
* **العدالة وعدم التحيز (`Fairness by Design`):** **صفر متغيرات ديموغرافية أو حساسة** — لا يوجد جنس، أو عمر، أو عرق، أو حالة اجتماعية، أو راتب، أو موقع جغرافي، أو رقم مدير (`ManagerID`) لمنع تعلم أي تحيز بشري أو إداري.
* **خلو تام من تسريب البيانات (`Zero Data Leakage`):** لا توجد أي أعمدة لاحقة للتقييم مثل حالة الفصل (`Termd`).
* **الاتساق الزمني (`Longitudinal Integrity`):** جميع السجلات مترابطة زمنياً؛ قيمة `prev_quarter_kpi` في أي ربع تساوي تماماً `kpi_value` للربع السابق لنفس الموظف، مع `0` قيم مفقودة.

### جدول المدخلات الـ 17 (`Input Features — X`)

| # | اسم الـ Feature | المدى | الجدول المصدر في PostgreSQL | الشرح الوظيفي |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `achievement_score` | `0 – 100` | `KPI_SCORE / TASK` | نسبة نقاط المهام المنجزة إلى المسندة (وزن 30%). |
| 2 | `quality_score` | `0 – 100` | `KPI_SCORE / TASK` | جودة المهام: 80% تقييم المدير الموزون بالحجم + 20% القبول من أول مرة (وزن 25%). |
| 3 | `evaluation_score` | `20 – 100` | `QUARTERLY_EVALUATION` | متوسط تقييم المدير الربع سنوي في الـ 5 معايير محولاً لمقياس 100 (وزن 20%). |
| 4 | `attendance_score` | `0 – 100` | `HR_RECORD` | الانضباط في الحضور: `100 - 5×الغياب - 2×التأخير` خلال الربع (وزن 15%). |
| 5 | `commitment_score` | `0 – 100` | `TASK & HR_RECORD` | نسبة التسليم في الموعد مطروحاً منها خصم الإنذارات السلوكية (وزن 10%). |
| 6 | `points_assigned` | `16 – 60` | `TASK` | إجمالي نقاط المهام المسندة في الربع (`Small=1, Med=2, Large=4, XL=8`). |
| 7 | `large_tasks_ratio` | `0.05 – 0.88` | `TASK` | نسبة نقاط المهام المعقدة (`Large` و `Extra Large`) من إجمالي شغل الموظف. |
| 8 | `first_time_acceptance_pct` | `15 – 100%` | `TASK` | نسبة المهام المقبولة من أول تسليم بدون إرجاع للتعديل. |
| 9 | `avg_return_count` | `0.00 – 3.20` | `TASK` | متوسط عدد مرات إرجاع المهمة الواحدة للتعديل (`Send Back / return_count`). |
| 10 | `overdue_tasks_count` | `0 – 15` | `TASK` | عدد المهام المتأخرة عن موعد التسليم النهائي في الربع. |
| 11 | `eval_criteria_std` | `0.00 – 1.65` | `QUARTERLY_EVALUATION` | الانحراف المعياري بين الـ 5 معايير في تقييم المدير (يكشف عدم توازن المهارات). |
| 12 | `quarter_absences` | `0 – 14` | `HR_RECORD` | عدد أيام الغياب غير المعتمد خلال الربع (الإجازات المعتمدة لا تُحسب). |
| 13 | `quarter_late_days` | `0 – 16` | `HR_RECORD` | عدد مرات التأخير الصباحي خلال الربع. |
| 14 | `conduct_warnings_count` | `0 – 3` | `HR_RECORD` | عدد الإنذارات السلوكية أو التأديبية المسجلة في الربع. |
| 15 | `prev_quarter_kpi` | `0 – 100` | `KPI_SCORE` | درجة الـ KPI في الربع السابق (أو الحالية إذا كان أول ربع للموظف). |
| 16 | `kpi_delta` | `-35 to +35` | `KPI_SCORE` | مقدار التغير عن الربع السابق (`Current KPI - Previous KPI`). |
| 17 | `attended_training` | `0 or 1` | `TRAINING_ENROLLMENT` | هل حضر الموظف التدريب المرشح له في الربع؟ (`1 = حضر`، `0 = لم يحضر`). |

### المخرجات المستهدفة (`Targets — Y`)

1. **`performance_level_id` (`Y1` — 4 فئات):**
   * `1` = `PIP` (**16.9%** — 481 سجل)
   * `2` = `Needs Improvement` (**27.2%** — 775 سجل)
   * `3` = `Fully Meets` (**38.4%** — 1,094 سجل)
   * `4` = `Exceeds` (**17.6%** — 502 سجل)
2. **`next_quarter_outlook_id` (`Y2` — 3 فئات):**
   * `0` = `High Risk of Drop` (**27.5%** — 785 سجل)
   * `1` = `Stable` (**47.6%** — 1,357 سجل)
   * `2` = `Improving` (**24.9%** — 710 سجل)

---

## 4. منهجية التدريب، المقارنة، واختيار الموديل النهائي

### 1. التقسيم المجموعي المانع للتسريب (`Employee-Grouped Splitting`)
بما أن الموظف الواحد له عدة سجلات عبر الأرباع، فإن التقسيم العشوائي للصفوف يؤدي لتسريب بصمة الموظف بين التدريب والاختبار. لذلك تم استخدام:
* **`GroupShuffleSplit` برقم `employee_id`:**
  * **مجموعة التدريب (`80%`):** `600` موظف (`2,280` سجل).
  * **مجموعة الاختبار (`20%`):** `150` موظف جديد تماماً لم يرهم الموديل أبداً (`572` سجل).
* **`StratifiedGroupKFold (5-Folds)`** داخل مجموعة التدريب لضبط ومقارنة الموديلات.

### 2. معمارية الموديل المعتمد (`EPAS Soft-Voting Ensemble`)
تم بناء مقارنة معيارية بين **6 خوارزميات منفردة** بالإضافة إلى **EPAS Soft-Voting Ensemble** الذي يدمج الاحتمالات المعايرة لثلاث عائلات مختلفة من النماذج:
1. **`Balanced Multinomial Logistic Regression`** (مع `StandardScaler` و `class_weight='balanced'`) — لضمان حدود خطية ناعمة ومعايرة احتمالية ممتازة.
2. **`Tuned XGBoost Classifier`** — لالتقاط التفاعلات غير الخطية المعقدة (مثل تفاعل السرعة العالية مع الجودة المنخفضة، أو ضغط العمل مع التأخير) وتوفير قيم **TreeSHAP** التفسيرية الدقيقة.
3. **`Random Forest Classifier`** — لتقليل التباين (`Variance Reduction`) وزيادة الثبات على الحالات الحدية.

---

## 5. نتائج التجارب والمقارنة المعيارية (على الـ 150 موظف الجدد)

### أولاً: نتائج المهمة الأولى (`Task 1: Current Performance Level`)

| النموذج | CV Macro-F1 | Test Accuracy | Test Macro-F1 | ROC-AUC (OvR) | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0. الحدود الثابتة بدون AI (`50/70/85`)** | — | 73.78% | 73.83% | — | — |
| **1. Logistic Regression (L2)** | 93.48% | 93.53% | 93.86% | 99.54% | 0.1517 |
| **2. Logistic Regression (Balanced)** | 93.96% | 94.06% | 94.46% | 99.56% | 0.1448 |
| **3. SVM (RBF Kernel)** | 93.09% | 92.66% | 92.74% | 99.47% | 0.1623 |
| **4. Random Forest** | 93.64% | 93.71% | 93.90% | 99.44% | 0.1850 |
| **5. HistGradientBoosting** | 94.45% | 91.78% | 92.33% | 99.25% | 0.3671 |
| **6. XGBoost (Tuned)** | 94.06% | 93.53% | 93.84% | 99.44% | 0.1732 |
| **7. EPAS Soft-Voting Ensemble** | **94.24%** | **93.71%** | **94.12%** | **99.59%** | **0.1444** |

**الأداء التفصيلي لكل فئة في `Task 1`:**
* **`PIP`:** Precision = `98.00%` | Recall = `95.15%` | F1 = **`96.55%`**
* **`Needs Improvement`:** Precision = `90.70%` | Recall = `93.98%` | F1 = **`92.31%`**
* **`Fully Meets`:** Precision = `92.45%` | Recall = `93.78%` | F1 = **`93.11%`**
* **`Exceeds`:** Precision = `97.73%` | Recall = `91.49%` | F1 = **`94.51%`**
* **ملاحظة حاسمة:** مصفوفة الارتباك (`Confusion Matrix`) سجلت **صفر أخطاء غير متجاورة**، ومتوسط ثقة الموديل في التوقعات الصحيحة بلغ **`94.1%`** مقابل **`69.5%`** فقط في الحالات الحدية محل الخلاف.

### ثانياً: نتائج المهمة الثانية (`Task 2: Next-Quarter Early Warning`)

| النموذج | CV Macro-F1 | Test Accuracy | Test Macro-F1 | ROC-AUC (OvR) | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Logistic Regression (L2)** | 92.36% | 91.26% | 91.45% | 97.71% | 0.2522 |
| **2. Logistic Regression (Balanced)** | 91.76% | 90.91% | 91.12% | 97.57% | 0.2791 |
| **3. SVM (RBF Kernel)** | 93.13% | 91.08% | 91.28% | 97.71% | 0.2529 |
| **4. Random Forest** | 92.69% | **91.78%** | **91.99%** | 98.20% | 0.2342 |
| **5. HistGradientBoosting** | 92.36% | 91.61% | 91.83% | 98.17% | 0.3387 |
| **6. XGBoost (Tuned)** | 92.85% | 90.91% | 91.15% | **98.40%** | **0.2192** |
| **7. EPAS Soft-Voting Ensemble** | **93.26%** | **91.43%** | **91.65%** | **98.30%** | **0.2223** |

**الأداء التفصيلي لكل فئة في `Task 2`:**
* **`High Risk of Drop`:** Precision = `92.31%` | Recall = `91.76%` | F1 = **`92.04%`**
* **`Stable`:** Precision = `91.67%` | Recall = `89.19%` | F1 = **`90.41%`**
* **`Improving`:** Precision = `90.07%` | Recall = `95.10%` | F1 = **`92.52%`**

---

## 6. تفسير القرارات (`TreeSHAP`) وإثبات جدوى التدريب

باستخدام **Native TreeSHAP (`pred_contribs=True`)** من شجرة `XGBoost` المدربة:
1. **العوامل الأهم لتصنيف المستوى الحالي (`Task 1`):**
   `evaluation_score` ثم `commitment_score` ثم `quality_score` ثم `achievement_score` ثم `first_time_acceptance_pct` و `avg_return_count`.
2. **العوامل الأهم للتنبؤ بالربع القادم (`Task 2`):**
   `attended_training` ثم `points_assigned` (ضغط العمل) ثم `conduct_warnings_count` ثم `avg_return_count` ثم `eval_criteria_std` و `overdue_tasks_count`.
3. **إثبات أثر التدريب إحصائياً (إجابة سؤال شاشة الـ HR *"Did training help?"*):**
   الموظفون الذين حضروا التدريب المرشح (`attended_training = 1`) تحسّن أداؤهم في الربع التالي بنسبة **`85.3%`** وتراجع منهم **`2.7%`** فقط، مقارنة بنسبة تراجع **`37.5%`** لغير الحاضرين.

---

## 7. دليل التشغيل والربط البرمجي مع الباك إند (API / Backend Integration)

### 1. اختبار الموديل محلياً
```powershell
python models\epas_predictor.py
```

### 2. استدعاء الموديل داخل `Django REST Framework` أو `FastAPI`
يتم تحميل `EPASPredictor` **مرة واحدة فقط** عند بدء السيرفر، ثم استدعاء `predict(record_dict)` عند قفل الربع (`Close Quarter`):

```python
from models.epas_predictor import EPASPredictor

# يُحمل مرة واحدة عند تشغيل السيرفر
epas_ai = EPASPredictor()

# تمرير الـ 17 حقل المستخرجة من PostgreSQL للموظف في نهاية الربع
employee_quarter_features = {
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
}

prediction = epas_ai.predict(employee_quarter_features)
```

### 3. شكل الـ JSON الناتج من `epas_ai.predict(...)`
```json
{
  "model_version": "epas-dual-ensemble-v1.0",
  "formula_kpi_value": 75.1,
  "performance_level_id": 2,
  "performance_level": "Needs Improvement",
  "level_confidence_pct": 98.9,
  "borderline_review_flag": false,
  "next_quarter_outlook_id": 0,
  "next_quarter_outlook": "High Risk of Drop",
  "outlook_confidence_pct": 93.9,
  "ai_level_drivers": [
    "Task Quality Score (58.2)",
    "Task Rework / Return Rate (1.69)"
  ],
  "ai_outlook_drivers": [
    "Assigned Workload Points (52)",
    "Task Rework / Return Rate (1.69)"
  ],
  "weakness_recommendations": {
    "primary_weakness": "Task Quality (58.2/100)",
    "primary_training_level": "Standard",
    "secondary_weakness": "Manager Evaluation (64.0/100)",
    "secondary_training_level": "Standard"
  }
}
```

---

## 8. أهم أسئلة لجنة المناقشة وإجاباتها النموذجية المختصرة

1. **س: لماذا استخدمتم Machine Learning طالما توجد معادلة KPI رياضية؟**
   * **ج:** معادلة الـ KPI خطية تجميعية تتعرض لظاهرة الـ *Masking Effect* (ارتفاع السرعة يغطي على سوء الجودة وكثرة الإرجاع)، وعند اختبار الحدود الثابتة للـ KPI حققت دقة **73.78%** فقط، بينما رفع الموديل الدقة إلى **93.71%** لأنه يدرك التفاعل بين الـ 17 مؤشراً، بالإضافة لتوفيره التنبؤ المبكر بالربع القادم (`91.43%`) ومعامل ثقة معاير وتفسير سببي بـ `TreeSHAP`.

2. **س: لماذا لم تجعلوا الموديل يتوقع الـ `Weakness Point` بدلاً من الـ Rule-Based Engine؟**
   * **ج:** لأن بُعد الضعف معرف رياضياً في النظام بأنه أقل بُعد تحت درجة `70/100` من الأبعاد الخمسة المحسوبة، فحسابه رياضياً يعطي دقة **100%** بلا احتمال خطأ، بينما دور الـ AI هو تشخيص **السبب الجذري (`TreeSHAP Drivers`)** وراء هبوط المستوى والتنبؤ بنقاط الضعف المستقبلية قبل وقوعها.

3. **س: كيف ضمنتم عدالة الموديل (`Fairness`) وعدم حدوث `Data Leakage`؟**
   * **ج:** أولاً باستبعاد كافة السمات الحساسة (الجنس، العمر، العرق، الراتب، ورقم المدير) والاعتماد حصرياً على بيانات العمل المسجلة. وثانياً بتطبيق **`GroupShuffleSplit` و `StratifiedGroupKFold` على `employee_id`** بحيث لا يظهر نفس الموظف في التدريب والاختبار معاً.
