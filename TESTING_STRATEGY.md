# 🧪 Testing Strategy Guide

A comprehensive guide to test the AI Timetable Generator and improve its accuracy.

---

## 📊 Step-by-Step Testing Process

### Step 1: Generate Training Data

```bash
python generate_datasets.py
```

**What it does**: Creates synthetic training data in `data/raw/`:

- `historical_timetables.csv` - Past schedules for pattern learning
- `conflict_records.csv` - Conflict data for detector training
- `conflict_prone_slots.csv` - Slot conflict rates
- `teacher_workload.csv` - Workload history
- `adjustment_scenarios.csv` - Dynamic adjustment examples

**Verify**: Check that all 5 CSV files exist in `data/raw/`.

---

### Step 2: Train Models

```bash
python train_models.py
```

**Expected Output** (with new accuracy improvements):

```
Training Conflict Detector...
  Running GridSearchCV (this may take a moment)...
  Best Parameters: {...}
✓ Conflict Detector trained!
  Test Accuracy: ~75-85%
  F1 Score: ~0.7-0.85
  Cross-Validation Accuracy: ~72-82% (+/- 2-5%)

Training Conflict Predictor...
  Using polynomial features: 54 features
✓ Conflict Predictor trained!
  Best Alpha: 0.1 or 1.0
  R² Score: ~0.5-0.7
  Cross-Validation R²: ~0.4-0.6

Training Workload Balancer...
  Optimal K found: 3
✓ Workload Balancer trained!
  Silhouette Score: ~0.3-0.5

Training Dynamic Adjuster...
✓ Dynamic Adjuster trained!
  Test Accuracy: ~85-95%
  Cross-Validation Accuracy: ~80-92%
```

**Key Metrics to Check**:
| Model | Target Accuracy | Poor | Good | Excellent |
|-------|----------------|------|------|-----------|
| Conflict Detector | Accuracy | <60% | 60-80% | >80% |
| Conflict Predictor | R² Score | <0.3 | 0.3-0.6 | >0.6 |
| Workload Balancer | Silhouette | <0.2 | 0.2-0.4 | >0.4 |
| Dynamic Adjuster | Accuracy | <70% | 70-85% | >85% |

---

### Step 3: Generate Timetable

```bash
python main.py
```

**What to verify**:

1. ✓ "No conflicts detected!" should appear
2. ✓ Workload Balance Score > 70%
3. ✓ All requested classes are scheduled
4. ✓ Output file created at `data/generated/final_timetable.csv`

---

### Step 4: Run Feature Tests

```bash
python test_system.py
```

**Expected**: All 5 tests pass:

- ✓ Pattern Learning works!
- ✓ Conflict Detection works!
- ✓ Conflict Prediction works!
- ✓ Workload Balancing works!
- ✓ Dynamic Adjustment works!

---

## 🔧 Improving Accuracy

### If Conflict Detector Accuracy is Low (<70%)

1. **Increase training data**:

   ```python
   # In generate_datasets.py, change:
   df_conflicts = self.generate_conflict_records(500)  # was 300
   ```

2. **Add more features** in `conflict_detector.py`:

   - Teacher experience level
   - Classroom type/features

3. **Tune hyperparameters**:
   ```python
   param_grid = {
       'n_estimators': [200, 300, 500],  # Try more trees
       'max_depth': [10, 15, 20],         # Deeper trees
   }
   ```

### If Conflict Predictor R² is Low (<0.4)

1. **Use more historical data**:

   - Change `n_records=200` in `generate_conflict_prone_slots()`

2. **Adjust polynomial degree**:

   ```python
   self.poly = PolynomialFeatures(degree=3)  # Try degree=3
   ```

3. **Check for data issues**: Ensure conflict rates have variance (not all 0.3)

### If Workload Balancer Silhouette is Low (<0.25)

1. **Normalize features** (already implemented)
2. **Try different K values** manually:
   ```python
   WorkloadBalancer(n_clusters=4, auto_select_k=False)
   ```

---

## ✅ Validation Checklist

Run after every major change:

- [ ] All CSV files generated correctly
- [ ] All models train without errors
- [ ] Each model reports reasonable accuracy metrics
- [ ] Timetable generates without conflicts
- [ ] `test_system.py` passes all tests
- [ ] Generated timetable has no double-bookings

---

## 🎯 Performance Benchmarks

| Metric             | Minimum | Target | Ideal |
| ------------------ | ------- | ------ | ----- |
| Training Time      | <30s    | <15s   | <10s  |
| Conflict-free Rate | 95%     | 98%    | 100%  |
| Workload Balance   | 60%     | 75%    | 90%   |
| Adjustment Success | 70%     | 85%    | 95%   |

---

## 🐛 Troubleshooting

### "Model not trained yet!" Error

- Run `python train_models.py` first

### Low Accuracy Scores

- Increase training data size
- Check data quality in CSV files
- Verify feature engineering is correct

### Conflicts Still Occurring

- Lower the conflict probability threshold in `main.py`:
  ```python
  if conflict_check['conflict_probability'] < 0.3:  # was 0.5
  ```

### Memory Issues During GridSearchCV

- Reduce param_grid options
- Set `use_grid_search=False` for faster training
