import pandas as pd
import numpy as np
from main import AITimetableGenerator
from utils.validator import TimetableValidator

def test_all_features():
    """Test all 5 AI features with comprehensive validation"""
    
    print("="*80)
    print("COMPREHENSIVE AI TIMETABLE GENERATOR TESTING")
    print("="*80 + "\n")
    
    # Track test results
    test_results = []
    
    generator = AITimetableGenerator()
    
    # Test 1: Pattern Learning
    print("TEST 1: Pattern Learning")
    print("-"*80)
    try:
        best_slots = generator.pattern_learner.get_best_slots('T001', 'Mathematics', top_n=5)
        print("Top 5 slots for T001 teaching Mathematics:")
        for slot in best_slots:
            print(f"  {slot['day']} {slot['time_slot']}: Score {slot['score']:.3f}")
        
        # Validate scores are reasonable (0-1 range)
        valid_scores = all(0 <= s['score'] <= 1 for s in best_slots)
        assert valid_scores, "Scores should be in [0, 1] range"
        assert len(best_slots) == 5, "Should return exactly 5 slots"
        
        print("✓ Pattern Learning PASSED!\n")
        test_results.append(('Pattern Learning', True, None))
    except Exception as e:
        print(f"✗ Pattern Learning FAILED: {e}\n")
        test_results.append(('Pattern Learning', False, str(e)))
    
    # Test 2: Conflict Detection
    print("TEST 2: Conflict Detection")
    print("-"*80)
    try:
        conflict_check = generator.conflict_detector.predict_conflict(
            'T001', 'Mathematics', 'C001', 'Monday', '10:00-11:00'
        )
        print(f"Conflict Probability: {conflict_check['conflict_probability']:.2%}")
        print(f"Conflict Predicted: {conflict_check['conflict_predicted']}")
        
        # Validate probability is in [0, 1]
        assert 0 <= conflict_check['conflict_probability'] <= 1, "Probability should be in [0, 1]"
        assert isinstance(conflict_check['conflict_predicted'], bool), "Prediction should be boolean"
        
        print("✓ Conflict Detection PASSED!\n")
        test_results.append(('Conflict Detection', True, None))
    except Exception as e:
        print(f"✗ Conflict Detection FAILED: {e}\n")
        test_results.append(('Conflict Detection', False, str(e)))
    
    # Test 3: Conflict Prediction
    print("TEST 3: Conflict Prediction")
    print("-"*80)
    try:
        conflict_rate = generator.conflict_predictor.predict_conflict_rate(
            'Monday', '12:00-13:00'
        )
        print(f"Predicted Conflict Rate: {conflict_rate['predicted_conflict_rate']:.2%}")
        print(f"Risk Level: {conflict_rate['risk_level']}")
        
        # Validate rate is in [0, 1]
        assert 0 <= conflict_rate['predicted_conflict_rate'] <= 1, "Rate should be in [0, 1]"
        assert conflict_rate['risk_level'] in ['LOW', 'MEDIUM', 'HIGH'], "Invalid risk level"
        
        print("✓ Conflict Prediction PASSED!\n")
        test_results.append(('Conflict Prediction', True, None))
    except Exception as e:
        print(f"✗ Conflict Prediction FAILED: {e}\n")
        test_results.append(('Conflict Prediction', False, str(e)))
    
    # Test 4: Workload Balancing
    print("TEST 4: Workload Balancing")
    print("-"*80)
    try:
        workload_pred = generator.workload_balancer.predict_workload_category(
            16, 5, 30
        )
        print(f"Workload Category: {workload_pred['category']}")
        print(f"Cluster: {workload_pred['cluster']}")
        
        # Validate cluster and category
        assert workload_pred['cluster'] >= 0, "Cluster should be non-negative"
        valid_categories = ['Light', 'Moderate', 'Medium', 'Heavy', 'Overloaded', 'Unknown']
        assert workload_pred['category'] in valid_categories, f"Invalid category: {workload_pred['category']}"
        
        print("✓ Workload Balancing PASSED!\n")
        test_results.append(('Workload Balancing', True, None))
    except Exception as e:
        print(f"✗ Workload Balancing FAILED: {e}\n")
        test_results.append(('Workload Balancing', False, str(e)))
    
    # Test 5: Dynamic Adjustment
    print("TEST 5: Dynamic Adjustment")
    print("-"*80)
    try:
        adjustment_pred = generator.dynamic_adjuster.predict_adjustment_success(
            'Monday', '9:00-10:00', 'Monday', '11:00-12:00', 30
        )
        print(f"Adjustment Success Probability: {adjustment_pred['success_probability']:.2%}")
        print(f"Recommended: {adjustment_pred['recommended']}")
        
        # Validate
        assert 0 <= adjustment_pred['success_probability'] <= 1, "Probability should be in [0, 1]"
        assert isinstance(adjustment_pred['recommended'], bool), "Recommended should be boolean"
        
        print("✓ Dynamic Adjustment PASSED!\n")
        test_results.append(('Dynamic Adjustment', True, None))
    except Exception as e:
        print(f"✗ Dynamic Adjustment FAILED: {e}\n")
        test_results.append(('Dynamic Adjustment', False, str(e)))
    
    # Test 6: Validator (Enhanced)
    print("TEST 6: Enhanced Validator")
    print("-"*80)
    try:
        validator = TimetableValidator(max_daily_hours=6)
        
        # Create test timetable with known conflict
        test_df = pd.DataFrame([
            {'teacher_id': 'T001', 'classroom_id': 'C001', 'day': 'Monday', 'time_slot': '9:00-10:00', 'subject_id': 'Math'},
            {'teacher_id': 'T001', 'classroom_id': 'C002', 'day': 'Monday', 'time_slot': '9:00-10:00', 'subject_id': 'Physics'},  # Conflict!
            {'teacher_id': 'T002', 'classroom_id': 'C001', 'day': 'Monday', 'time_slot': '10:00-11:00', 'subject_id': 'Chem'},
        ])
        
        is_valid, conflicts = validator.validate(test_df)
        
        print(f"Is Valid: {is_valid}")
        print(f"Conflicts Found: {len(conflicts)}")
        print(validator.get_conflict_report())
        
        # Should detect the teacher conflict
        assert not is_valid, "Should detect the conflict"
        assert len(conflicts) >= 1, "Should have at least 1 conflict"
        
        # Test valid timetable
        valid_df = pd.DataFrame([
            {'teacher_id': 'T001', 'classroom_id': 'C001', 'day': 'Monday', 'time_slot': '9:00-10:00', 'subject_id': 'Math'},
            {'teacher_id': 'T002', 'classroom_id': 'C002', 'day': 'Monday', 'time_slot': '9:00-10:00', 'subject_id': 'Physics'},
            {'teacher_id': 'T001', 'classroom_id': 'C001', 'day': 'Monday', 'time_slot': '10:00-11:00', 'subject_id': 'Chem'},
        ])
        
        is_valid, _ = validator.validate(valid_df)
        assert is_valid, "Valid timetable should pass"
        
        print("✓ Enhanced Validator PASSED!\n")
        test_results.append(('Enhanced Validator', True, None))
    except Exception as e:
        print(f"✗ Enhanced Validator FAILED: {e}\n")
        test_results.append(('Enhanced Validator', False, str(e)))
    
    # Summary
    print("="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result, _ in test_results if result)
    total = len(test_results)
    
    for name, result, error in test_results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {name}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
    else:
        print("\n⚠️  Some tests failed. Check errors above.")
    
    print("="*80)
    return passed == total

if __name__ == "__main__":
    success = test_all_features()
    exit(0 if success else 1) 