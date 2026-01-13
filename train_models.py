import os
import pandas as pd
from models.pattern_learner import PatternLearner
from models.conflict_detector import ConflictDetector
from models.conflict_predictor import ConflictPredictor
from models.workload_balancer import WorkloadBalancer
from models.dynamic_adjuster import DynamicAdjuster

def train_all_models():
    """Train all AI models"""
    
    print("="*80)
    print("TRAINING ALL AI MODELS")
    print("="*80 + "\n")
    
    # Create models directory if doesn't exist
    os.makedirs('models/saved', exist_ok=True)
    
    # Load datasets
    print("Loading datasets...")
    df_historical = pd.read_csv('data/raw/historical_timetables.csv')
    df_conflicts = pd.read_csv('data/raw/conflict_records.csv')
    df_slots = pd.read_csv('data/raw/conflict_prone_slots.csv')
    df_workload = pd.read_csv('data/raw/teacher_workload.csv')
    df_adjustments = pd.read_csv('data/raw/adjustment_scenarios.csv')
    print("✓ Datasets loaded\n")
    
    # Train Model 1: Pattern Learner
    print("\n" + "-"*80)
    pattern_learner = PatternLearner()
    pattern_learner.train(df_historical)
    pattern_learner.save_model('models/saved/pattern_learner.pkl')
    print("✓ Pattern Learner saved")
    
    # Train Model 2: Conflict Detector
    print("\n" + "-"*80)
    conflict_detector = ConflictDetector()
    conflict_detector.train(df_conflicts)
    conflict_detector.save_model('models/saved/conflict_detector.pkl')
    print("✓ Conflict Detector saved")
    
    # Train Model 3: Conflict Predictor
    print("\n" + "-"*80)
    conflict_predictor = ConflictPredictor()
    conflict_predictor.train(df_slots)
    conflict_predictor.save_model('models/saved/conflict_predictor.pkl')
    print("✓ Conflict Predictor saved")
    
    # Train Model 4: Workload Balancer
    print("\n" + "-"*80)
    workload_balancer = WorkloadBalancer()
    workload_balancer.train(df_workload)
    workload_balancer.save_model('models/saved/workload_balancer.pkl')
    print("✓ Workload Balancer saved")
    
    # Train Model 5: Dynamic Adjuster
    print("\n" + "-"*80)
    dynamic_adjuster = DynamicAdjuster()
    dynamic_adjuster.train(df_adjustments)
    dynamic_adjuster.save_model('models/saved/dynamic_adjuster.pkl')
    print("✓ Dynamic Adjuster saved")
    
    print("\n" + "="*80)
    print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print("="*80)

if __name__ == "__main__":
    train_all_models()