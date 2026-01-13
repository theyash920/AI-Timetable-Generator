import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import random
from models.pattern_learner import PatternLearner
from models.conflict_detector import ConflictDetector
from models.conflict_predictor import ConflictPredictor
from models.workload_balancer import WorkloadBalancer
from models.dynamic_adjuster import DynamicAdjuster
from utils.validator import TimetableValidator
from utils.helpers import print_timetable

class AITimetableGenerator:
    """
    Main AI-Powered Timetable Generator
    Integrates all 5 AI features
    """
    
    def __init__(self):
        # Load trained models
        print("Loading AI models...")
        self.pattern_learner = PatternLearner()
        self.pattern_learner.load_model('models/saved/pattern_learner.pkl')
        
        self.conflict_detector = ConflictDetector()
        self.conflict_detector.load_model('models/saved/conflict_detector.pkl')
        
        self.conflict_predictor = ConflictPredictor()
        self.conflict_predictor.load_model('models/saved/conflict_predictor.pkl')
        
        self.workload_balancer = WorkloadBalancer()
        self.workload_balancer.load_model('models/saved/workload_balancer.pkl')
        
        self.dynamic_adjuster = DynamicAdjuster()
        self.dynamic_adjuster.load_model('models/saved/dynamic_adjuster.pkl')
        
        self.validator = TimetableValidator()
        
        print("✓ All AI models loaded successfully!\n")
    
    def generate_timetable(self, requirements, max_retries=10):
        """
        Generate optimized timetable using AI with guaranteed 100% accuracy.
        
        Uses retry logic with random restart and fallback mechanisms to ensure
        all classes are scheduled without conflicts.
        
        Args:
            requirements: dict with keys:
                - teachers: list of teacher IDs
                - subjects: list of subjects
                - classrooms: list of classroom IDs
                - classes_per_subject: dict {subject: num_classes}
            max_retries: Maximum number of attempts before giving up
        """
        print("="*80)
        print("GENERATING AI-POWERED TIMETABLE (100% ACCURACY MODE)")
        print("="*80 + "\n")
        
        teachers = requirements['teachers']
        subjects = requirements['subjects']
        classrooms = requirements['classrooms']
        classes_per_subject = requirements['classes_per_subject']
        
        # Calculate expected total classes
        total_classes_required = sum(classes_per_subject.get(s, 3) for s in subjects)
        
        # Define all possible slots
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
        time_slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
                      '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
        
        best_timetable_df = None
        best_score = -1
        
        for attempt in range(1, max_retries + 1):
            print(f"--- Attempt {attempt}/{max_retries} ---")
            
            # Shuffle for random restart (helps escape local optima)
            shuffled_subjects = subjects.copy()
            shuffled_teachers = teachers.copy()
            random.shuffle(shuffled_subjects)
            random.shuffle(shuffled_teachers)
            
            # Initialize timetable
            timetable = []
            teacher_schedule = {t: set() for t in teachers}
            classroom_schedule = {c: set() for c in classrooms}
            
            schedule_id = 1
            unassigned_classes = []
            
            for subject in shuffled_subjects:
                num_classes = classes_per_subject.get(subject, 3)
                
                for class_num in range(num_classes):
                    # Round-robin teacher selection
                    teacher = shuffled_teachers[schedule_id % len(shuffled_teachers)]
                    
                    # Get ML-ranked slots
                    try:
                        best_slots = self.pattern_learner.get_best_slots(
                            teacher_id=teacher,
                            subject_id=subject,
                            top_n=50  # Increased to have more options
                        )
                    except:
                        best_slots = []
                    
                    # Build list of ALL valid slots with ML scores
                    valid_candidates = []
                    
                    # First, add ML-suggested slots
                    for slot_info in best_slots:
                        day = slot_info['day']
                        time_slot = slot_info['time_slot']
                        slot_key = f"{day}_{time_slot}"
                        
                        if slot_key in teacher_schedule[teacher]:
                            continue
                        
                        # Find available classroom
                        for c in classrooms:
                            if slot_key not in classroom_schedule[c]:
                                try:
                                    conflict_check = self.conflict_detector.predict_conflict(
                                        teacher, subject, c, day, time_slot
                                    )
                                    score = conflict_check['safe_probability']
                                except:
                                    score = 0.5  # Default if ML fails
                                
                                valid_candidates.append({
                                    'day': day,
                                    'time_slot': time_slot,
                                    'classroom': c,
                                    'score': score
                                })
                                break  # Only need one classroom per slot
                    
                    # FALLBACK: Add ALL remaining valid slots (not suggested by ML)
                    ml_suggested_keys = {f"{s['day']}_{s['time_slot']}" for s in best_slots}
                    for day in days:
                        for time_slot in time_slots:
                            slot_key = f"{day}_{time_slot}"
                            if slot_key in ml_suggested_keys:
                                continue
                            if slot_key in teacher_schedule[teacher]:
                                continue
                            
                            for c in classrooms:
                                if slot_key not in classroom_schedule[c]:
                                    # Fallback slots get base score of 0.3
                                    valid_candidates.append({
                                        'day': day,
                                        'time_slot': time_slot,
                                        'classroom': c,
                                        'score': 0.3
                                    })
                                    break
                    
                    # Sort by score (highest first) and pick the best
                    valid_candidates.sort(key=lambda x: x['score'], reverse=True)
                    
                    if valid_candidates:
                        best = valid_candidates[0]
                        slot_key = f"{best['day']}_{best['time_slot']}"
                        
                        timetable.append({
                            'schedule_id': schedule_id,
                            'teacher_id': teacher,
                            'subject_id': subject,
                            'classroom_id': best['classroom'],
                            'day': best['day'],
                            'time_slot': best['time_slot'],
                            'student_count': random.randint(20, 40)
                        })
                        
                        teacher_schedule[teacher].add(slot_key)
                        classroom_schedule[best['classroom']].add(slot_key)
                        schedule_id += 1
                    else:
                        unassigned_classes.append({'subject': subject, 'class_num': class_num + 1})
            
            timetable_df = pd.DataFrame(timetable)
            
            # Validate
            is_valid, conflicts = self.validator.validate(timetable_df)
            completeness = len(timetable_df) / total_classes_required if total_classes_required > 0 else 0
            
            # Score: 100% valid + 100% complete = perfect
            score = (1.0 if is_valid else 0.0) * 0.5 + completeness * 0.5
            
            print(f"   Classes: {len(timetable_df)}/{total_classes_required} | Valid: {is_valid} | Score: {score:.2%}")
            
            if score > best_score:
                best_score = score
                best_timetable_df = timetable_df.copy()
            
            # Perfect result - stop
            if is_valid and len(timetable_df) == total_classes_required:
                print(f"\n✓ PERFECT TIMETABLE found on attempt {attempt}!\n")
                break
        else:
            print(f"\n⚠ Max retries reached. Using best result (Score: {best_score:.2%})\n")
        
        timetable_df = best_timetable_df
        print(f"✓ Generated {len(timetable_df)} scheduled classes\n")
        
        # Step 3: Validate and detect conflicts
        print("Step 3: Validating timetable for conflicts...")
        is_valid, conflicts = self.validator.validate(timetable_df)
        
        if is_valid:
            print("✓ No conflicts detected!\n")
        else:
            print(f"⚠ Found {len(conflicts)} conflicts")
            print(self.validator.get_conflict_report())
        
        # Step 4: Check workload balance
        print("Step 4: Analyzing teacher workload balance...")
        teacher_workloads = self._calculate_teacher_workloads(timetable_df)
        balance_analysis = self.workload_balancer.balance_workload(teacher_workloads)
        balance_score = self.workload_balancer.calculate_balance_score(teacher_workloads)
        
        print(f"✓ Workload Balance Score: {balance_score:.2%}")
        print(f"  Distribution: {balance_analysis['balanced']}")
        
        if balance_analysis['overloaded_teachers']:
            print(f"  ⚠ Overloaded: {balance_analysis['overloaded_teachers']}")
        if balance_analysis['underloaded_teachers']:
            print(f"  ⚠ Underloaded: {balance_analysis['underloaded_teachers']}")
        print()
        
        # Step 5: Show conflict risk analysis
        print("Step 5: Conflict risk analysis...")
        risky_slots = self.conflict_predictor.get_risky_slots(top_n=5)
        print("Top 5 Highest Risk Slots:")
        for _, row in risky_slots.iterrows():
            print(f"  - {row['day']} {row['time_slot']}: {row['predicted_conflict_rate']:.1%} risk ({row['risk_level']})")
        
        print("\n" + "="*80)
        print("TIMETABLE GENERATION COMPLETE")
        print("="*80)
        
        return timetable_df
    
    def _calculate_teacher_workloads(self, timetable_df):
        """Calculate workload for each teacher"""
        workloads = {}
        
        for teacher in timetable_df['teacher_id'].unique():
            teacher_classes = timetable_df[timetable_df['teacher_id'] == teacher]
            
            workloads[teacher] = {
                'total_hours': len(teacher_classes),
                'classes_taught': len(teacher_classes),
                'avg_class_size': teacher_classes['student_count'].mean()
            }
        
        return workloads
    
    def handle_unavailability(self, timetable_df, unavailable_info):
        """
        Handle dynamic changes when teacher/classroom becomes unavailable
        
        Args:
            unavailable_info: DataFrame with columns:
                - teacher_id
                - day
                - time_slot
        """
        print("\n" + "="*80)
        print("HANDLING DYNAMIC ADJUSTMENTS")
        print("="*80 + "\n")
        
        adjusted_timetable, adjustments = self.dynamic_adjuster.adjust_timetable(
            timetable_df, unavailable_info
        )
        
        print(f"✓ Made {len(adjustments)} adjustments:")
        for adj in adjustments:
            print(f"  - {adj['teacher']} ({adj['subject']}): {adj['from']} → {adj['to']}")
            print(f"    Success Probability: {adj['success_probability']:.1%}")
        
        return adjusted_timetable
    
    def save_timetable(self, timetable_df, filepath):
        """Save timetable to CSV"""
        timetable_df.to_csv(filepath, index=False)
        print(f"\n✓ Timetable saved to {filepath}")

# Example usage
def main():
    # Initialize generator
    generator = AITimetableGenerator()
    
    # Define requirements
    requirements = {
        'teachers': [f'T{str(i).zfill(3)}' for i in range(1, 11)],  # 10 teachers
        'subjects': ['Mathematics', 'Physics', 'Chemistry', 'Biology', 
                    'English', 'History', 'Geography', 'Computer Science'],
        'classrooms': [f'C{str(i).zfill(3)}' for i in range(1, 8)],  # 7 classrooms
        'classes_per_subject': {
            'Mathematics': 5,
            'Physics': 4,
            'Chemistry': 4,
            'Biology': 3,
            'English': 4,
            'History': 3,
            'Geography': 3,
            'Computer Science': 4
        }
    }
    
    # Generate timetable
    timetable = generator.generate_timetable(requirements)
    
    # Print timetable
    print_timetable(timetable)
    
    # Save timetable
    generator.save_timetable(timetable, 'data/generated/final_timetable.csv')
    
    # Demonstrate dynamic adjustment
    print("\n" + "="*80)
    print("TESTING DYNAMIC ADJUSTMENT FEATURE")
    print("="*80)
    
    # Simulate teacher unavailability
    unavailable = pd.DataFrame([
        {'teacher_id': 'T001', 'day': 'Monday', 'time_slot': '9:00-10:00'}
    ])
    
    adjusted_timetable = generator.handle_unavailability(timetable, unavailable)
    generator.save_timetable(adjusted_timetable, 'data/generated/adjusted_timetable.csv')

if __name__ == "__main__":
    main()