import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

class DatasetGenerator:
    def __init__(self):
        self.teachers = [f'T{str(i).zfill(3)}' for i in range(1, 21)]  # 20 teachers
        self.subjects = ['Mathematics', 'Physics', 'Chemistry', 'Biology', 
                        'English', 'History', 'Geography', 'Computer Science',
                        'Economics', 'Physical Education']
        self.classrooms = [f'C{str(i).zfill(3)}' for i in range(1, 16)]  # 15 classrooms
        self.days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
        self.time_slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
                          '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
        self.semesters = ['Fall2023', 'Spring2024', 'Fall2024']
        
    def generate_historical_timetables(self, n_records=500):
        """Generate historical timetable data"""
        print("Generating historical timetables...")
        
        data = []
        for i in range(n_records):
            # Simulate quality scores based on patterns
            day = random.choice(self.days)
            time_slot = random.choice(self.time_slots)
            
            # Morning slots tend to have higher quality
            base_quality = 0.7
            if time_slot in ['9:00-10:00', '10:00-11:00', '11:00-12:00']:
                base_quality = 0.8
            # Avoid lunch time
            elif time_slot == '12:00-13:00':
                base_quality = 0.5
            # Friday afternoon is less preferred
            if day == 'Friday' and time_slot in ['15:00-16:00', '16:00-17:00']:
                base_quality = 0.6
                
            quality_score = min(1.0, base_quality + random.uniform(-0.2, 0.2))
            
            data.append({
                'schedule_id': i + 1,
                'teacher_id': random.choice(self.teachers),
                'subject_id': random.choice(self.subjects),
                'classroom_id': random.choice(self.classrooms),
                'day': day,
                'time_slot': time_slot,
                'semester': random.choice(self.semesters),
                'quality_score': round(quality_score, 2),
                'student_count': random.randint(20, 45)
            })
        
        df = pd.DataFrame(data)
        return df
    
    def generate_conflict_records(self, n_records=300):
        """Generate conflict detection training data"""
        print("Generating conflict records...")
        
        data = []
        for i in range(n_records):
            teacher = random.choice(self.teachers)
            day = random.choice(self.days)
            time_slot = random.choice(self.time_slots)
            classroom = random.choice(self.classrooms)
            
            # Simulate conflicts with patterns
            # More conflicts on popular time slots
            conflict_probability = 0.3
            if time_slot in ['10:00-11:00', '11:00-12:00', '14:00-15:00']:
                conflict_probability = 0.5
            
            conflict_occurred = random.random() < conflict_probability
            
            if conflict_occurred:
                conflict_type = random.choice([
                    'teacher_double_booked',
                    'classroom_unavailable',
                    'teacher_unavailable',
                    'classroom_conflict'
                ])
            else:
                conflict_type = 'none'
            
            data.append({
                'schedule_id': i + 1,
                'teacher_id': teacher,
                'subject_id': random.choice(self.subjects),
                'classroom_id': classroom,
                'day': day,
                'time_slot': time_slot,
                'conflict_occurred': 1 if conflict_occurred else 0,
                'conflict_type': conflict_type,
                'semester': random.choice(self.semesters)
            })
        
        df = pd.DataFrame(data)
        return df
    
    def generate_conflict_prone_slots(self, n_records=100):
        """Generate historical conflict rate data for time slots"""
        print("Generating conflict-prone slot data...")
        
        data = []
        slot_id = 1
        
        for semester in self.semesters:
            for day in self.days:
                for time_slot in self.time_slots:
                    total_schedules = random.randint(30, 60)
                    
                    # Simulate conflict patterns
                    base_conflict_rate = 0.15
                    if time_slot in ['10:00-11:00', '11:00-12:00']:
                        base_conflict_rate = 0.35
                    elif time_slot == '12:00-13:00':
                        base_conflict_rate = 0.45
                    elif day == 'Monday' and time_slot == '9:00-10:00':
                        base_conflict_rate = 0.40
                    
                    conflict_rate = min(0.8, base_conflict_rate + random.uniform(-0.1, 0.1))
                    conflicts_occurred = int(total_schedules * conflict_rate)
                    
                    data.append({
                        'slot_id': slot_id,
                        'day': day,
                        'time_slot': time_slot,
                        'semester': semester,
                        'total_schedules': total_schedules,
                        'conflicts_occurred': conflicts_occurred,
                        'conflict_rate': round(conflict_rate, 3)
                    })
                    slot_id += 1
        
        df = pd.DataFrame(data)
        return df
    
    def generate_teacher_workload(self, n_records=120):
        """Generate teacher workload history"""
        print("Generating teacher workload data...")
        
        data = []
        record_id = 1
        
        for teacher in self.teachers:
            for semester in self.semesters:
                total_hours = random.randint(10, 24)
                classes_taught = random.randint(3, 8)
                avg_class_size = random.randint(20, 45)
                
                # Satisfaction inversely related to overwork
                if total_hours > 20:
                    satisfaction = random.uniform(0.4, 0.7)
                elif total_hours < 14:
                    satisfaction = random.uniform(0.6, 0.8)
                else:
                    satisfaction = random.uniform(0.7, 0.95)
                
                data.append({
                    'record_id': record_id,
                    'teacher_id': teacher,
                    'semester': semester,
                    'total_hours': total_hours,
                    'classes_taught': classes_taught,
                    'avg_class_size': avg_class_size,
                    'satisfaction_score': round(satisfaction, 2)
                })
                record_id += 1
        
        df = pd.DataFrame(data)
        return df
    
    def generate_adjustment_scenarios(self, n_records=150):
        """Generate dynamic adjustment scenarios"""
        print("Generating adjustment scenarios...")
        
        data = []
        for i in range(n_records):
            teacher = random.choice(self.teachers)
            original_day = random.choice(self.days)
            original_slot = random.choice(self.time_slots)
            
            # Generate alternative slot
            new_day = random.choice(self.days)
            new_slot = random.choice(self.time_slots)
            
            # Success depends on similarity and availability
            success_prob = 0.7
            if original_day == new_day:
                success_prob += 0.1
            if abs(self.time_slots.index(original_slot) - 
                   self.time_slots.index(new_slot)) <= 1:
                success_prob += 0.1
            
            adjustment_success = 1 if random.random() < min(0.95, success_prob) else 0
            students_affected = random.randint(15, 50)
            
            data.append({
                'incident_id': i + 1,
                'teacher_id': teacher,
                'original_day': original_day,
                'original_slot': original_slot,
                'new_day': new_day,
                'new_slot': new_slot,
                'adjustment_success': adjustment_success,
                'students_affected': students_affected,
                'reason': random.choice(['teacher_sick', 'emergency', 
                                        'classroom_unavailable', 'scheduled_event'])
            })
        
        df = pd.DataFrame(data)
        return df
    
    def generate_all_datasets(self):
        """Generate all datasets and save to CSV"""
        
        # Create directories if they don't exist
        os.makedirs('data/raw', exist_ok=True)
        
        # Generate datasets
        df_historical = self.generate_historical_timetables(500)
        df_conflicts = self.generate_conflict_records(300)
        df_slots = self.generate_conflict_prone_slots(100)
        df_workload = self.generate_teacher_workload(120)
        df_adjustments = self.generate_adjustment_scenarios(150)
        
        # Save to CSV
        df_historical.to_csv('data/raw/historical_timetables.csv', index=False)
        df_conflicts.to_csv('data/raw/conflict_records.csv', index=False)
        df_slots.to_csv('data/raw/conflict_prone_slots.csv', index=False)
        df_workload.to_csv('data/raw/teacher_workload.csv', index=False)
        df_adjustments.to_csv('data/raw/adjustment_scenarios.csv', index=False)
        
        print("\n✓ All datasets generated successfully!")
        print(f"✓ Historical Timetables: {len(df_historical)} records")
        print(f"✓ Conflict Records: {len(df_conflicts)} records")
        print(f"✓ Conflict-Prone Slots: {len(df_slots)} records")
        print(f"✓ Teacher Workload: {len(df_workload)} records")
        print(f"✓ Adjustment Scenarios: {len(df_adjustments)} records")
        
        return {
            'historical': df_historical,
            'conflicts': df_conflicts,
            'slots': df_slots,
            'workload': df_workload,
            'adjustments': df_adjustments
        }

# Run the generator
if __name__ == "__main__":
    generator = DatasetGenerator()
    datasets = generator.generate_all_datasets()