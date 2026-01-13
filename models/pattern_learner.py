import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle

class PatternLearner:
    """
    AI Feature #1: Learn patterns from historical timetables
    ML Concept: Rule-based learning with heuristic scoring
    """
    
    def __init__(self):
        self.slot_scores = {}
        self.teacher_preferences = {}
        self.subject_patterns = {}
        self.is_trained = False
    
    def train(self, historical_df):
        """Learn patterns from historical successful timetables"""
        print("Training Pattern Learner...")
        
        # Learn slot quality scores
        self._learn_slot_scores(historical_df)
        
        # Learn teacher preferences
        self._learn_teacher_preferences(historical_df)
        
        # Learn subject patterns
        self._learn_subject_patterns(historical_df)
        
        self.is_trained = True
        print("✓ Pattern Learner trained successfully!")
    
    def _learn_slot_scores(self, df):
        """Learn which time slots tend to produce better schedules"""
        grouped = df.groupby(['day', 'time_slot'])['quality_score'].mean()
        
        for (day, slot), score in grouped.items():
            key = f"{day}_{slot}"
            self.slot_scores[key] = score
    
    def _learn_teacher_preferences(self, df):
        """Learn teacher scheduling preferences"""
        for teacher in df['teacher_id'].unique():
            teacher_data = df[df['teacher_id'] == teacher]
            
            # Find preferred time slots
            preferred_slots = teacher_data.groupby(['day', 'time_slot']).size().sort_values(ascending=False).head(3)
            
            self.teacher_preferences[teacher] = {
                'preferred_slots': list(preferred_slots.index),
                'avg_quality': teacher_data['quality_score'].mean()
            }
    
    def _learn_subject_patterns(self, df):
        """Learn optimal patterns for subjects"""
        for subject in df['subject_id'].unique():
            subject_data = df[df['subject_id'] == subject]
            
            self.subject_patterns[subject] = {
                'best_time_slots': subject_data.groupby('time_slot')['quality_score'].mean().sort_values(ascending=False).head(3).index.tolist(),
                'avg_student_count': subject_data['student_count'].mean()
            }
    
    def predict_slot_quality(self, day, time_slot, teacher_id=None, subject_id=None):
        """Predict quality score for a given slot combination"""
        if not self.is_trained:
            return 0.5  # Default score if not trained
        
        key = f"{day}_{time_slot}"
        base_score = self.slot_scores.get(key, 0.5)
        
        # Adjust based on teacher preference
        if teacher_id and teacher_id in self.teacher_preferences:
            if (day, time_slot) in self.teacher_preferences[teacher_id]['preferred_slots']:
                base_score += 0.1
        
        # Adjust based on subject pattern
        if subject_id and subject_id in self.subject_patterns:
            if time_slot in self.subject_patterns[subject_id]['best_time_slots']:
                base_score += 0.1
        
        return min(1.0, base_score)
    
    def get_best_slots(self, teacher_id=None, subject_id=None, top_n=5):
        """Get best time slots for given teacher and subject"""
        slot_scores = []
        
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
        time_slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
                     '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
        
        for day in days:
            for slot in time_slots:
                score = self.predict_slot_quality(day, slot, teacher_id, subject_id)
                slot_scores.append({
                    'day': day,
                    'time_slot': slot,
                    'score': score
                })
        
        # Sort by score
        slot_scores.sort(key=lambda x: x['score'], reverse=True)
        
        return slot_scores[:top_n]
    
    def save_model(self, filepath):
        """Save trained model"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'slot_scores': self.slot_scores,
                'teacher_preferences': self.teacher_preferences,
                'subject_patterns': self.subject_patterns,
                'is_trained': self.is_trained
            }, f)
    
    def load_model(self, filepath):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.slot_scores = data['slot_scores']
            self.teacher_preferences = data['teacher_preferences']
            self.subject_patterns = data['subject_patterns']
            self.is_trained = data['is_trained']