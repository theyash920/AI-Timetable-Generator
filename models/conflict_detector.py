import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report, f1_score, 
                             roc_auc_score, recall_score, precision_score, 
                             precision_recall_curve, average_precision_score)
import pickle

# Try to import advanced libraries (optional but recommended)
try:
    from imblearn.over_sampling import SMOTE 
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("Warning: imbalanced-learn not installed. SMOTE will be disabled.")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: xgboost not installed. Using RandomForest as fallback.")


class ConflictDetector:
    """
    AI Feature #2: Detect conflicts in scheduling
    ML Concept: Classification with RECALL-OPTIMIZED training
    
    RECALL-FOCUSED IMPROVEMENTS:
    1. SMOTE oversampling for class imbalance
    2. XGBoost model (better for imbalanced data)
    3. Conflict-specific feature engineering
    4. GridSearchCV optimized for RECALL (not accuracy)
    5. Comprehensive metrics: Recall, F1, AUC-ROC, Precision
    
    PHILOSOPHY: Missing a real conflict is MORE harmful than a false alarm.
    """
    
    def __init__(self, use_grid_search=True, use_smote=True, model_type='xgboost'):
        self.use_grid_search = use_grid_search
        self.use_smote = use_smote and SMOTE_AVAILABLE
        self.model_type = model_type if XGBOOST_AVAILABLE or model_type != 'xgboost' else 'random_forest'
        self.model = None
        self.best_params = None
        self.teacher_encoder = LabelEncoder()
        self.subject_encoder = LabelEncoder()
        self.classroom_encoder = LabelEncoder()
        self.day_encoder = LabelEncoder()
        self.slot_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_names = []
        self.cv_scores = None
        self.training_metrics = {}
    
    def _extract_hour(self, time_slot):
        """Extract starting hour from time slot string like '9:00-10:00' -> 9"""
        try:
            return int(time_slot.split(':')[0])
        except:
            return 12  # Default to noon if parsing fails
    
    def prepare_features(self, df, fit_encoders=False, full_schedule_df=None):
        """
        Prepare features for classification with CONFLICT-SPECIFIC feature engineering.
        
        New features:
        - time_slot_hour: Numeric hour of the slot
        - is_peak_hour: 1 if 9-11am or 2-4pm (high contention periods)
        - is_lunch_hour: 1 if 12-2pm (typically fewer conflicts)
        - teacher_day_load: Count of teacher's classes that day (if full schedule provided)
        - classroom_day_load: Count of classroom's classes that day (if full schedule provided)
        """
        df = df.copy()
        
        # Basic encoding
        if fit_encoders:
            df['teacher_encoded'] = self.teacher_encoder.fit_transform(df['teacher_id'])
            df['subject_encoded'] = self.subject_encoder.fit_transform(df['subject_id'])
            df['classroom_encoded'] = self.classroom_encoder.fit_transform(df['classroom_id'])
            df['day_encoded'] = self.day_encoder.fit_transform(df['day'])
            df['slot_encoded'] = self.slot_encoder.fit_transform(df['time_slot'])
        else:
            df['teacher_encoded'] = self.teacher_encoder.transform(df['teacher_id'])
            df['subject_encoded'] = self.subject_encoder.transform(df['subject_id'])
            df['classroom_encoded'] = self.classroom_encoder.transform(df['classroom_id'])
            df['day_encoded'] = self.day_encoder.transform(df['day'])
            df['slot_encoded'] = self.slot_encoder.transform(df['time_slot'])
        
        # --- CONFLICT-SPECIFIC FEATURES ---
        
        # 1. Time-based features
        df['time_slot_hour'] = df['time_slot'].apply(self._extract_hour)
        df['is_peak_hour'] = ((df['time_slot_hour'] >= 9) & (df['time_slot_hour'] <= 11) | 
                              (df['time_slot_hour'] >= 14) & (df['time_slot_hour'] <= 16)).astype(int)
        df['is_lunch_hour'] = ((df['time_slot_hour'] >= 12) & (df['time_slot_hour'] <= 13)).astype(int)
        df['is_morning'] = (df['time_slot_hour'] <= 11).astype(int)
        df['is_late_afternoon'] = (df['time_slot_hour'] >= 15).astype(int)
        
        # 2. Day-based features
        df['is_monday'] = (df['day_encoded'] == 0).astype(int)
        df['is_friday'] = (df['day'] == 'Friday').astype(int)
        df['is_midweek'] = df['day'].isin(['Tuesday', 'Wednesday', 'Thursday']).astype(int)
        
        # 3. Interaction features (potential contention indicators)
        df['teacher_day_interaction'] = df['teacher_encoded'] * 10 + df['day_encoded']
        df['teacher_slot_interaction'] = df['teacher_encoded'] * 10 + df['slot_encoded']
        df['classroom_day_interaction'] = df['classroom_encoded'] * 10 + df['day_encoded']
        df['classroom_slot_interaction'] = df['classroom_encoded'] * 10 + df['slot_encoded']
        df['day_slot_interaction'] = df['day_encoded'] * 10 + df['slot_encoded']
        
        # 4. Resource contention indicators
        # Teacher load on same day (count of other classes)
        teacher_day_counts = df.groupby(['teacher_id', 'day']).size().reset_index(name='teacher_day_load')
        df = df.merge(teacher_day_counts, on=['teacher_id', 'day'], how='left')
        df['teacher_day_load'] = df['teacher_day_load'].fillna(1)
        
        # Classroom load on same day
        classroom_day_counts = df.groupby(['classroom_id', 'day']).size().reset_index(name='classroom_day_load')
        df = df.merge(classroom_day_counts, on=['classroom_id', 'day'], how='left')
        df['classroom_day_load'] = df['classroom_day_load'].fillna(1)
        
        # High contention flag (teacher or classroom has 4+ classes that day)
        df['high_contention'] = ((df['teacher_day_load'] >= 4) | (df['classroom_day_load'] >= 4)).astype(int)
        
        # 5. Priority clash proxy (subjects that tend to conflict more)
        # Based on subject frequency - more common subjects have higher clash potential
        subject_freq = df['subject_id'].value_counts(normalize=True).to_dict()
        df['subject_popularity'] = df['subject_id'].map(subject_freq).fillna(0)
        
        features = [
            'teacher_encoded', 'subject_encoded', 'classroom_encoded', 
            'day_encoded', 'slot_encoded',
            'time_slot_hour', 'is_peak_hour', 'is_lunch_hour', 'is_morning', 'is_late_afternoon',
            'is_monday', 'is_friday', 'is_midweek',
            'teacher_day_interaction', 'teacher_slot_interaction',
            'classroom_day_interaction', 'classroom_slot_interaction',
            'day_slot_interaction',
            'teacher_day_load', 'classroom_day_load', 'high_contention',
            'subject_popularity'
        ]
        
        self.feature_names = features
        return df[features]
    
    def train(self, conflict_df, verbose=True):
        """
        Train conflict detection model with RECALL-OPTIMIZED approach.
        
        Key changes:
        1. SMOTE oversampling to balance classes
        2. XGBoost with scale_pos_weight for imbalance
        3. GridSearchCV optimized for 'recall'
        4. Comprehensive metrics reporting
        """
        if verbose:
            print("Training Conflict Detector (RECALL-OPTIMIZED)...")
            print(f"  Model type: {self.model_type}")
            print(f"  SMOTE enabled: {self.use_smote}")
        
        # Prepare features
        X = self.prepare_features(conflict_df.copy(), fit_encoders=True)
        y = conflict_df['conflict_occurred']
        
        # Report class distribution
        conflict_rate = y.mean()
        if verbose:
            print(f"\n  Class Distribution:")
            print(f"    No Conflict: {(1-conflict_rate)*100:.1f}%")
            print(f"    Conflict: {conflict_rate*100:.1f}%")
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Apply SMOTE oversampling to training data
        if self.use_smote:
            if verbose:
                print("\n  Applying SMOTE oversampling...")
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            if verbose:
                print(f"    Before SMOTE: {len(X_train)} samples")
                print(f"    After SMOTE: {len(X_train_resampled)} samples")
        else:
            X_train_resampled, y_train_resampled = X_train, y_train
        
        # Calculate class weight ratio for XGBoost
        class_ratio = (1 - conflict_rate) / conflict_rate if conflict_rate > 0 else 1
        
        if self.use_grid_search:
            if verbose:
                print("\n  Running GridSearchCV (optimizing for RECALL)...")
            
            if self.model_type == 'xgboost' and XGBOOST_AVAILABLE:
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.05, 0.1],
                    'scale_pos_weight': [1, class_ratio, class_ratio * 1.5],
                    'min_child_weight': [1, 3],
                }
                base_model = XGBClassifier(
                    random_state=42, 
                    eval_metric='aucpr'
                )
            else:
                param_grid = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2],
                    'class_weight': ['balanced', {0: 1, 1: class_ratio}]
                }
                base_model = RandomForestClassifier(random_state=42)
            
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            
            # OPTIMIZE FOR RECALL instead of F1
            grid_search = GridSearchCV(
                base_model, param_grid, cv=cv, 
                scoring='recall',  # <-- KEY CHANGE
                n_jobs=-1, verbose=0
            )
            grid_search.fit(X_train_resampled, y_train_resampled)
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            
            if verbose:
                print(f"  Best Parameters: {self.best_params}")
        else:
            # Use default model with recall-focused settings
            if self.model_type == 'xgboost' and XGBOOST_AVAILABLE:
                self.model = XGBClassifier(
                    n_estimators=200, 
                    max_depth=5,
                    scale_pos_weight=class_ratio * 1.5,  # Favor recall
                    learning_rate=0.1,
                    random_state=42,
                    eval_metric='aucpr'
                )
            else:
                self.model = RandomForestClassifier(
                    n_estimators=200, 
                    max_depth=10, 
                    class_weight={0: 1, 1: class_ratio * 1.5},  # Favor recall
                    random_state=42
                )
            self.model.fit(X_train_resampled, y_train_resampled)
        
        # Cross-validation for robust estimation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='recall')
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1] 
        
        # Comprehensive metrics
        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc_roc = roc_auc_score(y_test, y_prob)
        avg_precision = average_precision_score(y_test, y_prob)
        
        self.training_metrics = {
            'accuracy': accuracy,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'auc_roc': auc_roc,
            'avg_precision': avg_precision,
            'cv_recall_mean': self.cv_scores.mean(),
            'cv_recall_std': self.cv_scores.std()
        }
        
        if verbose:
            print(f"\n✓ Conflict Detector trained!")
            print(f"\n  === RECALL-FOCUSED METRICS ===")
            print(f"  ★ RECALL (Conflict): {recall*100:.2f}%  ← PRIMARY METRIC") 
            print(f"    F1 Score: {f1:.3f}")
            print(f"    AUC-ROC: {auc_roc:.3f}")
            print(f"    Precision: {precision:.3f}")
            print(f"    Accuracy: {accuracy*100:.2f}%")
            print(f"\n  Cross-Validation Recall: {self.cv_scores.mean()*100:.2f}% (+/- {self.cv_scores.std()*100:.2f}%)")
            print("\n  Classification Report:")
            print(classification_report(y_test, y_pred, 
                                       target_names=['No Conflict', 'Conflict']))
        
        self.is_trained = True
        return self.training_metrics
    
    def predict_conflict(self, teacher_id, subject_id, classroom_id, day, time_slot):
        """Predict if a scheduling choice will cause conflict"""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        # Create dataframe for prediction
        data = pd.DataFrame({
            'teacher_id': [teacher_id],
            'subject_id': [subject_id],
            'classroom_id': [classroom_id],
            'day': [day],
            'time_slot': [time_slot]
        })
        
        # Prepare features
        X = self.prepare_features(data, fit_encoders=False)
        
        # Predict
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        return {
            'conflict_predicted': bool(prediction),
            'conflict_probability': probability[1],
            'safe_probability': probability[0]
        }
    
    def batch_predict(self, schedule_df):
        """Predict conflicts for entire schedule"""
        X = self.prepare_features(schedule_df.copy(), fit_encoders=False)
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        schedule_df = schedule_df.copy()
        schedule_df['conflict_predicted'] = predictions
        schedule_df['conflict_probability'] = probabilities[:, 1]
        
        return schedule_df
    
    def save_model(self, filepath):
        """Save trained model and encoders"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'teacher_encoder': self.teacher_encoder,
                'subject_encoder': self.subject_encoder,
                'classroom_encoder': self.classroom_encoder,
                'day_encoder': self.day_encoder,
                'slot_encoder': self.slot_encoder,
                'is_trained': self.is_trained,
                'feature_names': self.feature_names,
                'training_metrics': self.training_metrics,
                'model_type': self.model_type
            }, f)
    
    def load_model(self, filepath):
        """Load trained model and encoders"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.teacher_encoder = data['teacher_encoder']
            self.subject_encoder = data['subject_encoder']
            self.classroom_encoder = data['classroom_encoder']
            self.day_encoder = data['day_encoder']
            self.slot_encoder = data['slot_encoder']
            self.is_trained = data['is_trained']
            self.feature_names = data.get('feature_names', [])
            self.training_metrics = data.get('training_metrics', {})
            self.model_type = data.get('model_type', 'random_forest')