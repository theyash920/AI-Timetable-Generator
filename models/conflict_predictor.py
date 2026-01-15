import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import pickle

class ConflictPredictor:
    """
    AI Feature #3: Predict conflict-prone time slots
    ML Concept: Regression with Polynomial Features and Regularization
    
    ACCURACY IMPROVEMENTS:
    1. Ridge Regression with regularization to prevent overfitting
    2. Polynomial features to capture non-linear relationships
    3. Feature scaling for better convergence
    4. Time-based features (morning/afternoon, day of week patterns)
    5. Cross-validation for robust model evaluation
    """
    
    def __init__(self, use_polynomial=True):
        self.use_polynomial = use_polynomial
        self.model = None
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=2, include_bias=False) if use_polynomial else None
        self.day_encoder = LabelEncoder()
        self.slot_encoder = LabelEncoder()
        self.is_trained = False
        self.conflict_threshold = 0.3  # 30% conflict rate threshold
        self.cv_scores = None
        self.best_alpha = None
    
    def prepare_features(self, df, fit_encoders=False):
        """Prepare features for prediction with enhanced feature engineering"""
        df = df.copy()
        
        if fit_encoders:
            df['day_encoded'] = self.day_encoder.fit_transform(df['day'])
            df['slot_encoded'] = self.slot_encoder.fit_transform(df['time_slot'])
        else:
            df['day_encoded'] = self.day_encoder.transform(df['day'])
            df['slot_encoded'] = self.slot_encoder.transform(df['time_slot'])
        
        # Enhanced feature engineering
        df['total_schedules'] = df['total_schedules'] if 'total_schedules' in df.columns else 50
        
        # Time-based features
        df['is_morning'] = (df['slot_encoded'] <= 2).astype(int)  # Slots 0, 1, 2
        df['is_lunch'] = (df['slot_encoded'] == 3).astype(int)    # Lunch slot
        df['is_late_afternoon'] = (df['slot_encoded'] >= 5).astype(int)  # Late slots
        
        # Day-based features
        df['is_monday'] = (df['day_encoded'] == 0).astype(int)
        df['is_friday'] = (df['day_encoded'] == 4).astype(int)
        
        # Interaction features
        df['day_slot_interaction'] = df['day_encoded'] * df['slot_encoded']
        
        features = ['day_encoded', 'slot_encoded', 'total_schedules',
                   'is_morning', 'is_lunch', 'is_late_afternoon',
                   'is_monday', 'is_friday', 'day_slot_interaction']
        
        return df[features]
    
    def train(self, conflict_slots_df, verbose=True):
        """Train conflict rate prediction model with cross-validation"""
        if verbose:
            print("Training Conflict Predictor...")
        
        # Prepare features
        X = self.prepare_features(conflict_slots_df.copy(), fit_encoders=True)
        y = conflict_slots_df['conflict_rate']
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply polynomial features if enabled
        if self.use_polynomial:
            X_poly = self.poly.fit_transform(X_scaled)
            if verbose:
                print(f"  Using polynomial features: {X_poly.shape[1]} features")
        else:
            X_poly = X_scaled
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_poly, y, test_size=0.2, random_state=42
        )
        
        # HYPERPARAMETER TUNING for Ridge regression alpha
        alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        best_score = -np.inf
        best_alpha = 1.0
        
        for alpha in alphas:
            ridge = Ridge(alpha=alpha, random_state=42)
            scores = cross_val_score(ridge, X_train, y_train, cv=5, scoring='r2')
            if scores.mean() > best_score:
                best_score = scores.mean()
                best_alpha = alpha
        
        self.best_alpha = best_alpha
        
        # Train final model with best alpha
        self.model = Ridge(alpha=best_alpha, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Cross-validation on full data
        self.cv_scores = cross_val_score(self.model, X_poly, y, cv=5, scoring='r2')
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        if verbose:
            print(f"✓ Conflict Predictor trained!")
            print(f"  Best Alpha: {best_alpha}")
            print(f"  R² Score: {r2:.3f}")
            print(f"  Mean Absolute Error: {mae:.4f}")
            print(f"  Mean Squared Error: {mse:.4f}")
            print(f"  Cross-Validation R²: {self.cv_scores.mean():.3f} (+/- {self.cv_scores.std():.3f})")
        
        self.is_trained = True
        return {'r2': r2, 'mse': mse, 'mae': mae, 'cv_mean': self.cv_scores.mean()}
    
    def predict_conflict_rate(self, day, time_slot, total_schedules=50):
        """Predict conflict rate for a time slot"""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        # Create dataframe for prediction
        data = pd.DataFrame({
            'day': [day],
            'time_slot': [time_slot],
            'total_schedules': [total_schedules]
        })
        
        # Prepare features
        X = self.prepare_features(data, fit_encoders=False)
        
        # Scale features (must match training) - convert to DataFrame to preserve feature names
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Apply polynomial features if enabled
        if self.use_polynomial and self.poly is not None:
            # Convert back to numpy array for polynomial features (match training format)
            X_poly = self.poly.transform(X_scaled.values)
        else:
            X_poly = X_scaled
        
        # Predict
        conflict_rate = self.model.predict(X_poly)[0]
        
        # Ensure rate is between 0 and 1
        conflict_rate = max(0.0, min(1.0, conflict_rate))
        
        return {
            'day': day,
            'time_slot': time_slot,
            'predicted_conflict_rate': conflict_rate,
            'is_high_risk': conflict_rate > self.conflict_threshold,
            'risk_level': self._get_risk_level(conflict_rate)
        }
    
    def _get_risk_level(self, conflict_rate):
        """Categorize risk level"""
        if conflict_rate < 0.2:
            return 'LOW'
        elif conflict_rate < 0.4:
            return 'MEDIUM'
        else:
            return 'HIGH'
    
    def get_all_slot_predictions(self):
        """Get predictions for all possible time slots"""
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
        time_slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
                     '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
        
        predictions = []
        for day in days:
            for slot in time_slots:
                pred = self.predict_conflict_rate(day, slot)
                predictions.append(pred)
        
        return pd.DataFrame(predictions).sort_values('predicted_conflict_rate', ascending=False)
    
    def get_safe_slots(self, top_n=10):
        """Get safest time slots"""
        all_predictions = self.get_all_slot_predictions()
        return all_predictions.head(top_n)
    
    def get_risky_slots(self, top_n=10):
        """Get riskiest time slots to avoid"""
        all_predictions = self.get_all_slot_predictions()
        return all_predictions.tail(top_n)
    
    def save_model(self, filepath):
        """Save trained model with all components"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'poly': self.poly,
                'use_polynomial': self.use_polynomial,
                'day_encoder': self.day_encoder,
                'slot_encoder': self.slot_encoder,
                'is_trained': self.is_trained,
                'conflict_threshold': self.conflict_threshold,
                'best_alpha': self.best_alpha
            }, f)
    
    def load_model(self, filepath):
        """Load trained model with all components"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data.get('scaler', StandardScaler())
            self.poly = data.get('poly', None)
            self.use_polynomial = data.get('use_polynomial', False)
            self.day_encoder = data['day_encoder']
            self.slot_encoder = data['slot_encoder']
            self.is_trained = data['is_trained']
            self.conflict_threshold = data['conflict_threshold']
            self.best_alpha = data.get('best_alpha', 1.0)