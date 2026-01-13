# AI-Powered Automatic Timetable Generator

An intelligent timetable generation system that uses machine learning to create optimized academic schedules while minimizing conflicts and balancing workloads.

## Features

### 1. Pattern Learning (Rule-based Learning)
- Learns optimal scheduling patterns from historical data
- Recommends best time slots based on past success
- **ML Concept**: Heuristic scoring and pattern recognition

### 2. Conflict Detection (Classification)
- Automatically detects teacher and classroom conflicts
- Predicts potential scheduling issues
- **ML Concept**: Random Forest Classification

### 3. Conflict Prediction (Supervised Learning)
- Predicts conflict-prone time slots using historical data
- Identifies high-risk scheduling periods
- **ML Concept**: Linear Regression

### 4. Workload Balancing (Clustering)
- Analyzes and balances teacher workload distribution
- Ensures fair allocation of classes
- **ML Concept**: K-Means Clustering

### 5. Dynamic Adjustment (Greedy Optimization)
- Intelligently adjusts schedule when conflicts arise
- Finds optimal alternative slots automatically
- **ML Concept**: Reinforcement-style feedback with greedy optimization

## Installation
```bash
# Clone repository
git clone <repo-url>
cd ai-timetable-generator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Generate Datasets
```bash
python generate_datasets.py
```

### 2. Train Models
```bash
python train_models.py
```

### 3. Generate Timetable
```bash
python main.py
```

### 4. Run Tests
```bash
python test_system.py
```

## Project Structure
```
ai-timetable-generator/
├── data/
│   ├── raw/              # Generated datasets
│   └── generated/        # Output timetables
├── models/
│   ├── saved/            # Trained models
│   └── *.py              # Model implementations
├── utils/
│   ├── helpers.py        # Utility functions
│   └── validator.py      # Timetable validation
├── main.py               # Main generator
├── generate_datasets.py  # Dataset generation
├── train_models.py       # Model training
└── test_system.py        # Feature testing
```

## AI/ML Concepts Explained

1. **Rule-based Learning**: Pattern Learner analyzes historical schedules to identify successful patterns
2. **Random Forest**: Ensemble classifier for detecting conflicts with high accuracy
3. **Linear Regression**: Predicts conflict rates for different time slots
4. **K-Means Clustering**: Groups teachers by workload to ensure balanced distribution
5. **Greedy Optimization**: Finds best alternative slots when adjustments are needed

## Requirements
- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib

## Output
- Generated timetables in CSV format
- Conflict analysis reports
- Workload balance metrics
- Risk assessment for time slots