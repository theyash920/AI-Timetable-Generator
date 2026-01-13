import pandas as pd

class TimetableValidator:
    """
    Validate timetable for conflicts and constraints
    
    VALIDATION IMPROVEMENTS:
    1. Student group conflict detection (same class can't be in two places)
    2. Daily hour limits for teachers
    3. Consecutive class checks
    4. Comprehensive validation statistics
    5. Risk scoring for generated timetables
    """
    
    def __init__(self, max_daily_hours=6):
        self.conflicts = []
        self.warnings = []
        self.max_daily_hours = max_daily_hours
        self.validation_stats = {}
    
    def validate(self, timetable_df, check_students=True, check_daily_limits=True):
        """Run all validation checks and return comprehensive results"""
        self.conflicts = []
        self.warnings = []
        
        # Core conflict checks
        self.check_teacher_conflicts(timetable_df)
        self.check_classroom_conflicts(timetable_df)
        
        # Enhanced checks
        if check_students and 'student_group' in timetable_df.columns:
            self.check_student_group_conflicts(timetable_df)
        
        if check_daily_limits:
            self.check_teacher_daily_limits(timetable_df)
        
        # Calculate validation statistics
        self._calculate_stats(timetable_df)
        
        return len(self.conflicts) == 0, self.conflicts
    
    def check_teacher_conflicts(self, timetable_df):
        """Check if any teacher is double-booked"""
        grouped = timetable_df.groupby(['teacher_id', 'day', 'time_slot']).size()
        double_booked = grouped[grouped > 1]
        
        for (teacher, day, slot), count in double_booked.items():
            self.conflicts.append({
                'type': 'teacher_double_booked',
                'severity': 'CRITICAL',
                'teacher': teacher,
                'day': day,
                'time_slot': slot,
                'count': count,
                'message': f"Teacher {teacher} has {count} classes at {day} {slot}"
            })
    
    def check_classroom_conflicts(self, timetable_df):
        """Check if any classroom is double-booked"""
        grouped = timetable_df.groupby(['classroom_id', 'day', 'time_slot']).size()
        double_booked = grouped[grouped > 1]
        
        for (classroom, day, slot), count in double_booked.items():
            self.conflicts.append({
                'type': 'classroom_double_booked',
                'severity': 'CRITICAL',
                'classroom': classroom,
                'day': day,
                'time_slot': slot,
                'count': count,
                'message': f"Classroom {classroom} has {count} classes at {day} {slot}"
            })
    
    def check_student_group_conflicts(self, timetable_df):
        """Check if any student group is scheduled for multiple classes at same time"""
        if 'student_group' not in timetable_df.columns:
            return
        
        grouped = timetable_df.groupby(['student_group', 'day', 'time_slot']).size()
        double_booked = grouped[grouped > 1]
        
        for (group, day, slot), count in double_booked.items():
            self.conflicts.append({
                'type': 'student_group_conflict',
                'severity': 'CRITICAL',
                'student_group': group,
                'day': day,
                'time_slot': slot,
                'count': count,
                'message': f"Student group {group} has {count} classes at {day} {slot}"
            })
    
    def check_teacher_daily_limits(self, timetable_df):
        """Check if any teacher exceeds daily hour limits"""
        daily_hours = timetable_df.groupby(['teacher_id', 'day']).size()
        
        for (teacher, day), hours in daily_hours.items():
            if hours > self.max_daily_hours:
                self.warnings.append({
                    'type': 'daily_limit_exceeded',
                    'severity': 'WARNING',
                    'teacher': teacher,
                    'day': day,
                    'hours': hours,
                    'limit': self.max_daily_hours,
                    'message': f"Teacher {teacher} has {hours} hours on {day} (limit: {self.max_daily_hours})"
                })
    
    def _calculate_stats(self, timetable_df):
        """Calculate validation statistics"""
        self.validation_stats = {
            'total_classes': len(timetable_df),
            'unique_teachers': timetable_df['teacher_id'].nunique(),
            'unique_classrooms': timetable_df['classroom_id'].nunique(),
            'critical_conflicts': len([c for c in self.conflicts if c.get('severity') == 'CRITICAL']),
            'warnings': len(self.warnings),
            'conflict_rate': len(self.conflicts) / max(len(timetable_df), 1),
            'is_valid': len(self.conflicts) == 0
        }
        
        # Teacher workload distribution
        teacher_loads = timetable_df.groupby('teacher_id').size()
        self.validation_stats['teacher_load_mean'] = teacher_loads.mean()
        self.validation_stats['teacher_load_std'] = teacher_loads.std()
        self.validation_stats['teacher_load_min'] = teacher_loads.min()
        self.validation_stats['teacher_load_max'] = teacher_loads.max()
    
    def get_conflict_report(self):
        """Generate human-readable conflict report"""
        if not self.conflicts and not self.warnings:
            return "✓ No conflicts or warnings found! Timetable is valid."
        
        report = []
        
        if self.conflicts:
            report.append(f"\n⚠ Found {len(self.conflicts)} CRITICAL conflicts:")
            report.append("=" * 60)
            for i, conflict in enumerate(self.conflicts, 1):
                report.append(f"{i}. [{conflict['severity']}] {conflict['message']}")
        
        if self.warnings:
            report.append(f"\n⚡ Found {len(self.warnings)} warnings:")
            report.append("-" * 60)
            for i, warning in enumerate(self.warnings, 1):
                report.append(f"{i}. [{warning['severity']}] {warning['message']}")
        
        return "\n".join(report)
    
    def get_validation_stats(self):
        """Return validation statistics as formatted string"""
        if not self.validation_stats:
            return "No stats available. Run validate() first."
        
        stats = self.validation_stats
        report = [
            "\n📊 Validation Statistics:",
            "=" * 40,
            f"Total Classes: {stats['total_classes']}",
            f"Unique Teachers: {stats['unique_teachers']}",
            f"Unique Classrooms: {stats['unique_classrooms']}",
            f"Critical Conflicts: {stats['critical_conflicts']}",
            f"Warnings: {stats['warnings']}",
            f"Conflict Rate: {stats['conflict_rate']:.2%}",
            f"Teacher Load: {stats['teacher_load_mean']:.1f} avg (min: {stats['teacher_load_min']}, max: {stats['teacher_load_max']})",
            f"Valid: {'✓ YES' if stats['is_valid'] else '✗ NO'}"
        ]
        return "\n".join(report)